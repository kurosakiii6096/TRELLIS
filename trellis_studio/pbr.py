"""UV unwrap and bake standard glTF metallic-roughness maps from Mesh colors."""
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image


def _bake_vertex_colors(vertices, faces, uvs, colors, size):
    import nvdiffrast.torch as dr

    device = vertices.device
    uv_clip = torch.cat((uvs * 2 - 1, torch.full_like(uvs[:, :1], .5),
                         torch.ones_like(uvs[:, :1])), dim=-1)[None]
    rast_ctx = dr.RasterizeCudaContext(device=device)
    rast, _ = dr.rasterize(rast_ctx, uv_clip, faces.int(), (size, size))
    color_map, _ = dr.interpolate(colors[None], rast, faces.int())
    mask = rast[0, ..., 3] > 0
    rgb = (color_map[0].clamp(0, 1) * 255).byte()
    rgb[~mask] = 0
    image = Image.fromarray(rgb.cpu().numpy()).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    missing = (~mask).byte().cpu().numpy()
    if missing.any():
        array = cv2.inpaint(np.asarray(image), missing, 3, cv2.INPAINT_TELEA)
        image = Image.fromarray(array)
    del rast_ctx
    return image


def _bake_normal_map(vertices, faces, uvs, smooth_normals, size):
    import nvdiffrast.torch as dr

    device = vertices.device
    indices = faces.long()
    positions = vertices[indices].reshape(-1, 3)
    tri_uv = uvs[indices]
    edge1 = positions.reshape(-1, 3, 3)[:, 1] - positions.reshape(-1, 3, 3)[:, 0]
    edge2 = positions.reshape(-1, 3, 3)[:, 2] - positions.reshape(-1, 3, 3)[:, 0]
    uv1 = tri_uv[:, 1] - tri_uv[:, 0]
    uv2 = tri_uv[:, 2] - tri_uv[:, 0]
    determinant = uv1[:, 0] * uv2[:, 1] - uv1[:, 1] * uv2[:, 0]
    safe = torch.where(determinant.abs() > 1e-8, determinant, torch.ones_like(determinant))
    tangent = (edge1 * uv2[:, 1, None] - edge2 * uv1[:, 1, None]) / safe[:, None]
    bitangent = (edge2 * uv1[:, 0, None] - edge1 * uv2[:, 0, None]) / safe[:, None]
    normal = torch.nn.functional.normalize(torch.cross(edge1, edge2, dim=-1), dim=-1)
    tangent = torch.nn.functional.normalize(tangent - normal * (tangent * normal).sum(-1, keepdim=True), dim=-1)
    handedness = torch.where(determinant < 0, -1., 1.)
    bitangent = torch.nn.functional.normalize(torch.cross(normal, tangent, dim=-1), dim=-1) * handedness[:, None]
    tri_normals = smooth_normals[indices]
    tangent_normals = torch.stack((
        (tri_normals * tangent[:, None]).sum(-1),
        (tri_normals * bitangent[:, None]).sum(-1),
        (tri_normals * normal[:, None]).sum(-1),
    ), dim=-1)
    tangent_normals = torch.nn.functional.normalize(tangent_normals, dim=-1).reshape(-1, 3)

    uv_vertices = tri_uv.reshape(-1, 2)
    clip = torch.cat((uv_vertices * 2 - 1, torch.full_like(uv_vertices[:, :1], .5),
                      torch.ones_like(uv_vertices[:, :1])), dim=-1)[None]
    expanded_faces = torch.arange(len(positions), device=device, dtype=torch.int32).reshape(-1, 3)
    rast_ctx = dr.RasterizeCudaContext(device=device)
    rast, _ = dr.rasterize(rast_ctx, clip, expanded_faces, (size, size))
    normal_map, _ = dr.interpolate(tangent_normals[None], rast, expanded_faces)
    mask = rast[0, ..., 3] > 0
    encoded = ((normal_map[0] * .5 + .5).clamp(0, 1) * 255).byte()
    encoded[~mask] = torch.tensor([128, 128, 255], dtype=torch.uint8, device=device)
    image = Image.fromarray(encoded.cpu().numpy()).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    missing = (~mask).byte().cpu().numpy()
    if missing.any():
        array = cv2.inpaint(np.asarray(image), missing, 3, cv2.INPAINT_TELEA)
        image = Image.fromarray(array)
    del rast_ctx
    return image


def make_pbr_mesh(mesh, texture_size, roughness, metallic, max_faces=100000):
    """Return a Y-up trimesh with UVs, a base-color map and tangent-space normal map."""
    import trimesh
    import xatlas
    from trellis.representations import MeshExtractResult

    if mesh.vertex_attrs is None:
        source_colors = np.full((len(mesh.vertices), 3), .65, dtype=np.float32)
    else:
        source_colors = mesh.vertex_attrs[:, :3].detach().cpu().numpy().clip(0, 1).astype(np.float32)
    source_vertices = mesh.vertices.detach().cpu().numpy().astype(np.float32)
    source_faces = mesh.faces.detach().cpu().numpy().astype(np.uint32)
    original_faces = len(source_faces)
    if original_faces > max_faces:
        import open3d as o3d

        coarse = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(source_vertices),
            o3d.utility.Vector3iVector(source_faces.astype(np.int32)))
        coarse.vertex_colors = o3d.utility.Vector3dVector(source_colors)
        coarse = coarse.simplify_quadric_decimation(max(4, int(max_faces)))
        source_vertices = np.asarray(coarse.vertices).copy().astype(np.float32)
        source_faces = np.asarray(coarse.triangles).copy().astype(np.uint32)
        source_colors = np.asarray(coarse.vertex_colors).copy().astype(np.float32)
        decimated_vertices = torch.as_tensor(source_vertices, device=mesh.vertices.device)
        decimated_faces = torch.as_tensor(source_faces.astype(np.int64), device=mesh.vertices.device)
        decimated_colors = torch.as_tensor(source_colors, device=mesh.vertices.device)
        decimated_normals = mesh.comput_v_normals(decimated_vertices, decimated_faces)
        mesh = MeshExtractResult(decimated_vertices, decimated_faces,
                                 torch.cat((decimated_colors, decimated_normals), dim=-1), res=mesh.res)
    source_normals = mesh.comput_v_normals(mesh.vertices, mesh.faces).detach().cpu().numpy().astype(np.float32)
    mapping, faces, uv = xatlas.parametrize(source_vertices, source_faces,
                                            normals=source_normals)
    uv_vertices = source_vertices[mapping]
    uv_colors = torch.from_numpy(source_colors[mapping].copy()).to(mesh.vertices.device)
    uv_faces = torch.from_numpy(faces.astype(np.int64)).to(mesh.vertices.device)
    uv_coords = torch.from_numpy(uv.astype(np.float32)).to(mesh.vertices.device)
    uv_normals = torch.from_numpy(source_normals[mapping].copy()).to(mesh.vertices.device)
    base_color = _bake_vertex_colors(mesh.vertices.new_tensor(uv_vertices), uv_faces, uv_coords,
                                     uv_colors, texture_size)
    normal_map = _bake_normal_map(mesh.vertices.new_tensor(uv_vertices), uv_faces, uv_coords,
                                  uv_normals, texture_size)
    mr = Image.new("RGB", (texture_size, texture_size),
                   (0, round(roughness * 255), round(metallic * 255)))
    rotation = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float32)
    vertices_yup = uv_vertices @ rotation
    material = trimesh.visual.material.PBRMaterial(
        name="TRELLIS PBR material",
        baseColorFactor=np.array([255, 255, 255, 255], dtype=np.uint8),
        baseColorTexture=base_color,
        metallicFactor=1.0,
        roughnessFactor=1.0,
        metallicRoughnessTexture=mr,
        normalTexture=normal_map,
        doubleSided=True,
    )
    result = trimesh.Trimesh(vertices_yup, faces, visual=trimesh.visual.TextureVisuals(uv=uv, material=material), process=False)
    maps = dict(base_color=base_color, normal=normal_map, metallic_roughness=mr,
                roughness=roughness, metallic=metallic, uv_vertices=len(uv_vertices),
                uv_faces=len(faces), original_faces=original_faces,
                pbr_faces=len(source_faces), max_faces=max_faces)
    return result, maps


def write_pbr_package(mesh, maps, target, model_name="model.glb"):
    model_path = Path(target).with_suffix(".glb")
    mesh.export(str(model_path))
    material = dict(model=model_name, workflow="glTF 2.0 metallic-roughness",
                    textures=dict(base_color="base_color.png", normal="normal.png",
                                  metallic_roughness="metallic_roughness.png"),
                    roughness=maps["roughness"], metallic=maps["metallic"],
                    original_faces=maps["original_faces"], pbr_faces=maps["pbr_faces"],
                    uv_vertices=maps["uv_vertices"], uv_faces=maps["uv_faces"],
                    texture_size=maps["base_color"].width)
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(model_path, model_name)
        maps["base_color"].save(Path(target).parent / "base_color.png")
        maps["normal"].save(Path(target).parent / "normal.png")
        maps["metallic_roughness"].save(Path(target).parent / "metallic_roughness.png")
        for name in ("base_color.png", "normal.png", "metallic_roughness.png"):
            archive.write(Path(target).parent / name, name)
        archive.writestr("material.json", json.dumps(material, indent=2) + "\n")
        archive.writestr("README.txt", "model.glb contains embedded standard glTF 2.0 metallic-roughness materials. Separate maps are included for inspection and editing.\n")
    model_path.unlink(missing_ok=True)
    for name in ("base_color.png", "normal.png", "metallic_roughness.png"):
        (Path(target).parent / name).unlink(missing_ok=True)
