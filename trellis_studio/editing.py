"""Non-destructive asset edits in the original, z-up object coordinates."""
import copy

import numpy as np
import torch
from scipy.spatial.transform import Rotation

SH_C0 = 0.28209479177387814


def transform_components(edits, device="cuda"):
    rotation = Rotation.from_euler(
        "xyz", [edits.rotation_x, edits.rotation_y, edits.rotation], degrees=True
    ).as_matrix()
    return (torch.tensor(rotation, dtype=torch.float32, device=device),
            torch.tensor([edits.translate_x, edits.translate_y, edits.translate_z],
                         dtype=torch.float32, device=device))


def region_mask(points, edits):
    if not edits.region_enabled:
        return torch.ones(len(points), dtype=torch.bool, device=points.device)
    center = points.new_tensor([edits.region_x, edits.region_y, edits.region_z])
    size = points.new_tensor([edits.region_width, edits.region_depth, edits.region_height])
    return ((points-center).abs() <= size/2).all(dim=-1)


def retained_mask(points, edits):
    mask = (points[:, 2] >= edits.crop_min) & (points[:, 2] <= edits.crop_max)
    selected = region_mask(points, edits)
    count = int((selected & mask).sum())
    if edits.region_enabled and edits.region_action == "keep":
        mask &= selected
    elif edits.region_enabled and edits.region_action == "remove":
        mask &= ~selected
    return mask, count if edits.region_enabled else 0


def region_weights(points, edits):
    """A smooth influence inside the same object-space box, exactly zero outside."""
    if not edits.region_enabled:
        return torch.ones(len(points), dtype=points.dtype, device=points.device)
    center = points.new_tensor([edits.region_x, edits.region_y, edits.region_z])
    size = points.new_tensor([edits.region_width, edits.region_depth, edits.region_height])
    distance = ((points-center).abs()/(size/2)).amax(dim=-1)
    if edits.region_feather == 0:
        return (distance <= 1).to(points.dtype)
    weight = ((1-distance)/edits.region_feather).clamp(0, 1)
    return weight*weight*(3-2*weight)


def mesh_brush_weights(points, strokes, feather=0.25):
    """Return the smooth union of surface brush spheres in native object space."""
    if not strokes:
        return torch.zeros(len(points), dtype=points.dtype, device=points.device)
    centers = torch.as_tensor([stroke.center for stroke in strokes], dtype=points.dtype, device=points.device)
    radii = torch.as_tensor([stroke.radius for stroke in strokes], dtype=points.dtype, device=points.device)
    result = torch.zeros(len(points), dtype=points.dtype, device=points.device)
    for start in range(0, len(points), 8192):
        stop = min(start + 8192, len(points))
        distance = torch.cdist(points[start:stop], centers)
        falloff = max(float(feather), 0.02)
        t = ((distance-radii[None, :])/(radii[None, :]*falloff)).clamp(0, 1)
        weights = 1-t*t*(3-2*t)
        result[start:stop] = weights.amax(dim=1)
    return result


def rf_section_mask(points, edits):
    if not edits.rf_section_enabled:
        return torch.ones(len(points), dtype=torch.bool, device=points.device)
    axis = {"x": 0, "y": 1, "z": 2}[edits.rf_section_axis]
    return (points[:, axis]-edits.rf_section_center).abs() <= edits.rf_section_width/2


def tint_colors(values, selected, edits):
    if not edits.tint_strength or not selected.any():
        return values
    result = values.clone()
    rgb = values.new_tensor([int(edits.tint[i:i+2], 16)/255 for i in (1, 3, 5)])
    result[selected] = torch.lerp(values[selected], rgb, edits.tint_strength)
    return result


def tint_sh(dc, ac, selected, edits):
    if not edits.tint_strength or not selected.any():
        return dc, ac
    dc = dc.clone()
    rgb = dc.new_tensor([int(edits.tint[i:i+2], 16)/255 for i in (1, 3, 5)])
    dc[selected] = torch.lerp(dc[selected], (rgb-.5)/SH_C0, edits.tint_strength)
    if ac is not None and ac.numel() and len(ac) == len(selected):
        ac = ac.clone()
        ac[selected] *= 1-edits.tint_strength
    return dc, ac


def mesh_geometry(original, edits):
    from trellis.representations import MeshExtractResult
    points = original.vertices
    crop = (points[:, 2] >= edits.crop_min) & (points[:, 2] <= edits.crop_max)
    selection = region_mask(points, edits)
    face_mask = crop[original.faces].all(dim=1)
    if edits.region_enabled and edits.region_action == "keep":
        face_mask &= selection[original.faces].all(dim=1)
    elif edits.region_enabled and edits.region_action == "remove":
        face_mask &= ~selection[original.faces].any(dim=1)
    selected_count = int((selection & crop).sum()) if edits.region_enabled else 0
    if not face_mask.any():
        raise ValueError("当前操作移除了全部三角面，请扩大保留范围或撤销。")
    if face_mask.all():
        obj = copy.copy(original)
    else:
        faces = original.faces[face_mask]
        keep, remapped = torch.unique(faces, return_inverse=True)
        attrs = original.vertex_attrs[keep] if original.vertex_attrs is not None else None
        obj = MeshExtractResult(points[keep], remapped.reshape(-1, 3), attrs, res=original.res)
    brush = mesh_brush_weights(obj.vertices, edits.mesh_brush_strokes, edits.region_feather)
    box_weights = region_weights(obj.vertices, edits) if edits.region_enabled else torch.zeros_like(brush)
    weights = torch.maximum(brush, box_weights)
    if edits.mesh_brush_strokes:
        selected_count = int((weights > 0).sum())
    if edits.mesh_displace:
        if not edits.region_enabled and not edits.mesh_brush_strokes:
            raise ValueError("请使用笔刷或盒形选区，再调整表面鼓起或压入。")
        normals = obj.comput_v_normals(obj.vertices, obj.faces)
        displaced = obj.vertices + normals*(weights*edits.mesh_displace)[:, None]
        obj = MeshExtractResult(displaced, obj.faces, obj.vertex_attrs, res=obj.res)
    if edits.keep < .999 or edits.smooth:
        import open3d as o3d
        mesh = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(obj.vertices.cpu().numpy()),
            o3d.utility.Vector3iVector(obj.faces.cpu().numpy()))
        if obj.vertex_attrs is not None:
            mesh.vertex_colors = o3d.utility.Vector3dVector(
                obj.vertex_attrs[:, :3].cpu().numpy().clip(0, 1))
        if edits.keep < .999:
            mesh = mesh.simplify_quadric_decimation(max(4, int(len(obj.faces)*edits.keep)))
        if edits.smooth:
            mesh = mesh.filter_smooth_taubin(number_of_iterations=edits.smooth)
        device = points.device
        attrs = torch.tensor(np.asarray(mesh.vertex_colors).copy(), device=device, dtype=torch.float32) if mesh.has_vertex_colors() else None
        obj = MeshExtractResult(
            torch.tensor(np.asarray(mesh.vertices).copy(), device=device, dtype=torch.float32),
            torch.tensor(np.asarray(mesh.triangles).copy(), device=device), attrs, res=original.res)
    obj._studio_selected = selected_count
    return obj


def draw_region(image, edits, ext, intr):
    """Preview-only wire box; no annotation is written to exported asset tensors."""
    from PIL import ImageDraw
    from itertools import product
    center = ext.new_tensor([edits.region_x, edits.region_y, edits.region_z])
    size = ext.new_tensor([edits.region_width, edits.region_depth, edits.region_height])
    bits = list(product((-1, 1), repeat=3))
    points = center + ext.new_tensor(bits)*size/2
    camera = torch.cat((points, torch.ones_like(points[:, :1])), dim=1) @ ext.T
    screen = camera[:, :3] @ intr.T
    uv = screen[:, :2]/screen[:, 2:].clamp_min(1e-5)
    uv = (uv*image.width).cpu().numpy()
    depth = camera[:, 2].cpu().numpy()
    draw = ImageDraw.Draw(image)
    for i, a in enumerate(bits):
        for j in range(i+1, len(bits)):
            if sum(x != y for x, y in zip(a, bits[j])) == 1 and min(depth[i], depth[j]) > .01:
                xy = [tuple(uv[i]), tuple(uv[j])]
                draw.line(xy, fill=(20, 20, 20), width=4)
                draw.line(xy, fill=(255, 212, 71), width=2)
    return image
