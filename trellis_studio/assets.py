"""Versioned, pickle-free persistence of all three native representations."""
import json
from pathlib import Path

import numpy as np
import torch

GS_FIELDS = ("_xyz", "_features_dc", "_features_rest", "_scaling", "_rotation", "_opacity")
RF_FIELDS = ("structure", "position", "depth", "trivec", "density", "features_dc", "features_ac")


def save_asset(path, kind, obj):
    values = {}
    if kind == "gaussian":
        meta = dict(obj.init_params)
        for name in GS_FIELDS:
            value = getattr(obj, name, None)
            if value is not None:
                values[name] = value.detach().cpu().numpy()
    elif kind == "radiance_field":
        meta = dict(resolution=obj.resolution, aabb=obj.aabb.detach().cpu().tolist(),
                    sh_degree=obj.sh_degree, rank=obj.primitive_config["rank"],
                    dim=obj.primitive_config["dim"], density_shift=float(obj.density_shift))
        for name in RF_FIELDS:
            value = getattr(obj, name)
            # TRELLIS sh_degree=0 leaves an unused 8-leaf empty AC array.
            values[name] = value.detach().cpu().numpy()
    elif kind == "mesh":
        meta = dict(res=obj.res)
        values = dict(vertices=obj.vertices.detach().cpu().numpy(), faces=obj.faces.detach().cpu().numpy())
        if obj.vertex_attrs is not None:
            values["vertex_attrs"] = obj.vertex_attrs.detach().cpu().numpy()
    else:
        raise ValueError(kind)
    values["metadata"] = np.array(json.dumps(dict(version=1, kind=kind, args=meta)))
    np.savez_compressed(path, **values)


def load_asset(path, device="cuda"):
    from trellis.representations import Gaussian, Strivec, MeshExtractResult
    with np.load(path, allow_pickle=False) as stored:
        meta = json.loads(str(stored["metadata"]))
        if meta["version"] != 1:
            raise ValueError("Unsupported asset version")
        args = meta["args"]
        def tensor(name):
            return torch.from_numpy(stored[name].copy()).to(device)
        if meta["kind"] == "gaussian":
            obj = Gaussian(**args, device=device)
            for name in GS_FIELDS:
                setattr(obj, name, tensor(name) if name in stored else None)
        elif meta["kind"] == "radiance_field":
            shift = args.pop("density_shift")
            obj = Strivec(**args, device=device)
            for name in RF_FIELDS:
                setattr(obj, name, tensor(name))
            obj.density_shift = shift
        else:
            obj = MeshExtractResult(tensor("vertices"), tensor("faces"),
                                    tensor("vertex_attrs") if "vertex_attrs" in stored else None, **args)
    return obj


def native_bytes(obj, kind):
    names = GS_FIELDS if kind == "gaussian" else RF_FIELDS if kind == "radiance_field" else ("vertices", "faces", "vertex_attrs")
    return sum(v.numel() * v.element_size() for n in names if isinstance(v := getattr(obj, n, None), torch.Tensor))


def export_mesh(obj, path, keep=1.0):
    import trimesh
    vertices = obj.vertices.detach().cpu().numpy()
    faces = obj.faces.detach().cpu().numpy()
    colors = None
    if obj.vertex_attrs is not None:
        colors = (obj.vertex_attrs[:, :3].detach().cpu().numpy().clip(0, 1) * 255).astype(np.uint8)
    mesh = trimesh.Trimesh(vertices, faces, vertex_colors=colors, process=False)
    if keep < 0.999:
        import open3d as o3d
        o = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(faces))
        if colors is not None:
            o.vertex_colors = o3d.utility.Vector3dVector(colors / 255.)
        o = o.simplify_quadric_decimation(max(4, int(len(faces) * keep)))
        mesh = trimesh.Trimesh(np.asarray(o.vertices), np.asarray(o.triangles),
                               vertex_colors=(np.asarray(o.vertex_colors) * 255).astype(np.uint8) if o.has_vertex_colors() else None,
                               process=False)
    # The native frame is z-up. GLB and browser viewer use y-up.
    rotation = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    mesh.vertices = mesh.vertices @ rotation
    mesh.export(str(path))
    return mesh
