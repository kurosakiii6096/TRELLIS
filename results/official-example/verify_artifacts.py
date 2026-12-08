"""Decode exported videos, reload geometry, and record numerical checks."""
import hashlib
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import trimesh
from PIL import Image, ImageDraw
from plyfile import PlyData
from scipy.special import expit

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
report = {"videos": {}, "mesh": {}, "gaussian": {}}
canvas = Image.new("RGB", (1100, 1120), (245, 245, 245))
draw = ImageDraw.Draw(canvas)
image = Image.open(ROOT / "TRELLIS/assets/example_image/T.png").convert("RGBA")
background = Image.new("RGBA", image.size, "white")
background.alpha_composite(image)
image = background.convert("RGB")
image.thumbnail((240, 240))
canvas.paste(image, (30, 32))
draw.text((300, 80), "TRELLIS official example | seed = 1", fill="black")
draw.text((300, 110), "One input -> Gaussian / Radiance Field / Mesh", fill="black")
draw.text((300, 140), "Four sampled camera views from each 300-frame video", fill="black")

for row, (name, label) in enumerate([
    ("sample_gs.mp4", "3D Gaussian"),
    ("sample_rf.mp4", "Radiance Field"),
    ("sample_mesh.mp4", "Mesh normals"),
]):
    reader = imageio.get_reader(OUT / name)
    metadata = reader.get_meta_data()
    count = 0
    stats = []
    draw.text((30, 290 + row * 268), label, fill="black")
    for index, frame in enumerate(reader):
        assert frame.shape == (512, 512, 3), (name, index, frame.shape)
        if index in (0, 75, 150, 225):
            thumbnail = Image.fromarray(frame).resize((250, 250))
            canvas.paste(thumbnail, (30 + (index // 75) * 265, 308 + row * 268))
            stats.append({"frame": index, "mean": float(frame.mean()), "std": float(frame.std())})
        count += 1
    reader.close()
    assert count == 300, (name, count)
    report["videos"][name] = {
        "width": 512, "height": 512, "frames_decoded": count,
        "fps": float(metadata["fps"]), "duration_seconds": count / metadata["fps"],
        "sampled_frame_statistics": stats,
    }

scene = trimesh.load(OUT / "sample.glb", force="scene", process=False)
assert scene.geometry, "GLB contains no geometry"
for name, geometry in scene.geometry.items():
    assert len(geometry.vertices) > 0 and len(geometry.faces) > 0
    assert np.isfinite(geometry.vertices).all()
    texture = getattr(getattr(geometry.visual, "material", None), "baseColorTexture", None)
    report["mesh"][name] = {
        "vertices": len(geometry.vertices), "faces": len(geometry.faces),
        "bounds": geometry.bounds.tolist(), "visual_kind": geometry.visual.kind,
        "texture_size": list(texture.size) if texture is not None else None,
    }

vertices = PlyData.read(OUT / "sample.ply")["vertex"].data
assert len(vertices) > 0
nonfinite = {}
for field in vertices.dtype.names:
    values = vertices[field]
    counts = {
        "nan": int(np.isnan(values).sum()),
        "positive_infinity": int(np.isposinf(values).sum()),
        "negative_infinity": int(np.isneginf(values).sum()),
    }
    if any(counts.values()):
        nonfinite[field] = counts
    # The official exporter stores inverse_sigmoid(opacity); alpha == 1 yields +inf.
    if field == "opacity":
        assert not np.isnan(values).any()
        assert np.isfinite(expit(values)).all()
    else:
        assert np.isfinite(values).all(), field
report["gaussian"] = {
    "count": len(vertices), "properties": list(vertices.dtype.names),
    "nonfinite_raw_properties": nonfinite,
    "activated_opacity_finite": bool(np.isfinite(expit(vertices["opacity"])).all()),
    "xyz_bounds": [
        [float(vertices[k].min()) for k in ("x", "y", "z")],
        [float(vertices[k].max()) for k in ("x", "y", "z")],
    ],
    "note": "Original PLY preserved. Saturated opacity can produce infinite logits in official save_ply.",
}
report["files"] = {}
for name in ("sample_gs.mp4", "sample_rf.mp4", "sample_mesh.mp4", "sample.glb", "sample.ply"):
    path = OUT / name
    report["files"][name] = {
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
canvas.save(OUT / "preview.png")
(OUT / "artifact-check.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
