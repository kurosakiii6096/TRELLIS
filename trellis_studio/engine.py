"""Serialized GPU work, explicit shared sampling, native editing and metrics."""
import copy
import io
import json
import math
import time
import zipfile
from collections import OrderedDict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from .config import ROOT, RUNS, MODEL
from . import assets
from .schemas import EditOptions, ViewOptions
from .editing import (region_mask, retained_mask, tint_colors, tint_sh, mesh_geometry,
                      transform_components, draw_region, region_weights, rf_section_mask,
                      mesh_brush_weights)

import numpy as np
import torch
from PIL import Image

KINDS = ("gaussian", "mesh", "radiance_field")


def write_json(path, data):
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


class Engine:
    def __init__(self):
        self.pipeline = None
        self.cache_id = None
        self.cache = None
        self.loading = False
        self.mesh_edit_cache = OrderedDict()
        self.renderer_cache = {}

    def load(self):
        if self.pipeline is not None:
            return self.pipeline
        self.loading = True
        try:
            from trellis.pipelines import TrellisImageTo3DPipeline
            original_load = torch.hub.load
            cached = ROOT / "torch-cache/hub/facebookresearch_dinov2_main"
            def local_load(repo, *args, **kwargs):
                if repo == "facebookresearch/dinov2" and cached.is_dir():
                    return original_load(str(cached), *args, source="local", **kwargs)
                return original_load(repo, *args, **kwargs)
            with patch("torch.hub.load", local_load):
                self.pipeline = TrellisImageTo3DPipeline.from_pretrained(str(MODEL))
            self.pipeline.cuda()
            return self.pipeline
        finally:
            self.loading = False

    @contextmanager
    def measure(self, times, label):
        torch.cuda.synchronize()
        started = time.perf_counter()
        yield
        torch.cuda.synchronize()
        times[label] = time.perf_counter() - started

    @torch.no_grad()
    def generate(self, run_id, options, update):
        folder = RUNS / run_id
        times = {}
        started = time.perf_counter()
        self.cache = None
        self.cache_id = None
        self.mesh_edit_cache.clear()
        torch.cuda.empty_cache()
        update("running", "加载生成模型", 4)
        with self.measure(times, "model_load"):
            pipeline = self.load()
        torch.cuda.reset_peak_memory_stats()
        view_records = json.loads((folder / "task.json").read_text()).get("views", [])
        input_paths = [folder / record["file"] for record in view_records] if view_records else [folder / "input.png"]
        update("running", "处理输入视角", 10)
        with self.measure(times, "preprocess"):
            processed_views = []
            for index, input_path in enumerate(input_paths):
                original = Image.open(input_path)
                if options.remove_background:
                    if original.mode != "RGBA" or np.all(np.array(original.getchannel("A")) == 255):
                        import rembg
                        if getattr(pipeline,"rembg_session",None) is None:
                            pipeline.rembg_session = rembg.new_session("u2netp", providers=["CPUExecutionProvider"])
                    try:
                        processed = pipeline.preprocess_image(original)
                    except ValueError as exc:
                        raise ValueError(f"第 {index + 1} 个视角没有清晰前景，请换图或取消自动去背景。") from exc
                else:
                    rgba = original.convert("RGBA")
                    background = Image.new("RGBA", rgba.size, "white")
                    background.alpha_composite(rgba)
                    processed = background.convert("RGB").resize((518, 518), Image.Resampling.LANCZOS)
                processed_views.append(processed)
                if index == 0:
                    processed.save(folder / "preprocessed.png")
                if view_records:
                    processed.save(folder / "views" / f"processed_{index + 1}.png")
        view_records = view_records or [{"role": "正面", "file": "input.png"}]
        with (folder / "task.json").open("r+", encoding="utf-8") as f:
            task = json.load(f)
            task["views"] = [{**record, "processed_file": f"views/processed_{index + 1}.png" if len(processed_views) > 1 else "preprocessed.png"}
                              for index, record in enumerate(view_records)]
            f.seek(0); json.dump(task, f, ensure_ascii=False, indent=2); f.truncate()
        update("running", "提取图像特征", 18, view_count=len(processed_views))
        with self.measure(times, "image_condition"):
            cond = pipeline.get_cond(processed_views)
        if len(processed_views) > 1:
            cond["neg_cond"] = cond["neg_cond"][:1]
        torch.manual_seed(options.seed)
        params = dict(steps=options.steps, cfg_strength=options.cfg)
        update("running", "生成稀疏三维结构", 25)
        with self.measure(times, "sparse_structure"):
            if len(processed_views) > 1:
                coords = self.sample_multi_view(pipeline, cond, len(processed_views), 1, params, options.multi_view_mode)
            else:
                coords = pipeline.sample_sparse_structure(cond, 1, params)
        if not len(coords):
            raise ValueError("未生成有效三维结构，请换一张主体清晰的图片或更换随机种子。")
        update("running", "生成共享 SLAT", 40)
        with self.measure(times, "slat"):
            if len(processed_views) > 1:
                slat = self.sample_multi_view_slat(pipeline, cond, len(processed_views), coords, params, options.multi_view_mode)
            else:
                slat = pipeline.sample_slat(cond, coords, params)
        np.savez_compressed(folder / "slat.npz", coords=slat.coords.cpu().numpy(), features=slat.feats.cpu().numpy())
        outputs = {}
        for index, kind in enumerate(KINDS):
            update("running", f"解码 {kind}", 58 + index * 8)
            with self.measure(times, "decode_" + kind):
                outputs[kind] = pipeline.decode_slat(slat, [kind])[kind][0]
            if kind == "mesh" and not outputs[kind].success:
                raise ValueError("Mesh 解码得到空网格，请更换随机种子。")
            assets.save_asset(folder / (kind + ".npz"), kind, outputs[kind])
        del slat, cond
        self.cache_id, self.cache = run_id, outputs
        update("running", "保存原生资产与模型文件", 82)
        with self.measure(times, "export"):
            self.export_gaussian(outputs["gaussian"], folder / "gaussian.ply")
            assets.export_mesh(outputs["mesh"], folder / "mesh.glb", keep=0.2)
        stats = {}
        render_benchmark = {}
        update("running", "生成预览并测量渲染效率", 90)
        for kind in KINDS:
            obj = outputs[kind]
            native = assets.native_bytes(obj, kind)
            stats[kind] = dict(native_tensor_bytes=native, compressed_npz_bytes=(folder / (kind + ".npz")).stat().st_size)
            if kind == "gaussian":
                stats[kind]["primitives"] = int(len(obj._xyz))
            elif kind == "mesh":
                stats[kind].update(vertices=int(len(obj.vertices)), faces=int(len(obj.faces)))
            else:
                stats[kind].update(leaves=int(len(obj.position)), rank=int(obj.primitive_config["rank"]))
            view = ViewOptions(kind=kind, resolution=384)
            # One warm-up, then three synchronized renders at the same camera.
            self.render(run_id, view)
            elapsed = []
            for _ in range(3):
                torch.cuda.synchronize(); t = time.perf_counter()
                png = self.render(run_id, view)
                torch.cuda.synchronize(); elapsed.append(time.perf_counter() - t)
            (folder / (kind + ".png")).write_bytes(png)
            render_benchmark[kind] = dict(seconds=elapsed, median=float(np.median(elapsed)), p90=float(np.percentile(elapsed, 90)),
                                          resolution=384, repeats=3, includes="native load/cache, edits, renderer setup, GPU render, CPU copy and PNG encoding")
        files = {p.name: p.stat().st_size for p in folder.iterdir() if p.is_file() and p.suffix in (".npz", ".ply", ".glb")}
        metrics = dict(times=times, generation_shared_seconds=sum(times[k] for k in ("preprocess", "image_condition", "sparse_structure", "slat")),
                       total_seconds=time.perf_counter()-started, peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                       gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                       statistics=stats, render_benchmark=render_benchmark, files=files,
                       source_commit="193e0502b5cb3eb5997ec457d5340e95d09b158e",
                       model_revision="25e0d31ffbebe4b5a97464dd851910efc3002d96", created_at=now())
        write_json(folder / "metrics.json", metrics)
        self.package(run_id)
        update("complete", "生成完成，可以查看、编辑和导出", 100, metrics=metrics)
        return metrics

    @contextmanager
    def multi_view_sampler(self, pipeline, sampler_name, num_views, params, mode):
        sampler = getattr(pipeline, sampler_name)
        try:
            with pipeline.inject_sampler_multi_image(sampler_name, num_views, params["steps"], mode=mode):
                yield
        finally:
            if hasattr(sampler, "_old_inference_model"):
                sampler._inference_model = sampler._old_inference_model
                delattr(sampler, "_old_inference_model")

    def sample_multi_view(self, pipeline, cond, num_views, num_samples, params, mode):
        with self.multi_view_sampler(pipeline, "sparse_structure_sampler", num_views, params, mode):
            return pipeline.sample_sparse_structure(cond, num_samples, params)

    def sample_multi_view_slat(self, pipeline, cond, num_views, coords, params, mode):
        with self.multi_view_sampler(pipeline, "slat_sampler", num_views, params, mode):
            return pipeline.sample_slat(cond, coords, params)

    def objects(self, run_id):
        if self.cache_id != run_id or self.cache is None:
            self.mesh_edit_cache.clear()
            self.cache = None
            torch.cuda.empty_cache()
            self.cache = {k: assets.load_asset(RUNS / run_id / (k + ".npz")) for k in KINDS}
            self.cache_id = run_id
        return self.cache

    def edited(self, run_id, kind, edits):
        obj = copy.copy(self.objects(run_id)[kind])
        if edits.crop_min >= edits.crop_max:
            raise ValueError("裁剪下限必须小于上限。")
        if kind == "mesh":
            geometry_fields = ("crop_min", "crop_max", "keep", "smooth", "region_enabled",
                               "region_action", "region_x", "region_y", "region_z",
                               "region_width", "region_depth", "region_height", "mesh_displace", "region_feather")
            brush_key = tuple((tuple(stroke.center), stroke.radius) for stroke in edits.mesh_brush_strokes)
            mesh_key = (run_id,) + tuple(getattr(edits, k) for k in geometry_fields) + (brush_key,)
            if mesh_key not in self.mesh_edit_cache:
                self.mesh_edit_cache[mesh_key] = mesh_geometry(obj, edits)
                if len(self.mesh_edit_cache) > 6:
                    self.mesh_edit_cache.popitem(last=False)
            self.mesh_edit_cache.move_to_end(mesh_key)
            obj = copy.copy(self.mesh_edit_cache[mesh_key])
            selected = region_mask(obj.vertices, edits) if edits.region_enabled else torch.zeros(len(obj.vertices), dtype=torch.bool, device=obj.vertices.device)
            if edits.mesh_brush_strokes:
                selected |= mesh_brush_weights(obj.vertices, edits.mesh_brush_strokes, edits.region_feather) > 0
            if edits.tint_strength:
                attrs = obj.vertex_attrs.clone() if obj.vertex_attrs is not None else torch.cat((torch.full_like(obj.vertices, .65), obj.comput_v_normals(obj.vertices, obj.faces)), dim=1)
                painted = selected if (edits.region_enabled or edits.mesh_brush_strokes) else torch.zeros_like(selected)
                attrs[:, :3] = tint_colors(attrs[:, :3], painted, edits)
                obj.vertex_attrs = attrs
            return obj
        # RF positions are normalized leaf centers. Selection/cropping uses the
        # same physical z-up object coordinates as Gaussian and Mesh.
        points = obj.get_xyz if kind == "gaussian" else obj.position*obj.aabb[3:]+obj.aabb[:3]
        mask, selected_count = retained_mask(points, edits)
        section_count = 0
        if kind == "radiance_field":
            section_mask = rf_section_mask(points, edits)
            section_count = int(section_mask.sum()) if edits.rf_section_enabled else 0
            mask &= rf_section_mask(points, edits)
        obj._studio_pruned = 0
        if kind == "gaussian" and edits.gs_prune:
            faint = obj.get_opacity.flatten() < edits.gs_prune
            remove = faint & region_mask(points, edits) & mask
            obj._studio_pruned = int(remove.sum())
            mask &= ~remove
        if not mask.any():
            raise ValueError("当前操作移除了全部基元，请调整选区或撤销。")
        if not mask.all():
            fields = assets.GS_FIELDS if kind == "gaussian" else ("position", "depth", "trivec", "density", "features_dc", "features_ac")
            for name in fields:
                value = getattr(obj, name, None)
                if value is not None and len(value) == len(mask):
                    setattr(obj, name, value[mask])
        points = obj.get_xyz if kind == "gaussian" else obj.position*obj.aabb[3:]+obj.aabb[:3]
        selected = region_mask(points, edits)
        weights = region_weights(points, edits)
        obj._studio_selected = selected_count
        if kind == "gaussian":
            if edits.opacity != 1:
                alpha = obj.get_opacity.clone()
                alpha *= (1+(edits.opacity-1)*weights)[:, None]
                obj._opacity = torch.logit(alpha.clamp(1e-6, 1-1e-6)) - obj.opacity_bias
            if edits.gs_size != 1:
                sizes = obj.get_scaling * (1+(edits.gs_size-1)*weights)[:, None]
                obj.from_scaling(sizes.clamp_min(obj.mininum_kernel_size+1e-8))
            painted = selected if edits.region_enabled else torch.zeros_like(selected)
            obj._features_dc, obj._features_rest = tint_sh(obj._features_dc, obj._features_rest, painted, edits)
        else:
            if edits.density != 1:
                obj.density = obj.density.clone()
                obj.density *= (1+(edits.density-1)*weights)[:, None]
            painted = selected if edits.region_enabled else torch.zeros_like(selected)
            obj.features_dc, obj.features_ac = tint_sh(obj.features_dc, obj.features_ac, painted, edits)
        return obj

    @torch.no_grad()
    def render(self, run_id, view, include_stats=False):
        started = time.perf_counter()
        from trellis.utils import render_utils
        obj = self.edited(run_id, view.kind, view.edits)
        ext, intr = render_utils.yaw_pitch_r_fov_to_extrinsics_intrinsics(
            math.radians(view.yaw), math.radians(view.pitch), view.distance, 40)
        rotation, translation = transform_components(view.edits)
        transform = torch.eye(4, device="cuda")
        transform[:3, :3] = rotation*view.edits.scale
        transform[:3, 3] = translation
        region_ext = ext @ transform
        if view.kind == "gaussian":
            # A Gaussian rasterizer requires a rigid camera. Bake the object
            # transform into centers and covariance, matching PLY export.
            obj = self.bake_transform(obj, view.kind, view.edits)
        elif view.kind == "radiance_field":
            # Scale the physical RF bounds (both origin and extent); keep
            # normalized leaf coefficients unchanged and use a rigid camera.
            obj.aabb = obj.aabb*view.edits.scale
            transform[:3, :3] = rotation
            ext = ext @ transform
        else:
            ext = region_ext
        bg = (0.94, 0.95, 0.97) if view.background == "light" else (0.055, 0.067, 0.086)
        if view.kind not in self.renderer_cache:
            self.renderer_cache[view.kind] = render_utils.get_renderer(obj, resolution=view.resolution, near=.1, far=10, ssaa=1, bg_color=bg)
        renderer = self.renderer_cache[view.kind]
        renderer.rendering_options.update(resolution=view.resolution, near=.1, far=10, ssaa=1, bg_color=bg)
        if hasattr(renderer, "pipe") and hasattr(renderer.pipe, "scale_modifier"):
            renderer.pipe.scale_modifier = 1.0
        # Official RF ray marching samples random depth offsets even with jitter=False.
        # Fix its render seed without changing the generation RNG state.
        if view.kind == "radiance_field":
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.cuda.manual_seed(0)
                result = renderer.render(obj, ext, intr)
        elif view.kind == "mesh" and view.mesh_mode == "color" and obj.vertex_attrs is not None:
            result = renderer.render(obj, ext, intr, return_types=["mask", "normal", "color"])
        else:
            result = renderer.render(obj, ext, intr)
        if view.kind == "mesh":
            image = result["color"] if view.mesh_mode == "color" and "color" in result else result["normal"]
            mask = result["mask"][None] if "mask" in result else (image != .5).any(0, keepdim=True).float()
            image = image * mask + torch.tensor(bg,device="cuda")[:,None,None]*(1-mask)
            if view.mesh_mode in ("overlay", "wireframe"):
                import nvdiffrast.torch as dr
                from trellis.renderers.mesh_renderer import intrinsics_to_projection
                homogeneous = torch.cat((obj.vertices, torch.ones_like(obj.vertices[:, :1])), dim=1)
                projection = intrinsics_to_projection(intr, .1, 10)
                clip = (homogeneous @ (projection @ ext).T)[None]
                rast, derivatives = dr.rasterize(renderer.glctx, clip, obj.faces.int(),
                                                 (view.resolution, view.resolution), grad_db=True)
                # Distance to each triangle edge in screen pixels. Unlike a raw
                # barycentric threshold, line width stays constant as faces shrink.
                bary = torch.cat((rast[..., :2], 1-rast[..., :2].sum(-1, keepdim=True)), dim=-1)
                gradients = torch.stack((derivatives[..., :2], derivatives[..., 2:],
                                         -derivatives[..., :2]-derivatives[..., 2:]), dim=-2)
                distances = bary / gradients.norm(dim=-1).clamp_min(1e-8)
                edges = (1.2-distances.amin(-1)).clamp(0, 1) * (rast[..., 3] > 0)
                edges = edges[0][None]
                line = torch.tensor((.12, .85, .72), device="cuda")[:, None, None]
                if view.mesh_mode == "wireframe":
                    image = line * edges + torch.tensor(bg, device="cuda")[:, None, None]*(1-edges)
                else:
                    image = image*(1-edges*.85) + line*edges*.85
        elif view.kind == "radiance_field" and view.rf_mode == "alpha":
            alpha = result["alpha"].clamp(0, 1)
            image = torch.stack((alpha, alpha, alpha))
        elif view.kind == "radiance_field" and view.rf_mode == "depth":
            alpha = result["alpha"].clamp(0, 1)
            # The renderer accumulates depth weighted by alpha. Normalize to
            # expected distance, then use a fixed camera-relative range so that
            # before/after comparisons share the same color scale.
            depth = result["depth"]/alpha.clamp_min(1e-6)
            value = ((depth-(view.distance-1))/(2.0)).clamp(0, 1)
            image = torch.stack((1-value, 1-(2*value-1).abs(), value))
            image = image*alpha[None]+torch.tensor(bg, device="cuda")[:, None, None]*(1-alpha[None])
        else:
            image = result["color"]
        image = (image * view.edits.exposure).clamp(0, 1)
        array = (image.permute(1, 2, 0).cpu().numpy()*255).astype(np.uint8)
        image = Image.fromarray(array)
        if view.show_region and view.edits.region_enabled:
            image = draw_region(image, view.edits, region_ext, intr)
        stream = io.BytesIO(); image.save(stream, format="PNG", compress_level=1)
        if include_stats:
            original = self.objects(run_id)[view.kind]
            if view.kind == "mesh":
                z = original.vertices[:, 2]
                stats = dict(faces=len(obj.faces), original_faces=len(original.faces), vertices=len(obj.vertices))
            elif view.kind == "gaussian":
                z = original.get_xyz[:, 2]
                stats = dict(primitives=len(obj._xyz), original_primitives=len(original._xyz),
                             pruned_primitives=int(obj._studio_pruned), gs_size=view.edits.gs_size)
            else:
                z = original.position[:, 2]*original.aabb[5]+original.aabb[2]
                stats = dict(leaves=len(obj.position), original_leaves=len(original.position),
                             mean_alpha=round(float(result["alpha"].mean()), 5), rf_mode=view.rf_mode,
                             section_enabled=view.edits.rf_section_enabled,
                             section_kept=int(rf_section_mask(original.position*original.aabb[3:]+original.aabb[:3], view.edits).sum()) if view.edits.rf_section_enabled else len(original.position))
            points = original.vertices if view.kind == "mesh" else original.get_xyz if view.kind == "gaussian" else original.position*original.aabb[3:]+original.aabb[:3]
            bounds_min, bounds_max = points.amin(0), points.amax(0)
            stats.update(bounds_min=bounds_min.tolist(), bounds_max=bounds_max.tolist())
            if view.kind == "mesh":
                stats["mesh_displace"] = view.edits.mesh_displace
                stats["selected_elements"] = int(obj._studio_selected)
                if view.edits.mesh_brush_strokes:
                    stats["brush_strokes"] = len(view.edits.mesh_brush_strokes)
            stats.update(z_min=float(z.min()), z_max=float(z.max()), selected_elements=int(obj._studio_selected),
                         render_ms=round((time.perf_counter()-started)*1000, 1), resolution=view.resolution)
            return stream.getvalue(), stats
        return stream.getvalue()

    def bake_transform(self, obj, kind, edits):
        rotation, translation = transform_components(edits)
        if kind == "gaussian":
            import utils3d
            xyz = (obj.get_xyz @ rotation.T) * edits.scale + translation
            obj.from_xyz(xyz)
            obj.from_scaling((obj.get_scaling * edits.scale).clamp_min(obj.mininum_kernel_size + 1e-8))
            matrix = utils3d.torch.quaternion_to_matrix(obj._rotation + obj.rots_bias[None])
            obj._rotation = utils3d.torch.matrix_to_quaternion(rotation[None] @ matrix) - obj.rots_bias[None]
        elif kind == "mesh":
            from trellis.representations import MeshExtractResult
            obj = MeshExtractResult((obj.vertices @ rotation.T)*edits.scale + translation, obj.faces, obj.vertex_attrs, res=obj.res)
        return obj

    def export_gaussian(self, obj, path):
        obj = copy.copy(obj)
        # Official export logit(sigmoid(x)) can saturate to inf; clamp only the export copy.
        obj._opacity = torch.logit(obj.get_opacity.clamp(1e-6,1-1e-6)) - obj.opacity_bias
        obj.save_ply(str(path))
        # save_ply evaluates sigmoid again; enforce finite serialized logits.
        from plyfile import PlyData
        ply = PlyData.read(str(path), mmap=False)
        a = ply["vertex"].data["opacity"]
        a[:] = np.nan_to_num(a, posinf=13.802318, neginf=-13.81551)
        ply.write(str(path))

    @torch.no_grad()
    def export(self, run_id, options):
        kind, edits = options.kind, options.edits
        obj = self.edited(run_id, kind, edits)
        folder = RUNS / run_id / "edits"
        folder.mkdir(exist_ok=True)
        token = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        stem = folder / (kind + "_" + token)
        write_json(str(stem)+".json", options.model_dump())
        if kind == "radiance_field":
            # Keep axis-aligned native coefficients + explicit scene transform together.
            native = Path(str(stem)+".npz")
            assets.save_asset(native, kind, obj)
            target = Path(str(stem)+".zip")
            with zipfile.ZipFile(target,"w",zipfile.ZIP_DEFLATED) as z:
                z.write(native,"radiance_field.npz")
                z.write(str(stem)+".json","scene.json")
                z.writestr("README.txt","Load radiance_field.npz using trellis_studio.assets.load_asset; apply scene.json rotation, rotation_x, rotation_y, scale and translate_x/y/z in the renderer. Crop, region, spatial section, density and color are already baked. Do not apply them twice. Exposure and alpha/depth modes are display settings.\n")
        elif kind == "gaussian":
            obj = self.bake_transform(obj, kind, edits)
            target = Path(str(stem)+".ply")
            self.export_gaussian(obj,target)
        else:
            target = Path(str(stem)+(".zip" if options.pbr else ".glb"))
            if options.pbr:
                if kind != "mesh":
                    raise ValueError("UV / PBR 材质包仅适用于 Mesh。")
                from .pbr import make_pbr_mesh, write_pbr_package
                pbr_mesh, maps = make_pbr_mesh(obj, options.texture_size,
                                                options.roughness, options.metallic,
                                                max_faces=options.pbr_max_faces)
                native_rotation, translation = transform_components(edits, device="cpu")
                axis = np.array([[1,0,0],[0,0,1],[0,-1,0]])
                transform = np.eye(4)
                transform[:3,:3] = axis @ native_rotation.numpy() @ axis.T * edits.scale
                transform[:3,3] = axis @ translation.numpy()
                pbr_mesh.apply_transform(transform)
                write_pbr_package(pbr_mesh, maps, target)
            elif options.textured:
                from trellis.utils import postprocessing_utils
                gs = self.edited(run_id,"gaussian",edits)
                # Texture before applying the common transform to retain alignment.
                # Texture optimization needs autograd even though generation/rendering
                # use no_grad. Only the texture is optimized, never model weights.
                with torch.enable_grad():
                    mesh = postprocessing_utils.to_glb(gs,obj,simplify=0,fill_holes=False,texture_size=1024,verbose=False)
                # GLB is y-up, so the native z rotation becomes a y-axis rotation.
                native_rotation, translation = transform_components(edits, device="cpu")
                axis = np.array([[1,0,0],[0,0,1],[0,-1,0]])
                m = np.eye(4); m[:3,:3] = axis @ native_rotation.numpy() @ axis.T * edits.scale
                m[:3,3] = axis @ translation.numpy()
                mesh.apply_transform(m); mesh.export(str(target))
            else:
                obj = self.bake_transform(obj,kind,edits)
                assets.export_mesh(obj,target)
        return str(target.relative_to(RUNS))

    def package(self, run_id):
        folder = RUNS / run_id
        target = folder / "assets.zip"
        temporary = folder / "assets.zip.tmp"
        with zipfile.ZipFile(temporary,"w",zipfile.ZIP_DEFLATED) as z:
            for path in sorted(folder.iterdir()):
                if not path.is_file() or path.name in ("assets.zip", "assets.zip.tmp"):
                    continue
                if path.name == "task.json":
                    # The public task becomes complete only after this download
                    # is ready, but its embedded record must describe the result.
                    task = json.loads(path.read_text())
                    task.update(status="complete",message="生成完成，可以查看、编辑和导出",progress=100,
                                metrics=json.loads((folder / "metrics.json").read_text()))
                    z.writestr("task.json",json.dumps(task,ensure_ascii=False,indent=2))
                else:
                    z.write(path,path.name)
            task_record=json.loads((folder/"task.json").read_text())
            for view in task_record.get("views",[]):
                for key in ("file","processed_file"):
                    relative=view.get(key)
                    if relative and relative not in ("input.png", "preprocessed.png"):
                        member=folder/relative
                        if member.is_file():z.write(member,relative)
        temporary.replace(target)
