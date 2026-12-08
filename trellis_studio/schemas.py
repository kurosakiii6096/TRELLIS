from typing import Literal
from pydantic import BaseModel, Field


class GenerateOptions(BaseModel):
    seed: int = Field(1, ge=0, le=2147483647)
    steps: int = Field(25, ge=4, le=50)
    cfg: float = Field(5.0, ge=0, le=12)
    remove_background: bool = True
    multi_view_mode: Literal["multidiffusion", "stochastic"] = "multidiffusion"


class MeshBrushStroke(BaseModel):
    center: tuple[float, float, float]
    radius: float = Field(0.05, ge=0.005, le=0.35)


class EditOptions(BaseModel):
    model_config = {"allow_inf_nan": False}
    rotation: float = Field(0, ge=-180, le=180)
    rotation_x: float = Field(0, ge=-180, le=180)
    rotation_y: float = Field(0, ge=-180, le=180)
    translate_x: float = Field(0, ge=-0.6, le=0.6)
    translate_y: float = Field(0, ge=-0.6, le=0.6)
    translate_z: float = Field(0, ge=-0.6, le=0.6)
    scale: float = Field(1, ge=0.4, le=1.6)
    crop_min: float = Field(-0.55, ge=-0.6, le=0.6)
    crop_max: float = Field(0.55, ge=-0.6, le=0.6)
    opacity: float = Field(1, ge=0.0001, le=1)
    density: float = Field(1, ge=0.001, le=3)
    keep: float = Field(1, ge=0.001, le=1)
    exposure: float = Field(1, ge=0.25, le=2)
    tint: str = Field("#e63b2e", pattern=r"^#[0-9a-fA-F]{6}$")
    tint_strength: float = Field(0, ge=0, le=1)
    region_enabled: bool = False
    region_action: Literal["none", "keep", "remove", "tint"] = "none"
    region_x: float = Field(0, ge=-0.6, le=0.6)
    region_y: float = Field(0, ge=-0.6, le=0.6)
    region_z: float = Field(0, ge=-0.6, le=0.6)
    region_width: float = Field(0.5, ge=0.02, le=1.2)
    region_depth: float = Field(0.5, ge=0.02, le=1.2)
    region_height: float = Field(0.5, ge=0.02, le=1.2)
    smooth: int = Field(0, ge=0, le=10)
    gs_size: float = Field(1, ge=0.25, le=3)
    gs_prune: float = Field(0, ge=0, le=0.95)
    mesh_displace: float = Field(0, ge=-0.15, le=0.15)
    mesh_brush_strokes: list[MeshBrushStroke] = Field(default_factory=list, max_length=256)
    region_feather: float = Field(0.25, ge=0, le=0.8)
    rf_section_enabled: bool = False
    rf_section_axis: Literal["x", "y", "z"] = "z"
    rf_section_center: float = Field(0, ge=-0.6, le=0.6)
    rf_section_width: float = Field(1.1, ge=0.02, le=1.2)


class ViewOptions(BaseModel):
    model_config = {"allow_inf_nan": False}
    kind: Literal["gaussian", "mesh", "radiance_field"] = "gaussian"
    yaw: float = Field(30, ge=-720, le=720)
    pitch: float = Field(15, ge=-80, le=80)
    distance: float = Field(2.2, ge=1.4, le=4)
    resolution: Literal[256, 384, 512] = 512
    background: Literal["dark", "light"] = "dark"
    mesh_mode: Literal["normal", "overlay", "wireframe", "color"] = "normal"
    edits: EditOptions = Field(default_factory=EditOptions)
    show_region: bool = False
    rf_mode: Literal["color", "alpha", "depth"] = "color"


class ExportOptions(BaseModel):
    kind: Literal["gaussian", "mesh", "radiance_field"]
    edits: EditOptions = Field(default_factory=EditOptions)
    textured: bool = False
    pbr: bool = False
    texture_size: Literal[512, 1024, 2048] = 1024
    roughness: float = Field(0.8, ge=0, le=1)
    metallic: float = Field(0, ge=0, le=1)
    pbr_max_faces: Literal[50000, 100000, 200000] = 100000


class Rating(BaseModel):
    observer: str = Field(min_length=1, max_length=50)
    kind: Literal["gaussian", "mesh", "radiance_field"]
    appearance: int = Field(ge=1, le=5)
    completeness: int = Field(ge=1, le=5)
    detail: int = Field(ge=1, le=5)
    artifact_free: int = Field(ge=1, le=5)
    note: str = Field("", max_length=1000)
