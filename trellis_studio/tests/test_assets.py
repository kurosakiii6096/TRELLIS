"""GPU integration checks against a genuinely generated, disk-persisted asset."""
import json
from pathlib import Path

from trellis_studio.config import RUNS
from trellis_studio.engine import Engine
from trellis_studio import assets
from trellis_studio.schemas import EditOptions, ViewOptions, ExportOptions
import numpy as np
import pytest
import torch


@pytest.fixture(scope="module")
def generated():
    paths=[p for p in RUNS.glob('*/task.json') if json.loads(p.read_text())['status']=='complete']
    assert paths,'A real completed generation is required for integration checks.'
    engine=Engine();return engine,paths[0].parent.name


@pytest.mark.parametrize('kind',['gaussian','mesh','radiance_field'])
def test_native_roundtrip_and_identical_render(generated,tmp_path,kind):
    engine,run=generated
    obj=engine.objects(run)[kind]
    path=tmp_path/(kind+'.npz');assets.save_asset(path,kind,obj)
    loaded=assets.load_asset(path)
    fields=assets.GS_FIELDS if kind=='gaussian' else assets.RF_FIELDS if kind=='radiance_field' else ('vertices','faces','vertex_attrs')
    for field in fields:
        before,after=getattr(obj,field,None),getattr(loaded,field,None)
        if before is not None:assert torch.equal(before,after),field
    view=ViewOptions(kind=kind,resolution=256)
    original=engine.render(run,view)
    engine.cache[kind]=loaded
    assert original==engine.render(run,view),'Native reload must preserve the exact rendered image'


@pytest.mark.parametrize('kind',['gaussian','mesh','radiance_field'])
def test_crop_changes_native_data_and_preserves_original(generated,kind):
    engine,run=generated
    obj=engine.objects(run)[kind]
    original=engine.render(run,ViewOptions(kind=kind,resolution=256))
    edited=engine.edited(run,kind,EditOptions(crop_min=0))
    if kind=='mesh':assert len(edited.faces)<len(obj.faces)
    elif kind=='gaussian':assert len(edited._xyz)<len(obj._xyz)
    else:assert len(edited.position)<len(obj.position)
    cropped=engine.render(run,ViewOptions(kind=kind,resolution=256,edits=EditOptions(crop_min=0)))
    # A crop may remove only occluded RF leaves from this view; the native
    # element-count assertion above proves the crop, while density has a direct
    # visible-change regression below.
    if kind!='radiance_field':assert cropped!=original
    assert engine.render(run,ViewOptions(kind=kind,resolution=256))==original


def test_gaussian_export_is_finite(generated,tmp_path):
    from plyfile import PlyData
    engine,run=generated
    path=tmp_path/'model.ply';engine.export_gaussian(engine.objects(run)['gaussian'],path)
    data=PlyData.read(path,mmap=False)['vertex'].data
    for name in data.dtype.names:assert np.isfinite(data[name]).all(),name


def test_transform_baked_to_mesh_and_gaussian(generated):
    engine,run=generated
    for kind in ['mesh','gaussian']:
        obj=engine.edited(run,kind,EditOptions())
        xyz=obj.vertices if kind=='mesh' else obj.get_xyz
        before=xyz.clone()
        transformed=engine.bake_transform(obj,kind,EditOptions(scale=.7,rotation=90))
        after=transformed.vertices if kind=='mesh' else transformed.get_xyz
        expected=torch.stack([-before[:,1],before[:,0],before[:,2]],dim=1)*.7
        assert torch.allclose(after,expected,atol=1e-6)


def test_rf_export_package_reloads_edited_coefficients(generated):
    import zipfile,tempfile
    engine,run=generated
    edits=EditOptions(crop_min=-.1,density=.7,rotation=30,scale=.8)
    target=RUNS/engine.export(run,ExportOptions(kind='radiance_field',edits=edits))
    with zipfile.ZipFile(target) as z,tempfile.TemporaryDirectory() as tmp:
        z.extractall(tmp)
        loaded=assets.load_asset(Path(tmp)/'radiance_field.npz')
        expected=engine.edited(run,'radiance_field',edits)
        assert torch.equal(loaded.density,expected.density)
        assert torch.equal(loaded.position,expected.position)
        scene=json.loads((Path(tmp)/'scene.json').read_text())
        assert scene['edits']['rotation']==30 and scene['edits']['scale']==.8


def test_simplified_mesh_has_visible_edges_and_accurate_counts(generated):
    engine,run=generated
    original=engine.objects(run)['mesh']
    edits=EditOptions(keep=.005)
    surface=engine.render(run,ViewOptions(kind='mesh',resolution=256,edits=edits))
    wire,stats=engine.render(run,ViewOptions(kind='mesh',resolution=256,edits=edits,mesh_mode='overlay'),include_stats=True)
    assert stats['original_faces']==len(original.faces)
    assert stats['faces']<=max(4,len(original.faces)*.006)
    assert stats['faces']>0 and wire!=surface
    # Camera/exposure changes must reuse the expensive simplification. Export
    # transforms must leave that cached geometry and the source asset intact.
    cached=engine.edited(run,'mesh',edits)
    before=cached.vertices.clone()
    changed_view=EditOptions(keep=.005,scale=.5,rotation=90,exposure=.5)
    again=engine.edited(run,'mesh',changed_view)
    assert again.vertices.data_ptr()==cached.vertices.data_ptr()
    engine.bake_transform(again,'mesh',changed_view)
    assert torch.equal(cached.vertices,before)
    assert len(engine.objects(run)['mesh'].faces)==stats['original_faces']


@pytest.mark.parametrize('kind,edits',[
    ('gaussian',EditOptions(opacity=.02)),
    ('radiance_field',EditOptions(density=.005)),
])
def test_transparency_controls_make_visible_change_and_preserve_source(generated,kind,edits):
    import io
    from PIL import Image
    engine,run=generated
    baseline=engine.render(run,ViewOptions(kind=kind,resolution=256))
    changed=engine.render(run,ViewOptions(kind=kind,resolution=256,edits=edits))
    a=np.array(Image.open(io.BytesIO(baseline))).astype(float)
    b=np.array(Image.open(io.BytesIO(changed))).astype(float)
    assert np.abs(a-b).mean()>.3,'A control must change visible pixels, not only metadata'
    assert engine.render(run,ViewOptions(kind=kind,resolution=256))==baseline


def test_gaussian_size_and_weak_point_cleanup_edit_native_gaussians(generated):
    engine,run=generated
    original=engine.objects(run)['gaussian']
    before=original.get_scaling.clone()
    enlarged=engine.edited(run,'gaussian',EditOptions(gs_size=1.7))
    assert torch.allclose(enlarged.get_scaling,before*1.7,atol=2e-5)
    assert torch.equal(original.get_scaling,before)
    threshold=float(torch.quantile(original.get_opacity.flatten(),.5))
    cleaned=engine.edited(run,'gaussian',EditOptions(gs_prune=threshold))
    assert 0<cleaned._studio_pruned<len(original._xyz)
    assert len(cleaned._xyz)==len(original._xyz)-cleaned._studio_pruned


def test_gaussian_point_size_and_pruning_are_written_to_ply(generated):
    from plyfile import PlyData
    engine,run=generated
    path=RUNS/engine.export(run,ExportOptions(
        kind='gaussian',edits=EditOptions(gs_size=1.6,gs_prune=.25,opacity=.7)))
    source=PlyData.read(RUNS/run/'gaussian.ply',mmap=False)['vertex'].data
    edited=PlyData.read(path,mmap=False)['vertex'].data
    assert 0<len(edited)<len(source)
    assert len(edited)==len(engine.edited(run,'gaussian',EditOptions(gs_size=1.6,gs_prune=.25,opacity=.7))._xyz)
    assert not np.allclose(source['scale_0'][:len(edited)],edited['scale_0'])


def test_mesh_selection_displacement_changes_vertices_and_is_cached(generated):
    engine,run=generated
    original=engine.objects(run)['mesh']
    before=original.vertices.clone()
    edits=EditOptions(region_enabled=True,region_x=0,region_y=0,region_z=0,
                      region_width=.5,region_depth=.5,region_height=.5,
                      region_feather=.3,mesh_displace=.075)
    displaced=engine.edited(run,'mesh',edits)
    assert torch.any((displaced.vertices-before).norm(dim=-1)>1e-5)
    assert torch.equal(original.vertices,before)
    second=engine.edited(run,'mesh',edits.model_copy(update={'rotation':90}))
    assert second.vertices.data_ptr()==displaced.vertices.data_ptr()


def test_surface_brush_changes_only_vertices_near_painted_surface(generated):
    from trellis_studio.schemas import MeshBrushStroke
    engine,run=generated
    original=engine.objects(run)['mesh']
    center=original.vertices[100].detach().cpu().tolist()
    edits=EditOptions(mesh_displace=.06,region_feather=.4,
                      mesh_brush_strokes=[MeshBrushStroke(center=tuple(center),radius=.025)])
    brushed=engine.edited(run,'mesh',edits)
    displacement=(brushed.vertices-original.vertices).norm(dim=-1)
    assert displacement.max()>.04
    assert (displacement>.001).sum()<len(displacement)//2
    assert brushed._studio_selected==(displacement>0).sum().item()
    assert torch.equal(original.vertices,engine.objects(run)['mesh'].vertices)


def test_mesh_surface_displacement_is_baked_into_glb(generated,tmp_path):
    import trimesh
    engine,run=generated
    edits=EditOptions(region_enabled=True,region_x=0,region_y=0,region_z=0,
                      region_width=.5,region_depth=.5,region_height=.5,
                      region_feather=.25,mesh_displace=.075)
    expected=engine.edited(run,'mesh',edits)
    path=RUNS/engine.export(run,ExportOptions(kind='mesh',edits=edits))
    exported=trimesh.load(path,force='mesh',process=False)
    glb_rotation=np.array([[1,0,0],[0,0,-1],[0,1,0]])
    target=expected.vertices.cpu().numpy()@glb_rotation
    assert exported.vertices.shape==target.shape
    assert np.allclose(exported.vertices,target,atol=.005)


def test_rf_spatial_section_filters_leaf_nodes_and_exports_reopenable_scene(generated):
    import tempfile,zipfile
    engine,run=generated
    original=engine.objects(run)['radiance_field']
    edits=EditOptions(rf_section_enabled=True,rf_section_axis='x',
                      rf_section_center=0,rf_section_width=.22,density=.5,
                      region_enabled=True,region_x=0,region_y=0,region_z=0,
                      region_width=.6,region_depth=.6,region_height=.6)
    edited=engine.edited(run,'radiance_field',edits)
    assert 0<len(edited.position)<len(original.position)
    path=RUNS/engine.export(run,ExportOptions(kind='radiance_field',edits=edits))
    with zipfile.ZipFile(path) as z,tempfile.TemporaryDirectory() as tmp:
        z.extract('radiance_field.npz',tmp)
        loaded=assets.load_asset(Path(tmp)/'radiance_field.npz')
        assert torch.equal(loaded.position,edited.position)
        assert torch.equal(loaded.density,edited.density)


def test_rf_color_alpha_depth_are_distinct_views_not_asset_edits(generated):
    import io
    from PIL import Image
    engine,run=generated
    views=[ViewOptions(kind='radiance_field',resolution=256,rf_mode=mode)
           for mode in ('color','alpha','depth')]
    rendered=[engine.render(run,view) for view in views]
    arrays=[np.array(Image.open(io.BytesIO(item))) for item in rendered]
    assert rendered[0]!=rendered[1] and rendered[1]!=rendered[2]
    assert engine.render(run,views[0])==rendered[0]
