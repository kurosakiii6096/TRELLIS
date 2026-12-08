import json
import zipfile

import pytest
import torch
import trimesh

from trellis.representations import MeshExtractResult
from trellis_studio.pbr import make_pbr_mesh, write_pbr_package


@pytest.mark.skipif(not torch.cuda.is_available(), reason='TRELLIS rasterization requires CUDA')
def test_uv_pbr_package_contains_standard_maps_and_readable_glb(tmp_path):
    vertices=torch.tensor([
        [-.5,-.5,0.],[.5,-.5,0.],[.5,.5,0.],[-.5,.5,0.],
        [-.4,-.4,.3],[.4,-.4,.3],[.4,.4,.3],[-.4,.4,.3]],device='cuda')
    faces=torch.tensor([[0,1,2],[0,2,3],[4,5,6],[4,6,7],[0,1,5],[0,5,4]],device='cuda')
    colors=torch.tensor([[.8,.15,.1],[.8,.15,.1],[.1,.7,.25],[.1,.7,.25],
                         [.2,.25,.9],[.2,.25,.9],[.9,.75,.1],[.9,.75,.1]],device='cuda')
    normals=torch.nn.functional.normalize(vertices,dim=-1)
    mesh=MeshExtractResult(vertices,faces,torch.cat((colors,normals),dim=-1))
    pbr_mesh,maps=make_pbr_mesh(mesh,128,.72,.15)
    assert pbr_mesh.visual.uv.shape==(len(pbr_mesh.vertices),2)
    assert maps['base_color'].size==(128,128)
    assert maps['normal'].size==(128,128)
    assert maps['metallic_roughness'].getpixel((64,64))[1:]==(184,38)
    package=tmp_path/'asset.zip'
    write_pbr_package(pbr_mesh,maps,package)
    with zipfile.ZipFile(package) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist())=={'model.glb','base_color.png','normal.png','metallic_roughness.png','material.json','README.txt'}
        metadata=json.loads(archive.read('material.json'))
        assert metadata['roughness']==.72 and metadata['metallic']==.15
        archive.extract('model.glb',tmp_path)
    scene=trimesh.load(tmp_path/'model.glb',force='scene')
    exported=next(iter(scene.geometry.values()))
    assert exported.visual.uv.shape==(len(exported.vertices),2)
    assert exported.visual.material.baseColorTexture.size==(128,128)
    assert exported.visual.material.normalTexture.size==(128,128)
    assert exported.visual.material.metallicRoughnessTexture.size==(128,128)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='TRELLIS rasterization requires CUDA')
def test_pbr_export_reduces_faces_to_selected_uv_budget():
    vertices=torch.tensor([
        [-.5,-.5,0.],[.5,-.5,0.],[.5,.5,0.],[-.5,.5,0.],
        [-.4,-.4,.3],[.4,-.4,.3],[.4,.4,.3],[-.4,.4,.3]],device='cuda')
    faces=torch.tensor([[0,1,2],[0,2,3],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
                        [1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]],device='cuda')
    colors=torch.full((8,3),.5,device='cuda')
    mesh=MeshExtractResult(vertices,faces,torch.cat((colors,vertices),dim=-1))
    _,maps=make_pbr_mesh(mesh,64,.8,0,max_faces=8)
    assert maps['original_faces']==12
    assert maps['pbr_faces']<=8
    assert maps['pbr_faces']<maps['original_faces']
