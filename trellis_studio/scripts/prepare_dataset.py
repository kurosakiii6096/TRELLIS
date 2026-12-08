"""Author 20 distinct simple assets; render input views and voxelize surfaces.

All geometries are composed here, not taken from TRELLIS evaluation images.
The generated asset/data license is CC0-1.0. Synthetic-data limits are explicit.
"""
import csv
import hashlib
import json
from pathlib import Path

from trellis_studio.config import DATA
import numpy as np
import torch
import trimesh
import nvdiffrast.torch as dr
from PIL import Image, ImageDraw
from trellis.utils.render_utils import yaw_pitch_r_fov_to_extrinsics_intrinsics
from trellis.renderers.mesh_renderer import intrinsics_to_projection

PALETTE = [[203,103,76,255],[66,149,151,255],[215,169,68,255],[115,121,180,255]]


def make_object(category, variant):
    parts = []
    color = PALETTE[variant]
    dark = [48,58,72,255]
    wood = [159,108,66,255]
    def add(mesh, center, tint):
        mesh.apply_translation(center); mesh.visual.vertex_colors=tint; parts.append(mesh)
    def box(size, center, tint=color):
        add(trimesh.creation.box(size),center,tint)
    def cylinder(radius, height, center, tint=color, axis=None):
        m=trimesh.creation.cylinder(radius=radius,height=height,sections=32)
        if axis:
            m.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,axis))
        add(m,center,tint)
    def ball(radius, center, tint=color):
        add(trimesh.creation.icosphere(subdivisions=2,radius=radius),center,tint)
    if category == "chair":
        w=.52+variant*.025
        box([w,.48,.09],[0,0,.02])
        for x in [-w/2+.045,w/2-.045]:
            for y in [-.19,.19]: box([.065,.065,.42],[x,y,-.23],wood)
        for x in [-w/2+.04,w/2-.04]: box([.07,.07,.48],[x,.19,.29],wood)
        if variant%2:
            box([w,.07,.28],[0,.19,.4])
        else:
            for z in [.27,.43]: box([w,.065,.055],[0,.19,z])
    elif category == "table":
        w=.75; d=.48+variant*.045
        box([w,d,.09],[0,0,.3])
        for x in [-.29,.29]:
            for y in [-d/2+.07,d/2-.07]: box([.065,.065,.65],[x,y,-.065],wood)
        if variant%2:
            box([.6,d*.75,.04],[0,0,-.23],wood)
    elif category == "lamp":
        cylinder(.24,.065,[0,0,-.42],dark)
        cylinder(.035,.65,[0,0,-.08],wood)
        m=trimesh.creation.cone(radius=.3+variant*.015,height=.38,sections=40)
        m.apply_transform(trimesh.transformations.rotation_matrix(np.pi,[1,0,0]))
        add(m,[0,0,.44],color)
        ball(.065,[0,0,.17],[255,224,143,255])
    elif category == "vehicle":
        box([.8,.38,.18],[0,0,-.08])
        box([.38,.34,.24],[-.1,0,.13])
        box([.2,.35,.12],[.02,0,.15],[161,210,220,255])
        for x in [-.26,.26]:
            for y in [-.22,.22]:
                cylinder(.13,.08,[x,y,-.17],dark,[1,0,0])
                cylinder(.055,.085,[x,y,-.17],[190,194,200,255],[1,0,0])
        if variant%2: box([.23,.32,.16],[.25,0,.08],wood)
    else:
        box([.38,.25,.36],[0,0,0])
        box([.31,.27,.25],[0,0,.34])
        for x in [-.08,.08]: ball(.035,[x,-.145,.36],[240,230,174,255])
        box([.12,.025,.025],[0,-.145,.27],dark)
        for x in [-.27,.27]:
            box([.12,.17,.36],[x,0,-.015])
            ball(.085,[x,0,-.22],dark)
        for x in [-.11,.11]:
            box([.12,.15,.29],[x,0,-.3],dark)
            box([.16,.25,.07],[x,-.04,-.47])
        cylinder(.015,.13,[0,0,.53],dark); ball(.035,[0,0,.61])
    mesh=trimesh.util.concatenate(parts)
    center=mesh.bounds.mean(0); scale=.88/np.max(mesh.extents)
    mesh.vertices=(mesh.vertices-center)*scale
    return mesh


@torch.inference_mode()
def render(mesh, context):
    vertices=torch.tensor(np.asarray(mesh.vertices).copy(),dtype=torch.float32,device="cuda")
    faces=torch.tensor(np.asarray(mesh.faces).copy(),dtype=torch.int32,device="cuda")
    colors=np.asarray(mesh.visual.vertex_colors)[:,:3]/255.
    normals=np.asarray(mesh.vertex_normals).copy()
    light=np.array([-.5,-.7,1.]);light/=np.linalg.norm(light)
    colors=colors*(.42+.58*np.maximum(0,normals@light)[:,None])
    colors=torch.tensor(colors,dtype=torch.float32,device="cuda")[None]
    ext,intr=yaw_pitch_r_fov_to_extrinsics_intrinsics(-.7,.36,2.,36)
    projection=intrinsics_to_projection(intr,.1,10.)
    homogeneous=torch.cat([vertices,torch.ones_like(vertices[:,:1])],-1)
    clip=(homogeneous@(projection@ext).T)[None]
    rast,_=dr.rasterize(context,clip,faces,(512,512))
    rgb=dr.interpolate(colors.contiguous(),rast,faces)[0]
    mask=(rast[...,-1:]>0).float()
    rgb=dr.antialias(rgb,rast,clip,faces)
    rgba=torch.cat([rgb,mask],-1)[0].clamp(0,1).cpu().numpy()
    return Image.fromarray((rgba*255).astype(np.uint8),'RGBA')


def main():
    destination=DATA/'procedural'; images=destination/'images'; meshes=destination/'meshes'; voxels=destination/'voxels'
    for p in [images,meshes,voxels]: p.mkdir(parents=True,exist_ok=True)
    context=dr.RasterizeCudaContext()
    records=[]; metadata=[]
    from plyfile import PlyData,PlyElement
    for category in ['chair','table','lamp','vehicle','robot']:
        for variant in range(4):
            name=f'{category}_{variant+1:02d}'; mesh=make_object(category,variant)
            path=meshes/(name+'.ply');mesh.export(path)
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            image=render(mesh,context);image.save(images/(name+'.png'))
            # Grid-aligned surface voxels, matching the official occupancy convention.
            vg=mesh.voxelized(pitch=1/64)
            coords=np.floor((vg.points+.5)*64).astype(np.int32)
            coords=np.unique(np.clip(coords,0,63),axis=0)
            positions=(coords.astype(np.float32)+.5)/64-.5
            array=np.empty(len(positions),dtype=[('x','f4'),('y','f4'),('z','f4')])
            for i,k in enumerate(['x','y','z']):array[k]=positions[:,i]
            PlyData([PlyElement.describe(array,'vertex')]).write(voxels/(digest+'.ply'))
            # No fabricated aesthetic score: explicitly disable this filter in training config.
            metadata.append(dict(sha256=digest,voxelized=True,aesthetic_score=0.0,name=name))
            records.append(dict(id=name,category=category,image=str((images/(name+'.png')).relative_to(DATA)),
                                mesh=str(path.relative_to(DATA)),sha256=digest,source='procedurally authored by prepare_dataset.py',
                                license='CC0-1.0',synthetic=True,voxel_count=len(coords),resolution=[512,512]))
            print(name,'voxels',len(coords),flush=True)
    with (destination/'metadata.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(metadata[0]));writer.writeheader();writer.writerows(metadata)
    (destination/'manifest.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n')
    (destination/'LICENSE.txt').write_text('CC0-1.0: all generated procedural geometry, voxel data and rendered inputs are dedicated to the public domain. These are synthetic examples, not real captured photographs.\n')
    canvas=Image.new('RGB',(1000,850),'#f4f4f0'); draw=ImageDraw.Draw(canvas)
    for i,record in enumerate(records):
        im=Image.open(DATA/record['image']);bg=Image.new('RGBA',im.size,'white');bg.alpha_composite(im);bg=bg.convert('RGB').resize((185,185))
        x=(i%5)*200;y=(i//5)*210;canvas.paste(bg,(x,y));draw.text((x+8,y+188),record['id'],fill='black')
    canvas.save(destination/'contact-sheet.jpg')


if __name__=='__main__':main()
