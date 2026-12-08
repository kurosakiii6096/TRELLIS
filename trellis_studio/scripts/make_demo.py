"""Render a saved result into three synchronized rotation videos."""
import json
from pathlib import Path

from trellis_studio.config import APP, RUNS
from trellis_studio.engine import Engine
from trellis_studio.schemas import ViewOptions
import numpy as np
import imageio.v2 as imageio
from PIL import Image,ImageDraw
import io


def main():
    tasks=[json.loads(p.read_text()) for p in RUNS.glob('*/task.json')]
    task=next(t for t in tasks if t['name']=='chair_01' and t['status']=='complete')
    engine=Engine();movies={k:[] for k in ['gaussian','mesh','radiance_field']}
    for i in range(48):
        for kind in movies:
            png=engine.render(task['id'],ViewOptions(kind=kind,yaw=30+i*360/48,pitch=18,resolution=384))
            movies[kind].append(np.array(Image.open(io.BytesIO(png))))
    for kind,frames in movies.items():imageio.mimsave(APP/'reports'/('demo-'+kind+'.mp4'),frames,fps=12)
    combined=[]
    for i in range(48):
        canvas=Image.new('RGB',(1152,410),'#101721');draw=ImageDraw.Draw(canvas)
        for col,(kind,label) in enumerate([('gaussian','Gaussian'),('mesh','Mesh normals'),('radiance_field','Radiance Field')]):
            canvas.paste(Image.fromarray(movies[kind][i]),(col*384,26));draw.text((col*384+12,8),label,fill='white')
        combined.append(np.array(canvas))
    imageio.mimsave(APP/'reports/demo-comparison.mp4',combined,fps=12)
    print('Saved three 48-frame videos + comparison for',task['id'],flush=True)


if __name__=='__main__':main()
