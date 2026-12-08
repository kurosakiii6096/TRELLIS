"""Reload a native NPZ / exported RF ZIP without loading the generation model."""
import argparse
import json
import tempfile
import zipfile
from pathlib import Path

from trellis_studio.engine import Engine
from trellis_studio.assets import load_asset
from trellis_studio.schemas import EditOptions, ViewOptions


def main():
    parser=argparse.ArgumentParser();parser.add_argument('asset',type=Path);parser.add_argument('--output',type=Path,default=Path('reloaded.png'))
    parser.add_argument('--yaw',type=float,default=30);args=parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        edits=EditOptions()
        if args.asset.suffix=='.zip':
            with zipfile.ZipFile(args.asset) as z:
                # Read the two known members, without extracting arbitrary archive paths.
                native=Path(tmp)/'radiance_field.npz';native.write_bytes(z.read('radiance_field.npz'))
                scene=json.loads(z.read('scene.json'))
            transform_keys=('rotation','rotation_x','rotation_y','scale','translate_x','translate_y','translate_z','exposure')
            edits=EditOptions(**{k:v for k,v in scene['edits'].items() if k in transform_keys})
            kind='radiance_field'
        else:
            native=args.asset
            import numpy as np
            with np.load(native,allow_pickle=False) as archive:kind=json.loads(str(archive['metadata']))['kind']
        engine=Engine();engine.cache_id='external';engine.cache={kind:load_asset(native)}
        args.output.write_bytes(engine.render('external',ViewOptions(kind=kind,yaw=args.yaw,edits=edits)))
        print('Reloaded',kind,'->',args.output)


if __name__=='__main__':main()
