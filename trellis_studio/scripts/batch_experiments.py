"""Run authored inputs on a separate GPU; preserve failures and repeat labels."""
import argparse
import json
import time
import traceback
import uuid

from trellis_studio.config import DATA, RUNS
from trellis_studio.engine import Engine, now, write_json
from trellis_studio.schemas import GenerateOptions
from PIL import Image


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--limit',type=int,default=20);args=parser.parse_args()
    engine=Engine()
    records=json.loads((DATA/'procedural/manifest.json').read_text())[:args.limit]
    # Primary: 20 inputs once; then 3 warm repeats for a representative/category.
    work=[(r,1,1,25,'primary') for r in records]
    representatives=[r for r in records if r['id'].endswith('_01')]
    for repeat in range(2,args.repeats+2):work.extend((r,repeat,1,25,'timing_repeat') for r in representatives)
    work.extend((r,1,7,25,'seed_variation') for r in representatives)
    if representatives:work.append((representatives[0],1,1,12,'steps_ablation'))
    def run_case(record,repeat,seed,steps,group):
        run_id=uuid.uuid4().hex[:16];folder=RUNS/run_id;folder.mkdir()
        Image.open(DATA/record['image']).save(folder/'input.png')
        options=GenerateOptions(seed=seed,steps=steps,cfg=5)
        task=dict(id=run_id,name=record['id'],source='procedural',status='queued',message='批量实验已排队',progress=0,
                  created_at=now(),updated_at=now(),options=options.model_dump(),experiment=dict(image=record['id'],repeat=repeat,group=group))
        write_json(folder/'task.json',task)
        def update(status,message,progress,**extra):
            task.update(status=status,message=message,progress=progress,updated_at=now(),**extra)
            write_json(folder/'task.json',task)
        print('START',record['id'],group,repeat,run_id,flush=True)
        try:
            metrics=engine.generate(run_id,options,update)
            print('DONE',record['id'],group,round(metrics['total_seconds'],2),flush=True)
        except Exception as exc:
            (folder/'error.log').write_text(traceback.format_exc());update('failed',str(exc),0)
            print('FAILED',record['id'],str(exc),flush=True)
            engine.cache=None;engine.cache_id=None
            import torch;torch.cuda.empty_cache()
            return False
        return True

    for record,repeat,seed,steps,group in work:
        # Resume by the full experiment key. Existing successful jobs are never rerun.
        existing=[json.loads(p.read_text()) for p in RUNS.glob('*/task.json')]
        if any(t.get('experiment')==dict(image=record['id'],repeat=repeat,group=group) and t['status']=='complete' for t in existing):continue
        # A resumed process starts with cold models/kernels even if older records
        # exist. Keep its first full run separate from repeated timing statistics.
        if group=='timing_repeat' and engine.pipeline is None:
            if not run_case(record,0,seed,steps,'warmup'):
                raise RuntimeError('Warm-up failed; refusing to label cold measurements as warm repeats')
        run_case(record,repeat,seed,steps,group)


if __name__=='__main__':main()
