"""Run the official SparseStructureVaeTrainer with bounded local resources."""
import argparse
import csv
import json
import time
from pathlib import Path

from trellis_studio.config import APP, DATA, ROOT, MODEL
from trellis_studio.engine import write_json
import numpy as np
import torch
from torch.utils.data import DataLoader
from safetensors.torch import load_file
from trellis import models
from trellis.datasets import SparseStructure
from trellis.trainers import SparseStructureVaeTrainer
from trellis.utils.data_utils import ResumableSampler, cycle


class LocalTrainer(SparseStructureVaeTrainer):
    """Official loss/optimizer/checkpoints; change worker count and snapshot size only."""
    def prepare_dataloader(self, **kwargs):
        self.data_sampler=ResumableSampler(self.dataset,shuffle=True)
        self.dataloader=DataLoader(self.dataset,batch_size=self.batch_size_per_gpu,num_workers=0,
                                   drop_last=True,sampler=self.data_sampler)
        self.data_iterator=cycle(self.dataloader)

    def snapshot_dataset(self, num_samples=8):
        return super().snapshot_dataset(num_samples=min(8,len(self.dataset)))

    def snapshot(self, suffix=None, num_samples=2, batch_size=1, verbose=False):
        return super().snapshot(suffix=suffix,num_samples=2,batch_size=1,verbose=verbose)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--steps',type=int,default=50)
    parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    torch.manual_seed(17);np.random.seed(17)
    out=APP/'training/ss_vae';out.mkdir(parents=True,exist_ok=True)
    if (out/'log.txt').exists():
        (out/'log.txt').replace(out/'log.previous.txt')
    config=json.loads((ROOT/'TRELLIS/configs/vae/ss_vae_conv3d_16l8_fp16.json').read_text())
    config['dataset']['args']['min_aesthetic_score']=0
    for definition in config['models'].values():definition['args']['use_fp16']=False
    config['trainer']['args'].update(max_steps=args.steps,batch_size_per_gpu=1,fp16_mode=None,grad_clip=1.0,
                                    i_print=5,i_log=1,i_save=50,i_sample=50,prefetch_data=False,ema_rate=[0.9999])
    config['notes']=['Official model architecture/loss/trainer; float32, batch=1, workers=0 and reduced snapshots.',
                     'Aesthetic filter disabled via threshold=0; metadata 0 is an unscored sentinel, not a measured rating.',
                     'Initialize official SS encoder/decoder from pretrained safetensors; this is a short fine-tuning verification.']
    write_json(out/'config.json',config)
    dataset=SparseStructure(str(DATA/'procedural'),**config['dataset']['args'])
    assert len(dataset)>=8
    model_dict={name:getattr(models,m['name'])(**m['args']).cuda() for name,m in config['models'].items()}
    for name,filename in [('encoder','ss_enc_conv3d_16l8_fp16'),('decoder','ss_dec_conv3d_16l8_fp16')]:
        model_dict[name].load_state_dict(load_file(str(MODEL/'ckpts'/(filename+'.safetensors'))),strict=True)
    initial={name:next(model.parameters()).detach().cpu().clone() for name,model in model_dict.items()}
    # Read every sample explicitly: detect bad data instead of relying on the loader retry behavior.
    counts=[]
    for root,instance in dataset.instances:
        sample=dataset.get_instance(root,instance)['ss']; assert sample.shape==(1,64,64,64)
        counts.append(int(sample.sum()))
    write_json(out/'data-smoke.json',dict(samples=len(dataset),occupied_voxels=counts,shape=[1,64,64,64],all_read=True))
    trainer=LocalTrainer(model_dict,dataset,output_dir=str(out),load_dir=None,step=None,**config['trainer']['args'])
    steps_executed=[]
    original_step=trainer.optimizer.step
    def counted_step(*a,**kw):
        result=original_step(*a,**kw); steps_executed.append(len(steps_executed)+1);return result
    trainer.optimizer.step=counted_step
    started=time.perf_counter();trainer.run();torch.cuda.synchronize()
    trainer.writer.flush()
    duration=time.perf_counter()-started
    assert len(steps_executed)>=50
    before_reload={name:next(model.parameters()).detach().cpu().clone() for name,model in model_dict.items()}
    delta={name:float((before_reload[name]-initial[name]).abs().max()) for name in model_dict}
    assert all(d>0 for d in delta.values())
    # Exercise the official model + optimizer + EMA + sampler checkpoint loader.
    trainer.load(str(out),trainer.step)
    for name,model in model_dict.items():assert torch.equal(before_reload[name],next(model.parameters()).detach().cpu())
    optimizer_updates=max(int(state['step'].item()) for state in trainer.optimizer.state.values() if 'step' in state)
    assert optimizer_updates>=50
    records=[]
    for line in (out/'log.txt').read_text().splitlines():
        step, payload = line.split(': ', 1)
        record=json.loads(payload); record['step']=int(step); records.append(record)
    with (out/'loss.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['step','loss','dice','kl'])
        for rec in records:
            loss=rec['loss'];writer.writerow([rec['step'],loss['loss'],loss.get('dice'),loss['kl']])
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4));ax.plot([r['step'] for r in records],[r['loss']['loss'] for r in records],color='#21877f')
    ax.set(xlabel='Optimizer update',ylabel='Dice + 0.001 KL',title='Official SS VAE: short fine-tuning verification');ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'loss.png',dpi=160);plt.close(fig)
    summary=dict(official_trainer='SparseStructureVaeTrainer',samples=len(dataset),actual_optimizer_calls=len(steps_executed),
                 checkpoint_optimizer_step=optimizer_updates,parameter_max_abs_delta=delta,checkpoint_reload_exact=True,
                 elapsed_seconds=duration,gpu=torch.cuda.get_device_name(),first_loss=records[0]['loss']['loss'],last_loss=records[-1]['loss']['loss'],
                 limits='Synthetic dataset; 50 updates validate training plumbing, not convergence or full TRELLIS pretraining.')
    write_json(out/'verification.json',summary);print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
