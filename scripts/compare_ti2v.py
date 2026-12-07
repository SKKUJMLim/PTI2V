"""Matched official TI2V-Zero and normalized ST-JEPA-SCORE comparison on GPU2."""
import argparse
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def save(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def main(a):
    os.environ['CUDA_VISIBLE_DEVICES']='2'
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
    import torch,imageio
    from pti2v_physics.runtime import NativeTI2V,load_image,seed_all,sha,tensor_sha,video_uint8
    from pti2v_physics.sampler import guidance_steps
    from pti2v_physics.world import WorldEncoder
    from pti2v_physics.guidance import PhysicalGuidance
    from pti2v_physics.st_jepa_score import STScorer,preprocess
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    steps=guidance_steps(a.ddim_steps)
    if a.frames<2 or a.resample_iter<0 or a.strength<0:raise ValueError('Invalid configuration')
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    for package in ['pti2v_baseline','pti2v_physics']:
        source=json.loads((ROOT/package/'provenance.json').read_text())
        if package=='pti2v_baseline':
            for name,meta in source['files'].items():assert sha(ROOT/package/name)==meta['local_sha256'],name
        else:assert sha(ROOT/package/'st_jepa_score.py')==source['sha256']
    weights_provenance=json.loads((a.weights/'provenance.json').read_text())
    assert weights_provenance['repository']=='damo-vilab/modelscope-damo-text-to-video-synthesis'
    assert weights_provenance['revision']=='be1226886fc784c82239d75da687258d78cfd3bd'
    for name,digest in weights_provenance['files'].items():assert sha(a.weights/name)==digest,name
    source_hashes={str(f.relative_to(ROOT)):sha(f) for folder in ['pti2v_baseline','pti2v_physics','scripts'] for f in (ROOT/folder).glob('*.py')}
    config=dict(image=str(a.image.resolve()),image_sha256=sha(a.image),prompt=a.prompt,seed=a.seed,frames=a.frames,
        ddim_steps=a.ddim_steps,resample_iter=a.resample_iter,cfg=9.,fps=8,physical_gpu=2,
        strength=a.strength,guidance_steps_per_new_frame=steps,guidance_pass='final DDIM call after resampling',
        expected_guidance_updates=(a.frames-1)*len(steps) if a.strength else 0,
        energy='normalized ST-JEPA-SCORE;K8;RMS.01;epsilon1e-6;probe20261203',
        editable_latent='new frame only;1% RMS of editable clean latent',
        conditioning='actual15 clean RGB context frames fixed inside each guidance call',
        weights=weights_provenance,vjepa_checkpoint_sha256=sha(a.vjepa_checkpoint),
        vjepa_source=str(a.vjepa_source.resolve()),source_hashes=source_hashes,
        vjepa_source_hashes={str(f.relative_to(a.vjepa_source)):sha(f) for f in (a.vjepa_source/'src').rglob('*.py')},
        runtime={name:importlib.metadata.version(name) for name in ['torch','torchvision','numpy','open_clip_torch','einops','Pillow','pytorch-lightning']},
        dependency_lock_sha256=sha(ROOT/'requirements-pti2v.lock'),
        baseline='pinned official TI2V-Zero model/sampler sources with lightweight frontend; modern torch environment',
        zero_guidance_check=a.check_zero)
    config_path=out/'experiment.json'
    if config_path.exists():assert json.loads(config_path.read_text())==config,'Resume configuration/source mismatch'
    else:save(config_path,config)
    def complete(method):
        folder=out/method;mp=folder/'manifest.json'
        if not mp.exists():return False
        m=json.loads(mp.read_text())
        if m.get('state')!='complete':return False
        assert m['protocol_sha256']==sha(config_path)
        assert all(sha(folder/name)==digest for name,digest in m['files'].items())
        return True
    with (ROOT.parent/'.gpu2-research.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        free=int(subprocess.check_output(['nvidia-smi','-i','2','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        if free<21000:raise RuntimeError(f'GPU2 busy:only{free}MiB free; no other job is stopped')
        save(out/'status.json',dict(state='loading_native_models'))
        print('Loading pinned ModelScope models',flush=True)
        native=NativeTI2V(a.weights);text=native.text(a.prompt);image,window=load_image(a.image)
        imageio.imwrite(out/'input.png',image)
        encoder=None
        methods=['baseline']+(['zero_guidance'] if a.check_zero else [])+['physical_guidance']
        for method in methods:
            if complete(method):continue
            folder=out/method
            if folder.exists():folder.rename(out/f'{method}.incomplete_{time.time_ns()}')
            folder.mkdir();guide=None
            if method=='physical_guidance' and a.strength:
                if encoder is None:encoder=WorldEncoder(a.vjepa_source,a.vjepa_checkpoint,'cuda:0')
                guide=PhysicalGuidance(native.ae,encoder,folder/'guidance.jsonl',a.strength)
            elif method=='zero_guidance':
                guide=PhysicalGuidance(native.ae,None,folder/'guidance.jsonl',0.)
            seed_all(a.seed);torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
            save(out/'status.json',dict(state='running',method=method))
            try:
                video=native.generate(window,text,a.frames,a.ddim_steps,a.resample_iter,guide)
                torch.cuda.synchronize();elapsed=time.perf_counter()-start
                records=guide.records if guide is not None else []
                expected=config['expected_guidance_updates'] if method=='physical_guidance' else 0
                assert len(records)==expected
                assert all(r['relative_correction_rms']<=a.strength+1e-6 for r in records)
                frozen_models=[native.unet,native.ae,native.clip]+([encoder] if encoder is not None else [])
                assert all(not p.requires_grad and p.grad is None for m in frozen_models for p in m.parameters())
                torch.save(video,folder/'video.pt');frames=video_uint8(video)
                imageio.mimwrite(folder/'video.mp4',frames,fps=8,codec='libx264',pixelformat='yuv420p',
                    ffmpeg_params=['-movflags','+faststart'])
                save(folder/'guidance_summary.json',dict(updates=records))
                save(folder/'manifest.json',dict(state='complete',method=method,seconds=elapsed,
                    tensor_sha256=tensor_sha(video),initial_frame_sha256=tensor_sha(video[:,:,:1]),
                    cpu_rng_sha256=tensor_sha(torch.get_rng_state()),cuda_rng_sha256=tensor_sha(torch.cuda.get_rng_state()),
                    peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),protocol_sha256=sha(config_path),
                    files={n:sha(folder/n) for n in ['video.pt','video.mp4','guidance_summary.json']+(['guidance.jsonl'] if records else [])}))
            except BaseException as exc:
                save(folder/'manifest.json',dict(state='failed',error=repr(exc)));raise
        baseline=json.loads((out/'baseline/manifest.json').read_text());guided=json.loads((out/'physical_guidance/manifest.json').read_text())
        assert baseline['initial_frame_sha256']==guided['initial_frame_sha256']
        for key in ['cpu_rng_sha256','cuda_rng_sha256']:
            assert baseline[key]==guided[key],'Guidance changed diffusion random stream'
        if a.check_zero:
            zero=json.loads((out/'zero_guidance/manifest.json').read_text())
            for key in ['tensor_sha256','cpu_rng_sha256','cuda_rng_sha256']:assert baseline[key]==zero[key],key
            save(out/'zero_guidance_validation.json',dict(state='passed',output_and_rng_exact=True))
        # Fixed final-video energy comparison, no evaluator feedback or tuning.
        if encoder is None:encoder=WorldEncoder(a.vjepa_source,a.vjepa_checkpoint,'cuda:0')
        energy={}
        for method in ['baseline','physical_guidance']:
            vr=imageio.get_reader(out/method/'video.mp4');frames=__import__('numpy').stack([frame for frame in vr]);vr.close()
            x=preprocess(torch.from_numpy(frames).permute(3,0,1,2)[None].to('cuda',torch.float32)/127.5-1)
            energy[method]={str(seed):STScorer(encoder,seed).score(x) for seed in [20261203,20261204]}
        save(out/'final_mp4_energy.json',energy)
        left=torch.load(out/'baseline/video.pt',map_location='cpu',weights_only=True)
        right=torch.load(out/'physical_guidance/video.pt',map_location='cpu',weights_only=True)
        save(out/'comparison.json',dict(
            baseline_seconds=baseline['seconds'],guidance_seconds=guided['seconds'],
            initial_frame_exact=torch.equal(left[:,:,:1],right[:,:,:1]),
            mean_absolute_pixel_change_by_frame=(left-right).abs().mean((0,1,3,4)).tolist(),
            energy_reduction={str(seed):energy['baseline'][str(seed)]['energy']-energy['physical_guidance'][str(seed)]['energy'] for seed in [20261203,20261204]},
            physical_improvement_claim=False,pc_sa_evaluation_performed=False))
        save(out/'status.json',dict(state='generation_complete',completed_methods=methods,physical_quality_evaluated=False))
    subprocess.run([sys.executable,str(ROOT/'scripts/render_comparison.py'),'--output',str(out)],check=True)
    save(out/'status.json',dict(state='complete',completed_methods=methods,comparison_video='comparison.mp4',physical_quality_evaluated=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image',type=Path,required=True);p.add_argument('--prompt',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--weights',type=Path,default=ROOT/'weights/modelscope')
    p.add_argument('--vjepa-source',type=Path,default=Path('/home/jm.lim/VideoREPA/ckpt/vjepa2-source'))
    p.add_argument('--vjepa-checkpoint',type=Path,default=Path('/home/jm.lim/VideoREPA/ckpt/vjepa2-vitl.pt'))
    p.add_argument('--frames',type=int,default=16);p.add_argument('--ddim-steps',type=int,default=10)
    p.add_argument('--resample-iter',type=int,default=4);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--strength',type=float,default=.01);p.add_argument('--check-zero',action='store_true')
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    with (a.output/'.run.lock').open('a') as batch_lock:
        # A second launcher must not overwrite the active run's status.
        fcntl.flock(batch_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:main(a)
        except BaseException as e:
            save(a.output/'status.json',dict(state='failed',error=repr(e)))
            raise
