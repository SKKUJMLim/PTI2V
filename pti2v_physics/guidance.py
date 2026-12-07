"""Conditional clean-latent gradient: fixed15 context frames, editable new frame."""
import json
import time
import torch
from .st_jepa_score import STScorer,preprocess,rms

class PhysicalGuidance:
    def __init__(self,autoencoder,encoder,log_path,strength=.01):
        self.ae=autoencoder;self.scorer=STScorer(encoder)
        self.log_path=log_path;self.strength=strength;self.records=[]
        self.context=None;self.frame_index=None

    def set_context(self,context,frame_index):
        assert tuple(context.shape)==(1,3,15,256,256)
        self.context=context.detach();self.frame_index=frame_index

    def video_input(self,last_latent):
        frame=self.ae.decode((1./.18215)*last_latent).unsqueeze(2)
        return preprocess(torch.cat([self.context.to(frame),frame],dim=2))

    def __call__(self,clean,step,timestep):
        if self.strength==0:return clean
        start=time.perf_counter()
        cpu_rng=torch.get_rng_state().clone();cuda_rng=torch.cuda.get_rng_state(clean.device).clone()
        with torch.inference_mode(False),torch.enable_grad(),torch.autocast('cuda',enabled=False):
            z=clean[:,:, -1].detach().clone().float().requires_grad_(True)
            with torch.no_grad():x=self.video_input(z)
            gx,before=self.scorer.gradient(x)
            del x
            x_graph=self.video_input(z)
            grad,=torch.autograd.grad(x_graph,z,grad_outputs=gx)
            if not torch.isfinite(grad).all():raise FloatingPointError('Nonfinite clean gradient')
            scale=rms(z);gscale=rms(grad)
            updated=(z-self.strength*scale*grad/(gscale+1e-8)).detach()
            with torch.no_grad():after=self.scorer.score(self.video_input(updated))
            result=clean.clone();result[:,:,-1]=updated.to(clean.dtype)
            actual=rms(result[:,:,-1].float()-z.detach())
            record=dict(frame_index=self.frame_index,step_index=step,timestep=int(timestep),
                energy_before=before,energy_after=after,energy_decreased=after['energy']<before['energy'],
                gradient_rms=float(gscale),gradient_norm=float(grad.double().norm()),
                editable_latent_rms=float(scale),correction_rms=float(actual),
                relative_correction_rms=float(actual/scale) if scale>0 else 0.,
                seconds=time.perf_counter()-start,peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                context='fixed actual15 conditioning RGB frames',editable='last frame only',
                strength=self.strength,denoiser_backward=False,line_search=False)
        assert torch.equal(result[:,:,:-1],clean[:,:,:-1])
        assert torch.equal(cpu_rng,torch.get_rng_state()) and torch.equal(cuda_rng,torch.cuda.get_rng_state(clean.device))
        self.records.append(record)
        with self.log_path.open('a') as f:f.write(json.dumps(record,allow_nan=False)+'\n')
        print('guidance',self.frame_index,step,before['energy'],after['energy'],flush=True)
        return result
