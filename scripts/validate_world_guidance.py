"""GPU2 integration check with real V-JEPA2 and a tiny decoder; not a video experiment."""
import fcntl
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));os.environ['CUDA_VISIBLE_DEVICES']='2'
import torch
from pti2v_physics.world import WorldEncoder
from pti2v_physics.guidance import PhysicalGuidance

class TinyDecoder(torch.nn.Module):
    def decode(self,z):
        return torch.nn.functional.interpolate(z[:,:3],size=(256,256),mode='bilinear',align_corners=False).tanh()

with (ROOT.parent/'.gpu2-research.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    out=ROOT/'runs/world_guidance_validation';out.mkdir(parents=True,exist_ok=True)
    encoder=WorldEncoder('/home/jm.lim/VideoREPA/ckpt/vjepa2-source','/home/jm.lim/VideoREPA/ckpt/vjepa2-vitl.pt','cuda')
    guide=PhysicalGuidance(TinyDecoder(),encoder,out/'guidance.jsonl')
    torch.manual_seed(42)
    clean=torch.randn(1,4,16,32,32,device='cuda')*.1
    context=torch.zeros(1,3,15,256,256,device='cuda');guide.set_context(context,1)
    corrected=guide(clean,5,torch.tensor(401,device='cuda'))
    assert torch.equal(clean[:,:,:-1],corrected[:,:,:-1])
    r=guide.records[-1]
    assert .0099<r['relative_correction_rms']<=.010001 and torch.isfinite(corrected).all()
    assert all(not p.requires_grad and p.grad is None for p in encoder.parameters())
    (out/'validation.json').write_text(json.dumps(dict(state='passed',real_world_encoder=True,
        decoder='tiny differentiable decoder, not pretrained ModelScope VAE',
        context_preserved=True,rng_preserved=True,relative_correction_rms=r['relative_correction_rms'],
        energy_before=r['energy_before']['energy'],energy_after=r['energy_after']['energy'],
        seconds=r['seconds']),indent=2)+'\n')
