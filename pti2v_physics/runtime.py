"""Small loader/driver for the pinned official models and sampling loop.

Only the obsolete ModelScope registry/frontend is bypassed. Checkpoint tensors,
CLIP embedding class, UNet, VAE, DDIM equations and repeat-and-slide are retained.
"""
import hashlib
import json
import random
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from pti2v_baseline.autoencoder import AutoencoderKL
from pti2v_baseline.unet_sd import UNetSD
from pti2v_baseline.diffusion import GaussianDiffusion,beta_schedule
from pti2v_baseline.clip_encoder import FrozenOpenCLIPEmbedder
from pti2v_baseline.util import center_crop
from .sampler import clean_guidance_hook

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def tensor_sha(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)

def load_image(path):
    a=np.array(Image.open(path).convert('RGB'))
    a=np.asarray(Image.fromarray(center_crop(a)).resize((256,256)))
    x=torch.from_numpy(a/255.).float().permute(2,0,1)[None,:,None]
    return a,x.sub(.5).div(.5).repeat(1,1,15,1,1)

class NativeTI2V:
    def __init__(self,weights,device='cuda:0'):
        weights=Path(weights);self.device=torch.device(device)
        config=json.loads((weights/'configuration.json').read_text())['model'];c=config['model_cfg'];self.config=config
        assert c['mean_type']=='eps' and c['var_type']=='fixed_small' and config['model_args']['max_frames']==16
        self.unet=UNetSD(in_dim=c['unet_in_dim'],dim=c['unet_dim'],y_dim=c['unet_y_dim'],
            context_dim=c['unet_context_dim'],out_dim=c['unet_out_dim'],dim_mult=c['unet_dim_mult'],
            num_heads=c['unet_num_heads'],head_dim=c['unet_head_dim'],num_res_blocks=c['unet_res_blocks'],
            attn_scales=c['unet_attn_scales'],dropout=c['unet_dropout'],temporal_attention=c['temporal_attention']=='True')
        self.unet.load_state_dict(torch.load(weights/config['model_args']['ckpt_unet'],map_location='cpu',weights_only=True),strict=True)
        self.unet.eval().requires_grad_(False).to(self.device)
        self.diffusion=GaussianDiffusion(beta_schedule('linear_sd',c['num_timesteps'],init_beta=.00085,last_beta=.0120),
            mean_type=c['mean_type'],var_type=c['var_type'],loss_type=c['loss_type'],rescale_timesteps=False)
        dd=dict(double_z=True,z_channels=4,resolution=256,in_channels=3,out_ch=3,ch=128,
            ch_mult=[1,2,4,4],num_res_blocks=2,attn_resolutions=[],dropout=0.)
        self.ae=AutoencoderKL(dd,4)
        # This pinned official checkpoint includes legacy Lightning metadata.
        # torch1.13's original loader defaulted to weights_only=False. Retain
        # that behavior explicitly after the runner verifies all file hashes.
        state=torch.load(weights/config['model_args']['ckpt_autoencoder'],map_location='cpu',weights_only=False)
        if 'state_dict' in state:
            ae_weights={k.split('first_stage_model.')[-1]:v for k,v in state['state_dict'].items() if 'first_stage_model' in k}
        else:ae_weights=state
        self.ae.load_state_dict(ae_weights,strict=True)
        del state,ae_weights
        self.ae.eval().requires_grad_(False).to(self.device)
        self.clip=FrozenOpenCLIPEmbedder(version=str(weights/config['model_args']['ckpt_clip']),layer='penultimate')
        self.clip.eval().requires_grad_(False)

    @torch.no_grad()
    def text(self,prompt):
        from open_clip.tokenizer import _tokenizer
        count=len(_tokenizer.encode(prompt))+2
        if count>77:raise ValueError(f'Prompt has{count} CLIP tokens; shorten to <=77 to avoid silent truncation')
        self.clip.to(self.device)
        y=self.clip([prompt]);zero=self.clip('')
        self.clip.to('cpu');torch.cuda.empty_cache()
        return [{'y':y},{'y':zero}]

    @torch.no_grad()
    def new_frame(self,window,text,ddim_steps,resample_iter,corrector=None,frame_index=1,cfg=9.):
        assert window.shape==(1,3,15,256,256)
        context=window.to(self.device)
        # Same per-frame FP32 mean encoding as official forward_with_vid_resample.
        cond=torch.stack([.18215*self.ae.encode(context[:,:,i]).mean for i in range(15)],dim=2)
        if corrector is not None:corrector.set_context(context,frame_index)
        with clean_guidance_hook(self.diffusion,corrector,ddim_steps,resample_iter):
            with torch.autocast('cuda',dtype=torch.float16):
                z=self.diffusion.ddim_sample_loop_with_vid_resample(
                    noise=torch.randn(1,4,16,32,32).to(self.device),model=self.unet,model_kwargs=text,
                    cond_vid=cond,guide_scale=cfg,ddim_timesteps=ddim_steps,eta=0.,
                    add_vid_cond=True,use_ddpm_inversion=True,resample_iter=resample_iter)
                # Official wrapper unscales under autocast then returns FP32 CPU.
                unscaled=(1./.18215*z).float().cpu()
        # Official demo decodes the newly generated frame outside autocast.
        return self.ae.decode(unscaled[:,:,-1].to(self.device)).cpu().unsqueeze(2)

    @torch.no_grad()
    def generate(self,window,text,frames,ddim_steps,resample_iter,corrector=None,cfg=9.):
        output=window.clone()
        for i in range(frames-1):
            print(f'new frame {i+1}/{frames-1}',flush=True)
            frame=self.new_frame(window,text,ddim_steps,resample_iter,corrector,i+1,cfg)
            output=torch.cat([output,frame],dim=2)
            window=output[:,:,i+1:]
            assert window.shape[2]==15
        return output[:,:,14:]

def video_uint8(video):
    # Same unnormalization and truncation as official tensor2vid, without mutation.
    return (video.clone().mul(.5).add(.5).clamp(0,1)[0].permute(1,2,3,0).numpy()*255).astype('uint8')
