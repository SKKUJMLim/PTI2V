"""Strict frozen EMA ViT-L loader matching the existing VideoREPA experiment."""
import subprocess
import sys
from pathlib import Path
import torch

REVISION='204698b45b3712590f06245fbfba32d3be539812'

class WorldEncoder(torch.nn.Module):
    def __init__(self,source,checkpoint,device):
        super().__init__()
        source=Path(source).resolve()
        actual=subprocess.check_output(['git','rev-parse','HEAD'],cwd=source,text=True).strip()
        if actual!=REVISION:raise ValueError('Unexpected V-JEPA2 source revision')
        if 'src' in sys.modules and Path(sys.modules['src'].__file__).parent!=source/'src':
            raise RuntimeError('Conflicting src package; use a fresh process')
        sys.path.insert(0,str(source))
        from src.models.vision_transformer import vit_large
        self.encoder=vit_large(img_size=(256,256),num_frames=64,tubelet_size=2,
            use_sdpa=True,use_SiLU=False,wide_SiLU=True,uniform_power=False,
            use_rope=True,use_activation_checkpointing=True)
        state=torch.load(checkpoint,map_location='cpu',mmap=True,weights_only=False)
        weights={k.removeprefix('module.').removeprefix('backbone.'):v
                 for k,v in state['target_encoder'].items()}
        weights.pop('pos_embed',None)
        self.encoder.load_state_dict(weights,strict=True)
        self.eval().requires_grad_(False).to(device=device,dtype=torch.float32)

    def forward(self,x):
        if tuple(x.shape)!=(1,3,16,256,256):raise ValueError('Expected16 normalized256px frames')
        h=self.encoder(x)
        if h.shape[1:]!=(8*256,1024):raise ValueError(f'Unexpected tokens:{h.shape}')
        return h.reshape(1,8,256,1024)
