"""Keep official DDIM and resampling equations; replace clean prediction on final pass only."""
import contextlib
import torch

def guidance_steps(ddim_steps):
    if ddim_steps<10 or 1000%ddim_steps:raise ValueError('DDIM steps must divide1000 and be >=10')
    return [int(ddim_steps*p/10) for p in [5,6,7,8,9]]

@contextlib.contextmanager
def clean_guidance_hook(diffusion,corrector,ddim_steps,resample_iter):
    """Official outer loop calls DDIM resample_iter+1 times per timestep.

    Hook p_mean_variance only on the final call, so the native DDIM method
    re-derives epsilon and uses its unchanged noise draw and update equation.
    """
    if corrector is None or getattr(corrector,'strength',1)==0:
        yield {'calls':0,'applied':[]};return
    native=diffusion.p_mean_variance;steps=set(guidance_steps(ddim_steps))
    state={'calls':0,'applied':[]}
    def wrapped(xt,t,*args,**kwargs):
        mu,var,log_var,clean=native(xt,t,*args,**kwargs)
        call=state['calls'];state['calls']+=1
        step,inner=divmod(call,resample_iter+1)
        if step in steps and inner==resample_iter:
            expected=1+(ddim_steps-1-step)*(1000//ddim_steps)
            assert int(t[0])==min(expected,999),(step,int(t[0]),expected)
            corrected=corrector(clean,step,t[0])
            assert corrected.shape==clean.shape and torch.isfinite(corrected).all()
            mu,_,_=diffusion.q_posterior_mean_variance(corrected,xt,t)
            clean=corrected;state['applied'].append(step)
        return mu,var,log_var,clean
    diffusion.p_mean_variance=wrapped
    try:
        yield state
        assert state['calls']==ddim_steps*(resample_iter+1)
        assert state['applied']==sorted(steps)
    finally:diffusion.p_mean_variance=native
