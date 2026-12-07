"""Normalized temporal Jacobian sketch v1; an implicit-density proxy, not a density estimator guarantee."""
import math
import time
import torch
import torch.nn.functional as F


def rms(x):
    return x.float().square().mean().sqrt()


def preprocess(decoded):
    """Differentiable full-frame preprocessing. Input B,C,F,H,W in [-1,1]."""
    assert decoded.ndim == 5 and decoded.shape[0] == 1 and decoded.shape[1] == 3
    ids=torch.linspace(0,decoded.shape[2]-1,16,device=decoded.device).round().long()
    x=decoded.index_select(2,ids).float().add(1).div(2).clamp(0,1)
    x=F.interpolate(x[0].permute(1,0,2,3),size=(256,256),mode='bilinear',align_corners=False,antialias=True)
    mean=x.new_tensor([.485,.456,.406])[None,:,None,None]
    std=x.new_tensor([.229,.224,.225])[None,:,None,None]
    return ((x-mean)/std).permute(1,0,2,3)[None].contiguous()


def representation(tokens,temporal=True):
    assert tokens.ndim==4 and tokens.shape[0]==1 # B,T',N,D
    pooled=tokens.mean(2)
    return (pooled/math.sqrt(pooled.shape[1])).flatten() if temporal else pooled.mean(1).flatten()


def probes(shape,seed,count,device,dtype=torch.float32):
    # CPU generation makes the saved directions identical across physical GPUs.
    rng=torch.Generator(device='cpu').manual_seed(seed)
    result=[]
    for _ in range(count):
        v=torch.randn(shape,generator=rng,dtype=dtype)
        result.append((v/v.norm()).to(device))
    return result


def sketch(feature,x,directions,delta):
    return torch.stack([(feature(x+delta*v)-feature(x-delta*v))/(2*delta) for v in directions],1)


def gram_energy(q,epsilon=1e-6,diagnostics=False):
    if not torch.isfinite(q).all():raise FloatingPointError('Nonfinite sketch')
    q=q.double();k=q.shape[1];g=q.T@q
    a=g+epsilon*torch.eye(k,device=q.device,dtype=q.dtype)
    chol,info=torch.linalg.cholesky_ex(a)
    if int(info)!=0:raise FloatingPointError('Cholesky failed; epsilon is never adapted')
    logdet=2*chol.diag().log().sum();energy=-logdet/(2*k)
    if not torch.isfinite(energy):raise FloatingPointError('Nonfinite log determinant')
    if not diagnostics:return energy
    eig=torch.linalg.eigvalsh(g);s=torch.trace(g)/k
    # Tiny negative eigensolver roundoff is recorded, never used to modify E.
    result=dict(energy=float(energy),logdet=float(logdet),gram=g.detach().cpu().tolist(),
        eigenvalues=eig.detach().cpu().tolist(),trace=float(torch.trace(g)),s=float(s),epsilon=epsilon,
        eigenvalue_over_epsilon=(eig/epsilon).detach().cpu().tolist(),
        regularized_condition=float((eig[-1]+epsilon)/(eig[0]+epsilon)),
        unregularized_condition=float(eig[-1]/eig[0]) if eig[0]>0 else None,
        s_zero=bool(s==0),finite=True,cholesky_passed=True)
    if s>0:
        normalized=g/s;nc=torch.linalg.cholesky(normalized+(epsilon/s)*torch.eye(k,device=q.device,dtype=q.dtype))
        scale=k*s.log();shape=2*nc.diag().log().sum()
        result.update(normalized_eigenvalues=(eig/s).detach().cpu().tolist(),
            eigenvalue_fractions=(eig/(s*k)).detach().cpu().tolist(),
            logdet_scale_term=float(scale),logdet_normalized_term=float(shape),
            normalized_regularizer=float(epsilon/s),decomposition_error=float((scale+shape-logdet).abs()),
            decomposition_note='Normalized term also depends on epsilon/s; not a pure scale-independent shape effect.')
    else:
        result.update(normalized_eigenvalues=None,eigenvalue_fractions=None,logdet_scale_term=None,
            logdet_normalized_term=None,normalized_regularizer=None,decomposition_error=None,
            decomposition_note='s=0: normalized Gram undefined; logdet=K*log(epsilon), energy remains defined.')
    return energy,result,chol


def sequential_gradient(feature,x,directions,delta,epsilon=1e-6):
    """Exact first derivative of the defined finite-difference surrogate, via branch recomputation."""
    start=time.perf_counter()
    with torch.no_grad():q=sketch(feature,x,directions,delta)
    energy,record,chol=gram_energy(q,epsilon,True)
    with torch.no_grad():
        weights=-torch.cholesky_solve(q.double().T,chol).T/q.shape[1]
    forward_seconds=time.perf_counter()-start;back_start=time.perf_counter()
    grad=torch.zeros_like(x);max_recompute_error=0.
    for i,v in enumerate(directions):
        features=[]
        for sign in [1,-1]:
            with torch.enable_grad():
                branch=(x.detach()+sign*delta*v).requires_grad_(True)
                y=feature(branch)
                features.append(y.detach())
                upstream=(sign*weights[:,i]/(2*delta)).to(y.dtype)
                part,=torch.autograd.grad(y,branch,grad_outputs=upstream)
            grad.add_(part)
            del branch,y,part
        recomputed=(features[0]-features[1])/(2*delta)
        max_recompute_error=max(max_recompute_error,float((recomputed-q[:,i]).abs().max()))
    if not torch.isfinite(grad).all():raise FloatingPointError('Nonfinite energy gradient')
    record.update(scoring_seconds=forward_seconds,backward_recompute_seconds=time.perf_counter()-back_start,
        max_recomputed_q_abs_error=max_recompute_error,input_gradient_rms=float(rms(grad)),
        input_gradient_norm=float(grad.double().norm()))
    return grad,record


class STScorer:
    def __init__(self,encoder,seed=20261203,temporal=True):
        self.encoder=encoder;self.seed=seed;self.temporal=temporal;self.directions=None
    def feature(self,x):
        return representation(self.encoder(x),self.temporal)
    def setup(self,x):
        assert tuple(x.shape)==(1,3,16,256,256) and x.dtype==torch.float32
        if self.directions is None:self.directions=probes(x.shape,self.seed,8,x.device)
        self.delta=.01*math.sqrt(x.numel())
    def score(self,x):
        self.setup(x);start=time.perf_counter()
        with torch.no_grad():
            q=sketch(self.feature,x,self.directions,self.delta)
            _,r,_=gram_energy(q,diagnostics=True)
        r.update(seconds=time.perf_counter()-start,probe_seed=self.seed,k=8,delta=self.delta,perturbation_rms=.01,
            representation='spatial_mean_temporal_concat_div_sqrt_T' if self.temporal else 'global_mean')
        return r
    def gradient(self,x):
        self.setup(x)
        g,r=sequential_gradient(self.feature,x,self.directions,self.delta)
        r.update(probe_seed=self.seed,k=8,delta=self.delta,perturbation_rms=.01)
        return g,r
