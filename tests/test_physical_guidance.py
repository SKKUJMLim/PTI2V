import unittest
from types import SimpleNamespace
import torch
from pti2v_baseline.diffusion import GaussianDiffusion,beta_schedule,_i
from pti2v_physics.sampler import clean_guidance_hook,guidance_steps
from pti2v_physics.st_jepa_score import gram_energy,sketch,sequential_gradient,probes,representation

def diffusion():
    return GaussianDiffusion(beta_schedule('linear_sd',1000,.00085,.012),mean_type='eps',var_type='fixed_small')

class Tests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(2)

    def sample(self,corrector=None):
        d=diffusion();torch.manual_seed(42)
        noise=torch.randn(1,4,16,2,2);context=torch.randn(1,4,15,2,2)
        def model(x,t,**kwargs):return torch.tanh(x)*.1
        with clean_guidance_hook(d,corrector,10,4) as state:
            y=d.ddim_sample_loop_with_vid_resample(noise,model,cond_vid=context,
                add_vid_cond=True,use_ddpm_inversion=True,ddim_timesteps=10,resample_iter=4)
        return y,torch.get_rng_state(),state

    def test_native_identity_and_rng(self):
        a,rng,_=self.sample()
        calls=[]
        def identity(clean,step,t):calls.append((step,int(t)));return clean
        b,other,state=self.sample(identity)
        self.assertTrue(torch.equal(a,b));self.assertTrue(torch.equal(rng,other))
        self.assertEqual(state['calls'],50)
        self.assertEqual(calls,[(5,401),(6,301),(7,201),(8,101),(9,1)])

    def test_zero_hook_bypasses_everything(self):
        class Zero:
            strength=0
            def __call__(self,*args):raise AssertionError('Zero hook called')
        a,rng,_=self.sample();b,other,_=self.sample(Zero())
        self.assertTrue(torch.equal(a,b));self.assertTrue(torch.equal(rng,other))

    def test_changed_clean_uses_native_ddim_equation(self):
        d=diffusion();torch.manual_seed(10);x=torch.randn(1,4,16,2,2);t=torch.tensor([401])
        model=lambda z,ts:torch.tanh(z)*.1
        _,_,_,clean=d.p_mean_variance(x,t,model)
        corrected=clean.clone();corrected[:,:,-1]-=.01
        native=d.p_mean_variance
        d.p_mean_variance=lambda *a,**k:(None,None,None,corrected)
        y,pred=d.ddim_sample(x,t,model,ddim_timesteps=10,eta=0.)
        eps=(_i(d.sqrt_recip_alphas_cumprod,t,x)*x-corrected)/_i(d.sqrt_recipm1_alphas_cumprod,t,x)
        prev=_i(d.alphas_cumprod,t-100,x)
        expected=prev.sqrt()*corrected+(1-prev).sqrt()*eps
        self.assertTrue(torch.equal(y,expected));self.assertTrue(torch.equal(pred,corrected))
        self.assertTrue(torch.equal(pred[:,:,:-1],clean[:,:,:-1]))
        d.p_mean_variance=native

    def test_analytical_recomputation_and_directional_derivative(self):
        torch.manual_seed(5);x=torch.randn(3,4,dtype=torch.float64,requires_grad=True)
        matrix=torch.randn(20,12,dtype=torch.float64)
        feature=lambda z:torch.sin(matrix@z.flatten())
        directions=probes(x.shape,20261203,8,'cpu',torch.float64);delta=.01
        direct=gram_energy(sketch(feature,x,directions,delta));g,=torch.autograd.grad(direct,x)
        recomputed,_=sequential_gradient(feature,x.detach(),directions,delta)
        self.assertTrue(torch.allclose(g,recomputed,atol=1e-10,rtol=1e-8))
        direction=g/g.norm();h=1e-5
        numeric=(gram_energy(sketch(feature,x+h*direction,directions,delta))-gram_energy(sketch(feature,x-h*direction,directions,delta)))/(2*h)
        self.assertAlmostEqual(float(numeric),float(g.norm()),places=6)

    def test_temporal_normalization_and_spectrum_decomposition(self):
        torch.manual_seed(4);h=torch.randn(1,1,6,8,dtype=torch.float64)
        self.assertTrue(torch.allclose(representation(h).norm(),representation(h.repeat(1,8,1,1)).norm()))
        q=torch.randn(20,8,dtype=torch.float64)
        _,r,_=gram_energy(q,diagnostics=True)
        self.assertLess(r['decomposition_error'],1e-10)
        _,r,_=gram_energy(torch.zeros_like(q),diagnostics=True)
        self.assertTrue(r['s_zero'])
        self.assertEqual(guidance_steps(50),[25,30,35,40,45])

if __name__=='__main__':unittest.main()
