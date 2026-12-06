"""Simultaneous confidence upper bound in the structured switching experiment."""
from itertools import product
from pathlib import Path
import numpy as np
from multidate import MEAN,SD,PHI,QUALITY,probabilities

def bound(slopes,low,high,true,h):
    b=np.zeros_like(slopes[:,:,0]); cert=np.zeros(len(b)); actual=cert.copy()
    for _ in range(h):
        # For a fixed deployed rule its expected continuation is model-invariant.
        multiplier=SD*(b[:,::-1]-b)
        def linear(s):
            return MEAN[:,None,None]-2*PHI*multiplier[:,:,None,None]*s[:,:,:,None]*np.array([-1,1])
        def best(l):return np.clip(l/(2*PHI*SD**2),-1,1)
        def utility(l,w):return (l*w-PHI*SD**2*w*w).mean(-1)
        fit=linear(slopes);w=best(fit);idx=utility(fit,w).argmax(2)
        choose=np.eye(2)[idx]
        def gap(s):
            l=linear(s)
            return (utility(l,best(l)).max(2)-(utility(l,w)*choose).sum(2)).max(1)
        actual=np.maximum(actual,gap(true))
        for corner in product((0,1),repeat=2):
            cert=np.maximum(cert,gap(np.where(corner,high,low)))
        b=.8*b+.2*b[:,::-1]+MEAN*(w.mean(-1)*choose).sum(2)
    return actual*10000,cert*10000

def run():
    import json
    from multidate import OUT
    truth=probabilities(QUALITY)[None];coef=.16*(2*QUALITY-1)
    rng=np.random.default_rng(251140);n=512;row=np.arange(n);z=rng.integers(2,size=n)
    sums=np.zeros((n,2,2));count=sums.copy();output={}
    for t in range(1,4097):
        j=rng.integers(2,size=n)
        prob=truth[0,z,j].reshape(n,8)
        s,e,k=np.unravel_index((rng.random(n)[:,None]>prob.cumsum(-1)).sum(-1),(2,2,2))
        count[row,z,j]+=1;sums[row,z,j]+=(k!=z)*(2*s-1)*(2*e-1)
        z=k
        if t in (256,1024,4096):
            raw=sums/np.maximum(count,1)
            rad=np.sqrt(2*np.log(8*count.clip(1)*(count.clip(1)+1)/.05)/count.clip(1))
            lo=np.clip(raw-rad,-.2,.2);hi=np.clip(raw+rad,-.2,.2)
            est=np.clip(sums/(count+8),-.195,.195)
            obs,upper=bound(est,lo,hi,coef[None],12)
            with np.load(OUT/'dynamic_paths.npz') as f:
                np.testing.assert_allclose(obs,f[f'heterogeneous_{t}_12'][0],atol=1e-10)
            output[t]=dict(mean_actual=obs.mean(),mean_upper=upper.mean(),below_one_bp=(upper<=1).mean(),covered=(upper+1e-10>=obs).mean())
    (OUT/'certificates.json').write_text(json.dumps(output,indent=2))
    print(output)
if __name__=='__main__':run()
