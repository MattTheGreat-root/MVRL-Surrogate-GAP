"""An exogenous two-state market with repeated sensor and allocation choices."""
from pathlib import Path
import json
import numpy as np

PHI=3.
MEAN=np.array([.016,.001])
SD=.045
QUALITY=np.array([[.93,.60],[.60,.93]])
OUT=Path(__file__).resolve().parent

def probabilities(quality):
    # State persists with probability .8. A fair latent sign flips the sign
    # of correlation between current innovation and the switch indicator.
    table=np.zeros((2,2,2,2,2))
    for z,j,s,e,k in np.ndindex(table.shape):
        # e is the sign of the return innovation; k is the next state.
        for latent in (-1,1):
            switch=.2+.16*latent*(2*e-1)
            reading=quality[z,j] if (2*s-1)==latent else 1-quality[z,j]
            table[z,j,s,e,k]+=.25*reading*(switch if k!=z else 1-switch)
    np.testing.assert_allclose(table.sum(axis=(2,3,4)),1)
    return table

def coefficients(table, continuation):
    mass=table.sum(axis=(-2,-1))
    cond=table/mass[...,None,None]
    ret=(MEAN[:,None]+SD*np.array([-1,1]))[None,:,None,None,:,None]
    mean=(cond*ret).sum(axis=(-2,-1))
    variance=(cond*(ret-mean[...,None,None])**2).sum(axis=(-2,-1))
    future=continuation[:,None,None,None,None,:]
    tail=(cond*future).sum(axis=(-2,-1))
    cov=(cond*(ret-mean[...,None,None])*future).sum(axis=(-2,-1))
    return mass,mean,variance,tail,mean-2*PHI*cov

def rec(fit,truth,h,method):
    n=len(fit); a=np.zeros((n,2)); b=a.copy(); worst=np.zeros(n)
    for k in range(h):
        mass,m,v,tail,linear=coefficients(fit,a)
        w=np.clip(linear/(2*PHI*v),-1,1)
        score=(mass*(linear*w-PHI*v*w*w)).sum(-1)
        index=score.argmax(-1)
        mix=np.eye(2)[index]
        if method=='random':mix=np.full_like(mix,.5)
        if method=='fixed':mix[:]=[1,0]
        a=(mix*(mass*(m*w+tail)).sum(-1)).sum(-1)
        mass,m,v,tail,linear=coefficients(truth,b)
        best=np.clip(linear/(2*PHI*v),-1,1)
        optimal=(mass*(linear*best-PHI*v*best**2)).sum(-1).max(-1)
        actual=(mix*(mass*(linear*w-PHI*v*w*w)).sum(-1)).sum(-1)
        worst=np.maximum(worst,(optimal-actual).max(-1))
        b=(mix*(mass*(m*w+tail)).sum(-1)).sum(-1)
    return worst*10000

def run(quality,n,seed):
    rng=np.random.default_rng(seed)
    truth=probabilities(quality)[None]
    counts=np.zeros((n,2,2,2,2,2))
    z=rng.integers(2,size=n)
    rows=np.arange(n);out={}
    for t in range(1,4097):
        j=rng.integers(2,size=n)
        p=truth[0,z,j].reshape(n,8)
        outcome=(rng.random(n)[:,None]>p.cumsum(-1)).sum(-1)
        s,e,k=np.unravel_index(outcome,(2,2,2))
        counts[rows,z,j,s,e,k]+=1
        z=k
        if t in (256,1024,4096):
            # Learn dependence only. Both sign marginals are known fair,
            # and each state has a common known switch probability .2.
            # Estimate E[sign(signal)*sign(return)*switch] row-wise.
            nz=counts.sum(axis=(-3,-2,-1))
            switchcounts=counts[:,np.arange(2),:,:,:,1-np.arange(2)].transpose(1,0,2,3,4)
            slope=(switchcounts*np.array([[1,-1],[-1,1]])).sum(axis=(-2,-1))/(nz+8)
            slope=np.clip(slope,-.195,.195)
            fit=np.empty_like(counts)
            for state,j,s,e,k in np.ndindex(2,2,2,2,2):
                sw=.2+slope[:,state,j]*(2*s-1)*(2*e-1)
                fit[:,state,j,s,e,k]=.25*(sw if k!=state else 1-sw)
            for h in (1,3,12,24):
                oracle=rec(truth,truth,h,'learned')
                assert abs(oracle).max()<1e-9
                out[f'{t}_{h}']=np.array([rec(fit,truth,h,method) for method in ('learned','random','fixed')])
    return out
if __name__=='__main__':
    paths={}
    for case,q,seed in [('heterogeneous',QUALITY,251140),('equal',np.full((2,2),.8),251141),('null',np.full((2,2),.5),251142)]:
        for key,data in run(q,512,seed).items():paths[case+'_'+key]=data
    np.savez_compressed(OUT/'dynamic_paths.npz',**paths)
    summary={}
    for key,data in paths.items():
        delta=data[1]-data[0]
        summary[key]=[data.mean(1).tolist(),float(delta.mean()),float(1.96*delta.std(ddof=1)/np.sqrt(len(delta)))]
    (OUT/'dynamic_results.json').write_text(json.dumps(summary,indent=2))
    for k,v in summary.items():
        if k.endswith('_12'):print(k,np.round(v[0],4),round(v[2],4))
