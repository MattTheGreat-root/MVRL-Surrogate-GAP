"""Fixed-log sensitivity to estimating m and violating type-invariant means."""
import numpy as np
from benchmark import ROOT,MU,PHI,A,SIGMA,BETA,QUALITY,evaluate

def trial(shift,n,seed,tmax):
    rng=np.random.default_rng(seed);q=QUALITY['informative'];row=np.arange(n)
    counts=np.zeros((n,2,2,2));cum=np.zeros_like(counts);centered=cum.copy()
    cell_x=np.zeros_like(counts)
    by_action=np.zeros((*counts.shape,7));action_counts=by_action.copy()
    sum_x=np.zeros((n,2));visits=sum_x.copy()
    # Conditional within-type covariance is H*sigma*beta. Independent tail noise adds zero expectation.
    # Use TWO payoff draws from the same hidden type (including at shift=0).
    for t in range(tmax):
        z=rng.integers(2,size=n);j=rng.integers(2,size=n);h=rng.choice([-1,1],size=n)
        sig=(rng.random(n)<q[z,j])==(h>0);s=sig.astype(int)
        e=rng.choice([-1,1],(2,n))
        x=MU[z]+shift*h+SIGMA[z]*e
        y=h*BETA[z]*e+.025*rng.choice([-1,1],(2,n))
        slope=x.mean(0)-PHI*(x[0]-x[1])*(y[0]-y[1])
        m=sum_x[row,z]/(visits[row,z]+8)
        a=rng.integers(7,size=n);key=(row,z,j,s)
        # Known within-type curvature is common to all methods in this ablation.
        cell_x[key]+=x.mean(0);cum[key]+=slope;centered[key]+=slope-x.mean(0)+m;counts[key]+=1
        by_action[(*key,a)]+=slope*A[a]-PHI*SIGMA[z]**2*A[a]**2
        action_counts[(*key,a)]+=1
        sum_x[row,z]+=x.mean(0);visits[row,z]+=1
    linear=MU[:,None,None]+(shift-2*PHI*SIGMA*BETA)[:,None,None]*(2*q[:,:,None]-1)*np.array([-1,1])
    truth=(linear[...,None]*A-PHI*SIGMA[:,None,None,None]**2*A**2)*10000
    avg=np.maximum(counts,1)
    raw=cum/avg;corrected=centered/avg
    # Compare observed reading-specific means with common mean using an independently held calibration block.
    # A pooled-mean correction receives zero weight if evidence of a reading-dependent mean is strong.
    sum_d=np.zeros_like(counts);cal_n=sum_d.copy()
    for _ in range(128):
        z=rng.integers(2,size=n);j=rng.integers(2,size=n);h=rng.choice([-1,1],size=n)
        s=((rng.random(n)<q[z,j])==(h>0)).astype(int)
        x=MU[z]+shift*h+SIGMA[z]*rng.choice([-1,1],size=n)
        sum_d[row,z,j,s]+=x;cal_n[row,z,j,s]+=1
    dm=np.diff(sum_d/np.maximum(cal_n,1),axis=-1)
    se=SIGMA[None,:,None,None]*np.sqrt((1/np.maximum(cal_n,1)).sum(-1,keepdims=True))
    # Shared decision to disable centering for the whole sensor family.
    reject=(abs(dm)>2.5*se).any(axis=(1,2,3))
    choices=[by_action/np.maximum(action_counts,1)]
    observed=cell_x/avg
    pooled=(sum_x/(visits+8))[:,:,None,None]
    deviation=observed-pooled
    noise=SIGMA[None,:,None,None]**2/(2*avg)
    retain=deviation**2/(deviation**2+noise)
    adaptive=raw-observed+pooled+retain*deviation
    for l in (raw,corrected,np.where(reject[:,None,None,None],raw,corrected),adaptive):
        choices.append(l[...,None]*A-PHI*SIGMA[None,:,None,None,None]**2*A**2)
    return np.array([evaluate(a.max(-1).mean(-1)*10000,a*10000,truth) for a in choices])
if __name__=='__main__':
    for filename, n, seed in [('sensitivity',512,778130),('shift_confirmation',1024,312559)]:
        np.savez_compressed(ROOT/(filename+'.npz'),**{str(m):trial(m,n,seed+i,1024) for i,m in enumerate((0,.012,.025,-.025))})
