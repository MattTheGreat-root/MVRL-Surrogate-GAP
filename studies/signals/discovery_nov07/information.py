"""Repeated batches with a fixed budget for optional state observations."""
from pathlib import Path
import numpy as np
# Prior chance of positive latent state, instrument accuracy and decision scale by context.
P=np.array([.5,.5,.75,.75,.9])
AC=np.array([.55,.85,.95,.7,.95])
MAG=np.array([.15,.45,.9,.7,1.])
NAMES=['uniform','uncertainty','learned_value','oracle_value']


def simulate(case,n,seed,epsilon=.10):
    rng=np.random.default_rng(seed)
    # Beta(1,1) calibrations from revealed post-decision labels on acquired signals.
    hits=np.ones((4,n,5)); total=2*hits.copy()
    gain=np.zeros((4,3,n)); ix=np.arange(n)[:,None]
    for t in range(120):
        ctx=rng.integers(5,size=(n,20)); prior=P[ctx]
        accs=np.full(5,.85) if case=='common_sensor' else AC
        if case=='reversal' and t>=60: accs=AC[::-1]
        scale=np.ones(5)[ctx] if case=='homogeneous' else MAG[ctx]
        if case=='homogeneous':
            prior=np.full_like(prior,.5);accs=np.full(5,.8)
        a=accs[ctx]
        positive=rng.random(ctx.shape)<prior
        obs=np.where(rng.random(ctx.shape)<a,positive,~positive)
        ranknoise=rng.random(ctx.shape)
        for j in range(4):
            est=(hits[j]/total[j])[ix,ctx]
            quality=a if j==3 else est
            base=np.maximum(prior,1-prior)
            improved=(np.maximum(prior*quality,(1-prior)*(1-quality))
                     +np.maximum(prior*(1-quality),(1-prior)*quality))
            value=scale*(improved-base)
            rank=[ranknoise,1-abs(2*prior-1),value,value][j]+ranknoise*1e-8
            if j==2:
                explore=rng.random(n)<epsilon
                rank=np.where(explore[:,None],ranknoise,rank)
            idx=np.argpartition(rank,-4,axis=1)[:,-4:]
            p=prior[ix,idx]; q=quality[ix,idx]; sensor=obs[ix,idx]
            action=p*np.where(sensor,q,1-q)>=(1-p)*np.where(sensor,1-q,q)
            # Integrate over sensor and label, conditional on chosen context and fitted decision rule.
            plus=p*q>=(1-p)*(1-q); minus=p*(1-q)>=(1-p)*q
            acc=a[ix,idx]
            correct=np.where(plus,p*acc,(1-p)*(1-acc))+np.where(minus,p*(1-acc),(1-p)*acc)
            reward=(scale[ix,idx]*(correct-base[ix,idx])).mean(axis=1)
            gain[j,t//40]+=reward/40
            assert action.shape==(n,4)
            np.add.at(hits[j],(ix,ctx[ix,idx]),(sensor==positive[ix,idx]).astype(float))
            np.add.at(total[j],(ix,ctx[ix,idx]),1)
    return gain


if __name__=='__main__':
    result={}
    for split,n,seed in [('development',96,1412),('confirmation',512,73430)]:
        for i,case in enumerate(('targeted','common_sensor','homogeneous','reversal')):
            result[split+'_'+case]=simulate(case,n,seed+i)
    np.savez_compressed(Path(__file__).with_name('information.npz'),**result)
