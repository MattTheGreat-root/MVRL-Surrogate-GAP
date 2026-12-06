"""Two-step finite-action RL benchmark with exact policy evaluation."""
import argparse
import json
from pathlib import Path
import numpy as np
from hedge_feedback import local_reward_curve

ROOT=Path(__file__).resolve().parent
A=np.linspace(-1,1,7)
PHI=4.
MU=np.array([.003,-.003])
SIGMA=np.array([.04,.05])
BETA=np.array([.024,.030])
QUALITY={'informative':np.array([[.93,.58],[.60,.90]]),'common':np.full((2,2),.80),'null':np.full((2,2),.5)}
SIZES=(256,1024,4096)


def expected(q):
    signs=np.array([-1.,1.])
    slope=MU[:,None,None]-2*PHI*(SIGMA*BETA)[:,None,None]*(2*q[:,:,None]-1)*signs
    return 10000*(slope[...,None]*A-PHI*SIGMA[:,None,None,None]**2*A**2)


def evaluate(head,tail,utility):
    n=len(head)
    selected=head.argmax(-1)
    act=tail.argmax(-1)
    actual=np.take_along_axis(np.broadcast_to(utility,(n,*utility.shape)),act[...,None],axis=-1)[...,0].mean(-1)
    optimal=utility.max(-1).mean(-1).max(-1)
    loss=(optimal-np.take_along_axis(actual,selected[...,None],axis=-1)[...,0]).mean(-1)
    assert loss.min()>-1e-8
    return loss


def primitives(rng,n,q,correct=False):
    z=rng.integers(2,size=n)
    h=rng.choice([-1.,1.],size=n)
    # Coupled potential readings used solely by the simulator.
    readings=(rng.random((n,2))<q[z])==(h[:,None]>0)
    e=rng.choice([-1.,1.],size=n)
    x=MU[z]+SIGMA[z]*e
    y=h*BETA[z]*e+.025*rng.choice([-1.,1.],size=n)
    # Public simulator reward with fixed known centering, zero expected tail.
    reward=local_reward_curve(x,y,MU[z],PHI,A,center_return_news=correct)
    return z,readings.astype(int),reward


def online(q,seed,n,double,augment,correct=False):
    rng=np.random.default_rng(seed);ix=np.arange(n)
    head=np.zeros((2,n,2,2)); tail=np.zeros((2,n,2,2,2,len(A)))
    hc=head.copy();tc=tail.copy();store={}
    for t in range(1,max(SIZES)+1):
        z,signals,reward=primitives(rng,n,q,correct)
        h=head[:,ix,z].sum(0);j=np.where(rng.random(n)<.25,rng.integers(2,size=n),h.argmax(-1))
        s=signals[ix,j];v=tail[:,ix,z,j,s].sum(0)
        a=np.where(rng.random(n)<.25,rng.integers(len(A),size=n),v.argmax(-1))
        bh=rng.integers(2,size=n)*double;bt=rng.integers(2,size=n)*double
        best=tail[bh,ix,z,j,s].argmax(-1)
        target=tail[double-bh,ix,z,j,s,best]
        key=(bh,ix,z,j)
        hc[key]+=1;head[key]+=(target-head[key])/hc[key]**.65
        key=(bt,ix,z,j,s) if augment else (bt,ix,z,j,s,a)
        target=reward if augment else reward[ix,a]
        tc[key]+=1;tail[key]+=(target-tail[key])/tc[key]**.65
        if t in SIZES:store[t]=evaluate(head.sum(0),tail.sum(0),expected(q))
    return store


def conservative(values,counts,alpha):
    # Per-state minimizer of squared fitted error plus the CQL(H) penalty.
    # A small quadratic ridge anchors unobserved actions at zero.
    total=counts.sum(-1,keepdims=True)
    weights=counts/np.maximum(1,total)
    ridge=.01
    value=values.copy()
    for _ in range(600):
        exp=np.exp(value-value.max(-1,keepdims=True))
        grad=weights*(value-values)+ridge*value+alpha*(exp/exp.sum(-1,keepdims=True)-weights)
        value-=grad/(1+alpha+ridge)
        if np.max(abs(grad))<1e-6:break
    return value


def offline(q,seed,n,coverage,correct=False):
    rng=np.random.default_rng(seed);ix=np.arange(n)
    counts=np.zeros((n,2,2,2,len(A))); sums=counts.copy(); curves=counts.copy()
    store={}
    for t in range(1,max(SIZES)+1):
        z,signals,reward=primitives(rng,n,q,correct)
        j=(rng.random(n)<{'balanced':.5,'skewed':.1,'missing':0}[coverage]).astype(int)
        s=signals[ix,j];a=rng.integers(len(A),size=n)
        if coverage!='balanced':a=np.where(rng.random(n)<.8,3,a)
        key=(ix,z,j,s);counts[(*key,a)]+=1;sums[(*key,a)]+=reward[ix,a];curves[key]+=reward
        if t not in SIZES:continue
        visits=counts.sum(-1,keepdims=True); jvis=visits.sum(-2)[...,0]
        prob=visits[...,0]/np.maximum(1,jvis[...,None])
        for method in ('FQI','CQL'):
            for aug in (False,True):
                weights=np.broadcast_to(visits,counts.shape) if aug else counts
                means=(curves if aug else sums)/np.maximum(1,weights)
                # Normalize objective to units of 100 bp in both algorithms.
                tail=conservative(means/100,weights,.05)*100 if method=='CQL' else means
                head=(prob*tail.max(-1)).sum(-1)
                if method=='CQL':head=conservative(head/100,jvis,.05)*100
                store[method,aug,t]=evaluate(head,tail,expected(q))
        # Model-based comparison with known return mean, variance and unbiased cross moment.
        # Curvature is fixed. Antisymmetric reward slopes recover sample E[X-2phi(X-mu)Y].
        est=curves/np.maximum(visits,1)
        linear=(est[...,-1]-est[...,0])/2
        # Equal reading probabilities and opposite conditional hedge slopes are known here.
        contrast=(linear[...,1]-linear[...,0])/2
        linear=10000*MU[None,:,None,None]+contrast[...,None]*np.array([-1,1])
        tail=linear[...,None]*A-10000*PHI*SIGMA[None,:,None,None,None]**2*A**2
        head=tail.max(-1).mean(-1)
        store['structured',True,t]=evaluate(head,tail,expected(q))
    return store


def run(split,n,seed,correct=False):
    paths={}
    for i,(case,q) in enumerate(QUALITY.items()):
        for method,double in [('Q',False),('DoubleQ',True)]:
            for aug in (False,True):
                for t,v in online(q,seed+i,n,double,aug,correct).items():
                    paths[f'{case}.online.{method}.{int(aug)}.{t}']=v
        for cov in ('balanced','skewed','missing'):
            for (method,aug,t),v in offline(q,seed+i+100,n,cov,correct).items():
                paths[f'{case}.{cov}.{method}.{int(aug)}.{t}']=v
    np.savez_compressed(ROOT/f'{split}.npz',**paths)
    for k,v in paths.items():
        if k.startswith('informative.') and '.0.1024' in k:
            add=paths[k.replace('.0.1024','.1.1024')]
            print(k,round(v.mean(),2),round(add.mean(),2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('split',choices=['development','confirmation'])
    split=parser.parse_args().split
    run(split,64 if split=='development' else 256,1849 if split=='development' else 650119)
