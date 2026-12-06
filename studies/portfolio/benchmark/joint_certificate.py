"""Enumerate joint deviations for feasible scalar policies and check the span bound."""
import json
from pathlib import Path
import numpy as np

def moments():
    mu=np.array([.016,.001])
    quality=np.array([[.93,.60],[.60,.93]])
    # Exact law indexed by z,j,s, innovation e, successor k.
    joint=np.zeros((2,2,2,2,2))
    for (z,j,s,e,k),_ in np.ndenumerate(joint):
        for h in (-1,1):
            flip=.2+.16*h*(2*e-1)
            reading=quality[z,j] if 2*s-1==h else 1-quality[z,j]
            joint[z,j,s,e,k]+=.25*reading*(flip if k!=z else 1-flip)
    mass=joint.sum(axis=(-2,-1))
    conditional=joint/mass[:,:,:,None,None]
    ret=mu[:,None,None,None,None]+.045*np.array([-1,1])[None,None,None,:,None]
    mean=(conditional*ret).sum(axis=(-2,-1))
    var=(conditional*(ret-mean[:,:,:,None,None])**2).sum(axis=(-2,-1))
    cov_with_indicators=(conditional*(ret-mean[:,:,:,None,None])).sum(axis=-2)
    kernel=joint.sum(axis=(2,3))
    np.testing.assert_allclose(kernel[:,0],kernel[:,1])
    return mass,mean,var,cov_with_indicators,kernel[:,0]

def audit(weights,mix,critic,law):
    p,mu,var,cov,P=law
    phi=3
    b=np.zeros(2)
    span=np.ptp(critic[-1])
    observed=[]; certificates=[]
    def evaluate(continuation,w):
        slope=mu-2*phi*(cov@continuation)
        best=np.clip(slope/(2*phi*var),-1,1)
        value=lambda a: a*slope-phi*a*a*var
        return (value(best)*p).sum(-1),value(best)-value(w),value(w)
    for t in reversed(range(len(weights))):
        w,q=weights[t],mix[t]
        v,_,score=evaluate(b,w)
        observed.append(v.max(-1)-(q*(p*score).sum(-1)).sum(-1))
        vc,loss,_=evaluate(critic[t+1],w)
        eps=phi*span*(p*np.sqrt(var)).sum(-1)
        rank=vc[:,None,:]-vc[:,:,None]+(1-np.eye(2))*(eps[:,None,:]+eps[:,:,None])
        allocation=(p*(np.sqrt(np.maximum(loss,0))+.5*np.sqrt(phi)*span)**2).sum(-1)
        certificates.append((q*(rank.max(-1)+allocation)).sum(-1))
        income=(q*(p*mu*w).sum(-1)).sum(-1)
        b=income+P@b
        residual=critic[t]-income-P@critic[t+1]
        span=np.ptp(residual)+.5*np.abs(P[0]-P[1]).sum()*span
    return np.array(observed),np.array(certificates)

def main():
    rng=np.random.default_rng(6219)
    law=moments()
    offset_error=0.
    total=0
    margin=np.inf
    for _ in range(128):
        w=rng.uniform(-1,1,(12,2,2,2))
        q=rng.uniform(0,1,(12,2))
        q=np.stack([q,1-q],-1)
        critic=rng.normal(0,.03,(13,2))
        g,b=audit(w,q,critic,law)
        _,shift=audit(w,q,critic+rng.normal(0,2,(13,1)),law)
        np.testing.assert_allclose(shift,b,atol=1e-12)
        assert (g>=-1e-12).all() and (b>=g-1e-12).all()
        offset_error=max(offset_error,np.abs(b-shift).max())
        margin=min(margin,(b-g).min())
        total+=g.size
    out=dict(cells=total,min_slack=float(margin),max_offset_discrepancy=float(offset_error))
    (Path(__file__).parent/"joint_checks.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out)
if __name__=="__main__":
    main()
