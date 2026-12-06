from pathlib import Path
import sys,json
import numpy as np
from hedge_feedback import realized_score_curve
from benchmark import ROOT,A
sys.path.insert(0,str(ROOT.parent/'synthesis_nov10'))
from releases import data,month

def market_rows(sector=None):
    records=data();out=[]
    for i,(t,first,_,cheap,x,y,event) in enumerate(records):
        past=[r for r in records[:i] if r[0]+2<=t]
        latest=[r for r in records[:i] if r[0]+1==t]
        if len(past)<24 or not latest:continue
        mean=np.mean([r[4].mean() if sector is None else r[4][sector] for r in past])
        tail=np.mean([r[5] for r in past])
        returns=x.mean() if sector is None else x[sector]
        reward=realized_score_curve(returns,y,mean,tail,6,A)
        out.append((t,int(cheap),np.array([int(first>=0),int(latest[-1][4].mean()>=0)]),reward))
    return out

def run(rows,online,aug,n=128,average=False,cutoff=None,uniform_eval=False):
    if cutoff is None:cutoff=month(2000,1)
    rng=np.random.default_rng(194226);ix=np.arange(n)
    h=np.zeros((n,2,2));v=np.zeros((n,2,2,2,len(A)));hc=h.copy();vc=v.copy()
    freq=np.zeros(v.shape[:-1]);pending=[];test=[];frozen=False
    smooth_h=h.copy();smooth_v=v.copy()
    for t,z,signals,reward in rows:
        for item in [i for i in pending if i[0]+2<=t]:
            _,old,j,s,a,r=item
            vk=(ix,old,j,s) if aug else (ix,old,j,s,a)
            hk=(ix,old,j);hc[hk]+=1
            target=v[ix,old,j,s].max(-1)
            h[hk]+=(target-h[hk])/hc[hk]**.65
            vc[vk]+=1
            v[vk]+=((r if aug else r[a])-v[vk])/(vc[vk]**(.65 if online else 1))
            freq[ix,old,j,s]+=1
        pending=[i for i in pending if i[0]+2>t]
        evaluation=t>=cutoff
        if evaluation and not online and not frozen:
            h=(freq*v.max(-1)).sum(-1)/np.maximum(1,freq.sum(-1))
            frozen=True
        if average:
            smooth_h=.97*smooth_h+.03*h;smooth_v=.97*smooth_v+.03*v
        policy_h,policy_v=(smooth_h,smooth_v) if average else (h,v)
        j=policy_h[ix,z].argmax(-1)
        action=policy_v[ix,z,j,signals[j]].argmax(-1)
        if evaluation:
            if uniform_eval:
                # Enumerate each single-query policy, then mix their expected scores.
                # The learner never receives both readings or a counterfactual query transition.
                scores=[reward[policy_v[ix,z,k,signals[k]].argmax(-1)].mean() for k in range(2)]
                test.append((t,np.mean(scores)))
            else:
                test.append((t,reward[action].mean()))
        if online or not evaluation:
            uj=rng.random(n);rj=rng.integers(2,size=n)
            ua=rng.random(n);ra=rng.integers(len(A),size=n)
            j=np.where(uj<(.25 if online else 1),rj,j)
            s=signals[j];a=np.where(ua<(.25 if online else 1),ra,policy_v[ix,z,j,s].argmax(-1))
            if online or t+2<=cutoff:pending.append((t,z,j,s,a,reward))
    return np.array(test)

if __name__=='__main__':
    rows=market_rows();output={}
    for name,online in [('Q',True),('FQI',False)]:
        raw=run(rows,online,False);aug=run(rows,online,True)
        np.testing.assert_array_equal(raw[:,0],aug[:,0]);d=aug[:,1]-raw[:,1]
        rng=np.random.default_rng(3444);n=len(d)
        ids=(rng.integers(n,size=(4000,(n+11)//12,1))+np.arange(12))%n
        ci=np.quantile(d[ids.reshape(4000,-1)[:,:n]].mean(1),[.025,.975])
        output[name]=[n,float(d.mean()),ci.tolist(),float(raw[:,1].mean()),float(aug[:,1].mean())]
    print(output)
    (ROOT/'historical_results.json').write_text(json.dumps(output,indent=2))
