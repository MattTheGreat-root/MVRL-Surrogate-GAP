"""Delayed labels and label-free conditional payoff estimation."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'discovery_nov07'))
from information import P,AC,MAG

NAMES=['label_shared','label_context','payoff_random','payoff_value','payoff_stakes','no_query']
def fit(stats):
    count,x,y,xx,xy=stats
    den=np.maximum(1,count)
    mu=x/den
    return mu-12*(xy/den-mu*y/den),np.maximum(.0001,xx/den-mu**2)

def best(l,v):return np.clip(l/(12*v),0,1)
def obj(a,l,v):return a*l-6*v*a*a

def run(case,delay,coverage,n,seed):
    rng=np.random.default_rng(seed); mask_rng=np.random.default_rng(seed+91000)
    row=np.arange(n)[:,None];order=rng.random((n,5)).argsort(1)
    total=np.zeros((5,n,5));total[0]=4;total[3]=4*.04**2
    labeled=np.repeat(total,2,axis=2)
    cells=np.zeros((4,5,n,10));win=np.zeros((2,n,5));trials=win.copy()
    logfact=np.r_[0.,np.cumsum(np.log(np.arange(1,485)))]
    queue=[];result=np.zeros((6,3,n))
    for t in range(120):
        ctx=rng.integers(5,size=(n,20));state=rng.random(ctx.shape)<P[ctx]
        q=AC[order[row,ctx]] if case=='pure_hedge' else .82
        sig=np.where(rng.random(ctx.shape)<q,state,~state)
        sd=np.array([.028,.034,.04,.046,.052])[ctx];beta=.035*MAG[ctx]
        shock=rng.choice([-1.,1.],ctx.shape); x=.006+sd*shock
        y=np.where(state,beta,-beta)*shock+.025*rng.choice([-1.,1.],ctx.shape)
        true_l=.006-12*np.where(state,1,-1)*sd*beta;true_v=sd**2
        score_rng=rng.random(ctx.shape); explore=rng.random(n)<.10
        keep=mask_rng.random(ctx.shape)<coverage
        features=(np.ones_like(x),x,y,x*x,x*y)
        edits=[]
        for j in range(6):
            if j<2:
                def lb(h,k):return logfact[h]+logfact[k-h]-logfact[k+1]
                h=win[j].astype(int);k=trials[j].astype(int)
                common=(1+h.sum(1,keepdims=True))/(2+k.sum(1,keepdims=True))
                odds=lb(h,k).sum(1,keepdims=True)-lb(h.sum(1,keepdims=True),k.sum(1,keepdims=True))
                mix=1/(1+np.exp(-np.clip(odds,-600,600)))
                local=(mix*(1+h)/(2+k)+(1-mix)*common)[row,ctx]
                lp,vp=fit(labeled[:,row,2*ctx+1]);lm,vm=fit(labeled[:,row,2*ctx])
                counts=labeled[0,row,2*ctx+1]-4
                prior=(1+counts)/(2+counts+labeled[0,row,2*ctx]-4)
                def chooser(accuracy):
                    yes=prior*accuracy+(1-prior)*(1-accuracy)
                    hi=prior*accuracy/yes;lo=prior*(1-accuracy)/(1-yes)
                    def act(p):
                        l=p*lp+(1-p)*lm;v=p*vp+(1-p)*vm
                        a=best(l,v);return a,obj(a,l,v)
                    u,base=act(prior);up,high=act(hi);down,low=act(lo)
                    return u,up,down,yes*high+(1-yes)*low-base
                u,up,down,value=chooser(local)
                if j==0:value=chooser(common)[3]
            else:
                raw=total[:,row,ctx];prior_stats=12*raw/raw[0]
                a=cells[j-2,:,row,2*ctx].transpose(2,0,1)
                b=cells[j-2,:,row,2*ctx+1].transpose(2,0,1)
                freq=(1+b[0])/(2+a[0]+b[0])
                lp,vp=fit(b+prior_stats);lm,vm=fit(a+prior_stats)
                u=best(*fit(raw));up=best(lp,vp);down=best(lm,vm)
                value=freq*(obj(up,lp,vp)-obj(u,lp,vp))+(1-freq)*(obj(down,lm,vm)-obj(u,lm,vm))
                if j==2:value=score_rng
                elif j==3:value=np.where(explore[:,None],score_rng,value)
                else:value=MAG[ctx]**2
            ids=np.argpartition(value+1e-12*score_rng,-4,axis=1)[:,-4:]
            deployed=u.copy();deployed[row,ids]=np.where(sig,up,down)[row,ids]
            if j==5:deployed=u.copy()
            loss=obj(best(true_l,true_v),true_l,true_v)-obj(deployed,true_l,true_v)
            assert loss.min()>-1e-12
            result[j,t//40]+=loss.mean(1)*10000/40
            if j<2:edits.append(ids)
            elif j!=5:
                for arr,vals in zip(cells[j-2],features):
                    np.add.at(arr,(row,(2*ctx+sig)[row,ids]),vals[row,ids])
        for arr,vals in zip(total,features):np.add.at(arr,(row,ctx),vals)
        queue.append((ctx,state,sig,features,keep,edits))
        if len(queue)>delay:
            c,z,s,f,mask,indices=queue.pop(0)
            for arr,vals in zip(labeled,f):np.add.at(arr,(row,2*c+z),vals*mask)
            for j,ids in enumerate(indices):
                np.add.at(win[j],(row,c[row,ids]),((s==z)&mask)[row,ids])
                np.add.at(trials[j],(row,c[row,ids]),mask[row,ids])
    return result
if __name__=='__main__':
    dest=Path(__file__).with_name('feedback.npz')
    np.savez_compressed(dest,**{f'{c}_{d}_{p}':run(c,d,p,1024,102981+i) for i,c in enumerate(('pure_hedge','common')) for d,p in [(0,1),(12,1),(12,.25),(12,0)]})
