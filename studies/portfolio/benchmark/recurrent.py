"""Direct recurrent portfolio policies with a fixed second-leg hedge score."""
import json
import numpy as np
from run import ROOT, DATES, read_file

def inputs():
    directory=ROOT/"industry_inputs"
    total=read_file("10_Industry_Portfolios","Average Value Weighted Returns -- Monthly",directory)
    ff=read_file("F-F_Research_Data_Factors",",Mkt-RF",directory)
    x=total-ff[:,3,None]
    features,returns,innov,tail,dates=[],[],[],[],[]
    for t in range(120,len(DATES)-2):
        past=x[t-119:t+1]
        feature=np.column_stack([np.ones(10),x[t-2:t+1][::-1].T/past.std(0,ddof=1)[:,None]])
        features.append(feature)
        returns.append(x[t+1])
        innov.append(x[t+1]-past.mean(0))
        tail.append(.5*(ff[t+2,0]-ff[t-119:t+1,0].mean()))
        dates.append(int(DATES[t].strftime("%Y%m")))
    return tuple(map(np.array,(features,returns,innov,tail,dates)))

def trajectory(theta,features):
    n=len(theta)
    industries=features.shape[1]
    pos=np.zeros((n,industries))
    jac=np.zeros((*pos.shape,5))
    actions=[]; gradients=[]
    # Industry, seed, and parameter derivatives are vectorized. Time is recurrent.
    feedforward=np.einsum("tif,sf->tsi",features,theta[:,:4])
    for feat,base in zip(features,feedforward):
        prev=pos
        pos=np.tanh(base+theta[:,4,None]*prev)
        jac=jac*theta[:,4,None,None]
        jac[:,:,:4]+=feat[None]
        jac[:,:,4]+=prev
        jac*=1-pos[:,:,None]**2
        actions.append(pos); gradients.append(jac)
    return np.array(actions),np.array(gradients)

def metrics(a,x,d,y):
    change=np.diff(a,axis=0,prepend=np.zeros_like(a[:1]))
    cost=.001*np.abs(change)
    net=a*x[:,None,:]-cost
    joint=net-6*(a*d[:,None,:]+y[:,None,None])**2
    return joint,net,change

def objective(theta,features,x,d,y,mode):
    a,jac=trajectory(theta,features)
    joint,net,change=metrics(a,x,d,y)
    delta_jac=np.diff(jac,axis=0,prepend=np.zeros_like(jac[:1]))
    net_jac=x[:,None,:,None]*jac-.001*np.sign(change)[:,:,:,None]*delta_jac
    if mode=="Sharpe":
        mu=net.mean(0)
        sd=np.sqrt(net.var(0)+1e-12)
        weight=1/sd-mu*(net-mu)/sd**3
        return (mu/sd).mean(-1),(weight[:,:,:,None]*net_jac).mean((0,2))
    tail=y if mode=="Joint" else np.zeros_like(y)
    error=a*d[:,None,:]+tail[:,None,None]
    val=net-6*error**2
    grad=net_jac-12*(error*d[:,None,:])[:,:,:,None]*jac
    return val.mean((0,2)),grad.mean((0,2))

def fit(theta,data,mode):
    theta=theta.copy()
    m=np.zeros_like(theta); v=m.copy()
    for k in range(1,201):
        _,g=objective(theta,*data,mode)
        m=.9*m+.1*g
        v=.999*v+.001*g*g
        theta+=.01*(m/(1-.9**k))/(np.sqrt(v/(1-.999**k))+1e-8)
    return theta

def main():
    f,x,d,y,dates=inputs()
    train=dates<=199911
    test=dates>=200001
    assert dates[0]==197501 and dates[-1]==202510 and sum(test)==310
    init=np.random.default_rng(8821).normal(0,.08,size=(8,5))
    data=tuple(i[train] for i in (f,x,d,y))
    denom=12*(d[train]**2).mean(0)
    slope=(x[train]-12*d[train]*y[train,None]).mean(0)
    fixed=np.clip(np.sign(slope)*np.maximum(abs(slope)-.001/train.sum(),0)/denom,-1,1)
    paths={}; series={}; results={}
    for mode in ("Sharpe","Myopic","Joint","Cash","Third","Full","Fitted constant"):
        if mode in ("Sharpe","Myopic","Joint"):
            # Independent central differences verify the recurrent gradient.
            small=tuple(z[:40] for z in data)
            _,grad=objective(init[:1],*small,mode)
            eps=1e-6
            for i in range(5):
                shift=np.eye(5)[i]*eps
                hi=objective(init[:1]+shift,*small,mode)[0]
                lo=objective(init[:1]-shift,*small,mode)[0]
                np.testing.assert_allclose((hi-lo)/(2*eps),grad[:,i],rtol=2e-5,atol=1e-7)
            theta=fit(init,data,mode)
            paths[mode+"_theta"]=theta
            actions=trajectory(theta,f)[0]
        else:
            weight={"Cash":0.,"Third":1/3,"Full":1.,"Fitted constant":fixed}[mode]
            actions=np.zeros((len(x),1,10))+weight
        joint,net,change=metrics(actions,x,d,y)
        paths[mode+"_positions"]=actions[test]
        paths[mode+"_score"]=joint[test]*10000
        series[mode]=joint[test].mean((1,2))*10000
        sd=net[test].std(0,ddof=1)
        sharpe=np.divide(net[test].mean(0),sd,out=np.full_like(sd,np.nan),where=sd>0)*np.sqrt(12)
        results[mode]=dict(score=float(series[mode].mean()),net_pct=float(1200*net[test].mean()),
                           sharpe=float(sharpe.mean()) if mode!="Cash" else None,
                           traded=float(abs(change[test]).mean()),mean_position=float(actions[test].mean()))
    rng=np.random.default_rng(3444); n=sum(test)
    idx=(rng.integers(n,size=(4000,(n+11)//12,1))+np.arange(12))%n
    diffs={}
    for k in series:
        delta=series["Joint"]-series[k]
        diffs[k]=[float(delta.mean()),*np.quantile(delta[idx.reshape(4000,-1)[:,:n]].mean(1),[.025,.975]).tolist()]
    paths["dates"]=dates[test]
    np.savez_compressed(ROOT/"recurrent_paths.npz",**paths)
    out=dict(results=results,joint_minus=diffs)
    (ROOT/"recurrent_results.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out,indent=2))
if __name__=="__main__":
    main()
