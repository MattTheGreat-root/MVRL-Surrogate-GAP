import numpy as np
from benchmark import ROOT,MU,SIGMA,PHI,BETA,A,QUALITY,expected,evaluate,conservative
from hedge_feedback import local_reward_curve,realized_score_curve
from historical import market_rows,run,month

def check_rewards():
    for q in QUALITY.values():
        oracle=expected(q)
        for z,j,s in np.ndindex(2,2,2):
            empirical=np.zeros((2,7))
            for h in (-1,1):
                for e in (-1,1):
                    for f in (-1,1):
                        x=MU[z]+SIGMA[z]*e
                        y=h*BETA[z]*e+.025*f
                        prob=(q[z,j] if h==(2*s-1) else 1-q[z,j])/4
                        raw=(x-2*PHI*(x-MU[z])*y)*A-PHI*(A*(x-MU[z]))**2
                        observed=local_reward_curve(x,y,MU[z],PHI,A)
                        centered=local_reward_curve(x,y,MU[z],PHI,A,center_return_news=True)
                        np.testing.assert_allclose(observed,10000*raw,atol=1e-10)
                        np.testing.assert_allclose(centered,10000*(raw-(x-MU[z])*A),atol=1e-10)
                        np.testing.assert_allclose(realized_score_curve(x,y,MU[z],0,PHI,A),
                                                   observed-10000*PHI*y**2,atol=1e-10)
                        empirical+=prob*10000*np.stack([raw,raw-(x-MU[z])*A])
            np.testing.assert_allclose(empirical,np.tile(oracle[z,j,s],(2,1)),atol=1e-11)
        np.testing.assert_allclose(evaluate(oracle.max(-1).mean(-1)[None],oracle[None],oracle),0,atol=1e-12)

if __name__=='__main__':
    check_rewards()
    p=conservative(np.array([[.4,.1,-.3]]),np.array([[50,30,20]]),.05)
    ref=np.array([[.5,.3,.2]]);prob=np.exp(p)/np.exp(p).sum()
    gradient=ref*(p-[.4,.1,-.3])+.01*p+.05*(prob-ref)
    assert abs(gradient).max()<2e-6
    for name in ['development','confirmation','reserve_raw','reserve_corrected','neural','shift_confirmation']:
        with np.load(ROOT/(name+'.npz')) as f:
            for v in f.values():assert np.isfinite(v).all() and v.min()>-1e-7
    rows=market_rows()
    for online in (True,False):
        a=run(rows,online,True,n=8)
        b=run(rows[:-40],online,True,n=8)
        np.testing.assert_array_equal(a[:len(b)],b)
    print('Exact reward identities, oracle loss, CQL gradient, path losses and chronology checks passed.')

    import json
    from transfer import describe
    with np.load(ROOT/"regional_scores.npz") as regional:
        for method in ["Q","averaged_Q","FQI"]:
            scores=np.mean([regional[r+"_"+method] for r in ["Europe","Japan","Asia_Pacific_ex_Japan"]],axis=0)
            report=json.loads((ROOT/"regional_results.json").read_text())["pooled_"+method]
            np.testing.assert_allclose(describe(*scores)["interval"],report["interval"],atol=1e-10)
    with np.load(ROOT/"attribution.npz") as detail, np.load(ROOT/"reserve_corrected.npz") as tab, np.load(ROOT/"neural.npz") as nn:
        for agent in ("Q","DoubleQ","FQI","CQL","DQN"):
            for flag,name in enumerate(("factual","all")):
                coverage="online" if agent in ("Q","DoubleQ") else "balanced"
                expected_path=nn[f"informative.1.{flag}.1024"] if agent=="DQN" else tab[f"informative.{coverage}.{agent}.{flag}.1024"]
                total,query,allocation=detail[agent+"_"+name]
                np.testing.assert_allclose(total,expected_path,atol=1e-10)
                np.testing.assert_allclose(total,query+allocation,atol=1e-10)
    print("Regional calendar bootstrap, shared wrapper and primary loss decompositions verified.")
