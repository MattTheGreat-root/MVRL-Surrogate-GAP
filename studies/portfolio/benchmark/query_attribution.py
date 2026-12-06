"""Post-hoc policy attribution. Both readings are used only to score alternative policies."""
import json
import numpy as np
from run import ROOT, DATES, PANELS, SEEDS, N_ACTIONS, PHI, build_rows, read_file, learn

def main():
    factors = read_file("F-F_Research_Data_Factors", ",Mkt-RF")
    archive = np.load(ROOT/"paths.npz")
    number = sum(197501 <= int(d.strftime("%Y%m")) <= 202510 for d in DATES)
    rng = np.random.default_rng(261126)
    logged_j = rng.integers(2, size=(number,SEEDS))
    logged_a = rng.integers(N_ACTIONS, size=(number,SEEDS))
    components = {}
    intervention = {}
    controls = {}
    ids = np.arange(SEEDS)
    for panel, name in PANELS.items():
        rows = build_rows(name,factors)
        eligible = [r for r in rows if r[0]>=201001]
        rewards = np.array([r[3] for r in eligible])
        n = len(eligible)
        dates = np.array([r[0] for r in eligible])
        np.testing.assert_array_equal(archive["dates"], dates)
        total = read_file(name, "Average Value Weighted Returns -- Monthly")
        excess = total - factors[:,3,None]
        market_indices = [i for i,d in enumerate(DATES) if 201001<=int(d.strftime("%Y%m"))<=202510]
        for agent in ("FQI","Q"):
            for strength in (0,120):
                key = f"{agent}-{strength}"
                selections = []
                for arm in ("one","all"):
                    prefix = panel+"_"+key+"-"+arm
                    args = (rows,agent=="Q",arm=="all",strength,logged_j,logged_a)
                    choices,queries,_ = learn(*args)
                    np.testing.assert_array_equal(archive[prefix+"_holdings"],choices)
                    np.testing.assert_array_equal(archive[prefix+"_queries"],queries)
                    fixed = np.stack([learn(*args,evaluation_query=j)[0] for j in (0,1)])
                    np.testing.assert_array_equal(fixed[queries,np.arange(n)[:,None],ids],choices)
                    fixed_scores = rewards[np.arange(n)[None,:,None],fixed].mean(axis=2)
                    learned = rewards[np.arange(n)[:,None],choices].mean(axis=1)
                    np.testing.assert_allclose(archive[prefix][:,0], learned)
                    uniform = fixed_scores.mean(0)
                    selections.append((learned,uniform))
                    if arm == "all":
                        charge = []
                        for r,t,a in zip(eligible,market_indices,choices,strict=True):
                            _,_,weights,reward,x,_ = r
                            innovation = x - weights@excess[t-119:t+1].mean(0)
                            y = .5*(factors[t+2,0] - factors[t-119:t+1,0].mean())
                            # Differences relative to GMV. The common continuation square cancels.
                            own = 1e4*PHI*(np.mean(innovation[a]**2)-innovation[2]**2)
                            cross = 2e4*PHI*y*(np.mean(innovation[a])-innovation[2])
                            ret = 1e4*(np.mean(x[a])-x[2])
                            np.testing.assert_allclose(ret-own-cross,reward[a].mean()-reward[2],atol=1e-9)
                            charge.append([ret,own,cross])
                        components[panel+"_"+key] = np.array(charge)
                (one,uone),(all_,uall) = selections
                # Gain under a common uniform query and incremental effect of learned selection in each arm.
                intervention[panel+"_"+key] = np.column_stack([all_-one,uall-uone,all_-uall,one-uone])
    rng = np.random.default_rng(3444)
    idx = (rng.integers(n,size=(4000,(n+11)//12,1))+np.arange(12))%n
    idx = idx.reshape(4000,-1)[:,:n]
    for key in ("FQI-0","FQI-120","Q-0","Q-120"):
        series = np.mean([intervention[p+"_"+key] for p in PANELS],0)
        np.testing.assert_allclose(series[:,0],series[:,1]+series[:,2]-series[:,3],atol=1e-10)
        ci = np.quantile(series[idx].mean(1),[.025,.975],axis=0)
        controls[key] = dict(means=series.mean(0).tolist(),ci=ci.tolist(),
            risk=np.mean([components[p+"_"+key] for p in PANELS],axis=(0,1)).tolist())
    (ROOT/"query_attribution.json").write_text(json.dumps(controls,indent=2)+"\n")
    np.savez_compressed(ROOT/"query_attribution_paths.npz",dates=dates,**intervention,
                       **{"risk_"+k:v for k,v in components.items()})
    print(json.dumps(controls,indent=2))
if __name__ == "__main__":
    main()
