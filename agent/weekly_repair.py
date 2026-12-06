"""Controlled changes to portfolio decisions, followed by one locked calendar extension."""
import argparse
from dataclasses import dataclass
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mac_pilot import CFG, FIELDS, direct_value, evaluate, fit, logged, paired_bootstrap, sharpe
from weekly_market import ROOT, features, inputs, make_weeks, menu, outcomes

OUT = ROOT / "results/weekly_repair"
ORIGINAL = "original_weekly"
COLUMNS = ["date","end","maturity","seed","policy","fee_bps","action",*FIELDS]
OLD = ("validation","development")


@dataclass(frozen=True)
class Policy:
    critic: str
    anchor: bool
    spacing: int
    guard: bool

    @property
    def name(self):
        terms = [self.critic, "weekly" if self.spacing==1 else "four_week"]
        if self.anchor:
            terms.append("anchor_start")
        if self.guard:
            terms.append("guard")
        return "_".join(terms)

    @property
    def modifications(self):
        return sum([self.critic=="paired",self.anchor,self.spacing==4,self.guard])


POLICIES = [Policy(c,a,s,g) for c,a,s in itertools.product(("original","paired"),(False,True),(1,4))
            for g in ((False,True) if c=="paired" else (False,))]


def ridge_map(x, intercept):
    penalty = np.eye(x.shape[-1])*len(x)*CFG["fqi"]["ridge"]
    if intercept:
        penalty[0,0] = 0
    return np.linalg.solve(x.T@x+penalty,x.T)


def fit_paired(data, cutoff):
    x,_,r,nxt,dates = data
    take = dates < cutoff
    x,r,nxt = x[take],r[take],nxt[take]
    mu,scale = x.reshape(-1,x.shape[-1]).mean(0),x.reshape(-1,x.shape[-1]).std(0)
    mu[0],scale[0] = 0,1
    scale[scale<1e-12] = 1
    x,nxt = (x-mu)/scale,(nxt-mu)/scale
    state = x.mean(axis=1)
    centered = (x-state[:,None,:]).reshape(-1,x.shape[-1])
    baseline_map, adv_map = ridge_map(state,True),ridge_map(centered,False)
    next_state = nxt.mean(axis=2)
    next_difference = nxt-next_state[:,:,None,:]
    y = r
    for i in range(CFG["fqi"]["iterations"]):
        avg = y.mean(1)
        baseline = baseline_map @ avg
        advantage = adv_map @ (y-avg[:,None]).ravel()
        if i+1 < CFG["fqi"]["iterations"]:
            future = next_state@baseline+(next_difference@advantage).max(axis=2)
            y = r+CFG["fqi"]["discount"]*future
    # The common state value cancels when comparing feasible actions at deployment.
    return mu,scale,advantage


def scores(w, old, model):
    mu,scale,b = model
    return (features(w,old)-mu)/scale@b


def replay(weeks,indices,policy,seed,models,diagnose=False,actions=None):
    old=np.full(len(weeks[0].expected),1/len(weeks[0].expected))
    rows,contrasts=[],[]
    for k,index in enumerate(indices):
        w=weeks[index]
        curves=outcomes(w,old,.001)
        if actions is not None:
            action=int(actions[k])
        elif k==0 and policy.anchor:
            action=0
        elif k%policy.spacing:
            action=7
        else:
            action=int(np.argmax(scores(w,old,models[w.date.year][policy.critic])))
            if policy.guard and action!=7:
                advantages=direct_value(w,menu(w,old),old,.001)
                if advantages[action]<=advantages[7]:
                    action=7
        if diagnose:
            for name in ("original","paired"):
                chosen=int(np.argmax(scores(w,old,models[w.date.year][name])))
                gross=(1+curves["net"])/(1-.001*curves["turnover"])-1
                contrasts.append((w.date,seed,name,chosen,
                                  gross[chosen]-gross[7],curves["excess"][chosen]-curves["excess"][7],
                                  curves["reward"][chosen]-curves["reward"][7],curves["turnover"][chosen]))
        rows.append((w.date,w.end,w.maturity,seed,policy.name,10,action,*(curves[f][action] for f in FIELDS)))
        old=curves["next"][action]
    return rows,contrasts


def metrics(frame):
    rows=[]
    for (period,name,seed),g in frame.groupby(["period","policy","seed"]):
        rows.append(dict(period=period,policy=name,seed=seed,weeks=len(g),
                         sharpe=sharpe(g.excess.to_numpy()),weekly_traded=g.turnover.mean(),
                         score_bp=g.reward.mean()*10000,annual_return=np.expm1(np.log1p(g.net).mean()*52)))
    seeds=pd.DataFrame(rows)
    return seeds,seeds.drop(columns="seed").groupby(["period","policy"],as_index=False).mean()


def select(summary):
    panels=summary.pivot(index="policy",columns="period",values="sharpe")
    candidates=[p for p in POLICIES if p.name!=ORIGINAL]
    return max(candidates,key=lambda p:(min(panels.loc[p.name]-panels.loc[ORIGINAL]),-p.modifications))


def comparison(frame,selected,period):
    g=frame[frame.period==period]
    arrays={name:s.pivot(index="date",columns="seed",values="excess").to_numpy() for name,s in g.groupby("policy")}
    out={}
    for name in (ORIGINAL,"initial_anchor_hold","minimum_variance","direct_menu","direct_simplex","sequential_executed"):
        pair=arrays[selected],arrays[name]
        out[name]=dict(delta=float(np.mean(sharpe(pair[0])-sharpe(pair[1]))),
                       interval={str(block):paired_bootstrap(pair,block) for block in (13,4)})
    return out


def run(stage):
    OUT.mkdir(exist_ok=True)
    locked=stage=="extension"
    selected_file=OUT/"selection.json"
    if locked:
        record=json.loads(selected_file.read_text())
        selected=next(p for p in POLICIES if p.name==record["policy"])
        policies=[POLICIES[0],selected]
        periods=("extension",)
    else:
        policies=POLICIES
        periods=OLD
    raw,ff=inputs()
    # Discard the partial calendar week at the very end of the pinned vintage.
    asof=pd.Timestamp("2026-09-25") if locked else pd.Timestamp("2025-12-26")
    weeks=make_weeks(raw.loc[:asof],ff.loc[:asof],final_year=asof.year)
    paths,diag,sham=[],[],[]
    for seed in CFG["seeds"]:
        data,_=logged(weeks,seed)
        models={}
        baseline={}
        for y in ([2026] if locked else range(2008,2026)):
            cutoff=pd.Timestamp(y,1,1)
            base=fit(data,cutoff)
            baseline[y]=base
            models[y]={"original":base["sequential_all"],"paired":fit_paired(data,cutoff)}
        for period in periods:
            lo,hi=(2026,2026) if locked else CFG[period]
            indices=[i for i,w in enumerate(weeks) if lo<=w.date.year and w.maturity.year<=hi]
            for p in policies:
                rows,records=replay(weeks,indices,p,seed,models,diagnose=p.name==ORIGINAL)
                paths.extend((period,*r) for r in rows)
                diag.extend((period,*r) for r in records)
                if locked and p.name==selected.name:
                    # Preserve the initial action and action counts. This retrospective
                    # permutation is a diagnostic rather than a deployable policy.
                    actions=np.array([r[6] for r in rows])
                    rng=np.random.default_rng(seed)
                    for trial in range(100):
                        shifted=np.r_[actions[0],rng.permutation(actions[1:])]
                        simulated,_=replay(weeks,indices,p,seed,models,actions=shifted)
                        sham.append((seed,trial,sharpe(np.array([r[8] for r in simulated]))))
            for name in ("minimum_variance","direct_menu","direct_simplex","initial_anchor_hold","sequential_executed"):
                rows=evaluate(weeks,indices,name,.001,seed,baseline)
                paths.extend((period,*r) for r in rows)
    f=pd.DataFrame(paths,columns=["period",*COLUMNS])
    by_seed,summary=metrics(f)
    if not locked:
        # Match the actual primary archived paths, not just mean risk or Sharpe.
        prior=pd.read_csv(ROOT/"results/mac_weekly/weekly_paths.csv.gz",parse_dates=["date"])
        keys=["period","seed","date"]
        old=prior[(prior.fee_bps==10)&(prior.policy=="sequential_all")].sort_values(keys)
        new=f[f.policy==ORIGINAL].sort_values(keys)
        pd.testing.assert_frame_equal(old[keys].reset_index(drop=True),new[keys].reset_index(drop=True),check_dtype=False)
        np.testing.assert_array_equal(old.action,new.action)
        np.testing.assert_allclose(old[list(FIELDS)],new[list(FIELDS)],atol=1e-12)
        selected=select(summary)
        selected_file.write_text(json.dumps(dict(policy=selected.name,criterion="maximum worst-period net Sharpe improvement over original"),indent=2)+"\n")
    else:
        pd.DataFrame(sham,columns=["seed","permutation","sharpe"]).to_csv(OUT/"extension_shuffled_actions.csv",index=False)
    ci={p:comparison(f,selected.name,p) for p in periods}
    (OUT/(stage+"_contrasts.json")).write_text(json.dumps(ci,indent=2)+"\n")
    f.to_csv(OUT/(stage+"_paths.csv.gz"),index=False,compression={"method":"gzip","mtime":0})
    by_seed.to_csv(OUT/(stage+"_seeds.csv"),index=False)
    summary.to_csv(OUT/(stage+"_metrics.csv"),index=False)
    dd=pd.DataFrame(diag,columns=["period","date","seed","critic","action","gross_delta","net_delta","score_delta","traded"])
    dd.to_csv(OUT/(stage+"_matched_decisions.csv.gz"),index=False,compression={"method":"gzip","mtime":0})
    print(selected.name,flush=True)
    print(summary.pivot(index="policy",columns="period",values="sharpe").round(3).to_string())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["diagnosis","extension"])
    run(parser.parse_args().stage)
