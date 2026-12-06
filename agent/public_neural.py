"""Public development benchmark for paired allocation feedback in neural fitted Q."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from fetch_public import fetch
from mac_pilot import FIELDS, evaluate, fit, logged, sharpe
from weekly_market import ROOT, daily_panel, features, inputs, make_weeks, outcomes

REGIONS = ("US_industries", "Europe", "Japan")
ARMS = ("executed", "repeat_executed", "random_label", "all", "paired", "one_step")
CONTROLS = ("minimum_variance","initial_anchor_hold","direct_menu","direct_simplex","equal_weight")


def market(region):
    if region == "US_industries":
        assets,factors=inputs()
    else:
        directory=ROOT/"data/public"
        snapshot=json.loads((ROOT/"region_snapshot.json").read_text())
        names=[region+s for s in ("_25_Portfolios_ME_BE-ME_daily_CSV.zip","_3_Factors_Daily_CSV.zip")]
        fetch({n:snapshot[n] for n in names},directory)
        assets,factors=[daily_panel(directory/n) for n in names]
        pd.testing.assert_index_equal(assets.index,factors.index,check_names=False)
    cutoff="2013-12-27"
    return make_weeks(assets.loc[:cutoff],factors.loc[:cutoff],final_year=2013)


def mlp():
    return nn.Sequential(nn.Linear(15,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,1))


def train(data, arm, seed, updates):
    x,actions,r,nxt,dates=data
    use=dates<pd.Timestamp("2008-01-01")
    x,actions,r,nxt=x[use],actions[use],r[use],nxt[use]
    # Fit the scaler to factual rows only; every arm gets the same preprocessing.
    executed=x[np.arange(len(x)),actions]
    mu,scale=executed.mean(0),executed.std(0)
    scale[scale<1e-8]=1
    def normalized(a):
        return torch.as_tensor((a-mu)/scale,dtype=torch.float32)
    sx,nx=normalized(x),normalized(nxt)
    returns=torch.as_tensor(100*r,dtype=torch.float32)
    torch.manual_seed(seed)
    q=mlp()
    target=mlp()
    target.load_state_dict(q.state_dict())
    optimizer=torch.optim.Adam(q.parameters(),lr=.0003)
    dates_rng=np.random.default_rng(seed+707)
    choice_rng=np.random.default_rng(seed+808)
    columns=np.arange(8)[None,:]
    for step in range(updates):
        ix=dates_rng.integers(len(x),size=64)
        if arm in ("executed","repeat_executed"):
            which=actions[ix,None]
            if arm=="repeat_executed":
                which=np.repeat(which,8,axis=1)
        elif arm=="random_label":
            which=choice_rng.integers(8,size=(len(ix),1))
        else:
            which=columns
        row=ix[:,None]
        pred=q(sx[row,which]).squeeze(-1)
        y=returns[row,which]
        if arm!="one_step":
            with torch.no_grad():
                y=y+.95*target(nx[row,which]).squeeze(-1).amax(dim=-1)
        error=pred-y
        loss=error.square().mean()
        if arm=="paired":
            # Upweight differences within the same date while retaining value calibration.
            loss=loss+(error-error.mean(1,keepdim=True)).square().mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(q.parameters(),10)
        optimizer.step()
        if (step+1)%100==0:
            target.load_state_dict(q.state_dict())
    return q,mu,scale


def deploy(model,weeks,indices):
    q,mu,scale=model
    old=np.full(len(weeks[0].expected),1/len(weeks[0].expected))
    rows=[]
    with torch.inference_mode():
        for i in indices:
            w=weeks[i]
            z=torch.as_tensor((features(w,old)-mu)/scale,dtype=torch.float32)
            a=int(q(z).squeeze(-1).argmax())
            obs=outcomes(w,old,.001)
            rows.append((w.date,w.end,w.maturity,a,*(obs[k][a] for k in FIELDS)))
            old=obs["next"][a]
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--updates",type=int,default=20000)
    parser.add_argument("--regions",nargs="+",choices=REGIONS,default=list(REGIONS))
    parser.add_argument("--seeds",type=int,nargs="+",default=[11,23,47])
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    updates=3 if args.smoke else args.updates
    if updates<1:
        parser.error("updates must be positive")
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    tracked=[Path(__file__),*(ROOT/n for n in ("weekly_market.py","mac_pilot.py","fetch_public.py","region_snapshot.json","public_snapshot.json"))]
    fingerprint=hashlib.sha256(b''.join(p.read_bytes() for p in tracked)).hexdigest()
    config=dict(implementation=fingerprint,torch=str(torch.__version__),numpy=np.__version__,pandas=pd.__version__,
                machine=platform.machine(),updates=updates,regions=args.regions,seeds=args.seeds,device="cpu",
                smoke=args.smoke,training_before="2008-01-01",last_maturity="2013-12-27")
    manifest=out/"config.json"
    if manifest.exists() and json.loads(manifest.read_text())!=config:
        raise ValueError("Output directory belongs to another configuration")
    manifest.write_text(json.dumps(config,indent=2)+"\n")
    all_metrics=[]
    for region in args.regions:
        weeks=market(region)
        indices=[i for i,w in enumerate(weeks) if w.date.year>=2008]
        for seed in args.seeds:
            data,_=logged(weeks,seed)
            reference=fit(data,pd.Timestamp("2008-01-01"))
            for arm in (*CONTROLS,"sequential_executed","sequential_all",*ARMS):
                path=out/f"{region}-{seed}-{arm}.csv"
                weights=path.with_suffix(".pt")
                if not path.exists() or (arm in ARMS and not weights.exists()):
                    start=time.monotonic()
                    if arm in ARMS:
                        model=train(data,arm,seed,updates)
                        rows=deploy(model,weeks,indices)
                        q,mu,scale=model
                        staging=weights.with_suffix(".pt.partial")
                        torch.save({"weights":q.state_dict(),"mean":torch.tensor(mu),"scale":torch.tensor(scale)},staging)
                        staging.replace(weights)
                    else:
                        models={weeks[i].date.year:reference for i in indices}
                        baseline=evaluate(weeks,indices,arm,.001,seed,models)
                        rows=[(*r[:3],r[6],*r[7:]) for r in baseline]
                    df=pd.DataFrame(rows,columns=["date","end","maturity","action",*FIELDS])
                    if not np.isfinite(df[list(FIELDS)].to_numpy()).all():
                        raise ValueError(f"Nonfinite ledger for {region} {arm}")
                    temp=path.with_suffix(".partial")
                    df.to_csv(temp,index=False)
                    temp.replace(path)
                    print(f"{region} seed={seed} {arm}  {time.monotonic()-start:.2f} s",flush=True)
                df=pd.read_csv(path)
                all_metrics.append(dict(region=region,seed=seed,arm=arm,weeks=len(df),
                                    net_sharpe=sharpe(df.excess),score_bp=10000*df.reward.mean(),
                                    traded=df.turnover.mean(),hold_share=(df.action==7).mean()))
    pd.DataFrame(all_metrics).to_csv(out/"metrics.csv",index=False)
    print(f"Completed {len(all_metrics)} arms including controls. Results: {out/'metrics.csv'}")


if __name__=="__main__":
    main()
