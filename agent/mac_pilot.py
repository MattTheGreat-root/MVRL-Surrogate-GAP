"""Annual, expanding-window fitted Q and paired finance controls on weekly returns."""
import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import osqp
import pandas as pd
import scipy

from weekly_market import ROOT, capped, drift, features, inputs, make_weeks, menu, optimizer, outcomes, settle

CFG = json.loads((ROOT / "mac_protocol.json").read_text())
FIELDS = ("net","excess","reward","turnover","risk","hedge")
LEARNERS = ("sequential_all","sequential_executed","one_step_all")
CONTROLS = ("minimum_variance","direct_menu","direct_simplex","equal_weight",
            "buy_hold","inverse_volatility","initial_anchor_hold")


def logged(weeks, seed):
    rng = np.random.default_rng(seed)
    n = len(weeks[0].expected)
    holdings = np.full((4,n),1/n)
    paths = np.arange(4)
    previous = None
    samples, records = [], []
    for t,w in enumerate(weeks):
        query = ((paths >> (t%2)) & 1) ^ rng.integers(2)
        actions = rng.choice(8,4,p=[.5]+[.5/7]*7)
        current = features(w,holdings)
        obs = outcomes(w,holdings,.001)
        if previous is not None:
            current_row, action, reward, branches, query_before, maturity = previous
            # One logged path per date bought the fixed signal at both decisions.
            chosen, = np.flatnonzero((query==0)&(query_before==0))
            samples.append((current_row[chosen],action[chosen],reward[chosen],
                            features(w,branches[chosen]),maturity))
        previous = current,actions,obs["reward"],obs["next"],query,w.maturity
        for path in paths:
            records.append((w.date,seed,path,query[path],actions[path],.5,
                            .5 if actions[path]==0 else .5/7))
        holdings = obs["next"][paths,actions]
    x,actions,rewards,next_x,maturities = map(np.array,zip(*samples))
    return (x,actions,rewards,next_x,maturities), records


def fit(data, before):
    x,actions,rewards,nxt,dates = data
    mask = dates < before
    x,actions,rewards,nxt = x[mask],actions[mask],rewards[mask],nxt[mask]
    models = {}
    for name in LEARNERS:
        design, target, branches = x,rewards,nxt
        if name == "sequential_executed":
            ix = np.arange(len(actions))
            design, target, branches = x[ix,actions],rewards[ix,actions],nxt[ix,actions]
        design = design.reshape(-1,x.shape[-1])
        target = target.reshape(-1)
        mean, scale = design.mean(0), design.std(0)
        mean[0],scale[0] = 0,1
        scale[scale<1e-12] = 1
        design = (design-mean)/scale
        ridge = np.eye(design.shape[1])*len(design)*CFG["fqi"]["ridge"]
        ridge[0,0] = 0
        mapping = np.linalg.solve(design.T@design+ridge,design.T)
        beta = mapping @ target
        if name != "one_step_all":
            future = ((branches.reshape(-1,8,x.shape[-1])-mean)/scale)
            for _ in range(CFG["fqi"]["iterations"]-1):
                best = (future @ beta).max(1)
                beta = mapping @ (target+CFG["fqi"]["discount"]*best)
        models[name] = (mean,scale,beta)
    return models


def direct_value(w, targets, old, fee):
    return (targets@w.expected - 3*((targets@w.cov)*targets).sum(-1)
            - 6*(targets@w.hedge_cov) - fee*abs(targets-old).sum(-1))


def evaluate(weeks, selected, name, fee, seed, annual):
    n = len(weeks[0].expected)
    old = np.full(n,1/n)
    rows = []
    for index in selected:
        w = weeks[index]
        action = -1
        if name in LEARNERS:
            mean, scale, beta = annual[w.date.year][name]
            action = int(np.argmax(((features(w,old)-mean)/scale)@beta))
        elif name == "direct_menu":
            action = int(np.argmax(direct_value(w,menu(w,old),old,fee)))
        elif name == "direct_simplex":
            target = optimizer(6*w.cov,6*w.hedge_cov-w.expected,old,fee)
            if direct_value(w,old,old,fee) >= direct_value(w,target,old,fee):
                action = 7
        elif name == "minimum_variance":
            action = 0
        elif name == "buy_hold":
            action = 7
        elif name == "initial_anchor_hold":
            action = 7 if rows else 0
        elif name == "inverse_volatility":
            vol = 1/np.sqrt(w.cov.diagonal())
            target = capped(vol/vol.sum())
        elif name == "equal_weight":
            target = np.full(n,1/n)
        if action >= 0:
            target = menu(w,drift(old,w.overnight))[action]
        trade = settle(w,old,target,fee)
        rows.append((w.date,w.end,w.maturity,seed,name,round(fee*10000),action,
                     *(float(trade[key]) for key in FIELDS)))
        old = trade["next"]
    return rows


def sharpe(x,axis=0):
    return np.sqrt(52)*x.mean(axis)/x.std(axis,ddof=1)


def paired_bootstrap(delta_inputs,blocks):
    left,right = delta_inputs
    rng = np.random.default_rng(CFG["statistics"]["seed"])
    count = len(left)
    values = []
    for _ in range(CFG["statistics"]["paired_circular_bootstrap"]//100):
        starts = rng.integers(count,size=(100,(count+blocks-1)//blocks,1))
        idx = ((starts+np.arange(blocks))%count).reshape(100,-1)[:,:count]
        values.extend((sharpe(left[idx],1)-sharpe(right[idx],1)).mean(1))
    return np.quantile(values,[.025,.975]).tolist()


def summarize(paths):
    by_seed = []
    for (period,fee,name,seed), group in paths.groupby(["period","fee_bps","policy","seed"]):
        wealth = np.r_[1,(1+group.net).cumprod()]
        by_seed.append(dict(period=period,fee_bps=fee,policy=name,seed=seed,
                            weeks=len(group),sharpe=sharpe(group.excess.to_numpy()),
                            annual_return=wealth[-1]**(52/len(group))-1,
                            annual_volatility=group.net.std()*np.sqrt(52),
                            max_drawdown=(1-wealth/np.maximum.accumulate(wealth)).max(),
                            weekly_traded=group.turnover.mean(),weekly_score_bp=10000*group.reward.mean(),
                            weekly_excess_bp=10000*group.excess.mean(),risk_bp=10000*group.risk.mean(),
                            hedge_bp=10000*group.hedge.mean()))
    table = pd.DataFrame(by_seed)
    summary = table.drop(columns="seed").groupby(["period","fee_bps","policy"],as_index=False).mean()
    contrasts = {}
    for period, group in paths[paths.fee_bps==10].groupby("period"):
        arrays = {name:g.pivot(index="date",columns="seed",values="excess").to_numpy()
                  for name,g in group.groupby("policy")}
        contrasts[period] = {}
        for name in ("minimum_variance","direct_menu","direct_simplex","sequential_executed","one_step_all"):
            pair = arrays["sequential_all"], arrays[name]
            contrasts[period][name] = dict(difference=float((sharpe(pair[0])-sharpe(pair[1])).mean()),
                intervals={str(b):paired_bootstrap(pair,b) for b in CFG["statistics"]["blocks_weeks"]})
    return table,summary,contrasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True,exist_ok=True)
    start = time.monotonic()
    weeks = make_weeks(*inputs())
    paths,logs = [],[]
    control_rows = {}
    for seed in CFG["seeds"]:
        data, log = logged(weeks,seed)
        logs.extend(log)
        annual = {year: fit(data,pd.Timestamp(year,1,1)) for year in range(2008,2026)}
        for period in ("validation","development"):
            first,last = CFG[period]
            selected = [i for i,w in enumerate(weeks) if first<=w.date.year and w.maturity.year<=last]
            for bp in CFG["fee_bps"]:
                for name in (*CONTROLS,*LEARNERS):
                    key = (name,period,bp)
                    if name in CONTROLS and key in control_rows:
                        rr = [(*r[:3],seed,*r[4:]) for r in control_rows[key]]
                    else:
                        rr = evaluate(weeks,selected,name,bp/10000,seed,annual)
                        if name in CONTROLS:
                            control_rows[key] = rr
                    paths.extend((period,*r) for r in rr)
        print(f"Finished seed {seed}",flush=True)
    frame = pd.DataFrame(paths,columns=["period","date","end","maturity","seed","policy","fee_bps","action",*FIELDS])
    table,summary,contrasts = summarize(frame)
    ss = summary.query("period=='validation' and fee_bps==10").set_index("policy")
    gate = {name:bool(ss.loc["sequential_all","sharpe"]>ss.loc[name,"sharpe"])
            for name in ("minimum_variance","direct_menu","direct_simplex")}
    gate["executed_score"] = bool(ss.loc["sequential_all","weekly_score_bp"]>=ss.loc["sequential_executed","weekly_score_bp"])
    table.to_csv(out/"seed_metrics.csv",index=False)
    summary.to_csv(out/"metrics.csv",index=False)
    frame.to_csv(out/"weekly_paths.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pd.DataFrame(logs,columns=["date","seed","path","query","action","query_probability","action_probability"]).to_csv(
        out/"behavior_log.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    revision = subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    record = dict(revision=revision, gate=gate, pass_performance_gate=all(gate.values()),
                  sharpe_contrasts=contrasts,elapsed_seconds=round(time.monotonic()-start,2),
                  platform=platform.platform(),processor=platform.machine(),python=sys.version.split()[0],
                  numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,osqp=osqp.__version__)
    (out/"run.json").write_text(json.dumps(record,indent=2)+"\n")
    print(ss[["sharpe","weekly_score_bp","weekly_traded"]].to_string(),flush=True)
    print(gate)


if __name__=="__main__":
    main()
