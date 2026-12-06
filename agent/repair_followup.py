"""Historical diagnostics only. Veto one trade, or vary only the Bellman sweep count."""
import json
from time import perf_counter

import numpy as np
import pandas as pd

from mac_pilot import CFG, evaluate, fit, logged
from weekly_market import inputs, make_weeks, outcomes
from weekly_repair import COLUMNS, OLD, ORIGINAL, OUT, metrics, scores


def paired_interval(df,h):
    # A conditional mean per trade. Zero-trade dates retain calendar spacing.
    by_week=df.groupby("date").agg(total=("gain_bp","sum"),n=("gain_bp","count"))
    n=len(by_week)
    rng=np.random.default_rng(180)
    samples=[]
    for _ in range(100):
        starts=rng.integers(n,size=(100,(n+25)//26,1))
        idx=((starts+np.arange(26))%n).reshape(100,-1)[:,:n]
        total=by_week.total.to_numpy()[idx].sum(1)
        count=by_week.n.to_numpy()[idx].sum(1)
        samples.extend(total[count>0]/count[count>0])
    return dict(horizon_weeks=h,trades=int(df.gain_bp.count()),mean_gain_bp=float(df.gain_bp.mean()),
                interval_26week_blocks=np.quantile(samples,[.025,.975]).tolist())


def vetos(weeks,indices,seed,models):
    decisions=[]
    net=[]
    state=np.full(len(weeks[0].expected),1/len(weeks[0].expected))
    for ix in indices:
        w=weeks[ix]
        action=int(np.argmax(scores(w,state,models[w.date.year]["sequential_all"])))
        observed=outcomes(w,state,.001)
        decisions.append((state,action))
        net.append(observed["net"][action])
        state=observed["next"][action]
    records=[]
    for j,(initial,action) in enumerate(decisions):
        available=min(13,len(indices)-j)
        if action==7:
            for h in (1,4,13):
                if available>=h:
                    records.append((weeks[indices[j]].date,seed,h,np.nan))
            continue
        cv=initial
        alternative=1.
        for lag in range(available):
            w=weeks[indices[j+lag]]
            a=7 if lag==0 else int(np.argmax(scores(w,cv,models[w.date.year]["sequential_all"])))
            settle=outcomes(w,cv,.001)
            alternative*=1+settle["net"][a]
            cv=settle["next"][a]
            horizon=lag+1
            if horizon in (1,4,13):
                original=np.prod(1+np.array(net[j:j+horizon]))
                records.append((weeks[indices[j]].date,seed,horizon,10000*(original-alternative)))
    return records


def main():
    raw,ff=inputs()
    end=pd.Timestamp("2025-12-26")
    weeks=make_weeks(raw.loc[:end],ff.loc[:end])
    records,traces,times=[],[],[]
    original_iterations=CFG["fqi"]["iterations"]
    for seed in CFG["seeds"]:
        data,_=logged(weeks,seed)
        for iterations in (15,60,150):
            CFG["fqi"]["iterations"]=iterations
            start=perf_counter()
            annual={y:fit(data,pd.Timestamp(y,1,1)) for y in range(2008,2026)}
            times.append((seed,iterations,perf_counter()-start))
            for period in OLD:
                lo,hi=CFG[period]
                idx=[i for i,w in enumerate(weeks) if lo<=w.date.year and w.maturity.year<=hi]
                rows=evaluate(weeks,idx,"sequential_all",.001,seed,annual)
                records.extend((period,iterations,*r) for r in rows)
                if iterations==15:
                    traces.extend((period,*r) for r in vetos(weeks,idx,seed,annual))
    CFG["fqi"]["iterations"]=original_iterations
    frame=pd.DataFrame(records,columns=["period","iterations",*COLUMNS])
    frame["policy"]="iterations_"+frame.iterations.astype(str)
    _,summary=metrics(frame)
    summary.to_csv(OUT/"iteration_metrics.csv",index=False)
    frame.to_csv(OUT/"iteration_paths.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pd.DataFrame(times,columns=["seed","iterations","annual_fits_seconds"]).to_csv(OUT/"iteration_timing.csv",index=False)
    veto=pd.DataFrame(traces,columns=["period","date","seed","horizon","gain_bp"])
    veto.to_csv(OUT/"trade_veto.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    report={f"{period}_{h}":paired_interval(g,h) for (period,h),g in veto.groupby(["period","horizon"])}
    (OUT/"trade_veto_summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(summary.to_string(index=False))
    print(report)


if __name__=="__main__":
    main()
