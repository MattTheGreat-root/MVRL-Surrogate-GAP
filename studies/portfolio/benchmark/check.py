"""Independent checks on dates, action timing, payoff accounting and block sensitivity."""
import json
from zipfile import ZipFile
from pathlib import Path
import numpy as np
from run import ROOT, PANELS, SEEDS, build_rows, read_file, learn, N_ACTIONS
import pandas as pd

def verify():
    summary = json.loads((ROOT/"summary.json").read_text())
    paths = np.load(ROOT/"paths.npz")
    dates = np.array([int(p.strftime("%Y%m")) for p in pd.period_range("2010-01","2025-10",freq="M")])
    np.testing.assert_array_equal(paths["dates"], dates)
    n = len(dates)
    result = {}
    for panel in PANELS:
        for k in summary["pooled"]:
            series = paths[panel+"_"+k]
            assert series.shape==(n,3) and np.isfinite(series).all()
            rec = summary["summary"][panel+"_"+k]
            np.testing.assert_allclose(series.mean(0),[rec["score"],rec["gross_pct"]/1200,rec["l1"]])
    factors = read_file("F-F_Research_Data_Factors",",Mkt-RF")
    rows = build_rows(PANELS["BM"],factors)
    rng = np.random.default_rng(261126)
    j = rng.integers(2,size=(len(rows),SEEDS))
    a = rng.integers(N_ACTIONS,size=(len(rows),SEEDS))
    first = next(k for k,r in enumerate(rows) if r[0]==201001)
    # Corrupt every payoff that has not matured at January 2010.
    altered = [(*r[:3],r[3]*-27+1000,*r[4:]) if k>=first-1 else r for k,r in enumerate(rows)]
    for online in (True,False):
        for strength in (0,120):
            for all_actions in (True,False):
                label = f'{"Q" if online else "FQI"}-{strength}-{"all" if all_actions else "one"}'
                horizon = first+1 if online else len(rows)
                chosen,queries,_ = learn(altered[:horizon],online,all_actions,strength,j,a)
                for actual,name in [(chosen,"holdings"),(queries,"queries")]:
                    np.testing.assert_array_equal(actual,paths[f"BM_{label}_{name}"][:len(actual)])
    for k in ("FQI-0","FQI-120","Q-0","Q-120"):
        d = np.mean([paths[f"{p}_{k}-all"][:,0]-paths[f"{p}_{k}-one"][:,0] for p in PANELS],axis=0)
        result[k] = dict(first_half=float(d[:95].mean()),second_half=float(d[95:].mean()))
        for block in (6,12,24):
            rng = np.random.default_rng(3444)
            idx = (rng.integers(n,size=(4000,(n+block-1)//block,1))+np.arange(block))%n
            ci = np.quantile(d[idx.reshape(4000,-1)[:,:n]].mean(1),[.025,.975])
            result[k][str(block)] = ci.tolist()
        np.testing.assert_allclose(result[k]["12"],summary["comparisons"][k][1:])
    (ROOT/"sensitivity.json").write_text(json.dumps(result,indent=2)+"\n")
    print("Calendar, accounting, maturity, freeze and block sensitivity checks passed.")

if __name__=="__main__":
    verify()
