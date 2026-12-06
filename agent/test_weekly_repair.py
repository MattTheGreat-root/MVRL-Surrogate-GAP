"""Regression tests for the repair study's training and selection boundaries."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parent))
from mac_pilot import CFG
from weekly_repair import ORIGINAL, POLICIES, fit_paired, select


def test_paired_fit_maturity_and_within_date_centering(monkeypatch):
    rng=np.random.default_rng(42)
    x=rng.normal(size=(45,8,15))
    nxt=rng.normal(size=(45,8,8,15))
    x[:,:,0]=1
    nxt[:,:,:,0]=1
    y=rng.normal(size=(45,8))
    dates=pd.date_range("1999-06-01",periods=45,freq="W").to_numpy()
    cutoff=pd.Timestamp("2000-01-01")
    def fitted(rewards,next_x):
        return fit_paired((x,None,rewards,next_x,dates),cutoff)
    base=fitted(y,nxt)
    modified=y.copy()
    modified[dates>=cutoff]+=1000
    future=nxt.copy()
    future[dates>=cutoff]=1000
    for a,b in zip(base,fitted(modified,future)):
        np.testing.assert_array_equal(a,b)
    monkeypatch.setitem(CFG["fqi"],"iterations",1)
    shifted=y+rng.normal(size=(len(y),1))
    np.testing.assert_allclose(fitted(y,nxt)[2],fitted(shifted,nxt)[2],atol=1e-12)


def test_select_uses_smaller_improvement():
    rows=[]
    for p in POLICIES:
        scores=(0,0) if p.name==ORIGINAL else (-1,-1)
        if p.name=="original_weekly_anchor_start":
            scores=(.04,.04)
        if p.name=="paired_weekly":
            scores=(.8,.03)
        for period,value in zip(("validation","development"),scores):
            rows.append(dict(period=period,policy=p.name,sharpe=value))
    assert select(pd.DataFrame(rows)).name=="original_weekly_anchor_start"
