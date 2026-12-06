"""Accounting and chronology regressions for the weekly industry pilot."""
from dataclasses import replace
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from mac_pilot import fit, logged
from weekly_market import Week, drift, features, make_weeks, menu, optimizer, outcomes, settle


def example():
    return Week(*(pd.Timestamp(d) for d in ("2001-01-05","2001-01-12","2001-01-19")),
                np.tile([.6,.4],(7,1)),np.zeros(2),np.eye(2)*.001,np.zeros(2),
                np.zeros(2),0.,0.,.01,np.array([1.2,.8]),np.array([1.1,.9]),
                np.array([1.05,.95]),0.,.01)


def test_self_financing_cash_fees_drift_and_counterfactuals():
    w=example()
    old=np.array([.5,.5])
    result=outcomes(w,old,.001)
    assert result["turnover"][-1] == pytest.approx(0)
    assert result["net"][-1] == pytest.approx(.02)
    target=np.array([.3,.7])
    marked=settle(w,old,target,.001)
    assert marked["turnover"] == pytest.approx(.6)
    assert marked["net"] == pytest.approx((1-.0006)*.96-1)
    np.testing.assert_allclose(marked["next"],[.315/.98,.665/.98])
    altered=replace(w,targets=w.targets.copy())
    altered.targets[2]=target
    curves=outcomes(altered,old,.001)
    for k in marked:
        np.testing.assert_allclose(curves[k][2],marked[k])
    assert not np.allclose(curves["next"][2],curves["next"][0])
    assert outcomes(w,curves["next"][2],.001)["turnover"][0] != pytest.approx(
        outcomes(w,curves["next"][0],.001)["turnover"][0])


def test_missing_return_and_total_loss():
    w=example()
    with pytest.raises(ValueError):
        drift(np.array([.5,.5]),np.array([np.nan,1.]))
    partial=settle(replace(w,holding_period=np.array([0.,1.]),to_next_decision=np.array([0.,1.])),
                   np.array([.5,.5]),np.array([.5,.5]),0.)
    assert partial["net"]==pytest.approx(-.5)
    np.testing.assert_array_equal(partial["next"],[0.,1.])


def test_decision_close_and_maturity():
    rng=np.random.default_rng(16)
    dates=pd.bdate_range("1993-11-01","1996-02-01")
    assets=pd.DataFrame(rng.normal(0,.01,(len(dates),12)),index=dates)
    factors=pd.DataFrame(rng.normal(0,.002,(len(dates),4)),columns=["Mkt-RF","SMB","HML","RF"],index=dates)
    weeks=make_weeks(assets,factors)
    decision=weeks[35].date
    aa,ff=assets.copy(),factors.copy()
    aa.loc[decision:]*=-.5
    ff.loc[decision:]*=-.5
    altered=make_weeks(aa,ff)
    old=np.full(12,1/12)
    np.testing.assert_allclose(features(weeks[35],old),features(altered[35],old))
    np.testing.assert_allclose(weeks[35].targets,altered[35].targets)
    data,_=logged(weeks,11)
    changed,_=logged(altered,11)
    a,b=fit(data,decision),fit(changed,decision)
    for name in a:
        for x,y in zip(a[name],b[name]):
            np.testing.assert_allclose(x,y)
        mean,scale,beta=a[name]
        assert np.argmax((features(weeks[35],old)-mean)/scale@beta)==np.argmax((features(altered[35],old)-mean)/scale@beta)


def test_capped_minimum_variance_and_menu():
    cov=np.diag(np.arange(1,21,dtype=float))
    a=optimizer(cov)
    assert a.max()<=.100002 and a.min()>=0 and a.sum()==pytest.approx(1)
    assert a@cov@a <= np.full(20,.05)@cov@np.full(20,.05)
    np.testing.assert_array_equal(menu(example(),np.array([.4,.6]))[0],example().targets[0])
