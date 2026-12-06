"""Price-taking weekly portfolio ledger for the French daily industry panel."""
import io
import json
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import osqp
import pandas as pd
from scipy import sparse

from fetch_public import ROOT, fetch


def daily_panel(path):
    with ZipFile(path) as archive:
        lines = archive.read(archive.namelist()[0]).decode("latin-1").splitlines()
    start = next(i for i, line in enumerate(lines) if line.lstrip().startswith(","))
    end = next((i for i in range(start + 1, len(lines)) if not lines[i][:8].isdigit()), len(lines))
    prices = pd.read_csv(io.StringIO("\n".join(lines[start:end])), index_col=0)
    prices.index = pd.to_datetime(prices.index.astype(str), format="%Y%m%d")
    return prices.replace([-99.99, -999.0], np.nan) / 100


def inputs():
    directory = ROOT / "data/public"
    fetch(json.loads((ROOT / "public_snapshot.json").read_text()), directory)
    industries = daily_panel(directory / "49_Industry_Portfolios_daily_CSV.zip")
    factors = daily_panel(directory / "F-F_Research_Data_Factors_daily_CSV.zip")
    pd.testing.assert_index_equal(industries.index, factors.index)
    return industries, factors


def drift(weights, relatives):
    if not np.all(np.isfinite(relatives)):
        raise ValueError("Unresolved asset return in the industry ledger")
    values = weights * relatives
    return values / values.sum(axis=-1, keepdims=True)


def optimizer(cov, linear=None, old=None, fee=0.0):
    """Solve a capped convex quadratic; auxiliary variables price absolute trades."""
    n = len(cov)
    eye = sparse.eye(n, format="csc")
    bounds = [np.zeros(n), np.full(n, 0.1)]
    unit = sparse.csc_matrix(np.ones((1, n)))
    matrix = sparse.vstack([eye, unit], format="csc")
    lower = np.r_[bounds[0], 1.]
    upper = np.r_[bounds[1], 1.]
    quadratic = sparse.csc_matrix(cov)
    q = np.zeros(n) if linear is None else linear
    if fee:
        matrix = sparse.vstack([
            sparse.hstack([matrix, sparse.csc_matrix((n + 1, n))]),
            sparse.hstack([eye, -eye]), sparse.hstack([-eye, -eye])
        ], format="csc")
        lower = np.r_[lower, np.full(2*n, -np.inf)]
        upper = np.r_[upper, old, -old]
        quadratic = sparse.block_diag([quadratic, sparse.csc_matrix((n,n))], format="csc")
        q = np.r_[q, np.full(n, fee)]
    solver = osqp.OSQP()
    solver.setup(P=sparse.triu(1000 * quadratic, format="csc"), q=1000*q, A=matrix,
                 l=lower, u=upper, eps_abs=1e-7, eps_rel=1e-7, max_iter=50000,
                 polishing=True, verbose=False)
    solution = solver.solve(raise_error=True).x[:n]
    if abs(solution.sum()-1) > 2e-6 or solution.min() < -2e-6 or solution.max() > .100002:
        raise ValueError("Infeasible optimizer solution")
    solution = np.maximum(0, solution)
    return solution / solution.sum()


def capped(weights):
    # Euclidean projection onto the capped simplex.
    lo, hi = weights.min() - 0.1, weights.max()
    for _ in range(50):
        cut = (lo + hi) / 2
        if np.clip(weights-cut, 0, 0.1).sum() > 1:
            lo = cut
        else:
            hi = cut
    return np.clip(weights-(lo+hi)/2, 0, .1)


@dataclass
class Week:
    date: pd.Timestamp
    end: pd.Timestamp
    maturity: pd.Timestamp
    targets: np.ndarray
    expected: np.ndarray
    cov: np.ndarray
    hedge_cov: np.ndarray
    momentum: np.ndarray
    signal: float
    market: float
    volatility: float
    overnight: np.ndarray
    holding_period: np.ndarray
    to_next_decision: np.ndarray
    cash: float
    hedge: float


def make_weeks(industries, factors, *, final_year=2025):
    dates = industries.index
    r = industries.to_numpy()
    f = factors[["Mkt-RF","SMB","HML","RF"]].to_numpy()
    closes = pd.Series(np.arange(len(dates)),index=dates).groupby(dates.to_period("W-FRI")).last().to_numpy()
    out = []
    for t, u, v in zip(closes, closes[1:], closes[2:]):
        if not 1995 <= dates[t].year <= final_year:
            continue
        past, ff = r[t-252:t], f[t-252:t]
        if not np.isfinite(past).all() or not np.isfinite(r[t:u+1]).all() or not np.isfinite(f[t-252:v+1]).all():
            raise ValueError(f"Unresolved missing return near {dates[t]}; review eligibility before scoring")
        cov = 5 * np.cov(past.T)
        cov = .9*cov + .1*np.diag(np.diag(cov))
        expected = 5 * (past.mean(0) - ff[:,3].mean())
        expected = .1*expected + .9*expected.mean()
        momentum = np.prod(1+past[:-21],axis=0)-1
        gmv = optimizer(cov)
        equal = np.full(len(gmv),1/len(gmv))
        iv = capped(1 / np.sqrt(cov.diagonal()) / (1 / np.sqrt(cov.diagonal())).sum())
        top = np.zeros_like(gmv)
        count = int(np.ceil(len(top)/5))
        top[np.argsort(momentum,kind="stable")[-count:]] = 1/count
        targets = np.stack([gmv] + [(1-a)*gmv+a*target for target in (equal,iv,capped(top)) for a in (.1,.25)])
        # Estimate covariance with the subsequent market leg on completed five-day blocks.
        block_assets = np.prod((1+past[-250:]).reshape(50,5,-1),axis=1)-1
        block_total = np.prod((1+ff[-250:,0]+ff[-250:,3]).reshape(50,5),axis=1)-1
        block_rf = np.prod((1+ff[-250:,3]).reshape(50,5),axis=1)-1
        x = (block_assets-block_rf[:,None])[:-1]
        z = .5*(block_total-block_rf)[1:]
        cross = ((x-x.mean(0))*(z-z.mean())[:,None]).sum(0)/(len(z)-1)
        cross = .1*cross+.9*cross.mean()
        cash = np.prod(1+f[t+1:u+1,3])-1
        next_rf = np.prod(1+f[u+1:v+1,3])-1
        next_market = np.prod(1+f[u+1:v+1,0]+f[u+1:v+1,3])-1-next_rf
        out.append(Week(dates[t],dates[u],dates[v],targets,expected,cov,cross,momentum,
                        ff[-20:,1].sum(),ff[-20:,0].sum(),ff[-20:,0].std(ddof=1),
                        1+r[t],np.prod(1+r[t+1:u+1],axis=0),
                        np.prod(1+r[t+1:u],axis=0),cash,.5*(next_market-5*ff[:,0].mean())))
    return out


def menu(w, old):
    """Action zero is the anchor; action seven is no discretionary trade."""
    fixed = np.broadcast_to(w.targets, old.shape[:-1]+w.targets.shape)
    return np.concatenate([fixed, old[...,None,:]], axis=-2)


def features(w, old):
    choices = menu(w,old)
    trade = abs(choices-old[...,None,:]).sum(-1)
    risk = ((choices @ w.cov)*choices).sum(-1)
    old_risk = risk[...,-1:]
    mu = choices @ w.expected
    mom = choices @ w.momentum
    hold = np.zeros_like(risk)
    hold[...,-1] = 1
    # Allocation differences and market interactions use information at the previous close.
    ones = np.ones_like(mu)
    anchor_distance = abs(old-w.targets[0]).sum(-1,keepdims=True)
    return np.stack([ones, mu, risk, mom, trade, hold, ones*old_risk,
                     ones*anchor_distance, ones*w.market, ones*w.volatility, ones*w.signal,
                     (mom-mom[...,:1])*w.signal, (risk-risk[...,:1])*w.volatility,
                     trade*w.volatility, (mu-mu[...,:1])*w.market],axis=-1)


def settle(w, old, targets, fee):
    execution = drift(old,w.overnight)
    turnover = abs(targets-execution).sum(-1)
    gross = targets @ w.holding_period - 1
    net = (1 - fee*turnover)*(1+gross)-1
    excess = net-w.cash
    deviation = excess-targets@w.expected
    risk = -3*deviation**2
    hedge = -6*deviation*w.hedge
    return dict(net=net, excess=excess, turnover=turnover, risk=risk, hedge=hedge,
                reward=excess+risk+hedge, next=drift(targets,w.to_next_decision))


def outcomes(w, old, fee):
    # At execution the hold instruction carries actual positions through the close.
    targets = menu(w,drift(old,w.overnight))
    return settle(w, old[...,None,:], targets, fee)
