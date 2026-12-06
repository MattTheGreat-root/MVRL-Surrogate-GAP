"""Paired historical evaluation. Run from any working directory with numpy, pandas and scipy."""
from pathlib import Path
from zipfile import ZipFile
import csv
import io
import json
import hashlib
import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent
PANELS = {"BM": "25_Portfolios_5x5", "OP": "25_Portfolios_ME_OP_5x5", "INV": "25_Portfolios_ME_INV_5x5"}
DATES = pd.period_range("1965-01", "2025-12", freq="M")
SEEDS = 64
N_ACTIONS = 28
PHI = 6

def read_file(name, header, directory=None):
    path = (ROOT / "data" if directory is None else directory) / (name + "_CSV.zip")
    with ZipFile(path) as archive:
        lines = archive.read(archive.namelist()[0]).decode("utf-8-sig").splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip().startswith(header))
    if header.startswith("Average"):
        start += 1
    records = {}
    for fields in csv.reader(lines[start + 1:]):
        if not fields or not fields[0].strip().isdigit() or len(fields[0].strip()) != 6:
            break
        date = fields[0].strip()
        assert date not in records
        records[date] = [float(v) for v in fields[1:]]
    values = np.array([records[d.strftime("%Y%m")] for d in DATES])
    assert np.isfinite(values).all() and values.min() > -99
    return values / 100

def optimum(linear, quadratic):
    n = len(linear)
    def loss(w):
        return 1000 * (w @ quadratic @ w - w @ linear)
    def grad(w):
        return 1000 * (2 * quadratic @ w - linear)
    solution = minimize(loss, np.full(n, 1/n), jac=grad, bounds=[(0,1)] * n,
                        constraints=[dict(type="eq", fun=lambda w: w.sum()-1, jac=lambda w: np.ones(n))],
                        method="SLSQP", options=dict(ftol=1e-13, maxiter=300))
    w = solution.x
    gap = (w @ grad(w) - grad(w).min()) / 1000
    assert gap < 2e-7 and abs(w.sum()-1) < 1e-8 and w.min() >= -1e-9, (solution.message,gap)
    return w

def build_rows(name, factors):
    total = read_file(name, "Average Value Weighted Returns -- Monthly")
    assert total.shape == (len(DATES),25) and factors.shape == (len(DATES),4)
    excess = total - factors[:,3,None]
    rows = []
    for t, d in enumerate(DATES):
        if d < pd.Period("1975-01") or d > pd.Period("2025-10"):
            continue
        past = excess[t-119:t+1]
        mu = past.mean(0)
        cov = np.cov(past.T)
        regular = .9*cov + .1*np.diag(cov.diagonal())
        iv = 1/np.sqrt(cov.diagonal())
        # Adjacent matured pairs (first leg through t-1, second through t).
        pair = excess[t-120:t]
        y_history = .5*factors[t-119:t+1,0]
        cross = (pair-pair.mean(0)).T @ (y_history-y_history.mean()) / 119
        w = np.vstack([np.full(25,.04), iv/iv.sum(), optimum(np.zeros(25),regular),
                       np.eye(25), optimum(mu-2*PHI*cross,PHI*regular)])
        x = w @ excess[t+1]
        y = .5*factors[t+2,0]
        reward = 1e4*(x-PHI*(x-w@mu+y-y_history.mean())**2)
        signals = (factors[t-1,:3]>=0).astype(int)
        rows.append((int(d.strftime("%Y%m")), signals, w, reward, x, total[t+1]))
    return rows

def learn(rows, online, all_actions, strength, log_queries, log_actions, *, evaluation_query=None):
    """Fit on logged episodes. An optional fixed query changes only deployment."""
    if evaluation_query not in (None, 0, 1):
        raise ValueError("evaluation_query must be 0, 1, or None")
    ix = np.arange(SEEDS)
    values = np.zeros((SEEDS,2,2,2,N_ACTIONS))
    counts = np.zeros_like(values)
    pooled = np.zeros((SEEDS,N_ACTIONS))
    pooled_n = np.zeros_like(pooled)
    head = np.zeros((SEEDS,2,2))
    visits = np.zeros_like(head)
    reading_counts = np.zeros(values.shape[:-1])
    choices = []
    queries = []
    diagnostics = {}
    for k,(date,signals,_,_,_,_) in enumerate(rows):
        # The most recent eligible logged episode is k-2, including at the freeze date.
        if k>=2 and (online or date<=201001):
            _,past,_,rewards,_,_ = rows[k-2]
            z = past[0]
            j = log_queries[k-2]
            s = past[1:][j]
            a = log_actions[k-2]
            key = (ix,z,j,s)
            local = values[key]
            nlocal = counts[key]
            if strength:
                local = (nlocal*local+strength*pooled)/(nlocal+strength)
            visits[ix,z,j] += 1
            head[ix,z,j] += (local.max(-1)-head[ix,z,j]) / visits[ix,z,j]**.65
            reading_counts[key] += 1
            vkey = key if all_actions else (*key,a)
            pkey = slice(None) if all_actions else (ix,a)
            r = rewards[:N_ACTIONS] if all_actions else rewards[a]
            rate = .65 if online else 1.
            counts[vkey] += 1
            values[vkey] += (r-values[vkey])/counts[vkey]**rate
            pooled_n[pkey] += 1
            pooled[pkey] += (r-pooled[pkey])/pooled_n[pkey]**rate
        if date < 201001:
            continue
        if date == 201001:
            diagnostics = dict(empty=float(np.mean(counts==0)), median_count=float(np.median(counts)))
        z = signals[0]
        table = values[:,z]
        if strength:
            table = (counts[:,z]*table + strength*pooled[:,None,None,:])/(counts[:,z]+strength)
        if online:
            j = head[:,z].argmax(-1)
        else:
            freq = reading_counts[:,z]
            j = ((freq*table.max(-1)).sum(-1)/np.maximum(1,freq.sum(-1))).argmax(-1)
        if evaluation_query is not None:
            j = np.full(SEEDS, evaluation_query)
        a = table[ix,j,signals[1:][j]].argmax(-1)
        choices.append(a)
        queries.append(j)
    return np.array(choices),np.array(queries),diagnostics

def evaluate(rows, actions):
    drift = np.full((actions.shape[1],25),.04)
    score, excess, traded, singles = [],[],[],[]
    for row, a in zip(rows,actions,strict=True):
        _,_,w,r,x,total = row
        weights = w[a]
        traded.append(abs(weights-drift).sum(-1))
        score.append(r[a])
        excess.append(x[a])
        singles.append((a>=3)&(a<N_ACTIONS))
        drift = weights*(1+total)
        drift /= drift.sum(-1,keepdims=True)
    score,excess,traded,singles = map(np.array,(score,excess,traded,singles))
    net = excess-.001*traded
    sharpe = np.sqrt(12)*net.mean(0)/net.std(0,ddof=1)
    return np.stack([score.mean(1),excess.mean(1),traded.mean(1)],1), dict(
        score=float(score.mean()),gross_pct=float(1200*excess.mean()), net_pct=float(1200*net.mean()),
        net_sharpe=float(sharpe.mean()), l1=float(traded.mean()), singleton=float(singles.mean()))

def main():
    factors = read_file("F-F_Research_Data_Factors",",Mkt-RF")
    rng = np.random.default_rng(261126)
    ndates = len(pd.period_range("1975-01","2025-10",freq="M"))
    js = rng.integers(2,size=(ndates,SEEDS))
    acts = rng.integers(N_ACTIONS,size=(ndates,SEEDS))
    saved = {}
    records = {}
    coverage = {}
    for panel,name in PANELS.items():
        rows = build_rows(name,factors)
        test = [r for r in rows if r[0]>=201001]
        assert len(test)==190 and len(rows)==ndates
        results = {}
        for agent in ("FQI","Q"):
            for strength in (0,120):
                for all_actions in (False,True):
                    key = f"{agent}-{strength}-" + ("all" if all_actions else "one")
                    actions,queries,stats = learn(rows,agent=="Q",all_actions,strength,js,acts)
                    saved[panel+"_"+key+"_holdings"] = actions.astype(np.uint8)
                    saved[panel+"_"+key+"_queries"] = queries.astype(np.uint8)
                    coverage[key] = stats
                    results[key] = evaluate(test,actions)
        train_rewards = np.array([r[3][:N_ACTIONS] for r in rows if r[0]<=200911])
        for key,a in dict(EW=0,IV=1,GMV=2,Direct=28,Unconditional=train_rewards.mean(0).argmax()).items():
            results[key] = evaluate(test,np.full((len(test),1),a))
        for key,(series,stats) in results.items():
            saved[panel+"_"+key] = series
            records[panel+"_"+key] = stats
    saved["dates"] = np.array([r[0] for r in test])
    np.savez_compressed(ROOT/"paths.npz",**saved)
    pooled = {k:np.mean([saved[p+"_"+k][:,0] for p in PANELS],0) for k in results}
    block_rng = np.random.default_rng(3444)
    n = len(test)
    idx = (block_rng.integers(n,size=(4000,(n+11)//12,1))+np.arange(12))%n
    idx = idx.reshape(4000,-1)[:,:n]
    comparisons = {}
    bootstrap = []
    for agent in ("FQI","Q"):
        for strength in (0,120):
            key = f"{agent}-{strength}"
            d = pooled[key+"-all"]-pooled[key+"-one"]
            b = d[idx].mean(1)
            bootstrap.append(b-d.mean())
            comparisons[key] = [float(d.mean()),*np.quantile(b,[.025,.975]).tolist()]
    radius = float(np.quantile(np.abs(bootstrap).max(0),.95))
    contrasts = {}
    for k in results:
        for ref in ("GMV","EW","Direct","Unconditional","IV"):
            d = pooled[k]-pooled[ref]
            contrasts[k+"/"+ref] = [float(d.mean()),*np.quantile(d[idx].mean(1),[.025,.975]).tolist()]
    out = dict(summary=records, pooled={k:{stat:float(np.mean([records[p+"_"+k][stat] for p in PANELS]))
                                      for stat in results[k][1]} for k in results},
               comparisons=comparisons, simultaneous_radius=radius, controls=contrasts,
               coverage=coverage, sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                        for p in sorted((ROOT/"data").glob("*.zip"))})
    (ROOT/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps({k:out[k] for k in ("comparisons","pooled","coverage","simultaneous_radius")},indent=2))

if __name__=="__main__":
    main()
