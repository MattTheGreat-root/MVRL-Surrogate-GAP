"""Locked external-region test. Scores share dates across regions and policies."""
from zipfile import ZipFile
import csv
import io
import json
import numpy as np
from hedge_feedback import realized_score_curve
from benchmark import A, ROOT
from historical import month, run

CUTOFF = month(2010, 1)
REGIONS = ["Europe", "Japan", "Asia_Pacific_ex_Japan"]

def read_rows(region):
    with ZipFile(ROOT/"regional_data"/(region+".zip")) as archive:
        contents = archive.read(archive.namelist()[0]).decode("utf-8-sig")
    factors = {}
    for fields in csv.reader(io.StringIO(contents)):
        date = fields[0].strip() if fields else ""
        if len(date) != 6 or not date.isdigit():
            continue
        idx = month(int(date[:4]), int(date[4:]))
        values = np.array([float(field) for field in fields[1:4]])
        if idx <= month(2025,12) and np.all(values != -99.99):
            factors[idx] = values / 100
    rows = []
    matured = []
    for t in sorted(factors):
        if t-3 in factors and t-1 in factors:
            matured.append([factors[t-1][0], .5*factors[t][0]])
        if len(matured) < 24 or any(i not in factors for i in (t-1,t+1,t+2)):
            continue
        x, y = factors[t+1][0], .5*factors[t+2][0]
        mx, my = np.mean(matured,axis=0)
        reward = realized_score_curve(x,y,mx,my,6,A)
        signs = (factors[t-1]>=0).astype(int)
        rows.append((t,signs[0],signs[1:],reward))
    return rows

def describe(base, augmented):
    difference = augmented-base
    rng = np.random.default_rng(3444)
    n=len(base)
    ids=(rng.integers(n,size=(4000,(n+11)//12,1))+np.arange(12))%n
    ci = np.quantile(difference[ids.reshape(4000,-1)[:,:n]].mean(1),[.025,.975])
    return dict(n=n, factual=float(base.mean()), reconstructed=float(augmented.mean()),
                change=float(difference.mean()), interval=ci.tolist())

if __name__ == "__main__":
    scores = {}
    estimates = {}
    for region in REGIONS:
        rows=read_rows(region)
        test=[r for r in rows if r[0]>=CUTOFF]
        scores[region+"_dates"]=np.array([r[0] for r in test])
        for name,online,smoothed in [("Q",True,False),("averaged_Q",True,True),("FQI",False,False)]:
            pair=np.stack([run(rows,online,aug,average=smoothed,cutoff=CUTOFF)[:,1] for aug in (False,True)])
            scores[region+"_"+name]=pair
            estimates[region+"_"+name]=describe(*pair)
        for name,action in [("cash",3),("third",4)]:
            scores[region+"_"+name]=np.array([r[3][action] for r in test])
    for region in REGIONS:
        np.testing.assert_array_equal(scores[region+"_dates"],scores["Europe_dates"])
    for name in ["Q","averaged_Q","FQI","cash","third"]:
        series=np.mean([scores[r+"_"+name] for r in REGIONS],axis=0)
        estimates["pooled_"+name]=describe(*series) if series.ndim==2 else float(series.mean())
    np.savez_compressed(ROOT/"regional_scores.npz",**scores)
    (ROOT/"regional_results.json").write_text(json.dumps(estimates,indent=2))
    print(json.dumps({k:v for k,v in estimates.items() if k.startswith("pooled")},indent=2))
