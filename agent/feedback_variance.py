"""Empirical variance of paired versus independently drawn training labels."""
import json
import numpy as np
import pandas as pd
from mac_pilot import logged
from public_neural import ROOT, REGIONS, market

def main():
    report={}
    for region in REGIONS:
        weeks=market(region)
        records=[]
        for seed in (11,23,47):
            data,_=logged(weeks,seed)
            _,_,labels,_,maturity=data
            y=labels[maturity<pd.Timestamp("2008-01-01")]
            a,h=y[:,:7],y[:,7,None]
            paired=np.var(a-h,axis=0,ddof=1)
            independent=np.var(a,axis=0,ddof=1)+np.var(h,axis=0,ddof=1)
            records.append(dict(seed=seed,weeks=len(y),paired=paired.tolist(),independent=independent.tolist()))
        ratio=sum(sum(r["paired"]) for r in records)/sum(sum(r["independent"]) for r in records)
        report[region]=dict(ratio=ratio,records=records)
    out=ROOT/"results/public_feedback"
    out.mkdir(exist_ok=True)
    (out/"label_variance.json").write_text(json.dumps(report,indent=2)+"\n")
    for name,row in report.items():print(name,row["ratio"],row["records"][0]["weeks"])

if __name__=="__main__":
    main()
