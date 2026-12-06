"""Audit weekly return paths against daily holdings; measure support of deployed states."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mac_pilot import CFG, logged
from weekly_market import ROOT, inputs, make_weeks


def audit(directory):
    raw, factors = inputs()
    weeks = make_weeks(raw,factors)
    by_date = {w.date:w for w in weeks}
    paths = pd.read_csv(directory/"weekly_paths.csv.gz",parse_dates=["date","end","maturity"])
    paths = paths[paths.fee_bps==10]
    policies = ["sequential_all","sequential_executed","one_step_all","minimum_variance","direct_menu"]
    support = {}
    max_difference = 0.
    count = 0
    for seed in CFG["seeds"]:
        training,_ = logged(weeks,seed)
        design,_,_,_,maturities = training
        # The anchor distance is a state feature, common to every action.
        limits = {y:np.quantile(design[maturities<pd.Timestamp(y,1,1),0,7],.99) for y in range(2008,2026)}
        for (period,policy),group in paths[(paths.seed==seed)&paths.policy.isin(policies)].groupby(["period","policy"]):
            units = np.full(raw.shape[1],1/raw.shape[1])
            outside = []
            for row in group.itertuples():
                w = by_date[row.date]
                i,j = raw.index.get_indexer([row.date,row.end])
                holdings = units/units.sum()
                distance = abs(holdings-w.targets[0]).sum()
                outside.append(distance>limits[row.date.year])
                # Mark yesterday's dollar sleeves through execution, charge costs, then carry
                # constant share counts through each daily total return in the holding week.
                sleeves = units * (1+raw.iloc[i].to_numpy())
                start = sleeves.sum()
                pretrade = sleeves/start
                new = pretrade if row.action==7 else w.targets[row.action]
                traded = abs(new-pretrade).sum()
                after_fee = start*(1-.001*traded)*new
                daily = raw.iloc[i+1:j+1].to_numpy()
                for change in daily[:-1]:
                    after_fee *= 1+change
                units = after_fee.copy()  # last close visible to the next decision
                end = (after_fee*(1+daily[-1])).sum()
                cash = np.prod(1+factors.RF.iloc[i+1:j+1])-1
                error = np.max(np.abs([end/start-1-row.net, end/start-1-cash-row.excess, traded-row.turnover]))
                max_difference = max(max_difference,float(error))
                count += 1
            if policy == "sequential_all":
                support.setdefault(period,[]).append(float(np.mean(outside)))
    if max_difference>1e-10:
        raise AssertionError(f"Daily sleeves disagree with weekly ledger by {max_difference}")
    record = dict(checked_date_policy_seed_rows=count,max_absolute_difference=max_difference,
                  sequential_all_above_training_99pct_anchor_distance=support,
                  seed_order=CFG["seeds"])
    (directory/"audit.json").write_text(json.dumps(record,indent=2)+"\n")
    print(record)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    audit(parser.parse_args().out)
