"""Reconcile the US portion of the first long neural run to paths and saved weights."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from mac_pilot import FIELDS, paired_bootstrap, sharpe
from public_neural import ARMS, CONTROLS, ROOT, deploy, market, mlp

REGION = "US_industries"
SEEDS = (11, 23, 47)
POLICIES = (*CONTROLS, "sequential_all", "sequential_executed", *ARMS)


def main(source, out):
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads((source / "config.json").read_text())
    assert config["updates"] == 20000 and config["seeds"] == list(SEEDS) and not config["smoke"]
    summary = pd.read_csv(source / "metrics.csv").query("region == @REGION").set_index(["arm", "seed"])
    assert len(summary) == len(POLICIES) * len(SEEDS) and summary.index.is_unique
    torch.set_num_threads(1)
    weeks = market(REGION)
    indices = [i for i,w in enumerate(weeks) if w.date.year >= 2008]
    expected_dates = pd.DataFrame([(weeks[i].date, weeks[i].end, weeks[i].maturity) for i in indices],
                                  columns=["date", "end", "maturity"])
    paths, metrics = [], []
    for arm in POLICIES:
        for seed in SEEDS:
            prefix = f"{REGION}-{seed}-{arm}"
            frame = pd.read_csv(source / (prefix+".csv"), parse_dates=list(expected_dates))
            pd.testing.assert_frame_equal(frame[list(expected_dates)], expected_dates, check_dtype=False)
            recorded = summary.loc[(arm,seed)]
            np.testing.assert_allclose([len(frame), sharpe(frame.excess), frame.reward.mean()*10000,
                                        frame.turnover.mean(), (frame.action==7).mean()],
                                       recorded[["weeks","net_sharpe","score_bp","traded","hold_share"]].to_numpy(dtype=float))
            if arm in ARMS:
                ckpt = torch.load(source / (prefix+".pt"), map_location="cpu", weights_only=True)
                q = mlp()
                q.load_state_dict(ckpt["weights"])
                model = (q, ckpt["mean"].numpy(), ckpt["scale"].numpy())
                rows = deploy(model,weeks,indices)
                np.testing.assert_array_equal([r[3] for r in rows],frame.action)
                np.testing.assert_allclose([r[4:] for r in rows],frame[list(FIELDS)],atol=1e-12)
            gross_excess = (1+frame.net)/(1-.001*frame.turnover)-1-(frame.net-frame.excess)
            metrics.append(dict(arm=arm,seed=seed,net_sharpe=sharpe(frame.excess),
                                same_path_gross_sharpe=sharpe(gross_excess),weekly_score_bp=10000*frame.reward.mean(),
                                weekly_traded=frame.turnover.mean(),hold_share=(frame.action==7).mean()))
            paths.append(frame.assign(arm=arm,seed=seed))
    p = pd.concat(paths,ignore_index=True)
    s = pd.DataFrame(metrics)
    s.to_csv(out/"seed_metrics.csv",index=False)
    s.drop(columns="seed").groupby("arm").mean().to_csv(out/"mean_metrics.csv")
    p.to_csv(out/"weekly_paths.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    def returns(name):
        return p[p.arm==name].pivot(index="date",columns="seed",values="excess").to_numpy()
    comparisons = []
    for a,b in [("all","executed"),("all","direct_menu"),("all","initial_anchor_hold"),
                ("paired","all"),("sequential_all","sequential_executed"),("executed","repeat_executed")]:
        pair = returns(a),returns(b)
        lo,hi = paired_bootstrap(pair,13)
        comparisons.append(dict(arm=a,reference=b,mean_sharpe_gap=(sharpe(pair[0])-sharpe(pair[1])).mean(),
                                lower_95=lo,upper_95=hi))
    pd.DataFrame(comparisons).to_csv(out/"contrasts.csv",index=False)
    print(f"Verified {len(summary)} US records, {len(ARMS)*len(SEEDS)} checkpoints, {len(indices)} market weeks.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=ROOT/"runs/public_neural_20k")
    parser.add_argument("--out",type=Path,default=ROOT/"results/us_neural_20k")
    args=parser.parse_args()
    main(args.source,args.out)
