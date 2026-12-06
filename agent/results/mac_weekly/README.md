# Weekly industry portfolio pilot

The fixed-query linear agent missed the validation threshold that governed further spending. It ranked ahead of the same finance controls in the later US walk-forward period. The later comparison gives a reason to investigate whether the policy generalizes across market conditions. It shares a country, universe construction and training procedure with validation.

| Annualized net excess-return Sharpe at 10 bp per dollar traded | Validation, 2008–2013 | Development, 2014–2025 |
| --- | ---: | ---: |
| Sequential FQI, all eligible actions | 0.486 | 0.628 |
| Sequential FQI, executed action | 0.474 | 0.525 |
| One-step FQI, all eligible actions | 0.416 | 0.582 |
| Minimum variance | 0.529 | 0.589 |
| Direct cost-aware optimizer, same menu | 0.664 | 0.436 |
| Direct cost-aware optimizer, capped simplex | 0.541 | 0.588 |

The primary comparison covers 311 weeks in validation and 624 in development, excluding payoffs that cross the end of a reporting period. Each Sharpe is computed per seed, then averaged across the three common training seeds. In validation the all-actions agent's weekly mandate score was −1.29 bp versus −0.64 for executed-only FQI. All four prespecified performance conditions failed. The paired net Sharpe gap to the same-menu optimizer was −0.178 (95% calendar-block interval −0.339 to −0.009). In development that gap was +0.192 (0.007 to 0.371). The later gap to minimum variance was +0.039 (−0.062 to 0.149). Intervals are pointwise with 13-week circular blocks. The complete results include 6- and 26-week alternatives.

During validation the agent traded 15.5% of wealth per week and selected no trade on 61.6% of decisions. The same-menu optimizer traded 0.64% and selected no trade on 99.0%. The agent's annualized validation volatility was 17.9%, compared with 16.5% for minimum variance. Even with zero fees the agent's Sharpe was below minimum variance (0.532 versus 0.545). A support diagnostic also found that the agent's distance from the minimum-variance portfolio exceeded the training log's 99th percentile on 2%, 51% and 16% of validation weeks for seeds 11, 23 and 47. This measures a gap in the portfolio states the critic encountered during training. It does not identify a causal explanation for the Sharpe differences.

## Reproduction

The [protocol](../../mac_protocol.json) was committed at `32ecf7a` before evaluation. The [run record](run.json) identifies the implementation revision, package versions, elapsed time and all paired intervals. The reference run took 19.11 seconds on an M4 CPU. With Python 3.14.2, from the repository root:

```sh
python -m pip install -r agent/requirements-mac.txt
python agent/fetch_public.py
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python agent/mac_pilot.py --out agent/runs/mac_weekly
python agent/audit_weekly.py --out agent/runs/mac_weekly
python -m pytest agent/test_weekly.py
```

Install pytest to run the last command. The first value-weighted industry table was complete for the required rolling windows. The implementation stops on a missing return. Stock-level event handling and the Canadian transfer test require the institutional data described in the [research plan](../../PLAN.md).

- [metrics.csv](metrics.csv) and [seed_metrics.csv](seed_metrics.csv) contain all ten policies, four fee levels and both periods. At alternative fee rates the learned critics stay fixed and the direct optimizers evaluate the stated fee.
- [weekly_paths.csv.gz](weekly_paths.csv.gz) records trade dates, label maturity, actions, net returns, net excess returns, turnover and mandate components. Each period starts from equal weights at the preceding close. The fee applies to each dollar bought or sold.
- [behavior_log.csv.gz](behavior_log.csv.gz) records the random query, allocation and propensities for every behavior path. The fixed-SMB pilot uses factual consecutive SMB observations. The same dated training rows are available to both feedback variants. This pilot evaluates allocation under a fixed signal; the learned query and stress-player comparisons belong to later experiments.
- [audit.json](audit.json) reconciles 14,025 primary-fee policy/date/seed records against daily dollar holdings and reports training support by seed. The largest discrepancy in returns or turnover was below 7e−16. A second full run reproduced the compressed paths, behavior records and performance tables byte for byte.
