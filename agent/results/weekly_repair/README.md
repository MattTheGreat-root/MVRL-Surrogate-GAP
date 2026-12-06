# Weekly portfolio trade decisions and a locked 2026 replay

The revised rule improved the original agent's net Sharpe in both previously examined periods and in a short extension. Its performance in the extension was exactly reproducible by purchasing the initial minimum-variance portfolio and holding it. We find evidence of avoidable transaction costs and no evidence here of a reliable active trading advantage.

## Timing the original run

On the Apple M4 CPU, all three original learners across 18 annual dates and three seeds took 0.61 seconds to fit in total. The complete timed job took 20.08 seconds, including 7.50 seconds for policy evaluation and 7.40 for summary statistics with calendar-block resampling. A fit uses 676–1,563 eligible decision dates, eight candidate allocations, 15 linear features and 15 Bellman fits for each sequential model. The same 15-by-15 ridge system is reused as targets change. The 49 assets enter the construction of each portfolio and its features. They do not generate 49 independent market paths. [Stage timings](profile.json)

As a separate diagnostic after the locked comparison, we changed only the number of Bellman fits on the previously used periods. Moving from 15 to 60 to 150 raised validation Sharpe from 0.486 to 0.519 to 0.524, while development Sharpe fell from 0.628 to 0.596 to 0.584. Increasing this particular training budget did not deliver a consistent improvement. [Iteration experiment](iteration_metrics.csv)

## Evidence about the trades

On the portfolio held before each original trade, we priced two choices using the same execution close and subsequent market returns. Executing the selected trade rather than holding gained 0.41 bp gross but lost 3.62 bp net per trade in validation. In development the figures were +2.19 and −1.65 bp. These conditional, one-week changes are measured on the original positions. Summing them would double-count the effects of earlier decisions. [Matched decisions](diagnosis_matched_decisions.csv.gz)

The additional trade-veto experiment blocked only the selected trade and then resumed the original policy from the resulting holdings. A positive entry means that executing the trade generated more wealth than vetoing it. Values are mean basis points per eligible trade. Parentheses are pointwise 95% intervals from 10,000 paired 26-week calendar-block resamples, keeping seeds together. Complete horizons are required.

| Follow-up | 2008–2013 | 2014–2025 |
| --- | ---: | ---: |
| 1 week | −3.62 (−6.14, −1.35) | −1.65 (−3.70, 0.71) |
| 4 weeks | −0.93 (−8.41, 7.22) | −2.03 (−7.18, 3.44) |
| 13 weeks | +6.00 (−15.47, 32.83) | −5.81 (−15.22, 3.37) |

The most precise evidence concerns the original validation trades' immediate costs. The longer horizons leave room for both benefit and harm. [Trade-veto results](trade_veto_summary.json)

## The interventions

We compared 12 variants across the two previously examined periods, including the original. Starting from the original critic and allowing trades only every fourth week raised validation Sharpe by 0.010 and lowered development Sharpe by 0.015. Changing only the critic to learn action differences within each dated observation raised validation Sharpe by 0.038 and lowered development Sharpe by 0.046. Neither change on its own improved both periods.

The selected variant begins with minimum variance, uses within-date action comparisons and requires a separate past-data cost-aware score to prefer each proposed trade to holding. Keeping the same critic and initialization and turning on just this last requirement raised Sharpe from 0.538 to 0.609 in validation and from 0.653 to 0.668 in development. Average weekly traded wealth fell from 5.52% to 0.48% and from 7.03% to 0.39%, respectively. Initialization mattered too. With that trading rule but without the mandated minimum-variance first decision the Sharpe ratios were 0.528 and 0.502. The selected rule executed no subsequent trade in validation and only zero or one per seed in development. These differences measure interventions on these histories. The selected variant was chosen using both histories. [All variants](diagnosis_metrics.csv) · [Seed-level paths](diagnosis_paths.csv.gz)

## The extension

The research protocol was committed at `e92e1d4`. Selection and model code were published at `5e64377` before scoring the extension. It uses the same US industry vintage with 37 decisions from January 2 through September 11, 2026. Returns run through September 18 and all labels mature by September 25. Each policy starts from equal weights and pays for its own initial trade. All fits use labels matured before January 1, 2026.

| Net excess-return Sharpe at 10 bp per dollar traded | Validation | Development | 2026 extension |
| --- | ---: | ---: | ---: |
| Original sequential all-action FQI | 0.486 | 0.628 | 0.647 |
| Selected repair | 0.609 | 0.668 | 0.859 |
| Initial minimum variance, then hold | 0.609 | 0.758 | 0.859 |
| Weekly minimum variance | 0.529 | 0.589 | 0.907 |
| Direct optimizer over the same menu | 0.664 | 0.436 | 0.660 |
| Direct optimizer over the capped simplex | 0.541 | 0.588 | 1.198 |
| Executed-only sequential FQI | 0.474 | 0.525 | 0.915 |

The extension's Sharpe improvement over the original was 0.212, with a 95% paired 13-week block interval of −0.812 to +1.297. This short record has few effectively independent blocks. Every seed bought the starting portfolio and then held for 36 decisions. Shuffling all post-initialization actions therefore produced exactly the same return path. These data identify the implemented repair as a largely passive rule. They provide no financial basis for a claim that it outperforms the stronger controls. [Extension comparisons](extension_contrasts.json) · [Return paths](extension_paths.csv.gz)

## Reproduction on the pinned data

Install the [Mac dependencies](../../requirements-mac.txt) and run from the repository root with the documented public snapshot. The profile writes an original-pilot replica to the specified output path. The diagnosis stage checks each baseline action and each weekly ledger field against the archive before selecting a candidate. The extension reads the selected policy from disk. The follow-up script uses only the older two periods.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python agent/profile_weekly.py --out agent/runs/diagnostic_profile
python agent/weekly_repair.py diagnosis
python agent/weekly_repair.py extension
python agent/repair_followup.py
python -m pytest -q tests agent/test_weekly.py agent/test_weekly_repair.py
```
