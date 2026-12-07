# US portfolio learning implementation handoff

Updated 7 December 2026. **Use public US market data only.** This is the current implementation brief for *What to Observe and How to Hedge*. The first long Mac run is complete. Begin with its saved policies. The objective is a reproducible improvement on US portfolios after fees, under the same information and execution rules as strong US controls. No paid compute is authorized. The user launches long runs after receiving a tested command and timing estimate.

## What the US run established

The submitted input was `agent/runs/public_neural_20k/metrics.csv`. Of the 117 records, 39 are US records: 13 methods × seeds 11, 23 and 47. The six neural methods have 18 saved checkpoints. We recomputed all reported metrics from weekly returns and reloaded all 18 policies. Every neural action and ledger component matched the saved paths. A portable [US run archive](results/us_neural_20k/us_run.zip) contains the 39 paths, 18 checkpoints, US metrics and the original run configuration. [Audit script](audit_us_20k.py) · [Seed-level metrics](results/us_neural_20k/seed_metrics.csv) · [Paired contrasts](results/us_neural_20k/contrasts.csv)

All methods saw the same US 49-industry return panel, eight feasible choices for menu policies, and a weekly self-financing ledger with 10 bp per dollar traded. The direct full-simplex optimizer is a separate, more flexible control. The neural fits used 20,000 Adam updates each and only two-leg training labels mature before 1 January 2008. Policies were frozen for 311 evaluation weeks in 2008–2013. The endpoint below is the mean of three seed-specific annualized net excess-return Sharpes. All seeds share the same dated market outcomes.

| US method | Net Sharpe | Weekly mandate score, bp | Mean weekly wealth traded |
| --- | ---: | ---: | ---: |
| Direct cost-aware optimizer over the same menu | 0.664 | 4.72 | 0.64% |
| Buy initial minimum variance and hold | 0.609 | 4.26 | 0.48% |
| Linear sequential FQI, all / executed labels | 0.543 / 0.472 | 0.80 / −1.29 | 14.97% / 16.84% |
| Direct capped-simplex optimizer | 0.541 | 0.95 | 0.59% |
| Neural sequential FQI, executed labels | 0.531 | 0.03 | 14.43% |
| Weekly minimum variance | 0.529 | 1.80 | 5.17% |
| Neural sequential FQI, same executed label repeated | 0.520 | −0.37 | 14.41% |
| Neural sequential FQI, all action labels | 0.466 | −4.49 | 9.97% |
| Equal weight / neural random single label | 0.463 / 0.462 | −13.28 / −4.86 | 1.68% / 8.97% |
| One-step neural critic, all labels | 0.450 | −4.08 | 17.52% |
| Neural sequential FQI, extra weight on paired errors | 0.438 | −6.45 | 7.99% |

**The effect of additional feedback changed sign across model classes.** Linear FQI gained 0.071 Sharpe over its executed-only version (pointwise 95% paired interval 0.001 to 0.149). Neural FQI lost 0.065 (−0.178 to 0.044); all three seed-level differences were negative. Its gap to the same-menu optimizer was −0.198 (−0.344 to −0.063). Intervals use 10,000 circular 13-week block replicates with dates resampled jointly across seeds. These are exploratory development comparisons without multiple-comparison adjustment.

**Fees alone cannot explain the neural reversal.** Removing realized fees from the exact same positions gives gross Sharpe 0.496 for all labels versus 0.573 for executed-only, even though the all-label variant traded less. Among all-label seeds the hold share ranged from 22.8% to 94.2%. The cause of the policy differences remains open. The repeated-executed control and executed-only also produced slightly different outcomes despite the nominally equivalent objective; quantify numerical divergence before attributing small gaps to information. [Full averages including same-path gross results](results/us_neural_20k/mean_metrics.csv)

## Evidence to carry forward

- On the earlier monthly US benchmark, pooled tabular FQI and incremental Q gained 88.4 and 82.6 objective bp from all-holdings feedback. Their net Sharpes were 0.852 and 0.829 against minimum variance at 0.937. The narrower matched-learner result remains relevant. [Monthly experiments](../studies/README.md)
- The earlier annually refitted weekly pilot and the current frozen-fit experiment use different refitting schedules. In the annual study the selected repair largely reproduced a passive initial hedge; it held for all subsequent decisions on the 37 previously reserved 2026 weeks. The user has seen those outcomes. The 2008–2013, 2014–2025 and early 2026 US industry windows are development evidence for future redesigns. [Repairs and trade-veto tests](results/weekly_repair/README.md)
- A low-variance action difference is useful only if the learner can rank trades before returns are known. Ratios measured across all dates do not establish that conditional advantages are predictable. The existing paper reports reward alignment and a matched feedback test. Keep any proposed active agent out of the paper until it earns the economic claim. Keep historical artifacts and losses reproducible.

## First implementation ticket

1. **Start from the 18 checkpoints.** For seeds 11, 23 and 47, collect three common sets of decision states per date: executed-only policy holdings, all-label policy holdings, and the passive initial hedge's holdings. Score all eight actions from each common state with each frozen critic, using its own saved scaler. Verify that scoring from its own states reproduces its logged actions. This separates action disagreement at identical inputs from differences due to the positions already held.
2. **Measure the failure at the decision.** Save predicted trade-minus-hold advantages and realized paired net advantages. For one-step critics use the one-week mandate label after both payoff legs mature. For sequential critics also veto just the proposed trade and resume the same frozen policy for 4 and 13 weeks with candidate-specific holdings and fees. Divide critic outputs by 100 before comparing units to decimal rewards. Discount mandate rewards at 0.95 for sequential diagnostic targets and report compounded net wealth separately. Identify the endpoint convention and bootstrap calendar blocks jointly across seeds. Log prediction-bin calibration, action agreement, top-action margin, support relative to training states, turnover and trade share. A one-week payoff alone cannot validate a long-horizon Q estimate.
3. **Run a matched intervention using the diagnosis.** First compare linear versus neural critics for both label rules at identical dates, features, fee, reward, admissible actions and fixed refit schedule. The four saved paths already provide the performance cells. If action differences overfit, compare frozen linear FQI with a neural residual over that linear value, initialized at zero, and evaluate whether the residual adds value. If only the maximized continuation term fails, compare single-max and double-Q targets from identical data and update budgets. If model-state coverage fails, test a coverage-aware backup. Run the least complicated intervention justified by the measured failure. Give the same full-feedback information to the direct planner and a one-step supervised model. Report every run and include a passive-equivalence and fee check.
4. **Only then use more seeds or new panels.** Seeds 71 and 97 can check training sensitivity on this known period. Additional seeds do not create new market history. On US public benchmarks, prioritize the pre-specified NYSE(O), NYSE(N) and DJIA files in [the pinned OLPS manifest](olps_snapshot.json). Reproduce the original daily wealth and fee convention before running a learner. They are historical benchmark panels with selection and survivor limitations. They generally lack the factor columns of our industry data. Use shared price-derived inputs for all methods in a separate protocol, or verify exact dated factor alignment. A North America aggregate is outside the US-only scope. For any further held-back public US panel, document overlap with previously inspected returns and freeze the model and primary comparisons before inspecting results.
5. **Decide on publication with two tests.** For the ML claim, compare with matched learners and equally informed active competitors at fixed dates, optimizer budgets and tuning budgets. For economic performance, beat the same-menu cost-aware optimizer and the prespecified passive hedge after costs across held-back US benchmark families, with uncertainty, a materiality threshold fixed before scoring, and nontrivial decisions distinguishable from passive holdings. A useful proposed threshold from the earlier plan is +0.05 net Sharpe; it is a proposal for a future protocol, not a result or a threshold fit to this table. Keep the 0.664 figure as the measured hurdle on this particular development window. Every new panel needs its own benchmarks.

## Run instructions and publication record

The repository is MattTheGreat-root/MVRL-Surrogate-GAP. In the existing Mac checkout use its .venv. The original implementation and public-only benchmark design are available at revision 297400c. New jobs must explicitly specify US industries. The historical runner also supports other markets for reproducing earlier work.

```sh
# Recheck the completed local run without fitting any agent.
.venv/bin/python agent/audit_us_20k.py

# Optional, after diagnosis: only the two additional training seeds, on US data.
.venv/bin/python agent/public_neural.py --regions US_industries --seeds 71 97 --updates 20000 --output agent/runs/us_neural_20k_extra_seeds
```

For another checkout, unzip the [US run archive](results/us_neural_20k/us_run.zip) into an empty directory, supply its path to `audit_us_20k.py --source`, and use the pinned public industry/factor input vintage. The original Mac has that vintage cached. On the prior CPU calibration the optional two-seed job projects to about 1.4 minutes of neural training, plus baseline evaluation and I/O. It has not been launched as part of this handoff. The next substantive experiment is the matched-state diagnosis above.

## First message for the new implementation chat

> Read agent/US_IMPLEMENTATION_HANDOFF.md. Use public US data only. The first 20k run is complete and verified. Begin with the saved checkpoints and implement the matched-state trade-versus-hold diagnosis. Explain why the feedback effect reverses between the linear and neural learners only to the extent that controlled tests support it. Test one targeted repair against the direct optimizer and the initial passive hedge. Preserve the existing run, use common data and fees, and prepare any long Mac runs for me to launch. Keep unsupported agent claims out of the paper.
