# Reproducing the agent benchmark

## Quick check

With Python and NumPy available, change into agent_benchmark and run:

    python validate.py
    python summarize.py

Reference run used Python 3.14.2 and NumPy 2.5.2 on CPU. No GPU, external account or network access is required. Earlier experiments with Matplotlib are documented in final_information_paper/REPRODUCE.md.

## Full rerun

    python benchmark.py development
    python benchmark.py confirmation
    python reserve.py
    python dqn.py
    python attribution.py
    python sensitivity.py
    python historical.py
    python smoothing.py
    python transfer.py
    python query_value.py
    python validate.py
    python summarize.py

The first two commands reproduce the raw-label exploration and first confirmation. The primary tabular contrasts use the later paired reserve runs. DQN uses its own paired seeds. The protocol records the order of exploratory changes and subsequent checks. It is a local experiment record. The research histories permit chronological replay but are revised data vintages.

## Using the feedback with an agent

Call local_reward_curve in hedge_feedback.py when a payoff pair for a purchased signal matures. Inputs are the current return, realized payoff of the specified continuation, conditional return mean, risk aversion and feasible holdings. The output is a vector of objective labels in basis points. Train the terminal allocation head for that reading on each entry. Keep the query transition factual. Score or train the baseline on the entry indexed by its executed holding. The formula assumes an exogenous return and continuation and the common-mean restrictions in the paper. The optional linear-term centering requires reading-invariant means. The historical experiment instead calls realized_score_curve with past pooled means to measure its explicitly declared realized utility.

## Output keys and interpretation

- reserve_raw.npz and reserve_corrected.npz contain independent-path losses with keys of the form market.coverage.agent.augmentation.episodes. Online agents use “online” for coverage. An augmentation flag of 1 indicates training on all seven terminal actions. Offline runs also contain a structured moment planner. Lower loss is better.
- neural.npz uses market.centering.augmentation.episodes. paired_summary.json contains factual mean, reconstructed mean, paired improvement and its normal-approximation 95% half-width, in that order.
- attribution.npz stores total, query-choice and remaining allocation loss on each primary path; attribution.json reports the corresponding means. blind_all trains on all centered holdings with the continuation covariance omitted and is evaluated on the same full objective.
- shift_confirmation.npz contains five rows per mean shift: factual, raw reconstruction, hard centering, screened centering, soft shrinkage. Columns are independent training paths. The auxiliary observation model uses two draws per hidden type.
- historical_results.json contains paired US replay results in the order number of months, change, bootstrap interval, factual mean and reconstructed mean. Higher realized scores are better. smoothing_results.json gives reconstructed mean, factual mean and difference for each US portfolio and averaging setting.
- regional_scores.npz contains the underlying date-level paired scores. regional_results.json reports method and region, plus the equally weighted regional endpoint and fixed controls. Monthly source archives from the French Data Library are in regional_data. Inputs to the US replay are in synthesis_nov10 and stage_06_experiments/data.
- query_results.json compares a learned query with a uniform query at deployment using the same reconstructed downstream allocation map. Intervals are circular block-bootstrap percentiles. These diagnostic comparisons were specified after the primary experiments.
