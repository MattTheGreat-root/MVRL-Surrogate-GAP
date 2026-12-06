# Replicating the portfolio and signal studies

The monthly portfolio benchmark evaluates 25 size/value, size/profitability and size/investment portfolios on 190 common decision dates, January 2010 through October 2025. All methods use the same return histories. Read the [design record](portfolio/benchmark/design.md) for action timing, feedback, dates, fees and seed pairing. The [net performance table](portfolio/sections/net_table.tex) distinguishes the mandate score from the Sharpe ratio of the investable allocation leg.

From the repository root, in a separate Python environment with the [reference dependencies](portfolio/benchmark/requirements.txt), run:

```sh
cd studies/portfolio/benchmark
python run.py
python check.py
python query_attribution.py
python panel_gap.py
python temporal_comparison.py
python recurrent.py
python joint_certificate.py
python stress_certificate.py
python feedback_identification.py
python exhibits.py
python appendix_tables.py
```

The six archived monthly inputs have provider URLs and SHA-256 digests in [input_manifest.json](portfolio/benchmark/input_manifest.json). The industry experiment uses a separate factor vintage. Running the scripts regenerates the outputs in place. The saved date-level paths support paired comparisons across methods. The random seeds vary what the learner observes on a shared market history.

For the earlier signal experiments, use the [agent benchmark instructions](signals/agent_benchmark/REPRODUCE.md) and [dynamic observation instructions](signals/final_information_paper/REPRODUCE.md). These include the delayed-label replay, regional tests, learning curves and independent checks on the reward identities. The 40 PPO training checkpoints from the allocation study are under [ppo-final](../results/rl-extension/ppo-final), paired by seed and market persistence. Each ZIP is a Stable-Baselines3 model, alongside the compact NPZ policy and critic used by the numerical checks. The [original allocation study](../README.md#original-allocation-study) contains the certificate, policy-learning and covariance-estimation experiments.
