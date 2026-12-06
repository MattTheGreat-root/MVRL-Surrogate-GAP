"""Chronological and hindsight comparisons of a pooled agent with minimum variance."""
import json

import numpy as np

from run import PANELS, ROOT, build_rows, evaluate, read_file

WINDOW = 12
MATURITY = 2
GMV = 2
AGENTS = ("FQI", "Q")


def select_agent(differences):
    """A positive trailing mean selects the RL arm. History ends at t minus MATURITY."""
    selected = np.zeros_like(differences, dtype=bool)
    for t in range(WINDOW + MATURITY - 1, len(differences)):
        end = t - MATURITY + 1
        selected[t] = differences[end - WINDOW:end].mean(axis=0) > 0
    return selected


def main():
    records = {agent: [] for agent in AGENTS}
    factors = read_file("F-F_Research_Data_Factors", ",Mkt-RF")
    with np.load(ROOT / "paths.npz") as paths:
        dates = paths["dates"]
        n = len(dates)
        for panel, name in PANELS.items():
            rows = [r for r in build_rows(name, factors) if r[0] >= 201001]
            np.testing.assert_array_equal([r[0] for r in rows], dates)
            scores = np.stack([r[3] for r in rows])
            for agent in AGENTS:
                key = f"{panel}_{agent}-120-all"
                actions = paths[key + "_holdings"]
                agent_scores = scores[np.arange(n)[:, None], actions]
                difference = agent_scores - scores[:, [GMV]]
                np.testing.assert_allclose(difference.mean(1), paths[key][:, 0] - paths[panel + "_GMV"][:, 0], atol=1e-9)
                selected = select_agent(difference)
                # Independently check the cutoff at every dated decision.
                for t in range(n):
                    mature = difference[(np.arange(n) + MATURITY <= t)]
                    expected = mature[-WINDOW:].mean(0) > 0 if len(mature) >= WINDOW else np.zeros(actions.shape[1], bool)
                    np.testing.assert_array_equal(selected[t], expected)
                switch_actions = np.where(selected, actions, GMV)
                switched, investment = evaluate(rows, switch_actions)
                switch_gain = switched[:, 0] - scores[:, GMV]
                np.testing.assert_allclose(switch_gain, (selected * difference).mean(1), atol=1e-9)
                positive = np.maximum(difference, 0)
                fixed = np.maximum(difference.mean(0), 0)
                cancellation = positive.mean(0) - fixed
                assert cancellation.min() >= -1e-10
                records[agent].append(dict(
                    full=difference.mean(), monthly_oracle=positive.mean(), fixed_oracle=fixed.mean(),
                    cancellation=cancellation.mean(), selected=selected.mean(),
                    switched=switch_gain, net_sharpe=investment["net_sharpe"],
                    gmv_sharpe=evaluate(rows, np.full((n, 1), GMV))[1]["net_sharpe"],
                ))

    # Shared 12-month circular blocks for the paired, date-averaged gross score.
    rng = np.random.default_rng(3444)
    starts = rng.integers(n, size=(4000, (n + 11) // 12, 1))
    indices = ((starts + np.arange(12)) % n).reshape(4000, -1)[:, :n]
    result = {}
    for agent, panels in records.items():
        series = np.mean([r["switched"] for r in panels], axis=0)
        summary = {k: float(np.mean([r[k] for r in panels])) for k in panels[0] if k != "switched"}
        summary["switch_gain"] = float(series.mean())
        summary["switch_interval"] = np.quantile(series[indices].mean(1), [.025, .975]).tolist()
        result[agent] = summary
    (ROOT / "temporal_comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
