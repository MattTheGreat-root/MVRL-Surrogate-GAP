"""Ex post saddle gaps for five existing portfolio rules across three US panels."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PANELS = ("BM", "OP", "INV")
RULES = ("EW", "IV", "GMV", "FQI-120-all", "Q-120-all")


def main():
    with np.load(ROOT / "paths.npz") as paths:
        dates = paths["dates"]
        utilities = np.stack([
            np.column_stack([paths[f"{panel}_{rule}"][:, 0] for rule in RULES])
            for panel in PANELS
        ], axis=-1)
    assert utilities.shape == (190, 5, 3)
    losses = utilities[:, [2], :] - utilities
    average = losses.mean(axis=0)
    # Focal pair: hold GMV and weight each panel equally.
    def gap(matrix):
        return matrix[2].max() - matrix.mean(axis=1).min()

    total = len(dates)
    years = dates // 100
    by_date = np.array([gap(matrix) for matrix in losses])
    by_year = np.array([gap(losses[years == year].sum(axis=0)) for year in np.unique(years)])
    levels = [gap(average), by_year.sum() / total, by_date.mean()]
    assert np.all(average >= -1e-10)
    assert np.all(np.diff(levels) >= -1e-10)
    np.testing.assert_allclose(by_date, -losses.mean(axis=2).min(axis=1), atol=1e-10)
    report = dict(rules=RULES, panels=PANELS, dates=[int(dates[0]), int(dates[-1])],
                  average_agent_shortfall_bp=average.tolist(),
                  full_window_gap_bp=float(levels[0]), calendar_year_gap_bp=float(levels[1]),
                  monthly_gap_bp=float(levels[2]), strictly_positive_months=int((by_date > 1e-10).sum()))
    (ROOT / "panel_gap.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
