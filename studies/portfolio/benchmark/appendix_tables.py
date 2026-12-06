"""Render the appendix contrasts from the archived primary benchmark estimates."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
summary = json.loads((root / "summary.json").read_text())
sensitivity = json.loads((root / "sensitivity.json").read_text())
methods = {"FQI-0": "FQI, cellwise", "FQI-120": "FQI, pooled",
           "Q-0": "Q, cellwise", "Q-120": "Q, pooled"}
controls = {"EW": "Equal weight", "IV": "Inverse volatility", "GMV": "Minimum variance",
            "Direct": "Direct MV hedge", "Unconditional": "Unconditional ranking"}
def interval(lo, hi):
    return f"$[{lo:.2f},{hi:.2f}]$"

def table(filename, fmt, headers, rows):
    lines = [r"\begin{tabular}{" + fmt + "}", r"\toprule", " & ".join(headers) + r" \\", r"\midrule"]
    lines.extend(" & ".join(row) + r" \\" for row in rows)
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (root.parent / "sections" / filename).write_text("\n".join(lines) + "\n")

rows = []
for key, label in methods.items():
    mean, lo, hi = summary["comparisons"][key]
    radius = summary["simultaneous_radius"]
    rows.append([label, f"{mean:.2f}", interval(lo, hi), interval(mean-radius, mean+radius),
                 f'{sensitivity[key]["first_half"]:.2f}', f'{sensitivity[key]["second_half"]:.2f}'])
table("paired_intervals.tex", "lrrrrr",
      ["Agent", "Gain", "Pointwise 95\\%", "Joint 95\\%", "Early", "Late"], rows)
rows = []
for key, label in controls.items():
    row = [label]
    for agent in ("FQI-120-all", "Q-120-all"):
        mean, lo, hi = summary["controls"][f"{agent}/{key}"]
        row.extend([f"{mean:.2f}", interval(lo, hi)])
    rows.append(row)
table("economic_controls.tex","lrrrr",["Comparator","FQI gain","95\\% interval","Q gain","95\\% interval"],rows)
rows = []
for key in ("FQI-0-all", "FQI-120-all", "Q-0-all", "Q-120-all"):
    agent, ref = [summary["pooled"][k] for k in (key,"GMV")]
    linear = (agent["gross_pct"]-ref["gross_pct"]) * 100 / 12
    score = agent["score"]-ref["score"]
    traded = agent["l1"]-ref["l1"]
    net = (agent["net_pct"]-ref["net_pct"]) * 100 / 12
    assert abs(net - linear + 10*traded)<1e-9
    rows.append([methods[key[:-4]],*[f"{v:.2f}" for v in (linear,linear-score,score,10*traded,net)]])
table("risk_components.tex","lrrrrr",
      ["Agent","Return","Risk charge","Utility","Cost","Net return"], rows)
