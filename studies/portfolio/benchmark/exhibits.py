"""Build publication exhibits from timestamped panel scores."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
paper=ROOT.parent
r=json.loads((ROOT/"summary.json").read_text())
p=np.load(ROOT/"paths.npz")
panels=("BM","OP","INV")
names={"EW":"Equal weight","IV":"Inverse volatility","GMV":"Minimum variance","Direct":"Direct MV hedge",
       "Unconditional":"Unconditional ranking"}
for agent in ("FQI","Q"):
    for n in (0,120):
        for arm in ("one","all"):
            names[f"{agent}-{n}-{arm}"]=f"{agent}, "+("pooled" if n else "cellwise")+", "+arm

def table(path, columns, header, rows):
    tex = [r"\begin{tabular}{"+columns+"}",r"\toprule",header+r" \\",r"\midrule"]
    tex.extend(" & ".join(row)+r" \\" for row in rows)
    tex.extend([r"\bottomrule",r"\end{tabular}"])
    (paper/"sections"/path).write_text("\n".join(tex)+"\n")

rows=[]
panelrows=[]
for k in r["pooled"]:
    s=r["pooled"][k]
    rows.append([names[k],f'{s["score"]:.2f}',f'{s["gross_pct"]:.2f}',f'{s["net_pct"]:.2f}',f'{s["net_sharpe"]:.3f}',f'{s["l1"]:.3f}'])
    panelrows.append([names[k],*[f'{r["summary"][panel+"_"+k]["score"]:.2f}' for panel in panels]])
table("net_table.tex","lrrrrr",r"Policy & Score & Gross (\%) & Net (\%) & Net Sharpe & Traded",rows)
table("panel_table.tex","lrrr","Policy & Size/value & Size/profitability & Size/investment",panelrows)

fig,axes=plt.subplots(1,2,figsize=(9.1,3.55),gridspec_kw={"width_ratios":[1,1.04]},layout="constrained")
colors=["#228175","#214f78"]
for i,(key,v) in enumerate(r["comparisons"].items()):
    y=3-i
    axes[0].plot(v[1:], [y,y],color=colors[i//2],lw=2)
    axes[0].scatter(v[0],y,color=colors[i//2],s=37)
axes[0].set_yticks([3,2,1,0],["FQI, cellwise","FQI, pooled","Q, cellwise","Q, pooled"])
axes[0].axvline(0,color=".45",lw=.7)
axes[0].set(xlabel="Reconstructed minus executed (bp)",xlim=(-5,145),ylim=(-.6,3.6),title="Gain from allocation feedback")
for i,key in enumerate(["EW","IV","FQI-120-all","Q-120-all","Direct","Unconditional","GMV"]):
    axes[1].barh(i,r["pooled"][key]["score"],color=colors[0] if "all" in key else ".67")
axes[1].set_yticks(range(7),["Equal weight","Inverse volatility","Pooled FQI","Pooled Q","Direct hedge","Unconditional","Minimum variance"])
axes[1].set(xlabel="Gross objective score (bp)",title="Absolute performance")
for ax in axes:
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(axis="y",length=0,labelsize=9)
    ax.grid(axis="x",lw=.35,alpha=.5)
    ax.set_axisbelow(True)
fig.savefig(paper/"figures"/"market_comparison.pdf",bbox_inches="tight")
plt.close(fig)
