from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
paths = np.load(root/'dynamic_paths.npz')
cert = json.loads((root/'certificates.json').read_text())
fig, axes = plt.subplots(1, 2, figsize=(8,3.0), constrained_layout=True)
sizes=[256,1024,4096]
for ax, market, heading in zip(axes,['heterogeneous','null'],['Quality differs by state','Both sensors are uninformative']):
    y=np.array([paths[f'{market}_{n}_12'].mean(1) for n in sizes])
    for j,label,style in [(0,'Learned','o-'),(1,'Random','s--'),(2,'Fixed','^:')]:
        ax.plot(sizes,y[:,j],style,label=label,markersize=4)
    if market=='heterogeneous':
        ax.plot(sizes,[cert[str(n)]['mean_upper'] for n in sizes],'d-.',label='Certificate',color='#5b4866',markersize=4)
    ax.set(xscale='log',yscale='log',title=heading,xlabel='Observed transitions')
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xticks(sizes, labels=['256','1,024','4,096'])
    ax.grid(True,alpha=.18);ax.legend(frameon=False,fontsize=8)
axes[0].set_ylabel('Worst local deviation (objective bp)')
fig.savefig(root/'dynamic_learning.png',dpi=210)
