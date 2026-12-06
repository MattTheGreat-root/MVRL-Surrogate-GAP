import json
from pathlib import Path
import numpy as np
from feedback import run,NAMES
HERE=Path(__file__).resolve().parent
r=np.sqrt(.75)
# Enumerate joint observational probabilities in the two candidate context types.
for signal in (0,1):
    submeans=np.array([r,-r]) if signal==0 else np.zeros(2)
    np.testing.assert_allclose(((1+submeans)/2).mean(),.5)
    np.testing.assert_allclose(np.mean(1-submeans**2),.25 if signal==0 else 1)
    np.testing.assert_allclose(submeans.mean(),0)
np.testing.assert_allclose(.5*.25*(.4-.16)**2+.5*(.1-.16)**2,.009)
results={}
def summarize(v):
    z=v.mean(axis=1)
    delta=z[2]-z[3]
    return dict(loss=dict(zip(NAMES,z.mean(axis=1))),random_minus_payoff=float(delta.mean()),paired_mc_halfwidth=float(1.96*delta.std(ddof=1)/np.sqrt(len(delta))))
with np.load(HERE/'feedback.npz') as f:
    assert all(np.isfinite(a).all() for a in f.values())
    for k,a in f.items():results[k]=summarize(a)
    for c in ['pure_hedge','common']:
        np.testing.assert_array_equal(f[c+'_0_1'][2:],f[c+'_12_0'][2:])
        np.testing.assert_array_equal(f[c+'_12_0'][0],f[c+'_12_0'][1])
reserve=run('pure_hedge',12,.25,2048,671302)
results['fresh_2048']=summarize(reserve)
(HERE/'feedback_results.json').write_text(json.dumps(results,indent=2)+'\n')
print(results['fresh_2048'])
