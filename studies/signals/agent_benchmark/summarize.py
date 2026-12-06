import json
import numpy as np
from benchmark import ROOT
def stats(factual,full):
    delta=factual-full
    return [round(float(x),4) for x in (factual.mean(),full.mean(),delta.mean(),1.96*delta.std(ddof=1)/np.sqrt(len(delta)))]
out={}
for split in ('development','confirmation','reserve_raw','reserve_corrected'):
    with np.load(ROOT/(split+'.npz')) as f:
        out[split]={k:stats(f[k],f[k.replace('.0.','.1.')]) for k in f if '.0.' in k}
with np.load(ROOT/'neural.npz') as f:
    out['neural']={}
    for k in f:
        case,c,a,t=k.split('.')
        if a=='0':out['neural'][k]=stats(f[k],f[f'{case}.{c}.1.{t}'])
(ROOT/'paired_summary.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    for source in ('reserve_raw','reserve_corrected','neural'):
        for key,v in out[source].items():
            if key.startswith('informative.') and key.endswith('1024') and not ('missing' in key or 'skewed' in key):print(source,key,v)
