"""Score the same reconstructed allocation policy with learned and random queries."""
import json
import numpy as np
from benchmark import ROOT
from historical import market_rows, month, run
from transfer import read_rows, REGIONS, CUTOFF, describe

def run_queries():
    results={}
    series={}
    for region in ["US",*REGIONS]:
        rows=market_rows() if region=="US" else read_rows(region)
        cutoff=month(2000,1) if region=="US" else CUTOFF
        for name,online,average in [("Q",True,False),("averaged_Q",True,True),("FQI",False,False)]:
            pairs=[run(rows,online,True,average=average,cutoff=cutoff,uniform_eval=random) for random in [True,False]]
            np.testing.assert_array_equal(pairs[0][:,0],pairs[1][:,0])
            series[region+"_"+name]=np.stack([s[:,1] for s in pairs])
            results[region+"_"+name]=describe(*series[region+"_"+name])
    for name in ("Q","averaged_Q","FQI"):
        results["pooled_"+name]=describe(*np.mean([series[r+"_"+name] for r in REGIONS],axis=0))
    for outcome in results.values():
        outcome["uniform_query"]=outcome.pop("factual")
        outcome["learned_query"]=outcome.pop("reconstructed")
    return results
if __name__=="__main__":
    results=run_queries()
    (ROOT/"query_results.json").write_text(json.dumps(results,indent=2))
    for key,value in results.items():
        if key.startswith(("pooled","US")): print(key,value)
