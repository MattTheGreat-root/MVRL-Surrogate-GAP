from historical import market_rows,run,ROOT
import json,numpy as np
if __name__=='__main__':
    result={}
    for sec in [None,0,1,2,3,4]:
        rows=market_rows(sec)
        for smooth in (False,True):
            a=run(rows,True,True,average=smooth);b=run(rows,True,False,average=smooth)
            d=a[:,1]-b[:,1]
            result[f'{sec}_{int(smooth)}']=[a[:,1].mean(),b[:,1].mean(),d.mean()]
    print(result)
    (ROOT/'smoothing_results.json').write_text(json.dumps(result,indent=2))
