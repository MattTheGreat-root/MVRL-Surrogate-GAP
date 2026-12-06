from pathlib import Path
import json,re
import numpy as np
from experiment_core import RollingMoments,plan

ROOT=Path(__file__).parent


def first_monthly_block(path, columns):
    rows={}; started=False
    for line in path.read_text().splitlines():
        bits=line.split()
        if bits and re.fullmatch(r'\d{6}',bits[0]) and len(bits)==columns+1:
            if int(bits[0]) in rows: raise ValueError('Duplicate month in first block.')
            values=np.array([float(x) for x in bits[1:]])
            if np.any(np.isin(values,[-99.99,-999.])): raise ValueError('Missing observation.')
            rows[int(bits[0])]=values/100; started=True
        elif started:
            break
    if not rows: raise ValueError('Monthly data not found.')
    return rows


def causal_states(raw):
    return np.array([int(np.prod(1+raw[i-12:i].mean(axis=1))>=1) for i in range(12,len(raw)+1)])


def run():
    ind=first_monthly_block(ROOT/'data/5_Industry_Portfolios.txt',5)
    factors=first_monthly_block(ROOT/'data/F-F_Research_Data_Factors.txt',4)
    dates=np.array([x for x in sorted(ind.keys() & factors.keys()) if 197901<=x<=202512])
    expected=np.array([100*y+m for y in range(1979,2026) for m in range(1,13)])
    np.testing.assert_array_equal(dates,expected)
    raw=np.array([ind[x][:2] for x in dates]); rf=np.array([factors[x][3] for x in dates])
    returns=(1+raw)/(1+rf[:,None])-1
    z=causal_states(raw) # z[0] is January 1980; z[-1] is January 2026.
    dates=dates[12:]; returns=returns[12:]
    # Prefix invariance: changing future returns cannot change earlier states.
    altered=raw.copy(); altered[240:]=.4
    np.testing.assert_array_equal(causal_states(altered)[:229],causal_states(raw)[:229])
    horizon,burn,phi,limit,floor=6,120,10.,.5,1e-5
    methods=['expanding','window_8','window_24','frozen','myopic_24','fixed_25_25']
    capacities=[None,48,144,None,144,None]
    estimators=[RollingMoments(2,2,2.,c) for c in capacities]
    for i in range(burn):
        for e in estimators: e.observe(int(z[i]),returns[i],int(z[i+1]))
    total=len(returns)-burn
    assert total%horizon==0
    gross=np.zeros((total,len(methods))); turnover=np.zeros_like(gross)
    actions=np.zeros((total,len(methods),2)); last_holdings=np.zeros((len(methods),2))
    default_counts=np.zeros(len(methods),dtype=int); policies=[None]*len(methods)
    for n,start in enumerate(range(burn,len(returns),horizon)):
        for m,name in enumerate(methods):
            if name=='fixed_25_25':
                policies[m]=np.full((horizon,2,2),.25)
            elif name!='frozen' or n==0:
                fitted=estimators[m].snapshot()
                if np.linalg.eigvalsh(fitted.covariance).min()>=floor/2:
                    policies[m]=plan(fitted,horizon,phi,limit,myopic=name=='myopic_24')
                else:
                    policies[m]=np.zeros((horizon,2,2)); default_counts[m]+=1
        for t in range(horizon):
            i=start+t; out=i-burn
            for m in range(len(methods)):
                action=policies[m][t,z[i]]
                actions[out,m]=action
                turnover[out,m]=np.abs(action-last_holdings[m]).sum()
                gross[out,m]=action@returns[i]
                last_holdings[m]=action*(1+returns[i])
            for e in estimators: e.observe(int(z[i]),returns[i],int(z[i+1]))
    rows=[]
    for m,name in enumerate(methods):
        row={'method':name,'mean_monthly_turnover':float(turnover[:,m].mean()),'default_mandates':int(default_counts[m])}
        for bps in [0,5]:
            pnl=gross[:,m]-bps/10000*turnover[:,m]
            terminal=pnl.reshape(-1,horizon).sum(axis=1)
            row[f'utility_{bps}bps']=float(terminal.mean()-phi*terminal.var(ddof=1))
            row[f'annualized_pnl_mean_sd_ratio_{bps}bps']=float(np.sqrt(12)*pnl.mean()/pnl.std(ddof=1))
            row[f'mean_mandate_pnl_{bps}bps']=float(terminal.mean())
        rows.append(row)
    result=dict(start=int(dates[burn]),end=int(dates[-1]),months=total,mandates=total//horizon,
                burn_in_start=198001,burn_in_end=198912,horizon=horizon,phi=phi,assets=['Cnsmr','Manuf'],
                evaluated_state_counts=np.bincount(z[burn:-1],minlength=2).tolist(),rows=rows,
                data_vintage='202609 CRSP data, downloaded 2026-11-01',
                limitations='Revised data; research portfolios; proxy regimes not verified Markov; no oracle alignment/tracking metrics; descriptive comparison, no significance claim.')
    (ROOT/'historical_results.json').write_text(json.dumps(result,indent=2)+'\n')
    np.savez_compressed(ROOT/'historical_paths.npz',dates=dates[burn:],gross=gross,turnover=turnover,actions=actions)
    print(json.dumps(result,indent=2))


if __name__=='__main__': run()
