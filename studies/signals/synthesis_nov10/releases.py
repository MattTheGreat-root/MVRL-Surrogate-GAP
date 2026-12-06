"""First-release G.17 at month end, followed by two future monthly payoffs."""
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET
import datetime as dt
import calendar,re,json,sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'stage_06_experiments'))
from run_historical import first_monthly_block, ROOT

def month(y,m):return y*12+m-1
def datestr(k):return f'{k//12:04}-{k%12+1:02}'
def data():
    with ZipFile(HERE/'ipt.xlsx') as z:
        strings=[''.join(t.text or '' for t in s.iter('{*}t')) for s in []]
        strings=[''.join(t.text or '' for t in s.findall('.//{*}t')) for s in ET.fromstring(z.read('xl/sharedStrings.xml'))]
        rows=ET.fromstring(z.read('xl/worksheets/sheet2.xml')).findall('.//{*}row')
        releases={}
        for row in rows:
            vals={}
            for c in row:
                val=c.findtext('{*}v')
                if val is not None:vals[c.get('r')[0]]=strings[int(val)] if c.get('t')=='s' else val
            if re.fullmatch(r'\d{4}:\d\d',vals.get('A','')):
                def num(k):
                    try:return float(vals[k])
                    except (ValueError,KeyError):return np.nan
                releases[month(*map(int,vals['A'].split(':')))]=(num('B'),num('D'))
    cal={}
    for name,yr,stamp in re.findall(r'^([A-Z][a-z]+) +(\d{4})\s+(\d{1,2}-[A-Za-z]+-\d{4})', (HERE/'release_dates.html').read_text(),re.M):
        idx=month(int(yr),list(calendar.month_name).index(name));cal[idx]=dt.datetime.strptime(stamp,'%d-%B-%Y').date()
    industry=first_monthly_block(ROOT/'data/5_Industry_Portfolios.txt',5)
    fac=first_monthly_block(ROOT/'data/F-F_Research_Data_Factors.txt',4)
    out=[]
    for t in range(month(1980,1),month(2025,11)):
        def key(i):return 100*(i//12)+i%12+1
        if t not in cal or t-1 not in releases:continue
        cutoff=dt.date(t//12,t%12+1,calendar.monthrange(t//12,t%12+1)[1])
        if cal[t]>cutoff:continue
        first,third=releases[t-1]
        if not np.isfinite(first):continue
        x=industry[key(t+1)]-fac[key(t+1)][3]
        y=.5*fac[key(t+2)][0]
        out.append((t,first,third,fac[key(t)][0]>=0,x,y,cal[t].isoformat()))
    return out

def replay(rows):
    records=[];history=[];previous=[];spent=False;quarter=-1
    for i,(t,first,third,cheap,x,y,event) in enumerate(rows):
        known=[a for a in rows[:i] if a[0]+2<=t]
        if len(known)<36:continue
        def features(a):
            xx=a[4];yy=a[5]
            return np.array([xx,np.ones(5)*yy,xx*xx,xx*yy])
        feats=np.array([features(a) for a in known])
        base=feats.mean(0)
        h=np.array([a[3]==cheap for a in known])
        g=np.array([a[1]>=0 for a in known])
        cheapfit=(feats[h].sum(0)+24*base)/(h.sum()+24)
        def coeff(v):
            m,tail,m2,xy=v
            return m-12*(xy-m*tail),np.maximum(.0001,m2-m*m)
        def action(v):
            l,var=coeff(v);return np.clip(l/(12*var),-1,1)
        u=action(cheapfit);values=[];actions=[]
        for bit in (False,True):
            mask=h&(g==bit)
            fit=(feats[mask].sum(0)+24*cheapfit)/(mask.sum()+24)
            a=action(fit);l,var=coeff(fit)
            values.append((mask.sum()+1)/(h.sum()+2)*np.mean((a-u)*(l-6*var*(a+u))))
            actions.append(a)
        value=sum(values);a=actions[int(first>=0)]
        def loss(w):
            return np.mean(6*(w*(x-base[0])+(y-base[1]))**2-w*x)
        l0,l1=loss(u),loss(a)
        if t//3!=quarter:spent=False;quarter=t//3
        trigger=not spent and (t%3==2 or (len(previous)>=24 and value>np.quantile(previous[-120:],2/3)))
        spent|=trigger
        previous.append(value)
        records.append(dict(month=t,date=datestr(t),release=event,first=first,third=None if not np.isfinite(third) else third,
                            cheap=int(cheap),review=int(trigger),prospective=value,off=l0,on=l1))
    return records
if __name__=='__main__':
    rows=data();out=replay(rows)
    assert replay(rows[:200])==out[:len(replay(rows[:200]))]
    groups={}
    for r in out:
        if r['month']>=month(1990,1):groups.setdefault(r['month']//3,[]).append(r)
    complete=[rs for rs in groups.values() if len(rs)==3]
    scores=[];chosen=[]
    for rs in complete:
        l=np.array([r['off'] for r in rs]);delta=np.array([r['on']-r['off'] for r in rs])
        pick=np.array([r['review'] for r in rs]);assert pick.sum()==1
        scores.append([0,delta.mean()/3,*list(delta/3),delta@pick/3,delta.mean()]);chosen.extend(rs)
    score=np.array(scores)*10000
    diff=score[:,5]-score[:,1]
    rng=np.random.default_rng(81102);n=len(diff)
    idx=(rng.integers(n,size=(4000,(n+3)//4,1))+np.arange(4))%n
    ci=np.quantile(diff[idx.reshape(4000,-1)[:,:n]].mean(1),[.025,.975])
    both=[r for r in chosen if r['third'] is not None]
    result=dict(months=len(chosen),start=chosen[0]['date'],end=chosen[-1]['date'],third_count=len(both),sign_match=np.mean([(r['first']>=0)==(r['third']>=0) for r in both]),
                loss_minus_never_bp=dict(zip(['never','random_expected','first','second','last','learned','always'],score.mean(0))),learned_minus_random_block_interval=list(ci))
    print(json.dumps(result,indent=2))
    (HERE/'release_results.json').write_text(json.dumps(result,indent=2))
    (HERE/'replay_rows.json').write_text(json.dumps(chosen))
