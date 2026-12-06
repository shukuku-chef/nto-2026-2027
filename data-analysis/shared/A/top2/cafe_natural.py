from cafe_cold import folder,daily,rows,pd,wape,np,cold,fixed_pair,shops,annotate
import json
from pathlib import Path
if __name__=='__main__':
    records=[]
    for group,ds,h in [('month','2026-08-30',31),('late','2026-09-20',10),*[('main',ds,14) for ds in ['2026-09-02','2026-09-09','2026-09-16']],*[('week',str(t.date()),7) for t in pd.date_range('2026-08-26',periods=5,freq='7D')]]:
        end=pd.Timestamp(ds);tr=daily(rows[rows.date<=end]);va=daily(rows[(rows.date>end)&(rows.date<=end+pd.Timedelta(days=h))]);base=fixed_pair(tr,va,end)[1]
        unknown=~va.shop_id.isin(tr.loc[tr.open,'shop_id'])
        for m in ['B_7_v1','neighbors','half']:
            p=np.array(base)
            if m!='B_7_v1' and unknown.any():
                cc=cold(tr,va[unknown],'neighbors')
                p[unknown]=cc if m=='neighbors' else (base[unknown]+cc)/2
            records.append(dict(window=group,date=ds,mode=m,wape=wape(va.revenue,p),opens=int(sum(unknown&va.open))))
    d=pd.DataFrame(records);d.to_csv(folder/'cafe_natural.csv',index=False)
    print(d.groupby(['window','mode']).wape.mean())
