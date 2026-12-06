"""Test the prior by removing each established store's entire training history."""
from forecast import *
from stress import fixed_pair
if __name__=='__main__':
    end=pd.Timestamp('2026-08-30')
    tr=daily(rows[rows.date<=end])
    va=daily(rows[(rows.date>end)&(rows.date<=end+pd.Timedelta('31 days'))])
    out=[]
    for id in shops.index:
        if not tr.loc[tr.shop_id==id,'open'].all():
            continue
        data=tr[tr.shop_id!=id]
        target=va[va.shop_id==id]
        a,b=fixed_pair(data,target,end)
        out.append(dict(shop=id,A=wape(target.revenue,a),B=wape(target.revenue,b),
                        sales=float(target.revenue.sum())))
    result=pd.DataFrame(out)
    result.to_json(here/'coldstart.json',orient='records',indent=2)
    print('leave_one_shop_out',len(result),int((result.B<result.A).sum()),
          np.average(result.A,weights=result.sales),np.average(result.B,weights=result.sales))
