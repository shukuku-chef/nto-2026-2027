"""Check partially pooled levels on old and additional cutoff dates."""
from forecast import *
grid={
 'balanced':replace(settings,shrink_days=5,ticket_pool=1200,pay_pool=2000,median=.65,weekend_days=40),
 'adaptive':replace(settings,ticket_pool=1200,pay_pool=2000,median=.6,weekend_days=40),
 'unpooled_basket':replace(settings,shrink_days=5,ticket_pool=300,pay_pool=300,median=.6,weekend_days=50),
 'pooled':replace(settings,shrink_days=5,ticket_pool=10000,pay_pool=10000,median=.65,weekend_days=40),
}
def evaluate(cuts):
    result={}
    for ds,length in cuts:
        end=pd.Timestamp(ds)
        tr=daily(rows[rows.date<=end]);va=daily(rows[(rows.date>end)&(rows.date<=end+pd.Timedelta(days=length))])
        base=reference(tr,va)
        result.setdefault('A',[]).append(wape(va.revenue,base))
        for key,st in grid.items():
            if key=='adaptive':
                st=replace(st,shrink_days=90/((end-tr.date.min()).days+1))
            fit=train_model(tr,end,st)
            pred=apply(fit,va)
            for fraction in [.25,.5,1]:
                name=f'{key}_{fraction}'
                result.setdefault(name,[]).append(wape(va.revenue,(1-fraction)*base+fraction*pred))
    return result
if __name__=='__main__':
    scores=evaluate(windows)
    for k,v in scores.items():print(k,np.round((np.array(v)-scores['A'])*10000,2))
    (here/'blend_cv.json').write_text(json.dumps(scores,indent=2))
