"""Test whether the crossed-profile likelihood adds information beyond the prior IRT candidate."""
from views import *
from irt import irt
def combined(a,b):
    v=fit(a,b);p=irt(a,b)['irt']
    return dict(C_5_v2=v['C_5_v2'],previous_irt=p,new_views=p+.35*(v['views']-v['C_5_v2']))
if __name__=='__main__':
    a=audit.train;report={};out=a[['id','annotator_id','fake']].copy()
    for seed in [17,55109]:
        vals={}
        for tr,va in StratifiedKFold(4,shuffle=True,random_state=seed).split(a,a.annotator_id+a.fake.astype(str)):
            aa,bb=a.iloc[tr],a.iloc[va];sel=~bb.annotator_id.isin(['A03','A07'])
            for k,p in combined(aa,bb).items():vals.setdefault(k,[]).append(roc_auc_score(bb.fake[sel],p[sel]))
        report[str(seed)]=vals;print(seed,{k:np.mean(v) for k,v in vals.items()},flush=True)
    for g in sorted(a.annotator_id.unique()):
        m=a.annotator_id.eq(g)
        for k,p in combined(a[~m],a[m]).items():out.loc[m,k]=p
    report['loa']=audit.report(out)
    # Reuse paired influence estimator with IRT as explicit reference in a separate frame.
    sc=out[['id','annotator_id','fake','previous_irt','new_views']].rename(columns={'previous_irt':'C_5_v2'})
    report['paired_vs_irt']=evaluate(sc)
    (outdir/'increment.json').write_text(json.dumps(report,indent=2))
