from soft_profiles import *
result={}
for seed in [707,77103]:
    a=audit.train;rows=[]
    for tr,va in StratifiedKFold(4,shuffle=True,random_state=seed).split(a,a.annotator_id+a.fake.astype(str)):
        aa,bb=a.iloc[tr],a.iloc[va]
        corr=aa.groupby('annotator_id').apply(lambda d:d.fake.corr(d.reviewer_reviews),include_groups=False)
        use=bb.annotator_id.map(corr)>.12
        pred=graded(aa,bb)
        rows.append([roc_auc_score(bb.fake[use],pred[k][use]) for k in ['C_5_v2','blend25']])
    result[str(seed)]=rows
    print(seed,np.mean(rows,axis=0),flush=True)
(here/'5_confirm.json').write_text(json.dumps(result,indent=2))
