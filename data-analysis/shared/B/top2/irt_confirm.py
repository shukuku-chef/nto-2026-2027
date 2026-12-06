from irt import *
for seed in [707,77103]:
    a=audit.train;res=[]
    for tr,va in StratifiedKFold(4,shuffle=True,random_state=seed).split(a,a.annotator_id+a.fake.astype(str)):
        aa,bb=a.iloc[tr],a.iloc[va]
        corr=aa.groupby('annotator_id').apply(lambda d:d.fake.corr(d.reviewer_reviews),include_groups=False)
        use=bb.annotator_id.map(corr)>.12
        pred=irt(aa,bb)
        res.append([roc_auc_score(bb.fake[use],pred[k][use]) for k in ['C_5_v2','irt']])
    (here/f'5_irt_confirm_{seed}.json').write_text(json.dumps(res))
    print(seed,np.mean(res,axis=0),flush=True)
