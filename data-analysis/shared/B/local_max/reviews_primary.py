from reviews import *
a=audit.train
out={}
for tr,va in StratifiedKFold(4,shuffle=True,random_state=17).split(a,a.annotator_id+a.fake.astype(str)):
    train,valid=a.iloc[tr],a.iloc[va]
    corr=train.groupby('annotator_id').apply(lambda d:d.fake.corr(d.reviewer_reviews),include_groups=False)
    mask=valid.annotator_id.map(corr)>.12
    for model,p in predict(train,valid).items():
        out.setdefault(model,[]).append(audit.roc_auc_score(valid.fake[mask],p[mask]))
(here/'5_primary.json').write_text(json.dumps(out,indent=2))
print({k:np.mean(v) for k,v in out.items()})
