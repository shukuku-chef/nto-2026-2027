"""Estimate relative missingness from high-scoring anchors within unsupervised post types."""
from structural import *
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import normalize
from ad9 import fit_learners,margins,text_matrix

def partition(x,state=None):
    if state is None:
        svd=TruncatedSVD(n_components=36,n_iter=4,random_state=8190)
        embedded=normalize(svd.fit_transform(x))
        km=MiniBatchKMeans(n_clusters=10,n_init=4,batch_size=384,random_state=8190).fit(embedded)
        return km.predict(embedded),(svd,km)
    s,k=state
    return k.predict(normalize(s.transform(x))),state
def src(frame,types):
    out=[]
    for r,k in zip(frame.itertuples(),types):
        month=str(r.date)[:7]
        d={'topic'+str(k):1.2,'source'+r.channel:1.,'category'+r.channel_category:.7,
           'topic_source'+str(k)+r.channel:.75,'topic_cat'+str(k)+r.channel_category:.7,
           'month'+month:.7,'sourcequarter'+r.channel+str(pd.Period(r.date,freq='Q')):.6}
        out.append(d)
    return out
def fit_anchor(a):
    x=text_matrix(a);z=numeric(a);ch=a.channel.to_numpy();y=a.is_ad.to_numpy()
    types,clusters=partition(x)
    oof=np.zeros(len(y))
    for tr,va in StratifiedGroupKFold(3,shuffle=True,random_state=293).split(x,y,ch):
        learner=fit_learners(x[tr],z[tr],ch[tr],y[tr])
        values=margins(learner,x[va],z[va],ch[va])
        # Only the two text margins select anchors. Metadata predictions are deliberately excluded.
        oof[va]=.57*rank(values[:,0])+.43*rank(values[:,1])
    relative=np.zeros(len(y));refs={}
    for k in np.unique(types):
        idx=types==k;relative[idx]=rank(oof[idx]);refs[int(k)]=np.sort(oof[idx])
    # Relative percentiles identify anchors in each semantic family even when few labels survive.
    weights=.025+.975*expit((relative-.82)*29)
    enc=DictVectorizer(); source=enc.fit_transform(src(a,types))
    reg=LogisticRegression(C=.55,max_iter=500,random_state=8190,solver='lbfgs').fit(source,y,sample_weight=weights)
    prior=(weights@y)/weights.sum()
    return dict(cluster=clusters,encoder=enc,reg=reg,prior=prior)
def correct_anchor(state,frame,baseline):
    x=text_matrix(frame);types,_=partition(x,state['cluster'])
    propensity=state['reg'].predict_proba(state['encoder'].transform(src(frame,types)))[:,1].clip(.12,.95)
    r=rank(baseline)
    strength=np.clip((r-.16)/.68,.15,1.)
    offset=np.clip(logit(state['prior'])-logit(propensity),-1.6,1.6)
    return expit(logit(r)+.45*strength*offset),propensity,types
if __name__=='__main__':
    from experiment import folds,scenario_masks
    from sklearn.metrics import roc_auc_score
    a=pd.read_csv(old.ROOT/'data/9/train.csv'); masks=scenario_masks(a)
    for split,(tr,va) in folds(a).items():
        for kind in ['native','direct','natural']:
            key=split+'_'+kind
            base=D/f'{key}.csv'
            dest=D/f'anchor_{key}.csv'
            if dest.exists() or not base.exists():continue
            t=a.iloc[tr].copy();t.loc[t.index[masks[kind][1][tr]],'is_ad']=0
            ref=pd.read_csv(base);assert np.array_equal(a.iloc[va].id,ref.id)
            model=fit_anchor(t)
            v,e,k=correct_anchor(model,a.iloc[va],ref.v3)
            pd.DataFrame({'id':ref.id,'anchor':v,'anchor_prop':e,'cluster':k}).to_csv(dest,index=False)
            print(split,kind,roc_auc_score(ref.truth,v)-roc_auc_score(ref.truth,ref.v3),flush=True)
