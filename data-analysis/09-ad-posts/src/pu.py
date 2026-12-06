"""Stress tests for the change from explicit advertising labels to actual advertising."""
from pathlib import Path
import sys,json,re
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import ROOT,inputs,finish
from v2 import models,clean,rank
from snapshot import predict as predict_base
from sklearn.preprocessing import normalize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from scipy.sparse import vstack
from scipy.special import expit
import numpy as np
import pandas as pd

ADMIN=re.compile(r'\b(?:erid|инн|огрн|рекламодатель|ооо|самозанятый)\b\s*[:№#]?\s*[a-zа-я0-9_.-]*|[?&]utm_[^\s&]*',re.I)
URL=re.compile(r'(https?://|www\.)([\w.-]+)([^\s]*)',re.I)

def semantic_text(value):
    s=ADMIN.sub(' ',clean(value))
    s=URL.sub(lambda m:' сайт '+m.group(2).replace('.','_')+' ',s)
    return ' '.join([token[:6] for token in re.findall(r'[а-яa-z]{2,}|[₽%!?@]',s)])

def reliable_training_targets(x,frame):
    y=frame.is_ad.to_numpy()
    teacher=np.zeros(len(y))
    for tr,va in StratifiedGroupKFold(3,shuffle=True,random_state=716).split(x,y,frame.channel):
        est=LogisticRegression(C=7,solver='liblinear',max_iter=500,random_state=9).fit(x[tr],y[tr])
        teacher[va]=est.predict_proba(x[va])[:,1]
    # Экспериментальная гипотеза: канал с большой долей уверенных, но немаркированных
    # публикаций пропускает часть рекламы. Отношение сглаживается к общему уровню.
    positive=y==1
    predicted_mass=np.maximum(teacher-.25,0)
    claims=pd.DataFrame({'channel':frame.channel.to_numpy(),'marked':predicted_mass*positive,'all':predicted_mass})
    stats=claims.groupby('channel')[['marked','all']].sum()
    central=stats.marked.sum()/stats['all'].sum()
    propensity=(stats.marked+8*central)/(stats['all']+8)
    e=frame.channel.map(propensity).to_numpy()
    # При p=P(S=1|x) и e=P(S=1|Y=1) условная вероятность пропуска равна
    # p(1-e)/(e(1-p)). Верхний предел защищает от плохой калибровки teacher.
    missed=np.clip(teacher*(1-e)/(e*np.maximum(1-teacher,.025)),0,.75)
    return np.where(positive,1,missed),teacher

def predict_parts(state,frame):
    v=state['vectorizer'].transform(frame.text.fillna('').map(semantic_text))
    pu=rank(state['soft'].decision_function(v))
    hard=rank(state['hard'].decision_function(v))
    base=predict_base(state['base'],frame)
    return {'v2':base,'semantic hard':hard,'PU soft':pu,'mix hard':.7*base+.3*hard,'mix PU':.7*base+.3*pu}

def fit(a,b):
    base=models(a,b,return_state=True)
    vec=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,min_df=2,max_features=115000,dtype=np.float32)
    x=vec.fit_transform(a.text.fillna('').map(semantic_text))
    q,teacher=reliable_training_targets(x,a)
    y=a.is_ad.to_numpy()
    fixed=LogisticRegression(C=8,max_iter=500,solver='liblinear',random_state=9).fit(x,y)
    m=y==0
    features=vstack([x,x[m]],format='csr')
    labels=np.concatenate([y,np.ones(m.sum())])
    weights=np.concatenate([np.where(m,1-q,1),q[m]])
    model=LogisticRegression(C=8,max_iter=500,solver='liblinear',random_state=9).fit(features,labels,sample_weight=weights)
    state=dict(base=base,vectorizer=vec,hard=fixed,soft=model)
    stats={'mean_soft_negative_target':float(q[m].mean()),'fraction_soft_gt_half':float((q[m]>.5).mean())}
    return state,stats

def plans(train):
    group=train.text.fillna('').str.lower().str.replace(r'\W+','',regex=True)
    times=pd.to_datetime(train.date)
    result={'original':list(StratifiedGroupKFold(3,shuffle=True,random_state=54).split(train,train.is_ad,group)),
            'channels':list(StratifiedGroupKFold(4,shuffle=True,random_state=42).split(train,train.is_ad,train.channel)),
            'time':[(np.flatnonzero(times<l),np.flatnonzero((times>=l)&(times<r))) for l,r in [('2024-03-01','2024-05-01'),('2024-05-01','2024-06-15'),('2024-06-15','2024-08-01')]]}
    early=times<'2024-03-01'
    past=train[early].groupby('channel').is_ad.agg(['sum','size'])
    rates=(past['sum']+5*train.loc[early,'is_ad'].mean())/(past['size']+5)
    for name,channels in [('low',rates.nsmallest(len(rates)//3).index),('high',rates.nlargest(len(rates)//3).index)]:
        held=train.channel.isin(channels)
        result['stress_'+name]=[(np.flatnonzero(~held),np.flatnonzero(held&~early))]
    # На исходных train-fold дополнительно прячем часть известных положительных меток в половине каналов.
    result['thinned']=[result['original'][0]]
    return result

def summarize(train,test_meta):
    train_counts=train.channel_category.value_counts(normalize=True)
    test_counts=test_meta.channel_category.value_counts(normalize=True).reindex(train_counts.index,fill_value=0)
    channel_train=train.channel.value_counts(normalize=True)
    channel_test=test_meta.channel.value_counts(normalize=True).reindex(channel_train.index,fill_value=0)
    cate=train.groupby('channel_category').is_ad.agg(['size','mean']).rename(columns={'size':'train_n','mean':'marked_train'})
    cate['test_n']=test_meta.channel_category.value_counts()
    rates=train.groupby('channel').is_ad.mean()
    return dict(n_train=len(train),n_test=len(test_meta),n_channels=int(rates.size),n_categories=len(cate),
                marked_train=float(train.is_ad.mean()),unseen_channels=int((~test_meta.channel.isin(train.channel)).sum()),
                category_tv=float(np.sum(np.abs(train_counts-test_counts))*.5),channel_tv=float(np.sum(np.abs(channel_train-channel_test))*.5),
                channel_label_quantiles=rates.quantile([0,.25,.5,.75,1]).to_dict(),categories=cate.to_dict('index'))

if __name__=='__main__':
    p=Path(__file__).resolve().parent
    train=pd.read_csv(ROOT/'data/9/train.csv')
    test_meta=pd.read_csv(ROOT/'data/9/test.csv',usecols=['channel','channel_category'])
    result={'distributions':summarize(train,test_meta),'metrics':{},'diagnostics':{}}
    for kind,folds in plans(train).items():
        scores={}; diagnostics=[]
        for tr,va in folds:
            a=train.iloc[tr].copy(); b=train.iloc[va]
            if kind=='thinned':
                rng=np.random.default_rng(7571)
                chosen=a.channel.isin(sorted(a.channel.unique())[::2])
                drop=chosen&(a.is_ad==1)&(rng.random(len(a))<.60)
                a.loc[drop,'is_ad']=0
            state,stats=fit(a,b)
            outputs=predict_parts(state,b)
            for name,values in outputs.items():
                scores.setdefault(name,[]).append(roc_auc_score(b.is_ad,values))
            stats.update(n_train=len(a),n_validation=len(b),train_marked=float(a.is_ad.mean()),validation_marked=float(b.is_ad.mean()))
            diagnostics.append(stats)
            del state
            print(kind,scores,flush=True)
        result['metrics'][kind]=scores;result['diagnostics'][kind]=diagnostics
        (p/'pu_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    # Требуется преимущество в каждой исходной схеме, на двух крайних группах каналов
    # и при контролируемом сокрытии меток. Улучшение soft против hard проверяет вклад PU.
    m=result['metrics']
    strong=all(np.mean(v['mix PU'])>=np.mean(v['v2'])+.001 for v in m.values())
    strong&=all(np.mean(m[k]['mix PU'])>np.mean(m[k]['mix hard']) for k in ['stress_low','stress_high','thinned'])
    if strong:
        from modelio import save_verified
        from pu import fit as fit_export, predict
        train,test,sample=inputs(9)
        state,_=fit_export(train,test);out=predict(state,test)
        finish(9,sample,test,out,'ROC-AUC',m['original'],'mix PU','Оценка на исходных, канальных и временных фолдах, перенос между уровнями маркировки и искусственное сокрытие известных положительных.',version='v3')
        save_verified(p,'v3',state,predict,test,ROOT/'outbox/C_9_v3.csv','is_ad',{'v2_weight':.7,'PU_weight':.3})
def predict(state,frame):
    return predict_parts(state,frame)['mix PU']
