"""Features for ranking candidate posts within one question."""
import re
import numpy as np
from catboost import CatBoostRanker,Pool
from scipy.special import expit

def extra_features(docs,question,answer,days):
    channels=docs.channel.to_numpy()
    genres=docs.channel_type.to_numpy()
    same=channels[:,None]==channels
    distances=np.abs(days[:,None]-days)
    question=str(question).lower()
    ref={w[:5] for w in re.findall(r'\w{4,}',question)}
    rows=[]
    for i,r in enumerate(docs.itertuples()):
        text=r.text.lower().replace('ё','е')
        terms={w[:5] for w in re.findall(r'\w{4,}',text)}
        channel_terms={w[:5] for w in re.findall(r'\w{4,}',str(r.channel).lower())}
        nums=re.findall(r'(?<!\d)\d+(?:[.,]\d+)?',text)
        number=str(answer).replace(',','.')
        cited=any(n.replace(',','.')==number for n in nums)
        rows.append([same[i].sum(),np.count_nonzero(same[i]&(distances[i]<=40)),
                     sum(genres==genres[i]),len(channel_terms&ref),len(terms&ref)/max(1,len(ref)),cited,len(nums),
                     *(r.channel_type==g for g in ('Паблик','СМИ','Афиша','Блогер/политик','Регион/ПФО','Спорт')),
                     *(key in text for key in ('уточн','по данным','сообщ','сегодня','вчера','объяв','однако','итог',
                                                'законч','заверш','обещ','планиру','состо','продл','накануне'))])
    return np.array(rows,dtype='f')

def fit_ranker(xs,ys,fit,gold,group_weights=None):
    idx=[i for i in fit if len(ys[i]) and np.any(ys[i]) and not np.all(ys[i])]
    size=[len(ys[i]) for i in idx]
    weights=[np.sqrt(gold[i]['_w'])/min(5,max(1,len(gold[i]['_G']))) for i in idx]
    if group_weights is not None:
        weights=[group_weights[i] for i in idx]
    pool=Pool(np.vstack([xs[i] for i in idx]),label=np.concatenate([ys[i] for i in idx]),
              group_id=np.repeat(idx,size),group_weight=np.repeat(weights,size))
    model=CatBoostRanker(loss_function='PairLogit',iterations=330,depth=5,learning_rate=.055,l2_leaf_reg=6,
                         random_seed=42,thread_count=2,allow_writing_files=False,verbose=False)
    model.fit(pool)
    return model

def combine(base,ranker,x):
    val=ranker.predict(x)
    return .55*base+.45*expit(val)
