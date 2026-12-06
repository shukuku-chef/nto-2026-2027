"""Find companion queries without using the held-out story IDs for prediction."""
from collections import defaultdict
from datetime import date
from hashlib import file_digest
import itertools
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits

CONTENT=Path("/content")
ASSETS=CONTENT/"nto-fourth-linear/assets/reference/2b/overnight"
DATA=ASSETS/"data"
OUTPUT=CONTENT/"story-neighbors"
sys.path[:0]=[str(DATA),str(ASSETS)]
import score
from split_by_ids import reader_folds

STEMS=re.compile(r"[а-яa-z0-9]{3,}",re.I)
FORMATS=("number","date","yesno","status","choice")


def terms(text):
    return [word[:6] for word in STEMS.findall(text.lower().replace("ё","е"))]


def read(path):
    frame=pd.read_csv(path,dtype=str,keep_default_na=False).set_index("qid")
    assert frame.index.is_unique
    return frame


def recall(target, found):
    return bool(target.intersection(found))


def run():
    OUTPUT.mkdir(exist_ok=True)
    train,test=[read(DATA/f"{p}.csv") for p in ("train","test")]
    questions=pd.concat([train,test]).drop(columns=["answer","evidence","level"])
    q=list(questions.itertuples())
    groups=read(DATA/"train_groups.csv").group.loc[train.index]
    truth=np.r_[groups.to_numpy(),np.repeat("",len(test))]
    gold={g["id"]:g for g in score.load_gold([str(DATA/"train.csv")])}
    posts=pd.read_parquet(DATA/"corpus.parquet",columns=["post_id","date"])
    pids=posts.post_id.to_numpy()
    location={int(p):i for i,p in enumerate(pids)}
    days=pd.to_datetime(posts.date).to_numpy(dtype="datetime64[D]")
    asked=pd.to_datetime(questions.asked_at).to_numpy(dtype="datetime64[D]")
    file=CONTENT/"independent-retrieval/ranks.json"
    with file.open("rb") as stream:
        assert file_digest(stream,"sha256").hexdigest()==json.loads(
                       (file.parent/"metrics.json").read_text())["sha256"]
    prior=json.loads(file.read_text())
    archive=pd.concat([read(CONTENT/"pool-followup-results"/f"pool-followup{s}.csv") for s in ("-oof","")])
    assert set(prior)==set(questions.index)
    raw=[prior[k]["raw"][:48] for k in questions.index]
    shortlist=[prior[k]["expansion"][:48] for k in questions.index]
    anchor=[list(map(int,archive.at[k,"evidence"].split())) for k in questions.index]
    dated=[set(location[p] for p in r[:20]) for r in raw]
    vec=np.load(CONTENT/"e5-vectors.npy",mmap_mode="r")
    assert len(vec)==len(q)+len(pids)
    E=np.asarray(vec[:len(q)],dtype=np.float32)
    docs=vec[len(q):]
    mean=np.asarray([docs[[location[p] for p in ix[:6]]].mean(0) for ix in raw],dtype=np.float32)
    mean/=np.maximum(np.linalg.norm(mean,axis=1,keepdims=True),.0001)
    tfidf=TfidfVectorizer(analyzer=terms,sublinear_tf=True,min_df=2,dtype=np.float32)
    text=tfidf.fit_transform(questions.question)
    sparse=(text@text.T).toarray()
    similar=E@E.T
    doc_sim=mean@mean.T
    cross=E@mean.T
    normalized=[set(terms(s)) for s in questions.question]
    idf={term:tfidf.idf_[i] for term,i in tfidf.vocabulary_.items()}
    stamp=np.array([date.fromisoformat(row.asked_at).toordinal() for row in q])
    pos=[{p:i for i,p in enumerate(r[:24])} for r in raw]

    def feature(i,j):
        identical=normalized[i]&normalized[j]
        universe=normalized[i]|normalized[j]
        shared=set(pos[i])&set(pos[j])
        overlap=dated[i]&dated[j]
        a,b=q[i],q[j]
        gap=abs(stamp[i]-stamp[j])
        return [similar[i,j],sparse[i,j],doc_sim[i,j],min(cross[i,j],cross[j,i]),max(cross[i,j],cross[j,i]),
                len(identical),len(identical)/max(1,len(universe)),
                sum(idf.get(word,0.) for word in identical)/max(1,len(universe)),
                len(shared),len(overlap),
                sum(1/(2+pos[i][p]+pos[j][p]) for p in shared),
                min((pos[i][p]+pos[j][p] for p in shared),default=100)/50.,
                gap==0,np.log1p(gap)/8.,
                a.answer_format==b.answer_format,a.unit==b.unit and a.unit!="",
                *[a.answer_format==fmt or b.answer_format==fmt for fmt in FORMATS]]

    def pairs(ids, training):
        out=[]
        for i,j in itertools.combinations(ids,2):
            target=training and truth[i]==truth[j]
            if target or similar[i,j]>.57 or sparse[i,j]>.045 or dated[i]&dated[j]:
                out.append((i,j))
        return out

    folds=reader_folds(train,groups,ASSETS/"kaggle/four-output")
    folds.append((np.arange(len(train)),np.arange(len(train),len(q))))
    levels=(.60,.78,.90,.96)
    link_stats=defaultdict(lambda:np.zeros(4))
    source_stats=defaultdict(lambda:np.zeros(5))
    candidates={}
    for fold,(fit,held) in enumerate(folds):
        pairs_fit=pairs(fit,True)
        x=np.asarray([feature(i,j) for i,j in pairs_fit],dtype=np.float32)
        y=np.array([truth[i]==truth[j] for i,j in pairs_fit])
        weights=np.where(y,np.sqrt(len(y)/y.sum()),1.)
        model=HistGradientBoostingClassifier(max_iter=105,max_leaf_nodes=15,min_samples_leaf=55,
                    l2_regularization=1.5,learning_rate=.07,random_state=42).fit(x,y,sample_weight=weights)
        pairs_test=pairs(held,False)
        z=np.asarray([feature(i,j) for i,j in pairs_test],dtype=np.float32)
        pr=model.predict_proba(z)[:,1]
        adjacent=defaultdict(list)
        if fold<4:
            n_links=sum(1 for i,j in itertools.combinations(held,2) if truth[i]==truth[j])
            link_stats["possible"]+=np.array([n_links,0,len(pairs_test),0])
        for (i,j),p in zip(pairs_test,pr):
            if p<levels[0]:
                continue
            adjacent[i].append((float(p),j))
            adjacent[j].append((float(p),i))
            if fold<4:
                for t in levels:
                    if p>=t:
                        link_stats[str(t)]+=np.array([1,truth[i]==truth[j],
                                                      q[i].question==q[j].question,
                                                      q[i].answer_format!=q[j].answer_format])
        for i in held:
            key=questions.index[i]
            neighbors=sorted(adjacent[i],reverse=True)[:4]
            candidates[key]={"neighbors":[[questions.index[j],p] for p,j in neighbors],"sources":{}}
            previous=list(dict.fromkeys([*shortlist[i],*anchor[i]]))
            assert all(days[location[p]]<=asked[i] for p in previous)
            for cutoff in levels:
                novel=defaultdict(float)
                for prob,j in neighbors:
                    if prob<cutoff or asked[j]>asked[i]:
                        continue
                    for rank,p in enumerate(raw[j][:24]):
                        if p in previous or days[location[p]]>asked[i]:
                            continue
                        value=float(docs[location[p]]@E[i])
                        if value<.66:
                            continue
                        utility=prob*(value-.58)/(2+np.sqrt(rank))
                        novel[p]=max(novel[p],utility)
                extra=sorted(novel,key=lambda p:(-novel[p],p))[:8]
                candidates[key]["sources"][str(cutoff)]=extra
                if i>=len(train):
                    continue
                item=gold[key]
                refs=set(item["_G"])
                if not refs:
                    continue
                target=set(shortlist[i])
                fixed=(shortlist[i][:40]+extra+shortlist[i][40:])[:48]
                values=np.array([1,recall(refs,target),recall(refs,fixed),
                                 recall(refs,previous),recall(refs,previous+extra)])*item["_w"]
                for stratum in ["all",train.at[key,"level"],f"{train.at[key,'level']}/{q[i].answer_format}"]:
                    source_stats[(stratum,str(cutoff))]+=values
        print("NTO_STORY_FOLD",fold,len(pairs_test),sum(bool(adjacent[i]) for i in held),flush=True)

    text=json.dumps(candidates,sort_keys=True)
    dest=OUTPUT/"neighbors.json"
    dest.write_text(text)
    with dest.open("rb") as stream:
        sha=file_digest(stream,"sha256").hexdigest()
    report={"sha256":sha,"links":{k:v.tolist() for k,v in link_stats.items()}, "coverage":{}}
    for (stratum,level),(w,*v) in source_stats.items():
        report["coverage"].setdefault(stratum,{})[level]=dict(zip(
            ("fixed_base","fixed_new","union_base","union_new"),[100*x/w for x in v]))
    (OUTPUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print("NTO_STORY_RESULT",json.dumps({"sha256":sha,"links":report["links"],
                                        "all":report["coverage"]["all"]}),flush=True)


if __name__=="__main__":
    with threadpool_limits(3):
        run()
