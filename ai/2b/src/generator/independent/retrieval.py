"""Fit dated evidence retrieval with no archive predictions in the features."""
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

CONTENT = Path("/content")
ASSETS = CONTENT / "nto-fourth-linear/assets/reference/2b/overnight"
DATA = ASSETS / "data"
OUT = CONTENT / "independent-retrieval"
sys.path[:0] = [str(DATA), str(ASSETS)]
import score
from split_by_ids import reader_folds

WORD = re.compile(r"[а-яa-z0-9]{3,}", re.I)
SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
ROLE = re.compile(r"\s(?:между|с момента|со дня|от момента|до|после)\s", re.I)


def read(path):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False).set_index("qid")
    assert frame.index.is_unique
    return frame


def terms(text):
    return [word[:6] for word in WORD.findall(text.lower().replace("ё","е"))]


def unit_vec(x):
    return x / np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)


def top(values, eligible, count):
    if not len(eligible):
        return np.array([],dtype=int)
    if len(eligible) > count:
        keep = np.argpartition(-values[eligible],count-1)[:count]
        eligible = eligible[keep]
    return eligible[np.lexsort((eligible,-values[eligible]))]


def ranks(ids):
    return {int(i):1/(2+j) for j,i in enumerate(ids)}


def run():
    OUT.mkdir(exist_ok=True)
    train, test = [read(DATA / f"{part}.csv") for part in ("train","test")]
    questions = pd.concat([train,test]).drop(columns=["answer","evidence","level"])
    posts = pd.read_parquet(DATA/"corpus.parquet",columns=["post_id","date","text"])
    encoded = np.load(CONTENT/"e5-vectors.npy",mmap_mode="r")
    assert encoded.shape[0] == len(questions)+len(posts)
    document = unit_vec(np.asarray(encoded[len(questions):],dtype=np.float32))
    query = unit_vec(np.asarray(encoded[:len(questions)],dtype=np.float32))
    date = pd.to_datetime(posts.date).to_numpy(dtype="datetime64[D]")
    asked = pd.to_datetime(questions.asked_at).to_numpy(dtype="datetime64[D]")
    pid = posts.post_id.to_numpy()
    location = dict(zip(pid,range(len(pid))))
    groups = read(DATA / "train_groups.csv").loc[train.index,"group"]
    fold_dir = ASSETS / "kaggle/four-output"
    folds = reader_folds(train,groups,fold_dir)
    folds.append((np.arange(len(train)),np.arange(len(train),len(questions))))
    by_row = list(questions.itertuples())
    lex = TfidfVectorizer(analyzer=terms,min_df=2,max_features=180000,dtype=np.float32,
                          sublinear_tf=True)
    archive = lex.fit_transform(posts.text).tocsc()
    text_query = lex.transform(questions.question)
    role_query = lex.transform([piece for row in by_row for piece in role_pair(row.question)])
    print("NTO_RETRIEVAL_INDEX",len(posts), archive.shape,flush=True)

    @lru_cache(maxsize=24000)
    def contexts(j):
        text = posts.text.iat[j]
        lines = [set(terms(s)) for s in SENTENCE.split(text) if s.strip()]
        return set(terms(text)),set(terms(text[:240])),lines

    def pool_builder(i, dense, extra=None):
        lexical = (text_query[i] @ archive.T).toarray().ravel()
        left = (role_query[2*i] @ archive.T).toarray().ravel()
        right = (role_query[2*i+1] @ archive.T).toarray().ravel()
        past = np.flatnonzero(date<=asked[i])
        sem = top(dense,past,54)
        ling = top(lexical,past[lexical[past]>0],40)
        a = top(left,past[left[past]>0],18)
        b = top(right,past[right[past]>0],18)
        bank = [sem,ling,a,b]
        new = [] if extra is None else top(extra,past,40)
        indices = list(dict.fromkeys(int(j) for ls in bank+[new] for j in ls))
        scores = [ranks(ls) for ls in bank]
        raw_rrf = sorted(set(j for ls in bank for j in ls),
                         key=lambda j:-(scores[0].get(j,0)+scores[1].get(j,0)
                                        +.3*(scores[2].get(j,0)+scores[3].get(j,0))))
        return indices,raw_rrf,(lexical,left,right,scores)

    def form(i, indices, dense, inputs):
        lexical,left,right,scores = inputs
        row = by_row[i]
        words = set(terms(row.question))
        a,b = map(set,map(terms,role_pair(row.question)))
        sizes = [max(1,len(x)) for x in (words,a,b)]
        vals = []
        for j in indices:
            all_terms,head,lines=contexts(j)
            local=max((len(words&x) for x in lines),default=0)/sizes[0]
            vals.append([dense[j],lexical[j],left[j],right[j],
                         *[rank.get(j,0.) for rank in scores],
                         len(words&all_terms)/sizes[0],len(words&head)/sizes[0],local,
                         len(a&all_terms)/sizes[1],len(b&all_terms)/sizes[2],
                         np.log1p((asked[i]-date[j]).astype(int))/8,
                         len(all_terms)/400,len(lines)/30,
                         *[row.answer_format==x for x in ("number","date","yesno","status","choice")]])
        return np.asarray(vals,np.float32)

    first = {}
    for batch in range(0,len(questions),24):
        keys = range(batch,min(batch+24,len(questions)))
        raw = (document @ query[list(keys)].T).T
        for i,dense in zip(keys,raw):
            indices,rrf,features = pool_builder(i,dense)
            first[i] = indices,rrf,form(i,indices,dense,features)
    print("NTO_RETRIEVAL_RAW",len(first),flush=True)

    gold = {item["id"]:item for item in score.load_gold([str(DATA/"train.csv")])}
    refs = {i:{location[p] for p in gold[train.index[i]]["_G"]} for i in range(len(train))}
    weights = [gold[k]["_w"] for k in train.index]
    outputs = {}
    test_fingerprints = []
    for fold,(fit,held) in enumerate(folds):
        xx,yy,weight = [],[],[]
        for i in fit:
            ix,rrf,x = first[i]
            target = np.array([j in refs[i] for j in ix])
            xx.append(x)
            yy.append(target)
            weight.append(np.where(target,3.,1.)*np.sqrt(weights[i])/max(1,len(ix)))
        model = HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=55,
                 learning_rate=.055,l2_regularization=1.5,random_state=42).fit(
                 np.vstack(xx),np.concatenate(yy),sample_weight=np.concatenate(weight))
        fit_valid = [i for i in fit if refs[i]]
        directions = np.array([unit_vec(document[sorted(refs[i])].mean(0))-query[i] for i in fit_valid])
        transform = Ridge(alpha=24.,fit_intercept=True).fit(query[fit_valid],directions)
        adapted = unit_vec(query[held]+.8*transform.predict(query[held]))
        for offset in range(0,len(held),24):
            sub = held[offset:offset+24]
            raw = (document @ query[sub].T).T
            projected = (document @ adapted[offset:offset+24].T).T
            for i,dense,resid in zip(sub,raw,projected):
                indices,raw_rank,features = pool_builder(i,dense,resid)
                x = form(i,indices,dense,features)
                p = model.predict_proba(x)[:,1]
                reorder = np.argsort(-p,kind="stable")
                ranked = [indices[j] for j in reorder]
                initial = set(first[i][0])
                reranked = [j for j in ranked if j in initial]
                fused = sorted(zip(indices,p),key=lambda jp:-(jp[1]+.3*(resid[jp[0]]-dense[jp[0]])))
                k = questions.index[i]
                all_ranks = {
                    "raw":raw_rank[:80],
                    "pure":reranked[:80],
                    "expansion":list(dict.fromkeys([*[j for j,_ in fused[:55]],*ranked[:50]]))[:100],
                }
                outputs[k]={name:[int(pid[j]) for j in ids] for name,ids in all_ranks.items()}
                assert all(date[j]<=asked[i] for ids in all_ranks.values() for j in ids)
        test_fingerprints.append(dict(fold=fold,n_fit=len(fit),n_predict=len(held),groups_fit=int(groups.iloc[fit].nunique())))
        print("NTO_RETRIEVAL_FOLD",fold,len(held),flush=True)

    payload = json.dumps(outputs,sort_keys=True).encode()
    (OUT/"ranks.json").write_bytes(payload)
    report = {"sha256":hashlib.sha256(payload).hexdigest(),"folds":test_fingerprints,
              "score":measure(outputs,gold,train)}
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print("NTO_INDEPENDENT",json.dumps(report),flush=True)


def role_pair(text):
    split = ROLE.split(text,maxsplit=1)
    return split if len(split)==2 else (text,text)


def measure(outputs,gold,train):
    totals = defaultdict(lambda:np.zeros(6))
    incumbent = read(CONTENT/"pool-followup-results/pool-followup-oof.csv")
    for k,item in gold.items():
        w=item["_w"]
        target=set(item["_G"])
        if not target:
            continue
        row=incumbent.loc[k]
        methods={**outputs[k],"incumbent":list(map(int,row.evidence.split()))}
        for name,ids in methods.items():
            value=score.score_item(item,{"answer":row.answer,"evidence":ids[:5]})
            ceiling=score.score_item(item,{"answer":item["answer"],"evidence":ids[:5]})
            vector=np.array([1,bool(target&set(ids[:5])),bool(target&set(ids[:48])),
                             value["e"],value["s"],ceiling["s"]])*w
            for strata in ("all",train.at[k,"level"],train.at[k,"level"]+"/"+train.at[k,"answer_format"]):
                totals[(strata,name)]+=vector
    report={}
    for (strata,name),(w,*v) in totals.items():
        report.setdefault(strata,{})[name]=dict(zip(("hit5","hit48","AP5","S_with_archived_answers","S_with_gold_answers"),[100*x/w for x in v]))
    return report


if __name__=="__main__":
    with threadpool_limits(3):
        run()
