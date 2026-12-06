"""Find earlier reports sharing an article URL or a distinctive quoted name."""
from collections import Counter,defaultdict
from pathlib import Path
from urllib.parse import urlsplit,unquote
import json,re,sys,math,hashlib
import numpy as np
import pandas as pd
src=Path('/kaggle/input');dst=Path('/kaggle/working')
root=next(src.rglob('specialists-input.json')).parent/'reference/2b/overnight'
data=next(src.rglob('qwen-nf4')).parent/'data'
sys.path[:0]=[str(root),str(data)]
import score,submission
from focus_grounding import stems
def read(p):return pd.read_csv(p,dtype=str,keep_default_na=False).set_index('qid')
train,test=[read(data/f'{s}.csv') for s in ('train','test')]
q=pd.concat([train,test])
base=pd.concat([read(next(src.rglob('yesno-routed-merged'+s+'.csv'))) for s in ('-oof','')]).loc[q.index]
posts=pd.read_parquet(data/'corpus.parquet',columns=['date','post_id','text']).set_index('post_id')
dates=posts.date.astype(str).to_dict()
gold={g['id']:g for g in score.load_gold([str(data/'train.csv')])}
groups=read(data/'train_groups.csv').group
banks=[json.loads((root/'checks'/f'{s}-search-lists.json').read_text()) for s in ('planned','passage')]
urls=re.compile(r"(?:https?://|www\.|(?<!\w)t\.me/)[^\s<>«»\"()]+",re.I)
quote=re.compile(r'«([^«»\n]{5,110})»')
word=re.compile(r'[а-яa-z0-9]{2,}',re.I)
def tags(txt):
    keys=set()
    for m in urls.findall(txt):
        u=m.rstrip('.,;!?)]')
        if '://' not in u:u='https://'+u
        try:z=urlsplit(u); host=z.hostname
        except ValueError:continue
        path=unquote(z.path).lower().rstrip('/')
        if not host or not path or (host=='t.me' and not re.fullmatch(r'/[^/]+/\d+',path)):continue
        if not re.search(r'[0-9]|[-_/].{6}',path):continue
        keys.add(('url',host.removeprefix('www.')+path))
    for raw in quote.findall(txt.lower().replace('ё','е')):
        terms=word.findall(raw)
        if 2<=len(terms)<=12:keys.add(('quote',' '.join(terms)))
    return keys
index=defaultdict(list);post_tags={}
for p,txt in posts.text.items():
    keys=tags(txt)
    if keys:post_tags[p]=keys
    for t in keys:index[t].append(p)
out=base.copy();stats=Counter();ranks={}
for k,row in q.iterrows():
    old=list(map(int,base.at[k,'evidence'].split()));lists=[b[k]['rank'][:24] for b in banks]
    prior=set(old).union(*map(set,lists))
    seeds=list(dict.fromkeys([*old[:3],*[p for ls in lists for p in ls[:3]]]))
    scores=Counter();qs=stems(row.question);hits=defaultdict(set)
    for j,p in enumerate(seeds):
        for t in post_tags.get(p,()):
            eligible=[other for other in index[t] if dates[other]<=row.asked_at]
            if not 2<=len(eligible)<=25:continue
            for other in eligible:
                if other in seeds:continue
                hits[other].add(t)
                scores[other]+=(2. if t[0]=='url' else 1.)/(1+math.log(len(eligible)))/(2+j)
    for t in tags(row.question):
        for other in index.get(t,()):
            if dates[other]<=row.asked_at:
                scores[other]+=.55;hits[other].add(t)
    for p in scores:scores[p]*=.25+len(qs&stems(posts.at[p,'text']))/max(1,len(qs))
    best=[p for p,v in scores.most_common() if p not in prior][:24];ranks[k]=best
    if k in gold and gold[k]['_G']:
        g=set(gold[k]['_G']);n=len(g&prior);new=set(best)&g
        stats['scored']+=1;stats['had_edges']+=bool(best);stats['new_gold_doc']+=bool(new)
        stats['first_gold']+=n==0 and bool(new);stats['second_gold']+=n==1 and bool(new)
    if old and base.at[k,'answer'] not in ('no_info','skip') and best:
        first=best[0]
        if (len(hits[first])>=2 or any(t[0]=='url' for t in hits[first])) and scores[first]>.25:
            out.at[k,'evidence']=' '.join(map(str,list(dict.fromkeys([*old[:3],first,*old[3:]]))[:5]))
def scores(f):
    return [score.score_item(g,{'answer':f.at[k,'answer'],'evidence':f.at[k,'evidence'].split()}) for k,g in gold.items()]
a,b=scores(base),scores(out);w=np.asarray([r['w'] for r in a]);delta=np.asarray([v['s']-u['s'] for u,v in zip(a,b)])
z=pd.DataFrame({'weight':w,'gain':w*delta},index=list(gold)).groupby(groups).sum().to_numpy()
boot=z[np.random.default_rng(42).integers(len(z),size=(4000,len(z)))].sum(1)
report=dict(stats=stats,base=score.total(a),score=score.total(b),ci=(100*np.quantile(boot[:,1]/boot[:,0],[.025,.975])).tolist())
for f,rows,s in [('train',train,'-oof'),('test',test,'')]:
    p=dst/f'corpus-links{s}.csv';out.loc[rows.index].to_csv(p)
    assert not submission.validate_rows(submission.read_csv(p,['qid','answer','evidence'],exact=True),submission.read_csv(data/f'{f}.csv',['qid','answer_format']),set(posts.index))
    assert all(dates[int(pid)]<=rows.at[k,'asked_at'] for k,r in out.loc[rows.index].iterrows() for pid in r.evidence.split())
    if f=='test':assert read(p).index.equals(read(data/'sample_submission.csv').index)
    report[f]={'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'changed':int(out.loc[rows.index].ne(base.loc[rows.index]).any(axis=1).sum())}
(dst/'link-metrics.json').write_text(json.dumps(report,indent=2))
(dst/'link-candidates.json').write_text(json.dumps(ranks))
