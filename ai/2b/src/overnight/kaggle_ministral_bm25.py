"""Blind, independent BM25 and Ministral pilot on one question per story."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import re
import sys
import tarfile
import time
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

inputs = Path('/kaggle/input')
out = Path(os.environ.get('NTO_OUTPUT','/kaggle/working'))
out.mkdir(parents=True,exist_ok=True)
work = Path(os.environ.get('NTO_WORK','/kaggle/temp/ministral'))
work.mkdir(parents=True,exist_ok=True)
from contextlib import contextmanager
from datetime import date
from decimal import Decimal, DecimalException
import subprocess
from urllib.error import URLError

def official_data():
    provided=os.environ.get('NTO_DATA')
    if provided:
        return Path(provided)
    return next(p.parent for p in inputs.rglob('corpus.parquet')
                if all((p.parent / f).exists() for f in ('train.csv','train_groups.csv','score.py','submission.py')))
data = official_data()
sys.path.insert(0,str(data))
from submission import valid_answer

expression = re.compile(r'(days|months|years|diff|sum|ratio|increase)\(([^,()]{1,30}),([^,()]{1,30})\)')

def compute(raw, dates):
    match = expression.fullmatch(raw.strip())
    if not match:
        return raw,False
    op,lo,hi=map(str.strip,match.groups())
    if op in ('days','months','years'):
        def resolve(s):
            if s.startswith('@'):
                pos=int(s[1:])
                if not 1<=pos<=len(dates):
                    raise ValueError('unknown post')
                return date.fromisoformat(dates[pos-1])
            return date.fromisoformat(s)
        a,b=resolve(lo),resolve(hi)
        if b<a:
            raise ValueError('negative duration')
        months=(b.year-a.year)*12+b.month-a.month-(b.day<a.day)
        out = (b-a).days if op=='days' else months if op=='months' else months//12
        return str(out),True
    a,b=Decimal(lo),Decimal(hi)
    if op=='diff':
        out=a-b
    elif op=='sum':
        out=a+b
    elif op=='ratio':
        out=a/b
    else:
        out=100*(b-a)/a
    return format(out,'.11g'),True

RELEASE = 'b12738'

ASSETS = {
    'llama-b12738-bin-ubuntu-x64.tar.gz':
        'e37941d22b599d528410c81f17d84b6586a2d82ecb2f4840cebc8b83ad9f8fcd',
}

def retrieve(url, path, digest):
    if not path.exists():
        temporary=path.with_suffix(path.suffix+'.part')
        subprocess.run(['curl','-fLsS','--retry','3','--retry-delay','3',
                        '--connect-timeout','20','-C','-','-o',str(temporary),url],check=True)
        temporary.replace(path)
    with path.open('rb') as f:
        got = hashlib.file_digest(f,'sha256').hexdigest()
    if got != digest:
        raise ValueError(f'Unexpected SHA-256 for {path.name}: {got}')
    print('Verified',path.name,'bytes',path.stat().st_size,flush=True)
    return path

def decode(text,row):
    posts=row['posts']
    dates=[d['date'] for d in posts]
    for line in reversed(text.splitlines()):
        raw,bar,rest=line.strip().strip('`*').partition('|')
        if not bar:
            continue
        expr=re.sub(r'^ответ\s*[:=]\s*','',raw.strip(),flags=re.I).strip('`* ').lower()
        try:
            a,program=compute(expr.replace('−','-'),dates)
        except (ValueError,DecimalException):
            continue
        a=a.replace(',','.')
        if not valid_answer(a,row['format']):
            continue
        proof=[str(posts[int(p)-1]['id']) for p in re.findall(r'(?<!\d)\d{1,2}(?!\d)',rest)
               if 1<=int(p)<=len(posts)]
        if a=='no_info':
            proof=[]
        return [a,' '.join(list(dict.fromkeys(proof))[:5]),program]

@contextmanager
def serve(command, env, log, uri):
    with log.open('a') as stream:
        server=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,env=env)
    try:
        started=time.monotonic()
        while True:
            if server.poll() is not None or time.monotonic()-started>600:
                raise RuntimeError(log.read_text(errors='replace')[-2500:])
            try:
                with urlopen(uri+'/health',timeout=3) as response:
                    if json.load(response).get('status')=='ok':
                        break
            except (URLError,TimeoutError):
                time.sleep(3)
        print('Model serving locally',round(time.monotonic()-started),'seconds',flush=True)
        yield
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()

model_name = 'Ministral-3-3B-Reasoning-2512-Q3_K_M.gguf'
revision = 'e22649036c52d4ea95a91a9900dd97b2c431852a'
digest = '23284537196464cb55ba36bb2c835b10cef4133c0259c4b56c4e4f898f494327'
seed = 4913
formats = ['number','date','status','choice','yesno']
stops = set('как для что где это его ее при чем сколько какой какая какое какие когда ли был была были уже есть тот эта эти или между после перед который году года год каком какой всего'.split())
word = re.compile(r'[а-яa-z0-9]+')
def terms(s):
    raw = word.findall(s.casefold().replace('ё','е'))
    return [w[:6] if len(w)>6 else w for w in raw if len(w)>1 and w not in stops]

questions = pd.read_csv(data/'train.csv',usecols=['qid','asked_at','question','options','unit','answer_format'],dtype=str,keep_default_na=False).set_index('qid')
groups = pd.read_csv(data/'train_groups.csv',dtype=str).set_index('qid').group
rng = np.random.default_rng(seed)
used = set()
selected = []
for k in range(8):
    for fmt in formats:
        possible = questions.index[(questions.answer_format==fmt)&~groups.reindex(questions.index).isin(used)]
        story = str(rng.choice(sorted(set(groups.loc[possible]))))
        key = str(rng.choice(sorted(possible[groups.loc[possible].eq(story)])))
        selected.append(key)
        used.add(story)
assert len(selected)==len(used)==40
questions = questions.loc[selected]
fmt_tokens = {'yesno':'yes, no','status':'done, promised, postponed, cancelled','choice':'a, b, c, d','number':'число','date':'ГГГГ-ММ-ДД'}
def retrieval_query(row):
    return set(terms(row.question)) | set(terms(row.options))
vocab = {s:i for i,s in enumerate(sorted(set.union(*(retrieval_query(row) for row in questions.itertuples()))))}
posts = pd.read_parquet(data/'corpus.parquet',columns=['date','post_id','text']).sort_values(['date','post_id']).reset_index(drop=True)
post_dates = posts.date.astype(str).to_numpy()
counts, cols, indptr, lengths = [],[],[0],[]
for article in posts.text:
    ts = terms(article)
    lengths.append(len(ts))
    c = Counter(vocab[t] for t in ts if t in vocab)
    cols.extend(c.keys()); counts.extend(c.values()); indptr.append(len(cols))
matrix = csr_matrix((np.asarray(counts,dtype=np.float32),cols,indptr),shape=(len(posts),len(vocab))).tocsc()
lengths = np.asarray(lengths,dtype=np.float32)
def packet(row):
    query = retrieval_query(row)
    size = int(np.searchsorted(post_dates,row.asked_at,side='right'))
    scores = np.zeros(size)
    prior = 1.2*(.25+.75*lengths[:size]/max(1,lengths[:size].mean()))
    for t in query:
        v = vocab[t]
        ii = slice(matrix.indptr[v],matrix.indptr[v+1])
        idx = matrix.indices[ii]
        df = np.searchsorted(idx,size)
        idx = idx[:df]
        freq = matrix.data[ii][:df]
        scores[idx] += np.log1p((size-df+.5)/(df+.5))*2.2*freq/(freq+prior[idx])
    docs = []
    for i in np.argsort(-scores,kind='stable')[:10]:
        if scores[i]<=0:
            continue
        post = posts.iloc[i]
        lines = re.split(r'(?<=[.!?])\s+|\n+',post.text)
        best = max(lines,key=lambda s:len(query.intersection(terms(s)))/(1+len(s)/500))
        excerpt = post.text if len(post.text)<=480 else ' '.join(dict.fromkeys([post.text[:125],best[:335]]))
        docs.append(dict(id=int(post.post_id),date=str(post.date),text=excerpt))
    assert all(p['date']<=row.asked_at for p in docs)
    return dict(qid=row.Index,question=row.question,date=row.asked_at,unit=row.unit,options=row.options,format=row.answer_format,posts=docs)

packets = [packet(row) for row in questions.itertuples()]
(out/'ministral-packets.json').write_text(json.dumps(packets,ensure_ascii=False))
print('Frozen independent BM25 packets',len(packets),flush=True)
# A cold offline replay can supply the already verified GGUF and runtime tarball.
if os.environ.get('NTO_MODEL') and not (work / model_name).exists():
    (work / model_name).symlink_to(Path(os.environ['NTO_MODEL']).resolve())
asset,checksum = next(iter(ASSETS.items()))
if os.environ.get('NTO_LLAMA_ARCHIVE') and not (work / asset).exists():
    (work / asset).symlink_to(Path(os.environ['NTO_LLAMA_ARCHIVE']).resolve())
with ThreadPoolExecutor(2) as pool:
    f = pool.submit(retrieve,f'https://huggingface.co/unsloth/Ministral-3-3B-Reasoning-2512-GGUF/resolve/{revision}/{model_name}',work/model_name,digest)
    z = pool.submit(retrieve,f'https://github.com/ggml-org/llama.cpp/releases/download/{RELEASE}/{asset}',work/asset,checksum)
    model,archive = f.result(),z.result()
assert model.stat().st_size==1795550976
with tarfile.open(archive) as tar:
    tar.extractall(work/'release',filter='data')
binary = next((work/'release').rglob('llama-server'))
libs = ':'.join(sorted({str(p.parent) for p in (work/'release').rglob('*.so*')}))
env = dict(os.environ,LD_LIBRARY_PATH=libs,GGML_BACKEND_PATH=str(binary.parent))
port = '18745'
base = f'http://127.0.0.1:{port}'
cmd = [str(binary),'-m',str(model),'--host','127.0.0.1','--port',port,'--jinja','--offline','--no-webui','-ngl','0','-c','4096','-b','256','-ub','128','-t',str(min(4,len(os.sched_getaffinity(0)))),'-np','1','--reasoning-format','auto','--reasoning-budget','384']
instructions = ('Ответь по публикациям на указанную дату. Различай дату новости и события. '
    'Финальную строку напиши в формате ответ | номера источников до пяти через пробел. '
    'Если сведений нет, напиши no_info |. Если событие только обещано, допустим ответ promised. '
    'Числа давай в единице вопроса. Вместо числа можно написать days(ранняя дата,поздняя дата), '
    'months(A,B), years(A,B), sum(A,B), diff(A,B), ratio(A,B), increase(A,B). '
    'Даты формата ГГГГ-ММ-ДД или @номер источника. Пример: days(@1,@2) | 1 2.')
path = out/'ministral-predictions.jsonl'
started = time.monotonic()
with serve(cmd,env,out/'ministral-server.log',base),path.open('w') as stream:
    for i,p in enumerate(packets,1):
        content = '\n'.join([f"{p['date']}. {p['question']}",f"Тип ответа: {fmt_tokens[p['format']]}. Единица: {p['unit']}. {p['options']}",
                             *(f"[{j}] {s['date']}. {s['text']}" for j,s in enumerate(p['posts'],1))])
        payload = dict(messages=[dict(role='system',content=instructions),dict(role='user',content=content)],seed=seed,temperature=0,max_tokens=512)
        request = Request(base+'/v1/chat/completions',data=json.dumps(payload,ensure_ascii=False).encode(),headers={'Content-Type':'application/json'})
        t = time.monotonic()
        with urlopen(request,timeout=950) as response:
            res=json.load(response)
        choice=res['choices'][0]
        msg=choice['message']
        text=msg.get('content') or ''
        prediction=decode(text,p)
        item=dict(qid=p['qid'],raw=text,reasoning=msg.get('reasoning_content') or '',prediction=prediction,
                  finish=choice['finish_reason'],usage=res['usage'],seconds=round(time.monotonic()-t,2))
        stream.write(json.dumps(item,ensure_ascii=False)+'\n'); stream.flush()
        if i==1 or i%4==0:
            print('Finished',i,'of',len(packets),'seconds',round(time.monotonic()-started),flush=True)

# Load labels and the incumbent only after the immutable blind predictions exist.
frozen_sha = hashlib.sha256(path.read_bytes()).hexdigest()
raw = [json.loads(s) for s in path.read_text().splitlines()]
assert [r['qid'] for r in raw]==selected
import score
gold = {r['id']:r for r in score.load_gold([str(data/'train.csv')])}
base_csv = os.environ.get('NTO_BASE_OOF')
if not base_csv:
    base_csv = next(inputs.rglob('specialists-input.json')).parent/'reference/2b/overnight/numeric-archive-oof.csv'
old = pd.read_csv(base_csv,dtype=str,keep_default_na=False).set_index('qid')
def evaluate(keys):
    values=[]
    hit=[]
    correctness=Counter()
    for r in raw:
        k=r['qid']
        if k not in keys:
            continue
        a,e,_=r['prediction'] or ['skip','','']
        before=score.score_item(gold[k],dict(answer=old.at[k,'answer'],evidence=old.at[k,'evidence'].split()))['s']
        after=score.score_item(gold[k],dict(answer=a,evidence=e.split()))['s']
        norm=lambda v: score.norm(v,gold[k]['answer_format'])[0]
        target=norm(gold[k]['answer'])
        ok_old=score.correct(norm(old.at[k,'answer']),target,gold[k]['answer_format'])
        ok_new=score.correct(norm(a),target,gold[k]['answer_format'])
        correctness[('both' if ok_old else 'ministral_only') if ok_new else ('incumbent_only' if ok_old else 'neither')] += 1
        values.append([gold[k]['_w'],before,after])
        hit.append(bool(gold[k]['_G'] and set(gold[k]['_G']) & {p['id'] for p in packets[selected.index(k)]['posts']}))
    w,x,y=np.asarray(values).T
    ix=np.random.default_rng(42).integers(len(w),size=(2000,len(w)))
    delta=(w*(y-x))[ix].sum(1)/w[ix].sum(1)
    base_score=float(100*np.average(x,weights=w))
    direct_score=float(100*np.average(y,weights=w))
    return dict(n=len(w),incumbent=max(0.,base_score),direct=max(0.,direct_score),incumbent_raw=base_score,direct_raw=direct_score,raw_delta_ci=(100*np.quantile(delta,[.025,.975])).tolist(),hit_retrieval=int(sum(hit)),correct_counts=dict(correctness))
metrics=dict(all=evaluate(selected),by_format={f:evaluate(questions.index[questions.answer_format==f]) for f in formats},
             valid=sum(r['prediction'] is not None for r in raw),finish=dict(Counter(r['finish'] for r in raw)),
             total_seconds=time.monotonic()-started,generation_seconds=sum(r['seconds'] for r in raw),
             completion_tokens=sum(r['usage']['completion_tokens'] for r in raw),sha256=frozen_sha,seed=seed)
metrics['completion_tokens_per_second'] = metrics['completion_tokens']/metrics['generation_seconds']
metrics['truncated'] = metrics['finish'].get('length',0)
(out/'ministral-metrics.json').write_text(json.dumps(metrics,indent=2))
print(metrics,flush=True)
