"""Retrieve posts near dates mentioned in a question."""
import argparse
from calendar import monthrange
from datetime import date
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from compare import read, score


MONTHS = (
    'январ[ьяеюём]+', 'феврал[ьяеюём]+', 'март(?:а|е|у|ом)?',
    'апрел[ьяеюём]+', 'ма[йяеу]|маем', 'июн[ьяеюём]+', 'июл[ьяеюём]+',
    'август(?:а|е|у|ом)?', 'сентябр[ьяеюём]+', 'октябр[ьяеюём]+',
    'ноябр[ьяеюём]+', 'декабр[ьяеюём]+',
)
MONTH_NAME = re.compile(r'\b('+'|'.join(MONTHS)+r')\b(?:\s+(20\d\d))?')
TOKEN = re.compile('[а-яa-z0-9]{3,}')
STOP = set('когда сколько можно были была было есть этот этой этих того что при уже после перед где'.split())


def anchors(text, asked):
    times, spans = [], []
    for match in MONTH_NAME.finditer(text):
        month = next(i for i, pattern in enumerate(MONTHS, 1) if re.fullmatch(pattern, match[1]))
        left = text[max(0, match.start()-22):match.start()]
        number = re.search(r'(?<!\d)([1-9]|[12]\d|3[01])\s*$', left)
        early = re.search(r'\b(?:начал\w*|первой половине)\s*$', left)
        late = re.search(r'\b(?:конц\w*|второй половине)\s*$', left)
        year = int(match[2]) if match[2] else asked.year-(month > asked.month)
        day = int(number[1]) if number else 5 if early else 25 if late else 15
        day = min(day, monthrange(year, month)[1])
        instant = date(year, month, day)
        if (instant-asked).days > 31:
            continue
        times.append(instant)
        spans.append(match.span())
    masked = list(text)
    for start, end in spans:
        masked[start:end] = ' '*(end-start)
    return list(dict.fromkeys(times))[:3], ''.join(masked)


def terms(text):
    return [t[:6] for t in TOKEN.findall(text.lower().replace('ё','е')) if t not in STOP]


def top(values, rows, limit):
    if not len(rows):
        return []
    size = min(limit,len(rows))
    best = rows[np.argpartition(-values[rows],size-1)[:size]]
    return best[np.argsort(-values[best],kind='stable')].tolist()


def evidence_features(docs, entry):
    from quantities import dates as date_mentions

    if not entry:
        return np.zeros((len(docs),9),dtype='float32')
    targets = [date.fromisoformat(d) for d in entry['dates']]
    ranks = {p:(1/(1+i),sem,lex,fusion) for i,(p,sem,lex,fusion) in enumerate(entry['rank'])}
    features=[]
    for row in docs.itertuples():
        published=date.fromisoformat(str(row.date))
        gaps=[(published-target).days for target in targets]
        nearest=min(gaps,key=abs)
        mentioned=[abs((d-target).days) for d,_,style in date_mentions(row.text.lower(),published)
                   if style in (1,2,3) for target in targets]
        features.append([*ranks.get(row.Index,(0.,0.,0.,0.)), np.sign(nearest)*np.log1p(abs(nearest)),
                         np.exp(-abs(nearest)/40), min(mentioned,default=365),
                         any(-30<=gap<=0 for gap in gaps),any(0<gap<=30 for gap in gaps)])
    return np.array(features,dtype='float32')


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    train,test = [read(root/'data'/f'{name}.csv') for name in ('train','test')]
    questions = pd.concat([train,test])
    posts = pd.read_parquet(root/'data/corpus.parquet',columns=['date','post_id','text'])
    ids = posts.post_id.to_numpy()
    published = pd.to_datetime(posts.date).to_numpy(dtype='datetime64[D]').astype('int64')
    vectors = np.load(root.parent/'e5-vectors.npy',mmap_mode='r')
    documents = vectors[len(questions):]
    assert len(documents)==len(posts)
    prior = np.load(root.parent/'retrieval-candidates.npz')['idx']
    current = pd.concat([read(root/f'best-local{s}.csv') for s in ('-oof','')])
    search = [json.loads((root/'checks'/name).read_text()) for name in
              ('planned-search-lists.json','passage-search-lists.json')]
    gold = {item['id']:item for item in score.load_gold([str(root/'data/train.csv')])}
    queries = [anchors(row.question.lower(),date.fromisoformat(row.asked_at)) for row in questions.itertuples()]
    keys = [i for i,(refs,_) in enumerate(queries) if refs]
    print(len(keys),'questions with a date reference',flush=True)
    encoder = CountVectorizer(analyzer=terms,min_df=3,dtype=np.float32)
    sparse = encoder.fit_transform(posts.text.fillna(''))
    frequency = sparse.getnnz(axis=0)
    idf = np.log1p((len(ids)-frequency+.5)/(frequency+.5)).astype('float32')
    lengths = np.asarray(sparse.sum(axis=1)).ravel()
    normalizer = 1.2*(.35+.65*lengths/lengths.mean())
    sparse.data = sparse.data*2.2*idf[sparse.indices]/(sparse.data+np.repeat(normalizer,np.diff(sparse.indptr)))
    lexical_queries = encoder.transform([queries[i][1] for i in keys])
    lexical_queries.data.fill(1.)
    results={}
    summary=[]
    for j,i in enumerate(keys):
        row = questions.iloc[i]
        qid = row.name
        asked = int(np.datetime64(row.asked_at,'D').astype('int64'))
        days = [int(np.datetime64(day,'D').astype('int64')) for day in queries[i][0]]
        lexical = (sparse@lexical_queries[j].T).toarray().ravel()
        lexical /= max(1.,lexical.max())
        semantic = documents@vectors[i]
        mix = .62*semantic+.38*lexical
        merged={}
        for day in days:
            gap = published-day
            possible = published<=asked
            narrow = np.flatnonzero(possible & (gap>=-53) & (gap<=37))
            broad = np.flatnonzero(possible & (gap>=-160) & (gap<=95))
            before = np.flatnonzero(possible & (gap>=-95) & (gap<=2))
            close = np.exp(-np.abs(gap)/32)
            branches = (top(mix+.09*close,narrow,12),top(semantic+.025*close,broad,9),
                        top(lexical+.08*close,broad,9),top(mix,before,8))
            for branch in branches:
                for k,pos in enumerate(branch):
                    merged[pos]=merged.get(pos,0.)+1/(5+k)
        positions = sorted(merged,key=merged.get,reverse=True)[:30]
        results[qid] = {'dates':[day.isoformat() for day in queries[i][0]],
                        'rank':[[int(ids[p]),round(float(semantic[p]),5),round(float(lexical[p]),5),
                                 round(merged[p],5)] for p in positions]}
        if qid in gold and gold[qid]['_G']:
            old = {int(ids[p]) for p in prior[i] if p>=0}
            old.update(map(int,current.at[qid,'evidence'].split()))
            for source in search:
                old.update(source[qid]['rank'])
            references=set(gold[qid]['_G'])
            fresh={int(ids[p]) for p in positions}
            summary.append((row.answer_format,row.level,bool(references&old),bool(references&(old|fresh)),
                            len(references&old),len(references&(old|fresh))))
    args.output.write_text(json.dumps(results,ensure_ascii=False))
    table=pd.DataFrame(summary,columns=['format','level','old','union','old_posts','union_posts'])
    print(table.groupby(['format','level']).agg(n=('old','size'),old=('old','sum'),
          union=('union','sum'),old_posts=('old_posts','sum'),union_posts=('union_posts','sum')).to_string())


if __name__=='__main__':
    run()
