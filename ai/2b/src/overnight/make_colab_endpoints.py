"""Prepare a grouped pilot for selecting the reports that define a duration."""
from collections import Counter
import hashlib
import json
import re
from zipfile import ZIP_DEFLATED, ZipFile

from sklearn.model_selection import GroupKFold

from compare import read
from interval_pool import by_id, events, posts, proposals, root, terms, train

groups=read(root/'data/train_groups.csv').loc[train.index,'group']
fit,held=next(GroupKFold(4).split(train,groups=groups))
assert set(groups.iloc[fit]).isdisjoint(groups.iloc[held])
training=set(train.index[fit])
intervals=json.loads((root/'program-targets-train.json').read_text())
linked=json.loads((root/'linked-posts.json').read_text())
retrieved=json.loads((root/'checks/endpoint-search.json').read_text())
roles={r['qid']:r['scores'] for r in map(json.loads,
       (root/'checks/event-token-roles-nested-0.jsonl').read_text().splitlines())}
base=read(root/'calendar-reader-oof.csv')


def compact(text, hint):
    q=set(terms(hint))
    lines=re.split(r'(?<=[.!?])\s+|\n+',text)
    ranked=sorted(lines,key=lambda s:len(q & set(terms(s)))/(1+len(s)/220),reverse=True)
    headline=lines[0].strip()
    snippet=ranked[0].strip()
    return headline[:85]+' / '+snippet[:160] if snippet!=headline else snippet[:160]


def material(qid, side, fit):
    row=train.loc[qid]
    marks=events(row.question)
    selected=set()
    if fit:
        selected={str(t['posts'][side]) for t in intervals.get(qid,[]) if t.get('report_dates')}
        if not selected:
            return None
    table=roles[qid][side]
    main=sorted(table,key=table.get,reverse=True)[:12]
    extra=list(map(str,linked[qid][side][:6]))
    found=list(retrieved[qid][side])[:5]
    pool=list(dict.fromkeys([*main[:4],*extra[:2],*found[:2],*main[4:],*extra[2:],*found[2:]]))
    if fit and selected.isdisjoint(pool[:8]):
        pool=[*pool[:6],*sorted(selected)[:2],*pool[6:]]
    out=[]
    counts=Counter()
    for pid in dict.fromkeys(pool):
        j=by_id.get_loc(int(pid))
        published=str(posts.date.iat[j])
        assert published<=row.asked_at
        if counts[published]>=2 and pid not in selected:
            continue
        counts[published]+=1
        item={'answer':published,'evidence':pid,'passages':compact(posts.text.iat[j],marks[side])}
        if fit:
            item['utility']=float(pid in selected)
        out.append(item)
        if len(out)==8:
            break
    if not out or (fit and len({c['utility'] for c in out})<2):
        return None
    label='начало' if side==0 else 'конец'
    packet={'qid':f'{qid}-{side}',
            'question':f'{row.question} Какой пост отмечает {label} отсчёта: {marks[side]}?',
            'asked_at':row.asked_at,'unit':'дата публикации','format':'date',
            'options':'','candidates':out}
    if fit:
        packet['weight']=1.0
    return packet


fit_rows,valid_rows=[],[]
for qid in train.index:
    if qid not in proposals:
        continue
    for side in range(2):
        row=material(qid,side,qid in training)
        if row:
            (fit_rows if qid in training else valid_rows).append(row)
valid_ids=sorted({r['qid'].rsplit('-',1)[0] for r in valid_rows})
assert len(valid_rows)==2*len(valid_ids) and len({r['qid'] for r in valid_rows})==len(valid_rows)
assert all('weight' not in row and all('utility' not in c for c in row['candidates']) for row in valid_rows)
path='/tmp/nto2b-colab-endpoints.zip'
with ZipFile(path,'w',ZIP_DEFLATED) as z:
    z.write(root/'colab_train_ranker.py','train_ranker.py')
    z.writestr('fit.json',json.dumps(fit_rows,ensure_ascii=False))
    z.writestr('held.json',json.dumps(valid_rows,ensure_ascii=False))
base.loc[valid_ids].to_csv(root/'checks/colab-endpoints-base.csv')
with open(path,'rb') as f:
    print('Train endpoint roles',len(fit_rows),'held roles',len(valid_rows),'SHA256',hashlib.file_digest(f,'sha256').hexdigest())
