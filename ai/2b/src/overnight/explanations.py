"""Keep short excerpts for the leading arithmetic candidates."""
from datetime import date
import json
from pathlib import Path
import pandas as pd
from quantities import candidates,read

here=Path(__file__).resolve().parent
data=here/'data'
base=here.parent
q=pd.concat([read(data/f'{part}.csv') for part in ('train','test')])
def ranked(stem):
    return pd.concat([read(stem.parent/(stem.name+s+'.csv')) for s in ('-oof','')]).loc[q.index]
evidence=ranked(base/'arithmetic-dense').evidence
timeline=ranked(here/'timeline').evidence
corpus=pd.read_parquet(data/'corpus.parquet').set_index('post_id')
ranks=json.loads((here/'grounded-ranks.json').read_text())
op_names=['дата публикации','дата в тексте','дата начала','относительная дата','день недели','день недели',
          'число в тексте','пересчёт единиц','интервал','интервал с обеими границами','календарные месяцы',
          'разность','сумма','отношение','процент изменения','доля в процентах','нет данных','обещание']
hints={}
for i,r in enumerate(q.itertuples()):
    if r.Index not in ranks: continue
    ids=list(dict.fromkeys((evidence.iat[i]+' '+timeline.iat[i]).split()))[:8]
    posts=[(corpus.at[int(j),'text'],pd.Timestamp(corpus.at[int(j),'date']).date()) for j in ids]
    assert all(str(d)<=r.asked_at for _,d in posts)
    trace=candidates(r,posts,{a for a,_ in ranks[r.Index][:6]})
    lines=[]
    for a,_ in ranks[r.Index][:6]:
        if not trace.get(a):
            lines.append(a)
            continue
        op,doc,pos,left,other,end,right=trace[a][0]
        def excerpt(j,p):
            if j==len(posts): return 'из вопроса'
            if p==0 and op in (0,8,9,10): return str(posts[j][1])
            return ' '.join(posts[j][0][max(p-25,0):p+38].split())
        desc=f'{a} ({op_names[op]}; {left}: {excerpt(doc,pos)}'
        if (doc,pos)!=(other,end): desc+=f'; {right}: {excerpt(other,end)}'
        lines.append(desc+')')
    hints[r.Index]=lines
(here/'arithmetic-hints.json').write_text(json.dumps(hints,ensure_ascii=False))
