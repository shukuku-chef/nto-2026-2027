"""Retrieve the two endpoints of a duration from different publication dates."""
from datetime import date
from itertools import combinations
import json
import re

import numpy as np
import onnxruntime as ort
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoTokenizer

from interval_pool import by_id, dates, duration, events, posts, proposals, questions, root, terms, train
from compare import score
from quantities import months

workspace = root.parent
pools = json.loads((root / 'interval-post-pool.json').read_text())
vectors = np.load(workspace / 'e5-vectors.npy', mmap_mode='r')
documents = vectors[len(questions):]
ids = posts.post_id.to_numpy()
day_num = dates.astype('int64')
vectorizer = TfidfVectorizer(analyzer=terms, min_df=2, sublinear_tf=True, dtype=np.float32)
text_vectors = vectorizer.fit_transform(posts.text.fillna(''))
month_words = re.compile(r'\b('+'|'.join(rf'{m}\w*' for m in months if m!='ма')+r'|ма[йяе])\b')
hints = {
    'reported': r'\b(?:перв\w+ сообщ\w+|перв\w+ новост\w+|объявлен\w+|в архиве)\b',
    'closed': r'\b(?:закры\w+|встал\w*|перекры\w+|прекрат\w+)\b',
    'opened': r'\b(?:откры\w+|старт\w*|запуск\w*|начал\w+|заработ\w+|возобнов\w+)\b',
    'finished': r'\b(?:в итоге|закончил\w+|заверш\w+|состоял\w+|прош[её]л\w*)\b',
}
patterns = {name: re.compile(exp) for name, exp in hints.items()}
doc_cues = np.column_stack([posts.text.str.lower().str.contains(p).to_numpy() for p in patterns.values()])


def encode(texts):
    tok = AutoTokenizer.from_pretrained(workspace / 'e5-fp16', local_files_only=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    model = ort.InferenceSession(str(workspace / 'weights/model_qint8_avx512_vnni.onnx'),
                                 sess_options=options, providers=['CPUExecutionProvider'])
    fields = {p.name for p in model.get_inputs()}
    result = []
    for start in range(0, len(texts), 24):
        batch = tok(['query: '+t for t in texts[start:start+24]], max_length=96, truncation=True,
                    padding=True, return_tensors='np')
        mask = batch.attention_mask
        feed = {'input_ids':batch.input_ids, 'attention_mask':mask, 'token_type_ids':np.zeros_like(mask)}
        tokens = model.run(None, {k:feed[k] for k in fields})[0]
        emb = (tokens*mask[:,:,None]).sum(1)/mask.sum(1,keepdims=True)
        emb /= np.linalg.norm(emb,axis=1,keepdims=True).clip(1e-8)
        result.extend(emb.astype('float32'))
    return np.array(result).reshape(-1, 2, documents.shape[1])


def top_per_day(values, allowed, n, per_day):
    top = allowed[np.argsort(-values[allowed], kind='stable')[:n*12]]
    count = {}
    found = []
    for p in top:
        day = day_num[p]
        if count.get(day, 0) < per_day:
            found.append(p)
            count[day] = count.get(day, 0)+1
        if len(found) == n:
            break
    return found


def normalize(x):
    return (x - x.mean()) / (x.std() + 1e-6)


def day_bias(text, asked):
    month = month_words.search(text)
    if not month:
        return 0.
    prefix = month[1]
    month_no = next(i+1 for i,m in enumerate(months) if prefix.startswith(m))
    year = re.search(r'\b20\d\d\b', text)
    y = int(year[0]) if year else asked.year-(month_no > asked.month)
    middle = np.datetime64(date(y, month_no, 15),'D').astype('int64')
    return .45*np.exp(-np.abs(day_num-middle)/27)


def search(qid, emb, endpoints):
    r = questions.loc[qid]
    asked = date.fromisoformat(r.asked_at)
    allowed = np.flatnonzero(dates <= np.datetime64(asked))
    i = questions.index.get_loc(qid)
    anchor = normalize(documents @ vectors[i])
    sim = documents @ emb.T
    sparse = (text_vectors @ vectorizer.transform([*endpoints,r.question]).T).toarray()
    whole_lexical = normalize(sparse[:,2])
    ranked = []
    for side, hint in enumerate(endpoints):
        lex = normalize(sparse[:,side])
        semantic = normalize(sim[:,side])
        date_bonus = day_bias(hint.lower(), asked)
        cue = np.array([bool(p.search(hint.lower())) for p in patterns.values()])
        news = doc_cues @ cue.astype('float32') / max(cue.sum(),1)
        other = normalize(sim[:,1-side])
        base = .35*semantic+.30*lex+.22*anchor+.13*whole_lexical
        direct = base+.1*(semantic-other)+.4*news+date_bonus
        diverse = top_per_day(direct, allowed, 24, 2)
        lexical = top_per_day(.55*lex+.20*whole_lexical+.25*anchor+date_bonus,allowed,14,2)
        visible = list(dict.fromkeys([*diverse,*lexical]))
        ranked.append({str(ids[p]):float(direct[p]) for p in visible})
    return ranked


def matched(qid, pool):
    r = train.loc[qid]
    ref = set(map(int,r.evidence.split())) & set(map(int,pool))
    ix = by_id.get_indexer(list(ref))
    available = sorted({pd.Timestamp(d) for d in dates[ix]})
    g = score.norm(r.answer,'number')[0]
    return any(score.correct(float(duration(a,b,r.unit)),g,'number') for a,b in combinations(available,2))


if __name__ == '__main__':
    chosen = list(proposals)
    events_by_id = {q:events(questions.at[q,'question']) for q in chosen}
    encoded = encode([hint for q in chosen for hint in events_by_id[q]])
    result = {}
    before = after = 0
    for i, q in enumerate(chosen):
        sides = search(q,encoded[i],events_by_id[q])
        result[q] = sides
        if q in train.index:
            existing = pools[q]['ids']
            before += matched(q,existing)
            after += matched(q,[*existing,*sides[0],*sides[1]])
    (root/'checks/endpoint-search.json').write_text(json.dumps(result))
    print('Duration questions',len(chosen),'verified gold pairs before',before,'after',after)
