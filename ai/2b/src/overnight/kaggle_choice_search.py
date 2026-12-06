"""Retrieve dated publications independently for each answer option."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

inputs = Path('/kaggle/input')
out = Path('/kaggle/working')
work = Path('/kaggle/temp/nto-choice-search')
work.mkdir(parents=True, exist_ok=True)
source = next(inputs.rglob('factorized-input.json')).parent
root = next(inputs.rglob('specialists-input.json')).parent / 'reference/2b/overnight'
archive = next(inputs.rglob('portable-evaluation.json')).parent / 'reference/2b'
data = next(inputs.rglob('qwen-nf4')).parent / 'data'
sys.path[:0] = [str(root), str(data), str(source)]
import score
import submission
from split_by_ids import reader_folds

WORDS = re.compile(r'[а-яa-z0-9]+')
MATCHES = re.compile(r'\b\d+\s*[:–—-]\s*\d+\b')
LETTERS = 'abcd'
E5 = 'https://huggingface.co/intfloat/multilingual-e5-small/resolve/614241f622f53c4eeff9890bdc4f31cfecc418b3'


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index('qid')


def retrieve(name, digest):
    destination = work / Path(name).name
    subprocess.run(['curl', '-fsSL', '--retry', '3', '-o', str(destination), E5 + '/' + name], check=True)
    with destination.open('rb') as binary:
        assert hashlib.file_digest(binary, 'sha256').hexdigest() == digest
    return destination


def tokens(text):
    words = WORDS.findall(text.lower().replace('ё', 'е'))
    exact = {re.sub(r'\s+|[:–—-]', '', s) for s in MATCHES.findall(text)}
    return {w[:5] for w in words if len(w) >= 3 or w.isdigit()} | exact


def encode(texts):
    try:
        import onnxruntime as ort
    except ModuleNotFoundError:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'onnxruntime==1.32.0'], check=True)
        import onnxruntime as ort
    import sentencepiece as sp
    with ThreadPoolExecutor(2) as pool:
        model_file = pool.submit(retrieve, 'onnx/model_qint8_avx512_vnni.onnx',
                                 'dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88')
        tokenizer_file = pool.submit(retrieve, 'sentencepiece.bpe.model',
                                     'cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865')
        model, tokenizer = model_file.result(), tokenizer_file.result()
    processor = sp.SentencePieceProcessor(model_file=str(tokenizer))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    encoder = ort.InferenceSession(str(model), sess_options=options, providers=['CPUExecutionProvider'])
    seq = processor.encode([('query: ' + t)[:1700] for t in texts], num_threads=2)
    vectors = []
    for i in range(0, len(seq), 32):
        batch = [[0] + [v + 1 if v else 3 for v in x[:126]] + [2] for x in seq[i:i + 32]]
        ids = np.ones((len(batch), max(map(len, batch))), dtype=np.int64)
        for k, x in enumerate(batch):
            ids[k, :len(x)] = x
        mask = (ids != 1).astype(np.int64)
        row = dict(input_ids=ids, attention_mask=mask, token_type_ids=np.zeros_like(ids))
        hidden = encoder.run(None, {p.name: row[p.name] for p in encoder.get_inputs()})[0]
        vec = (hidden * mask[:, :, None]).sum(1) / mask.sum(1)[:, None]
        vectors.append(vec / np.linalg.norm(vec, axis=1, keepdims=True).clip(1e-12))
    return np.vstack(vectors).astype(np.float32)


def strongest(values, eligible, count):
    k = min(len(eligible), count)
    if k == 0:
        return []
    local = values[eligible]
    candidates = np.argpartition(-local, k - 1)[:k]
    return eligible[candidates[np.argsort(-local[candidates], kind='stable')]].tolist()


def run():
    train, test = (read(data / f'{part}.csv') for part in ('train', 'test'))
    q = pd.concat([train, test])
    base = pd.concat([read(root / f'numeric-archive{s}.csv') for s in ('-oof', '')]).loc[q.index]
    old_readers = [pd.concat([read(source / 'alternatives' / f'{n}{s}.csv') for s in ('-oof', '')])
                   for n in ('cloud-restricted4-v1', 'cloud-restricted4-v2', 'complete-answer-evidence')]
    raw_logits = json.loads((source / 'complete-answer-scores.json').read_text())
    known = [json.loads((root / 'checks' / f'{name}-search-lists.json').read_text()) for name in ('planned','passage')]
    gold = {item['id']:item for item in score.load_gold([str(data / 'train.csv')])}
    posts = pd.read_parquet(data / 'corpus.parquet', columns=['post_id','date','text']).set_index('post_id')
    times = pd.to_datetime(posts.date).to_numpy(dtype='datetime64[D]')
    encoded = np.load(archive / 'e5-vectors.npy', mmap_mode='r')
    doc_vectors = encoded[len(q):]
    assert len(posts) == len(doc_vectors)
    choices = [(idx, row, [re.sub(r'^[a-d][)]\s*', '', s.strip(), flags=re.I) for s in json.loads(row.options)])
               for idx, row in enumerate(q.itertuples()) if row.answer_format == 'choice']
    assert all(len(options) == 4 for _, _, options in choices)
    query_vectors = encode([row.question + ' Вариант ответа: ' + answer for _, row, opts in choices for answer in opts])
    cases = {}
    coverage = np.zeros(3)
    lists = {}
    for start in range(0, len(choices), 8):
        sub = choices[start:start + 8]
        scores = doc_vectors @ query_vectors[4 * start:4 * (start + len(sub))].T
        for j, (i, row, options) in enumerate(sub):
            rank = scores[:, 4*j:4*j+4]
            current = base.loc[row.Index]
            old = list(map(int, current.evidence.split()))
            raw = [f[row.Index]['rank'][:14] for f in known]
            fixed = list(dict.fromkeys([*old, *raw[0], *raw[1]]))
            eligible = np.flatnonzero(times <= np.datetime64(row.asked_at))
            extra = [strongest(rank[:, k], eligible, 16) for k in range(4)]
            token_sets = [tokens(option) for option in options]
            exclusive = [v - set.union(*(u for k, u in enumerate(token_sets) if k != j2)) for j2, v in enumerate(token_sets)]
            current_pair = dict(answer=current.answer, evidence=old)
            item = gold.get(row.Index)
            before = score.score_item(item,current_pair)['s'] if item else 0.
            if item and item['answer'] in LETTERS:
                refs = set(item['_G'])
                k = LETTERS.index(item['answer'])
                new = set(posts.index[extra[k]])
                coverage += item['_w'] * np.array([1., bool(refs & set(fixed)), bool(refs & (set(fixed) | new))])
            record = raw_logits[row.Index]
            probability = dict(zip(record['options'], record['logits']))
            labels = [r.at[row.Index,'answer'] for r in old_readers]
            the_question = tokens(row.question)
            lists[row.Index] = {label: [int(posts.index[v]) for v in extra[k]] for k, label in enumerate(LETTERS)}
            variants = []
            for k, letter in enumerate(LETTERS):
                pools = [fixed, list(dict.fromkeys([*fixed, *lists[row.Index][letter]]))]
                by_pool = []
                for pool in pools:
                    ar = posts.index.get_indexer(pool)
                    assert (ar >= 0).all() and (times[ar] <= np.datetime64(row.asked_at)).all()
                    default_sim = doc_vectors[ar] @ encoded[i]
                    contrast = rank[ar,k] - np.delete(rank[ar,:],k,axis=1).max(1)
                    distinctive, overlap, base_overlap = [], [], []
                    for p in ar:
                        observed = tokens(posts.iloc[p].text)
                        distinctive.append(len(exclusive[k] & observed)/max(1,len(exclusive[k])))
                        overlap.append(len(token_sets[k] & observed)/max(1,len(token_sets[k])))
                        base_overlap.append(len(the_question & observed)/max(1,len(the_question)))
                    prior = np.array([1/(1+old.index(p)) if p in old else 0 for p in pool])
                    merit = (.42 * rank[ar,k] + .24 * default_sim + .14 * contrast + .09 * np.array(distinctive)
                             + .035 * np.array(overlap) + .035 * np.array(base_overlap) + .04 * prior)
                    order = np.argsort(-merit, kind='stable')
                    kept = list(dict.fromkeys([*(pool[a] for a in order[:2]), *old, *(pool[a] for a in order[2:5])]))[:5]
                    result = dict(answer=letter,evidence=kept)
                    idx = order[0]
                    x = [probability.get(letter,-25), probability.get(letter,-25) - probability.get(current.answer,-25),
                         letter == current.answer, *[letter==a for a in labels], len(exclusive[k]),len(token_sets[k]),
                         merit[idx], rank[ar[idx],k], default_sim[idx], contrast[idx], distinctive[idx], overlap[idx],
                         base_overlap[idx], pool[idx] in old, len(set(kept)&set(old))]
                    value = score.score_item(item,result)['s'] - before if item else 0.
                    by_pool.append((x,value,result))
                variants.append(by_pool)
            cases[i] = variants
    print('Retrieved choice passages', len(cases), 'weighted coverage', (coverage[1:] / coverage[0]).tolist(), flush=True)
    groups = read(data / 'train_groups.csv').loc[train.index,'group']
    folds = reader_folds(train, groups, source / 'kaggle/four-output')
    folds.append((np.arange(len(train)),np.arange(len(train),len(q))))
    changes = {name:base.copy() for name in ('stored','option-search')}
    for fit, hold in folds:
        include = [i for i in fit if i in cases]
        w = np.repeat([np.sqrt(gold[q.index[i]]['_w']) for i in include], 4)
        for k, (name,result) in enumerate(changes.items()):
            examples = [pack[k] for i in include for pack in cases[i]]
            x,y = np.array([r[0] for r in examples]),np.array([r[1] for r in examples])
            linear = make_pipeline(StandardScaler(),Ridge(alpha=35)).fit(x,y,ridge__sample_weight=w)
            trees = HistGradientBoostingRegressor(max_iter=85,max_leaf_nodes=6,min_samples_leaf=18,l2_regularization=7).fit(x,y,sample_weight=w)
            for i in hold:
                if i not in cases:
                    continue
                options = [pack[k] for pack in cases[i]]
                x = np.array([r[0] for r in options])
                delta = (.6 * linear.predict(x) + .4 * trees.predict(x))
                win = int(np.argmax(delta))
                if delta[win] > .125:
                    row = options[win][2]
                    result.iloc[i] = row['answer'], ' '.join(map(str,row['evidence']))
    assert test.index.equals(read(data / 'sample_submission.csv').index)
    def evaluate(frame):
        return [score.score_item(item,dict(answer=frame.at[item['id'],'answer'], evidence=frame.at[item['id'],'evidence'].split())) for item in gold.values()]
    prior = evaluate(base)
    metrics = dict(baseline=score.total(prior), weighted_recall=(coverage[1:] / coverage[0]).tolist())
    for name,result in changes.items():
        cv = out / f'choice-search-{name}-oof.csv'
        pred = out / f'choice-search-{name}.csv'
        result.loc[train.index].to_csv(cv)
        result.loc[test.index].to_csv(pred)
        assert not submission.validate_rows(submission.read_csv(pred,['qid','answer','evidence'],exact=True),
            submission.read_csv(data/'test.csv',['qid','answer_format']),set(posts.index))
        assert all(str(posts.at[int(p),'date'])<=test.at[i,'asked_at'] for i,row in result.loc[test.index].iterrows() for p in row.evidence.split())
        scored = evaluate(result)
        totals = {}
        for item, new in zip(prior,scored):
            line = totals.setdefault(groups.at[item['qid']],np.zeros(2))
            line += item['w']*np.array([1.,new['s']-item['s']])
        blocks = np.array(list(totals.values()))
        boot = blocks[np.random.default_rng(42).integers(len(blocks),size=(2000,len(blocks)))].sum(1)
        metrics[name] = dict(S=score.total(scored), interval=(100*np.quantile(boot[:,1]/boot[:,0],[.025,.975])).tolist(),
                             changed_cv=int(result.loc[train.index].ne(base.loc[train.index]).any(axis=1).sum()),
                             changed_test=int(result.loc[test.index].ne(base.loc[test.index]).any(axis=1).sum()))
    print(metrics,flush=True)
    (out/'choice-search-lists.json').write_text(json.dumps(lists))
    (out/'choice-search-metrics.json').write_text(json.dumps(metrics,indent=2))


with threadpool_limits(3):
    run()
