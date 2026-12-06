"""Check whether a saved yes/no adapter can run through llama.cpp on Kaggle CPU."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import time
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from safetensors.torch import load_file
from transformers import AutoTokenizer

inputs = Path('/kaggle/input')
out = Path('/kaggle/working')
work = Path('/kaggle/temp/nto-yesno-cpu')
work.mkdir(parents=True, exist_ok=True)
bundle = next(inputs.rglob('specialists-input.json')).parent
root = bundle / 'reference/2b/overnight'
data = next(inputs.rglob('qwen-nf4')).parent / 'data'
helper = next(inputs.rglob('cpu_moe.py')).parent
sys.path[:0] = [str(root), str(data), str(helper), str(root / 'kaggle/program-four')]
import score
import submission
from calculate import snippets
from cpu_moe import ASSETS, RELEASE, retrieve, serve

try:
    import gguf
except ModuleNotFoundError:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'gguf==0.18.0'], check=True)
    import gguf

QUANT = 'Qwen3.5-4B-Q4_K_M.gguf'
REVISION = 'e87f176479d0855a907a41277aca2f8ee7a09523'
DIGEST = '00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4'
LABELS = ('yes', 'no', 'promised', 'no_info')
INSTRUCTION = (
    'Ответь на вопрос по архиву на указанную дату. Проверь событие и период в вопросе. '
    'Ответы: 1 да, 2 нет, 3 только обещано, 4 сведений нет. '
    'Напиши номер ответа, затем номер самой важной публикации. '
    'Пример: 2 5. Если сведения отсутствуют, напиши только 4.'
)


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index('qid')


def adapter_to_gguf(source, model, destination):
    config = json.loads((source / 'adapter_config.json').read_text())
    assert config['peft_type'] == 'LORA' and not config.get('use_dora') and not config.get('use_rslora')
    tensors = load_file(str(source / 'adapter_model.safetensors'))
    base = gguf.GGUFReader(str(model))
    shapes = {t.name: tuple(t.shape.tolist()) for t in base.tensors}
    architecture = base.fields['general.architecture'].contents()
    writer = gguf.GGUFWriter(str(destination), architecture)
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, 'lora')
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, float(config['lora_alpha']))
    installed = {}
    for key, tensor in tensors.items():
        match = re.fullmatch(r'base_model\.model\.model\.(?:language_model\.)?layers\.(\d+)\.mlp\.(gate|up|down)_proj\.lora_([AB])\.weight', key)
        if not match:
            raise ValueError(f'Unsupported adapter tensor {key}')
        layer, name, side = match.groups()
        dest = f'blk.{layer}.ffn_{name}.weight'
        dim_in, dim_out = shapes[dest]
        expected = (config['r'], dim_in) if side == 'A' else (dim_out, config['r'])
        assert tuple(tensor.shape) == expected
        writer.add_tensor(f'{dest}.lora_{side.lower()}', tensor.half().numpy())
        installed.setdefault(dest, set()).add(side)
    assert installed and all(s == {'A', 'B'} for s in installed.values())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print('Packed', len(installed), 'LoRA matrices', flush=True)


from hashlib import file_digest, sha256

def bucket(qid):
    return int.from_bytes(sha256(('2b-yesno-v1:' + qid).encode()).digest()[:8], 'big') % 4

def run(k):
    train, test = (read(data / f'{part}.csv') for part in ('train', 'test'))
    questions = pd.concat([train, test])
    original = np.load(bundle / 'reference/2b/retrieval-candidates.npz')['idx']
    assert len(original) == len(questions)
    posts = pd.read_parquet(data / 'corpus.parquet', columns=['date', 'post_id', 'text']).set_index('post_id')
    base = pd.concat([read(root / f'numeric-archive{s}.csv') for s in ('-oof', '')]).loc[questions.index]
    readers = [pd.concat([read(root / f'{name}{s}.csv') for s in ('-oof', '')])
               for name in ('reader4-strict', 'reader4-reason-calc')]
    plan, passage, dated = [json.loads((root / 'checks' / f'{name}-search-lists.json').read_text())
                            for name in ('planned', 'passage', 'dated')]
    fold_path = next(inputs.rglob(f'four-ids-{k}.json'))
    held = [qid for qid in json.loads(fold_path.read_text()) if train.at[qid, 'answer_format'] == 'yesno']
    test_ids = [qid for qid in test.index[test.answer_format.eq('yesno')] if bucket(qid)==k]
    gold = {item['id']: item for item in score.load_gold([str(data / 'train.csv')])}
    group = read(data / 'train_groups.csv').group
    tokenizer_path = next(p.parent for p in inputs.rglob('tokenizer_config.json') if p.parent.name == 'Qwen3.5-4B')
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    tokens = [tokenizer.encode(c, add_special_tokens=False) for c in '123456789 ']
    assert all(len(piece) == 1 for piece in tokens)
    codes = [piece[0] for piece in tokens[:-1]]
    space = tokens[-1][0]
    adapter_dataset = next(p.parent for p in inputs.rglob('adapter_model.safetensors') if 'private-yesno-cpu-adapter' in str(p))
    manifest_path = next(inputs.rglob('routed-sha256.json'))
    manifest = json.loads(manifest_path.read_text())[f'fold{k}']
    if k < 2:
        adapter_dataset = work / f'fold{k}'
        adapter_dataset.mkdir(exist_ok=True)
        for name in manifest:
            link = adapter_dataset/name
            if not link.exists():
                link.symlink_to(manifest_path.parent/f'fold{k}-{name}')
    for name,expected in manifest.items():
        with (adapter_dataset/name).open('rb') as f:
            assert file_digest(f,'sha256').hexdigest() == expected
    all_held = json.loads(fold_path.read_text())
    assert len(set(all_held)) == len(all_held)
    assert set(group.loc[all_held]).isdisjoint(group.loc[train.index.difference(all_held)])
    arch, sha = next(iter(ASSETS.items()))
    base_url = f'https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/{REVISION}'
    binary_url = f'https://github.com/ggml-org/llama.cpp/releases/download/{RELEASE}/{arch}'
    with ThreadPoolExecutor(2) as pool:
        model_job = pool.submit(retrieve, f'{base_url}/{QUANT}', work / QUANT, DIGEST)
        cpu_job = pool.submit(retrieve, binary_url, work / arch, sha)
        model, release_tar = model_job.result(), cpu_job.result()
    folder = work / 'release'
    with tarfile.open(release_tar) as release:
        release.extractall(folder, filter='data')
    binary = next(folder.rglob('llama-server'))
    adapter = work / f'yesno-fold{k}.gguf'
    adapter_to_gguf(adapter_dataset, model, adapter)
    import os
    library = ':'.join(sorted({str(p.parent) for p in folder.rglob('*.so*')}))
    env = dict(os.environ, LD_LIBRARY_PATH=library, GGML_BACKEND_PATH=str(binary.parent), HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    uri = 'http://127.0.0.1:18742'
    threads = str(min(4, len(os.sched_getaffinity(0))))
    command = [str(binary), '-m', str(model), '--lora', str(adapter), '--host', '127.0.0.1', '--port', '18742',
               '-ngl', '0', '-np', '1', '-c', '4096', '-b', '256', '-ub', '128', '-t', threads, '-tb', threads,
               '--offline', '--no-webui', '--cache-ram', '0']

    def api(route, payload):
        request = Request(uri + route, data=json.dumps(payload, ensure_ascii=False).encode(), headers={'Content-Type': 'application/json'})
        with urlopen(request, timeout=360) as response:
            return json.load(response)

    def probabilities(prompt, allowed):
        result = api('/completion', dict(prompt=prompt, n_predict=1, n_probs=len(allowed), return_tokens=True,
                     cache_prompt=True, temperature=1., min_p=0., top_k=0, top_p=1., typical_p=1.,
                     post_sampling_probs=True, logit_bias=[[code, 100.] for code in allowed], seed=1487))
        item = result['completion_probabilities'][0]
        likelihood = {t['id']: t['prob'] for t in item['top_probs']}
        p = np.asarray([likelihood.get(code, 0.) for code in allowed])
        if not np.isfinite(p).all() or p.sum() < .995:
            raise RuntimeError(f'Unexpected candidate probabilities from local server: {p.tolist()}')
        return p / p.sum()

    def predict(qid, result):
        row = questions.loc[qid]
        old = base.at[qid, 'answer']
        evidence = base.at[qid, 'evidence'].split()
        sources = (list(map(int, evidence)), plan[qid]['rank'][:22], passage[qid]['rank'][:22],
                   [int(posts.index[j]) for j in original[questions.index.get_loc(qid)] if j >= 0],
                   [item[0] for item in dated.get(qid, {}).get('rank', [])])
        votes = {}
        for bank, weight in zip(sources, (2.3, 1., .85, 1., .7)):
            for i, pid in enumerate(bank):
                votes[pid] = votes.get(pid, 0.) + weight / (3 + i)
        docs = sorted(votes, key=votes.get, reverse=True)[:9]
        if not docs:
            return None
        assert all(str(posts.at[p,'date']) <= row.asked_at for p in docs)
        def render(order):
            clips, _ = snippets(row, order, posts)
            text = '\n'.join([f'{row.asked_at}. {row.question}', *(line[:310] for line in clips)])
            messages = [dict(role='system', content=INSTRUCTION), dict(role='user', content=text)]
            chat = tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=False, add_generation_prompt=True)
            return tokenizer.encode(chat, add_special_tokens=False)
        # Reverse the shown publications, then map pointer positions back to post IDs.
        prompt = render(docs)
        reverse_prompt = render(docs[::-1])
        a = probabilities(prompt, codes[:4])
        b = probabilities(reverse_prompt, codes[:4])
        probs = (a+b)/2
        best = int(probs.argmax())
        old_idx = LABELS.index(old) if old in LABELS else None
        old_prob = probs[old_idx] if old_idx is not None else 0.
        choice = LABELS[best]
        switch = (choice != old and probs[best] > .68 and probs[best] - old_prob > .28
                  and any(reader.at[qid, 'answer'] == choice for reader in readers))
        index = best if switch or old_idx is None else old_idx
        citations = probabilities([*prompt, codes[index], space], codes[:len(docs)]) if LABELS[index] != 'no_info' else np.zeros(len(docs))
        if LABELS[index] != 'no_info':
            reverse_cites = probabilities([*reverse_prompt, codes[index], space], codes[:len(docs)])
            citations = (citations + reverse_cites[::-1])/2
        order = np.argsort(-citations, kind='stable')
        if switch:
            evidence = [] if choice == 'no_info' else list(dict.fromkeys([*(str(docs[j]) for j in order[:2]), *evidence]))[:5]
            result.loc[qid] = choice, ' '.join(evidence)
        elif old_idx is not None and old != 'no_info' and citations[order[0]] > .48:
            evidence = list(dict.fromkeys([str(docs[order[0]]), *evidence]))[:5]
            result.at[qid, 'evidence'] = ' '.join(evidence)
        return dict(qid=qid, docs=docs, answer=probs.tolist(), citation=citations.tolist())

    result = base.copy()
    keys = held + test_ids
    with serve(command, env, out/f'yesno-routed-server-{k}.log', uri):
        for char,wanted in zip('123456789 ', [*codes,space]):
            assert api('/tokenize',dict(content=char,add_special=False))['tokens'] == [wanted]
        for j,qid in enumerate(keys,1):
            predict(qid,result)
            if j%8==0 or j==len(keys):
                result.loc[keys[:j]].to_csv(out/f'routed-fold-{k}.csv')
                print('Fold',k,'completed',j,'of',len(keys),flush=True)
    (out/f'routed-fold-{k}.json').write_text(json.dumps(dict(fold=k, held=len(held), test=len(test_ids), adapter=manifest, base=DIGEST)))



for fold in (0,1,2):
    run(fold)

from hashlib import file_digest,sha256
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

inputs=Path('/kaggle/input')
out=Path('/kaggle/working')
root=next(inputs.rglob('specialists-input.json')).parent/'reference/2b/overnight'
data=next(inputs.rglob('qwen-nf4')).parent/'data'
sys.path.insert(0,str(data))
import score,submission

def read(path):
    frame=pd.read_csv(path,dtype=str,keep_default_na=False).set_index('qid')
    assert frame.index.is_unique
    return frame

def bucket(qid):
    return int.from_bytes(sha256(('2b-yesno-v1:' + qid).encode()).digest()[:8], 'big') % 4

def digest(path):
    with path.open('rb') as binary:
        return file_digest(binary,'sha256').hexdigest()

train,test=[read(data/f'{s}.csv') for s in ('train','test')]
groups=read(data/'train_groups.csv').group
articles=pd.read_parquet(data/'corpus.parquet',columns=['post_id','date']).set_index('post_id').date.astype(str)
base=pd.concat([read(root/f'numeric-archive{s}.csv') for s in ('-oof','')])
questions=pd.concat([train,test])
base=base.loc[questions.index]
result=base.copy()
arch=next(inputs.rglob('four-ids-0.json')).parent
source=out
expert2=next(inputs.rglob('yesno-cpu-test.csv'))
assert digest(expert2)==json.loads(expert2.with_name('yesno-cpu-test-manifest.json').read_text())['sha256']
shas={}
fold_report=[]
held_folds=[json.loads((arch/f'four-ids-{k}.json').read_text()) for k in range(4)]
all_ids=[qid for fold in held_folds for qid in fold]
assert len(all_ids)==len(set(all_ids)) and set(all_ids)==set(train.index)
for k,held_all in enumerate(held_folds):
    assert len(held_all)==200 and set(groups.loc[held_all]).isdisjoint(groups.loc[train.index.difference(held_all)])
    held=[q for q in held_all if train.at[q,'answer_format']=='yesno']
    testing=[q for q in test.index if test.at[q,'answer_format']=='yesno' and bucket(q)==k]
    if k==3:
        fold_report.append(dict(fold=k, held=len(held), test=len(testing), unchanged=True))
        continue
    part=read(source/f'routed-fold-{k}.csv')
    assert set(part.index)==set(held+testing)
    result.loc[part.index]=part
    shas[str(k)]=json.loads((source/f'routed-fold-{k}.json').read_text())
    fold_report.append(dict(fold=k,held=len(held),test=len(testing)))
assert len(train)==800 and len(test)==400
def validate(file,part,suffix):
    actual=read(file)
    assert list(actual.columns)==['answer','evidence'] and actual.index.equals(part.index)
    assert actual.answer.ne('').all() and not actual.answer.str.lower().isin(['nan','inf','+inf','-inf']).any()
    assert not submission.validate_rows(submission.read_csv(file,['qid','answer','evidence'],exact=True),submission.read_csv(data/('train.csv' if suffix else 'test.csv'),['qid','answer_format']),set(articles.index))
    assert all(articles.at[int(p)]<=part.at[q,'asked_at'] for q,row in actual.iterrows() for p in row.evidence.split())

def write_checked(table,stem):
    for part,suffix in ((train,'-oof'),(test,'')):
        file=out/f'{stem}{suffix}.csv'
        table.loc[part.index].to_csv(file)
        validate(file,part,suffix)

write_checked(result,'yesno-routed')
assert read(data/'sample_submission.csv').index.equals(test.index)
labels=score.load_gold([str(data/'train.csv')])
blocks=defaultdict(lambda:np.zeros(2))
def outcome(row,table):
    q=row['id']
    return score.score_item(row,dict(answer=table.at[q,'answer'],evidence=table.at[q,'evidence'].split()))
s0,s1=[],[]
for item in labels:
    a,b=outcome(item,base),outcome(item,result)
    s0.append(a)
    s1.append(b)
    blocks[groups.at[item['id']]]+=item['_w']*np.array([1.,b['s']-a['s']])
cells=np.asarray(list(blocks.values()))
boot=cells[np.random.default_rng(42).integers(len(cells),size=(4000,len(cells)))].sum(1)
report=dict(n=len(train),test=len(test),stories=len(blocks),router='sha256 first 8 bytes big endian mod 4; prefix 2b-yesno-v1:',folds=fold_report,base=score.total(s0),candidate=score.total(s1),ci=(100*np.quantile(boot[:,1]/boot[:,0],[.025,.975])).tolist(),test_changed_answers=int(result.loc[test.index].answer.ne(base.loc[test.index].answer).sum()),test_changed_evidence=int(result.loc[test.index].evidence.ne(base.loc[test.index].evidence).sum()),sha256=digest(out/'yesno-routed.csv'),oof_sha256=digest(out/'yesno-routed-oof.csv'),components=shas,fold2_test_sha256=digest(expert2))
for row in fold_report:
    ids=set(json.loads((arch/f"four-ids-{row['fold']}.json").read_text()))
    old=[entry for entry in s0 if entry['qid'] in ids]
    new=[entry for entry in s1 if entry['qid'] in ids]
    row['all_base']=score.total(old)
    row['all_candidate']=score.total(new)
    row['yesno_base']=score.total([e for e in old if train.at[e['qid'],'answer_format']=='yesno'])
    row['yesno_candidate']=score.total([e for e in new if train.at[e['qid'],'answer_format']=='yesno'])
(out/'yesno-routed-metrics.json').write_text(json.dumps(report,indent=2))
print(report,flush=True)

merged_dir=next(inputs.rglob('merged-metrics.json')).parent
origin=json.loads((merged_dir/'merged-metrics.json').read_text())
pinned={'train':'aba1bd03e43f55e45af5be2727927f89ea053df54632e992627b8f0b1fbdc346',
        'test':'eb9f322221d98a37ba61f46e26cfa1ca750f875563a86b3e3d4e686fdef9e07a'}
pieces=[]
for part,name,suffix in ((train,'train','-oof'),(test,'test','')):
    path=merged_dir/f'merged-evidence{suffix}.csv'
    assert digest(path)==origin[name]['sha256']==pinned[name]
    validate(path,part,suffix)
    pieces.append(read(path))
merged=pd.concat(pieces).loc[questions.index]
combined=merged.copy()
yesno=questions.index[questions.answer_format.eq('yesno')]
combined.loc[yesno]=result.loc[yesno]
write_checked(combined,'counterbalanced-merged')
blocks=defaultdict(lambda:np.zeros(2))
old,new=[],[]
for item in labels:
    a,b=outcome(item,merged),outcome(item,combined)
    old.append(a)
    new.append(b)
    blocks[groups.at[item['id']]]+=item['_w']*np.array([1.,b['s']-a['s']])
cells=np.asarray(list(blocks.values()))
boot=cells[np.random.default_rng(42).integers(len(cells),size=(4000,len(cells)))].sum(1)
assert abs(score.total(old)-origin['CV'])<1e-8

prior=pd.concat([read(next(inputs.rglob('yesno-routed-merged'+suffix+'.csv'))) for suffix in ('-oof','')]).loc[questions.index]
scores_new=[];scores_old=[]
for item in labels:
    scores_old.append(outcome(item,prior))
    scores_new.append(outcome(item,combined))
w=np.array([r['w'] for r in scores_old])
delta=np.array([b['s']-a['s'] for a,b in zip(scores_old,scores_new)])
ids=[r['qid'] for r in scores_old]
blocks=pd.DataFrame({'weight':w,'delta':w*delta},index=ids).groupby(groups).sum().to_numpy()
resample=np.random.default_rng(42).integers(len(blocks),size=(10000,len(blocks)))
boot=blocks[resample].sum(1)
summary=dict(previous=score.total(scores_old),score=score.total(scores_new),n=len(ids),test=len(test),ci=(100*np.quantile(boot[:,1]/boot[:,0],[.025,.975])).tolist(),sha256=digest(out/'counterbalanced-merged.csv'))
(out/'counterbalanced-metrics.json').write_text(json.dumps(summary,indent=2))
print(summary)
