"""Check whether a saved yes/no adapter can run through llama.cpp on Kaggle CPU."""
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
    test_ids = [qid for qid in test.index[test.answer_format.eq('yesno')] if bucket(qid)==k and k<2]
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
        clips, _ = snippets(row, docs, posts)
        text = '\n'.join([f'{row.asked_at}. {row.question}', *(line[:310] for line in clips)])
        messages = [dict(role='system', content=INSTRUCTION), dict(role='user', content=text)]
        chat = tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=False, add_generation_prompt=True)
        prompt = tokenizer.encode(chat, add_special_tokens=False)
        probs = probabilities(prompt, codes[:4])
        best = int(probs.argmax())
        old_idx = LABELS.index(old) if old in LABELS else None
        old_prob = probs[old_idx] if old_idx is not None else 0.
        choice = LABELS[best]
        switch = (choice != old and probs[best] > .68 and probs[best] - old_prob > .28
                  and any(reader.at[qid, 'answer'] == choice for reader in readers))
        index = best if switch or old_idx is None else old_idx
        citations = probabilities([*prompt, codes[index], space], codes[:len(docs)]) if LABELS[index] != 'no_info' else np.zeros(len(docs))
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
