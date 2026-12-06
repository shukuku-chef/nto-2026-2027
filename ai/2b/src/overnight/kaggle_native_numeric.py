"""Score numbered arithmetic options with the original folded reader adapters."""
from concurrent.futures import ThreadPoolExecutor
import json
from math import isfinite
import os
from pathlib import Path
import random
import re
from string import ascii_uppercase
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
work = Path('/kaggle/temp/nto-native-numeric')
work.mkdir(parents=True, exist_ok=True)
root = next(inputs.rglob('specialists-input.json')).parent / 'reference/2b/overnight'
data = next(inputs.rglob('qwen-nf4')).parent / 'data'
helper = next(inputs.rglob('cpu_moe.py')).parent
sys.path[:0] = [str(root), str(data), str(helper), str(root / 'kaggle/program-four')]
import score
from calculate import compute, snippets
from calculation_proof import published_date
from compact_pointer import events, operator
from cpu_moe import ASSETS, RELEASE, retrieve, serve
from focus_grounding import proof_score, stems

try:
    import gguf
except ModuleNotFoundError:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'gguf==0.18.0'], check=True)
    import gguf

QUANT = 'Qwen3.5-4B-Q4_K_M.gguf'
REVISION = 'e87f176479d0855a907a41277aca2f8ee7a09523'
DIGEST = '00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4'
CHOICES = ascii_uppercase[:23]
SYSTEM = ('Ответь на числовой вопрос по архиву на заданную дату. Проверь единицу измерения. '
          'Для срока найди оба указанных события и проверь даты. Для стоимости, числа и доли '
          'проверь, к чему относится каждое число. Посчитай ответ и выбери одну букву. '
          'Если точного ответа среди вариантов нет, напиши X.')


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


def fold_choices(row, options, posts):
    pids = list(dict.fromkeys([*(p for option in options[:5] for p in (option['pair'] or option['evidence'][:1])),
                               *(p for option in options for p in option['evidence'][:2])]))[:11]
    local = {pid: j for j, pid in enumerate(pids, 1)}
    clips, _ = snippets(row, pids, posts)
    lines = [f'{row.asked_at}. {row.question}', f'Единица: {row.unit}', *(p[:190] for p in clips), 'Ответы:']
    for char, option in zip(CHOICES, options):
        c = [local[p] for p in option['evidence'][:2] if p in local]
        ref = f' посты {" ".join(map(str, c))}' if c else ''
        dates = ', '.join(option.get('dates', ()))
        note = f' даты {dates}' if dates else ''
        lines.append(f'{char} {option["answer"]}{ref}{note}')
    return '\n'.join(lines)


def equal(answer, target):
    return score.correct(score.norm(answer, 'number')[0], score.norm(target, 'number')[0], 'number')


def source_check(row, option, earlier, posts):
    def article(pid):
        p = posts.loc[int(pid)]
        assert str(p.date) <= row.asked_at
        return dict(text=p.text, date=str(p.date))

    op = operator(row.unit)
    if option['pair'] and op:
        left, right = option['pair']
        sources = [article(p) for p in (left, right)]
        dates = option.get('dates') or [p['date'] for p in sources]
        if dates[0] < dates[1] and equal(compute(f'{op}(@1,@2)', dates)[0], option['answer']):
            phrases = events(row.question)
            if all(published_date(day, {}, {p: text}) and stems(phrase) & stems(text['text'])
                   for p, day, text, phrase in zip((left, right), dates, sources, phrases)):
                return True
    packet = dict(question=row.question, unit=row.unit, date=row.asked_at, format='number')
    new = proof_score(option['answer'], packet, [article(p) for p in option['evidence'][:3]])
    old = proof_score(earlier['answer'], packet, [article(p) for p in earlier['evidence'][:3]])
    return new >= .55 and new >= old + .035


def run():
    train, test = (read(data / f'{part}.csv') for part in ('train', 'test'))
    base = read(root / 'numeric-archive-oof.csv')
    gold = {item['id']: item for item in score.load_gold([str(data / 'train.csv')])}
    groups = read(data / 'train_groups.csv').group
    posts = pd.read_parquet(data / 'corpus.parquet', columns=['post_id','date','text']).set_index('post_id')
    catalog = json.loads((root / 'checks/numeric-choice-event-candidates.json').read_text())
    archived = next(inputs.rglob('four-ids-0.json')).parent
    membership = {qid: fold for fold in range(4) for qid in json.loads((archived / f'four-ids-{fold}.json').read_text())}
    assert set(membership) == set(train.index)
    chooser = random.Random(1772)
    selected = []
    for fold in range(4):
        for level, count in (('heavy', 18), ('medium', 12)):
            ids = [qid for qid in train.index[(train.level == level) & train.answer_format.eq('number')]
                   if membership[qid] == fold and catalog.get(qid)]
            chooser.shuffle(ids)
            selected.extend(ids[:count])
    chooser.shuffle(selected)
    print('Constrained numeric evaluation on', len(selected), 'held questions', flush=True)
    weights = next(p.parent for p in inputs.rglob('tokenizer_config.json') if p.parent.name == 'Qwen3.5-4B')
    tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
    vocab = {c: tokenizer.encode(c, add_special_tokens=False) for c in CHOICES + 'X'}
    assert all(len(t) == 1 for t in vocab.values())
    asset, checksum = next(iter(ASSETS.items()))
    base_url = f'https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/{REVISION}'
    binary_url = f'https://github.com/ggml-org/llama.cpp/releases/download/{RELEASE}/{asset}'
    with ThreadPoolExecutor(2) as pool:
        model_job = pool.submit(retrieve, f'{base_url}/{QUANT}', work / QUANT, DIGEST)
        asset_job = pool.submit(retrieve, binary_url, work / asset, checksum)
        model, release_tar = model_job.result(), asset_job.result()
    folder = work / 'release'
    with tarfile.open(release_tar) as release:
        release.extractall(folder, filter='data')
    binary = next(folder.rglob('llama-server'))
    adapters = []
    for fold in range(4):
        source = archived / f'four-adapter-{fold}'
        dest = work / f'numeric-fold-{fold}.gguf'
        adapter_to_gguf(source, model, dest)
        adapters.extend(['--lora', str(dest)])
    library = ':'.join(sorted({str(p.parent) for p in folder.rglob('*.so*')}))
    env = dict(os.environ, LD_LIBRARY_PATH=library, GGML_BACKEND_PATH=str(binary.parent), HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    uri = 'http://127.0.0.1:18742'
    threads = str(min(4, len(os.sched_getaffinity(0))))
    command = [str(binary), '-m', str(model), *adapters, '--lora-init-without-apply', '--host', '127.0.0.1', '--port', '18742',
               '-ngl', '0', '-np', '1', '-c', '4096', '-b', '256', '-ub', '128', '-t', threads, '-tb', threads,
               '--offline', '--no-webui', '--cache-ram', '0']

    def api(route, payload):
        req = Request(uri + route, data=json.dumps(payload, ensure_ascii=False).encode(), headers={'Content-Type': 'application/json'})
        with urlopen(req, timeout=360) as response:
            return json.load(response)

    def options_probability(prompt, letters, fold):
        ids = [vocab[c][0] for c in letters]
        result = api('/completion', dict(prompt=prompt, n_predict=1, n_probs=len(ids), return_tokens=True,
                     cache_prompt=True, temperature=1., min_p=0., top_k=0, top_p=1., typical_p=1.,
                     post_sampling_probs=True, logit_bias=[[code, 100.] for code in ids], seed=1772,
                     lora=[dict(id=fold, scale=1.)]))
        values = {t['id']: t['prob'] for t in result['completion_probabilities'][0]['top_probs']}
        p = np.asarray([values.get(k, 0.) for k in ids])
        if not isfinite(p.sum()) or p.sum() < .995:
            raise RuntimeError(f'Unexpected probabilities {p.tolist()}')
        return p / p.sum()

    log = out / 'native-numeric-server.log'
    decisions, stats = [], []
    with serve(command, env, log, uri):
        assert api('/tokenize', dict(content='X', add_special=False))['tokens'] == vocab['X']
        start = time.monotonic()
        for j, qid in enumerate(selected, 1):
            row = train.loc[qid]
            old = dict(answer=base.at[qid, 'answer'], evidence=list(map(int, base.at[qid, 'evidence'].split())), pair=[])
            options = [old, *[item for item in catalog[qid] if not equal(item['answer'], old['answer'])][:22]]
            order = list(range(len(options)))
            random.Random(qid).shuffle(order)
            prompt = fold_choices(row, [options[k] for k in order], posts)
            messages = [dict(role='system', content=SYSTEM), dict(role='user', content=prompt)]
            text = tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=False, add_generation_prompt=True)
            allowed = CHOICES[:len(options)] + 'X'
            probabilities = options_probability(tokenizer.encode(text, add_special_tokens=False), allowed, membership[qid])
            top = int(probabilities.argmax())
            best = order[top] if top < len(order) else 0
            old_prob = probabilities[order.index(0)]
            guard = best if (best and probabilities[top] > .60 and probabilities[top] - old_prob > .26
                             and source_check(row, options[best], old, posts)) else 0
            item = gold[qid]
            values = [score.score_item(item, option)['s'] for option in options]
            decisions.append(dict(qid=qid, options=options, order=order, probabilities=probabilities.tolist(), top=best, guarded=guard))
            stats.append([groups.at[qid], item['_w'], values[0], values[best], values[guard], max(values), guard != 0])
            if j == 1 or j % 10 == 0:
                print('Predicted', j, 'of', len(selected), 'seconds', round(time.monotonic() - start), flush=True)
    scores = np.asarray([s[2:] for s in stats])
    weight = np.asarray([s[1] for s in stats])
    by_story = {}
    for s in stats:
        cell = by_story.setdefault(s[0], np.zeros(2))
        cell += s[1] * np.array([1., s[4] - s[2]])
    blocks = np.array(list(by_story.values()))
    boot = blocks[np.random.default_rng(42).integers(len(blocks), size=(2000, len(blocks)))].sum(1)
    report = dict(zip(('incumbent','direct','guarded','oracle','changed_weight'), (100 * np.average(scores, axis=0, weights=weight)).tolist()))
    report.update(n=len(stats), stories=len(by_story), interval=(100 * np.quantile(boot[:, 1] / boot[:, 0], [.025, .975])).tolist())
    print(report, flush=True)
    (out / 'native-numeric-choices.json').write_text(json.dumps(decisions, ensure_ascii=False))
    (out / 'native-numeric-metrics.json').write_text(json.dumps(report, indent=2))


run()
