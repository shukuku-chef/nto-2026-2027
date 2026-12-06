"""Read held-out numerical questions on CPU and verify evidence before scoring."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tarfile

import numpy as np
import pandas as pd
import psutil

inputs = Path('/kaggle/input')
out = Path('/kaggle/working')
work = Path('/kaggle/temp/nto-cpu-moe36')
work.mkdir(parents=True, exist_ok=True)
source = next(inputs.rglob('previous-packets.json')).parent
root = next(inputs.rglob('specialists-input.json')).parent / 'reference/2b/overnight'
data = next(inputs.rglob('qwen-nf4')).parent / 'data'
sys.path[:0] = [str(root), str(data)]
import score
from calculation_proof import contains_number, verify_formula
from focus_grounding import choose_grounded, stems


def read_json(path):
    return json.loads(path.read_text())


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index('qid')


def excerpt(text, question):
    if len(text) <= 460:
        return text
    tokens = stems(question)
    lines = re.split(r'(?<=[.!?])\s+|\n+', text)
    top = sorted(lines, key=lambda s: len(stems(s) & tokens) / (1 + len(s) / 300), reverse=True)[:3]
    return ' '.join(dict.fromkeys([lines[0][:95], *[line[:125] for line in top]])).strip()


def prepare():
    train = read(data / 'train.csv')
    base = read(root / 'numeric-archive-oof.csv')
    posts = pd.read_parquet(data / 'corpus.parquet', columns=['post_id', 'date', 'text']).set_index('post_id')
    seen = set(read_json(source / 'previous-packets.json'))
    planned, passages = [read_json(root / 'checks' / f'{name}-search-lists.json') for name in ('planned', 'passage')]
    hops = read_json(next(inputs.rglob('two-hop-source-lists.json')))
    rng = random.Random(1651)
    strata = []
    for level, count in (('heavy', 40), ('medium', 16)):
        possible = train.index[(train.level == level) & (train.answer_format == 'number')].difference(seen).tolist()
        rng.shuffle(possible)
        strata.append(possible[:count])
    selected = []
    for i, qid in enumerate(strata[0]):
        selected.append(qid)
        if i % 2 == 0 and i // 2 < len(strata[1]):
            selected.append(strata[1][i // 2])
    rows = []
    for qid in selected:
        q = train.loc[qid]
        old = [int(p) for p in base.at[qid, 'evidence'].split()]
        votes = {}
        for bank, w in ((old, 1.8), (planned[qid]['rank'][:12], 1.), (passages[qid]['rank'][:12], 1.1),
                        (hops[qid]['rank'][:10], .65)):
            for i, doc in enumerate(bank):
                votes[doc] = votes.get(doc, 0.) + w / (3 + i)
        chosen = sorted(votes, key=votes.get, reverse=True)[:12]
        documents = []
        for p in chosen:
            article = posts.loc[p]
            day = str(article.date)
            assert day <= q.asked_at
            documents.append(dict(id=p, date=day, text=excerpt(article.text, q.question)))
        rows.append(dict(qid=qid, question=q.question, date=q.asked_at, format=q.answer_format, unit=q.unit, posts=documents))
    packet = out / 'cpu-moe-packets.json'
    packet.write_text(json.dumps(rows, ensure_ascii=False))
    print('Prepared', len(rows), 'held-out questions without answers', flush=True)
    return packet, rows, base, posts


def compare(rows, records, base, posts):
    gold = {item['id']: item for item in score.load_gold([str(data / 'train.csv')])}
    groups = read(data / 'train_groups.csv').group
    differences = []
    chosen = []
    valid = 0
    for row, record in zip(rows, records):
        qid = row['qid']
        assert qid == record['qid']
        old = base.loc[qid]
        current = dict(answer=old.answer, evidence=old.evidence.split())
        direct = current
        guarded = current
        if record['result']:
            valid += 1
            answer, refs, program = record['result']
            refs = refs.split()
            direct = dict(answer=answer, evidence=refs)
            documents = {p['id']: p for p in row['posts'] if str(p['id']) in refs}
            verified = verify_formula(record['text'], row, refs) if program else contains_number(answer, row['unit'], documents)
            old_documents = [dict(date=str(posts.at[int(p), 'date']), text=posts.at[int(p), 'text']) for p in current['evidence']]
            if verified and documents and choose_grounded(answer, old.answer, row, list(documents.values()), old_documents, program):
                guarded = dict(answer=answer, evidence=list(dict.fromkeys([*refs, *current['evidence']]))[:5])
                chosen.append(qid)
        item = gold[qid]
        results = [score.score_item(item, candidate)['s'] for candidate in (current, direct, guarded)]
        differences.append([groups.at[qid], item['_w'], *results])
    w = np.array([v[1] for v in differences])
    vals = np.array([v[2:] for v in differences])
    strata = {}
    for row in differences:
        stats = strata.setdefault(row[0], np.zeros(2))
        stats += row[1] * np.array([1., row[4] - row[2]])
    blocks = np.array(list(strata.values()))
    rng = np.random.default_rng(42)
    simulated = blocks[rng.integers(len(blocks), size=(2000, len(blocks)))].sum(axis=1)
    interval = 100 * np.quantile(simulated[:, 1] / simulated[:, 0], [.025, .975])
    return dict(n=len(records), stories=len(strata), valid=valid, guarded_changes=len(chosen),
                paired_ci=interval.tolist(), scores=dict(zip(('baseline', 'direct', 'guarded'),
                (100 * np.average(vals, weights=w, axis=0)).tolist())))


def run():
    packet, rows, base, posts = prepare()
    model_dir = work / 'weights'
    model_dir.mkdir(exist_ok=True)
    disk = shutil.disk_usage(model_dir).free
    memory = psutil.virtual_memory().available
    print('CPU preflight disk', disk, 'RAM available', memory, flush=True)
    reserve = 2_500_000_000
    available = min(disk, memory) - reserve
    if available < 16_600_710_112:
        raise RuntimeError('CPU environment has insufficient memory or disk for pinned 35B quantizations')
    quantization = 'q4' if available >= 22_134_528_992 else 'q3'
    result = out / 'cpu-moe-predictions.jsonl'
    shutil.copyfile(root / 'kaggle/program-four/calculate.py', work / 'calculate.py')
    shutil.copyfile(data / 'submission.py', work / 'submission.py')
    shutil.copyfile(source / 'cpu_moe.py', work / 'cpu_moe.py')
    runner = work / 'reader.py'
    shutil.copyfile(Path(__file__), runner)
    command = [sys.executable, '-u', str(runner), '--read-model', '--input', str(packet), '--output', str(result),
               '--work', str(model_dir), '--budget', '300', '--timeout', '840', '--quantization', quantization,
               '--request-programs']
    try:
        subprocess.run(command, cwd=work, timeout=13200, check=True)
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as err:
        if not result.exists() or not result.stat().st_size:
            raise
        print('Scoring completed prefix after', repr(err), flush=True)
    records = [json.loads(line) for line in result.read_text().splitlines() if line.strip()]
    metrics = dict(model='Qwen3.6-35B-A3B', quantization=quantization, **compare(rows, records, base, posts))
    (out / 'cpu-moe-metrics.json').write_text(json.dumps(metrics, indent=2))
    print(metrics, flush=True)


def read_model():
    import cpu_moe

    cpu_moe.REVISION = 'a483e9e6cbd595906af30beda3187c2663a1118c'
    cpu_moe.MODELS = {
        'q3': ('Qwen3.6-35B-A3B-UD-Q3_K_M.gguf', '1b715841683f960bd9a49f008181bd910ee169b78d4cf465b6fde7f4d929ff99'),
        'q4': ('Qwen3.6-35B-A3B-UD-Q4_K_M.gguf', 'ac0e2c1189e055faa36eff361580e79c5bd6f8e76bffb4ce547f167d53e31a61'),
    }

    def prepare(directory, quantization):
        asset, checksum = next(iter(cpu_moe.ASSETS.items()))
        binary_url = f'https://github.com/ggml-org/llama.cpp/releases/download/{cpu_moe.RELEASE}/{asset}'
        name, digest = cpu_moe.MODELS[quantization]
        repo = 'https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF'
        model_url = f'{repo}/resolve/{cpu_moe.REVISION}/{name}'
        with ThreadPoolExecutor(2) as pool:
            downloadable = pool.submit(cpu_moe.retrieve, model_url, directory / name, digest)
            runtime = pool.submit(cpu_moe.retrieve, binary_url, directory / asset, checksum)
            model, release = downloadable.result(), runtime.result()
        folder = directory / 'release'
        with tarfile.open(release) as tar:
            tar.extractall(folder, filter='data')
        executable = next(folder.rglob('llama-server'))
        libs = ':'.join(sorted({str(p.parent) for p in folder.rglob('*.so*') if p.is_file()}))
        return model, executable, libs

    cpu_moe.prepare = prepare
    sys.argv.remove('--read-model')
    cpu_moe.run()


if '--read-model' in sys.argv:
    read_model()
else:
    run()
