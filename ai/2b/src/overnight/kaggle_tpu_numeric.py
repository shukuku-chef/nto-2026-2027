"""Train the numeric choice reader from the same fold adapter on TPU."""
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time
from string import ascii_uppercase

import numpy as np
import pandas as pd
import torch
import torch_xla
import torch_xla.core.xla_model as xm
import torch_xla.runtime as xr


inputs = Path('/kaggle/input')
out = Path('/kaggle/working')
root = next(inputs.rglob('specialists-input.json')).parent / 'reference/2b/overnight'
data = next(inputs.rglob('qwen-nf4')).parent / 'data'
source = next(inputs.rglob('factorized-input.json')).parent
if importlib.metadata.version('transformers') != '5.23.0':
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'transformers==5.23.0', 'peft==0.21.3'], check=True)

from peft import PeftModel
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

sys.path[:0] = [str(root), str(data), str(source), str(root / 'kaggle/program-four')]
import score
from calculate import compute, snippets
from calculation_proof import published_date
from compact_pointer import events, operator
from focus_grounding import proof_score, stems
from split_by_ids import reader_folds

# Read the shared prompt builder without importing the CUDA-only model loader.
choice_code = (root / 'train_numeric_choice.py').read_text()
prompt_code = choice_code[choice_code.index('LABELS='):choice_code.index('\ndef run():')]
exec(prompt_code)


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index('qid')


def equal(answer, target):
    return score.correct(score.norm(answer, 'number')[0], score.norm(target, 'number')[0], 'number')


def evidence_works(row, guess, old, posts):
    def source_for(p):
        return dict(text=posts.at[p, 'text'], date=str(posts.at[p, 'date']))

    op = operator(row.unit)
    if guess['pair'] and op:
        sources = [source_for(p) for p in guess['pair']]
        dates = guess.get('dates') or [p['date'] for p in sources]
        clues = events(row.question)
        if dates[0] < dates[1] and equal(compute(f'{op}(@1,@2)', dates)[0], guess['answer']) and all(
            published_date(d, {}, {pid: src}) and stems(phrase) & stems(src['text'])
            for d, pid, src, phrase in zip(dates, guess['pair'], sources, clues)
        ):
            return True
    packet = dict(question=row.question, unit=row.unit, format='number', date=row.asked_at)
    candidate = proof_score(guess['answer'], packet, [source_for(p) for p in guess['evidence'][:3]])
    incumbent = proof_score(old.answer, packet, [source_for(int(p)) for p in old.evidence.split()[:3]])
    return candidate >= .55 and candidate >= incumbent + .035


def run():
    assert xr.device_type() == 'TPU'
    torch.manual_seed(2963)
    device = torch_xla.device()
    print('TPU runtime', torch.__version__, torch_xla.__version__, device, flush=True)
    train = read(data / 'train.csv')
    groups = read(data / 'train_groups.csv').loc[train.index, 'group']
    fit, held = reader_folds(train, groups, source / 'kaggle/four-output')[0]
    catalog = json.loads((root / 'checks/numeric-choice-event-candidates.json').read_text())
    fit = [q for q in train.index[fit] if catalog.get(q)]
    held = [q for q in train.index[held] if catalog.get(q)]
    assert set(groups.loc[fit]).isdisjoint(groups.loc[held])
    base = read(root / 'numeric-archive-oof.csv').loc[held]
    posts = pd.read_parquet(data / 'corpus.parquet', columns=['date', 'post_id', 'text']).set_index('post_id')
    weights = next(p.parent for p in inputs.rglob('config.json') if p.parent.name == 'Qwen3.5-4B')
    adapter = next(p.parent for p in inputs.rglob('adapter_config.json') if p.parent.name == 'four-adapter-0')
    tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(weights, dtype=torch.bfloat16,
                    attn_implementation='eager', local_files_only=True)
    model.config.use_cache = False
    model = PeftModel.from_pretrained(model, adapter, is_trainable=True).to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=6e-5, weight_decay=.015, foreach=False)
    length = 1280
    codes = []
    for char in 'X' + LABELS:
        tokens = tokenizer.encode(char, add_special_tokens=False)
        assert len(tokens) == 1
        codes.append(tokens[0])
    codes = torch.tensor(codes, device=device)
    rng = np.random.default_rng(2963)

    def logits(row, options):
        chat = messages(row, options, posts, snippets)
        text = tokenizer.apply_chat_template(chat, tokenize=False, enable_thinking=False, add_generation_prompt=True)
        ids = tokenizer.encode(text, add_special_tokens=False)[-length:]
        pad = length - len(ids)
        seq = torch.tensor([[tokenizer.pad_token_id] * pad + ids], device=device)
        mask = torch.tensor([[0] * pad + [1] * len(ids)], device=device)
        positions = torch.clamp(mask.cumsum(1) - 1, min=0)
        output = model(input_ids=seq, attention_mask=mask, position_ids=positions, use_cache=False,
                       logits_to_keep=1).logits[0, -1].float()
        selected = output.index_select(0, codes)
        allowed = torch.tensor(np.arange(len(LABELS) + 1) <= len(options), device=device)
        return selected.masked_fill(~allowed, -10000.)

    model.train()
    optimizer.zero_grad(set_to_none=False)
    started = time.monotonic()
    for i, qid in enumerate(rng.permutation(fit), 1):
        row = train.loc[qid]
        options = list(catalog[qid])
        rng.shuffle(options)
        matches = [j for j, guess in enumerate(options, 1) if equal(guess['answer'], row.answer)] or [0]
        positive = torch.tensor(np.isin(np.arange(len(LABELS) + 1), matches), device=device)
        raw = logits(row, options)
        loss = (raw.logsumexp(0) - raw.masked_fill(~positive, -10000.).logsumexp(0))
        loss = loss * torch.tensor(np.sqrt(score.W[row.level]) / 6, device=device, dtype=torch.float32)
        loss.backward()
        if i % 4 == 0 or i == len(fit):
            torch.nn.utils.clip_grad_norm_(trainable, 1., foreach=False)
            xm.optimizer_step(optimizer)
            optimizer.zero_grad(set_to_none=False)
        torch_xla.sync()
        if i == 1 or i % 12 == 0 or i == len(fit):
            value = float(loss.detach().cpu())
            assert np.isfinite(value)
            print('Training', i, 'of', len(fit), 'loss', value, 'seconds', round(time.monotonic() - started), flush=True)

    model.eval()
    model.gradient_checkpointing_disable()
    direct, guarded = base.copy(), base.copy()
    records = []
    with torch.no_grad():
        for qid in held:
            row = train.loc[qid]
            options = catalog[qid]
            prob = logits(row, options).softmax(0).cpu().numpy()[:len(options) + 1]
            records.append(dict(qid=qid, p=prob.tolist()))
            selected = int(prob.argmax())
            if not selected:
                continue
            guess = options[selected - 1]
            old = base.loc[qid]
            if equal(guess['answer'], old.answer):
                continue
            result = [guess['answer'], ' '.join(map(str, guess['evidence']))]
            direct.loc[qid] = result
            p_old = max((p for p, option in zip(prob[1:], options) if equal(option['answer'], old.answer)), default=0.)
            if prob[selected] > .64 and prob[selected] - p_old > .30 and evidence_works(row, guess, old, posts):
                guarded.loc[qid] = result
    reports = {}
    for name, frame in [('base', base), ('direct', direct), ('guarded', guarded)]:
        path = out / f'tpu-numeric-{name}.csv'
        frame.to_csv(path)
        reports[name] = score.run(str(path), [str(data / 'train.csv')], subset=True)[1]['S']
    (out / 'tpu-numeric-probabilities.json').write_text(json.dumps(records))
    (out / 'tpu-numeric-metrics.json').write_text(json.dumps(reports, indent=2))
    model.save_pretrained(out / 'tpu-numeric-adapter')
    print(reports, flush=True)


run()
