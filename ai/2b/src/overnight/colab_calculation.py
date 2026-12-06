"""Adapt Qwen to emit a checked calculation or a direct answer."""
import argparse
import importlib.util
import json
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

from submission import valid_answer


def load_source(path):
    spec = importlib.util.spec_from_file_location('reason', path)
    reason = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reason)
    return reason


def message(row):
    system = (
        'Ответь по приведённым публикациям. Для ответа укажи число или дату ГГГГ-ММ-ДД. '
        'Если считаешь интервал, пиши days(A,B), months(A,B) или years(A,B). '
        'Даты A и B записывай как ГГГГ-ММ-ДД или @1, @2 и т.д. для даты публикации. '
        'Можно указать sum(A,B), diff(A,B), ratio(A,B), increase(A,B) для арифметики. '
        'Если сведений нет, пиши no_info. Если есть только обещание, пиши promised. '
        'Одна строка в формате ответ|номера публикаций, номера через пробел.'
    )
    refs = [f"[{i}] {p['date']}. {p['text']}" for i, p in enumerate(row['posts'], 1)]
    user = '\n'.join([f"{row['date']}. {row['question']}", f"Единица: {row['unit']}", *refs])
    return [{'role':'system','content':system}, {'role':'user','content':user}]


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--reason', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    fit = json.loads((args.folder / 'fit.json').read_text())
    held = json.loads((args.folder / 'held.json').read_text())
    assert {r['qid'] for r in fit}.isdisjoint(r['qid'] for r in held)
    assert all('target' not in r and 'weight' not in r for r in held)
    reason = load_source(args.reason)
    seed = 8576
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model, tok, _ = reason.load_teacher(args.weights)

    model.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    layers = model.config.text_config.num_hidden_layers
    model = get_peft_model(model, LoraConfig(
        r=12, lora_alpha=24, lora_dropout=.05, task_type='CAUSAL_LM',
        target_modules=['q_proj','v_proj','gate_proj','up_proj','down_proj'],
        layers_to_transform=list(range(layers-10,layers)), layers_pattern='layers'))
    weights = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(weights, lr=8e-5, weight_decay=.01)
    scaler = torch.amp.GradScaler('cuda')
    model.config.use_cache = False

    def prefix(row):
        rendered = tok.apply_chat_template(message(row), tokenize=False, enable_thinking=False,
                                           add_generation_prompt=True)
        ids = tok.encode(rendered, add_special_tokens=False)
        if len(ids) > 1600:
            ids = ids[:1450] + ids[-150:]
        return ids

    start = time.monotonic()
    opt.zero_grad(set_to_none=True)
    model.train()
    order = []
    for _ in range(args.epochs):
        phase = fit.copy()
        random.shuffle(phase)
        order.extend(phase)
    if args.limit:
        order = order[:args.limit]
    for i, row in enumerate(order, 1):
        prompt = prefix(row)
        suffix = tok.encode(row['target']+tok.eos_token, add_special_tokens=False)
        seq = torch.tensor([prompt+suffix],device='cuda')
        label = torch.tensor(suffix,device='cuda')
        with torch.autocast('cuda',dtype=torch.float16):
            output = model(input_ids=seq, use_cache=False, logits_to_keep=len(suffix)+1)
            loss = F.cross_entropy(output.logits[0,:-1].float(), label) * row['weight']
        if not torch.isfinite(loss):
            raise ArithmeticError('Nonfinite QLoRA loss')
        scaler.scale(loss/6).backward()
        if i%6==0 or i==len(order):
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(weights, 1)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
        if i%20==0 or i in (1,6,len(order)):
            print(i, '/', len(order), 'examples', 'loss',round(float(loss.detach()),3),
                  'seconds', round(time.monotonic()-start),
                  'peak MiB',round(torch.cuda.max_memory_reserved()/2**20),flush=True)

    model.eval()
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    held = held[:8] if args.limit else held
    with args.output.open('w') as stream, torch.inference_mode():
        for i,row in enumerate(held,1):
            ids = prefix(row)
            seq = torch.tensor([ids],device='cuda')
            out=model.generate(input_ids=seq,attention_mask=torch.ones_like(seq),do_sample=False,
                               max_new_tokens=35,pad_token_id=tok.pad_token_id)
            text = tok.decode(out[0,len(ids):],skip_special_tokens=True)
            source = row['posts']
            result = reason.parse(text, row['format'], [d['id'] for d in source],
                                  [d['date'] for d in source], valid_answer)
            record = {'qid':row['qid'],'text':text,'result':result}
            stream.write(json.dumps(record,ensure_ascii=False)+'\n')
            stream.flush()
            if i%20==0 or i==len(held):
                print('Predicted',i,'/',len(held),'seconds',round(time.monotonic()-start),flush=True)


if __name__ == '__main__':
    run()
