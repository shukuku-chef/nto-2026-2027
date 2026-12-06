"""Train a single GPU QLoRA teacher to choose a supported answer."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import random
import string
import time

import torch
from peft import LoraConfig, get_peft_model

parser=argparse.ArgumentParser()
parser.add_argument('--folder',type=Path,required=True)
parser.add_argument('--weights',type=Path,required=True)
parser.add_argument('--reason',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--limit',type=int,default=0)
parser.add_argument('--passage-chars',type=int,default=105)
parser.add_argument('--predictions-json',type=Path)
args=parser.parse_args()
spec=importlib.util.spec_from_file_location('reason',args.reason)
reason=importlib.util.module_from_spec(spec)
spec.loader.exec_module(reason)
fit=json.loads((args.folder/'fit.json').read_text())
held=json.loads((args.folder/'held.json').read_text())
assert not {r['qid'] for r in fit}.intersection(r['qid'] for r in held)
assert all('utility' not in c for r in held for c in r['candidates'])
seed=3107
rng=random.Random(seed)
rng.shuffle(fit)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
model,tok,_=reason.load_teacher(args.weights)
# Keep the frozen embedding and output projection in FP16 on the T4.
model.requires_grad_(False)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
layers=model.config.text_config.num_hidden_layers
model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,task_type='CAUSAL_LM',
    target_modules=['q_proj','v_proj','gate_proj','up_proj','down_proj'],
    layers_to_transform=list(range(layers-8,layers)),layers_pattern='layers'))
weights=[p for p in model.parameters() if p.requires_grad]
optimizer=torch.optim.AdamW(weights,lr=6e-5,weight_decay=.01)
scaler=torch.amp.GradScaler('cuda')
model.config.use_cache=False
letters=string.ascii_uppercase[:12]
letter_ids=[]
for a in letters:
    found={seq[0] for form in (a,' '+a) if len(seq:=tok.encode(form,add_special_tokens=False))==1}
    assert found,a
    letter_ids.append(sorted(found))

status={'done':'состоялось','promised':'только запланировано','postponed':'перенесено',
        'cancelled':'отменено','yes':'да','no':'нет','no_info':'сведений нет','skip':'нет ответа'}

def prompt(row,order):
    options=json.loads(row['options']) if row['format']=='choice' else []
    lines=[f"Дата вопроса {row['asked_at']}. {row['question']}",f"Единица: {row['unit']}",
           "Выбери вариант, который подтверждается приведёнными постами. Напиши букву."]
    for letter,j in zip(letters,order):
        c=row['candidates'][j]
        a=c['answer']
        label=options[ord(a)-97] if options and a in tuple('abcd') and ord(a)-97<len(options) else status.get(a,a)
        passages=c['passages'].split(' / ')
        proof=' / '.join(t[:args.passage_chars] for t in passages[:2]).strip()
        lines.append(f'{letter}. {label} | {proof}')
    msg=[{'role':'user','content':'\n'.join(lines)}]
    text=tok.apply_chat_template(msg,tokenize=False,enable_thinking=False,add_generation_prompt=True)+'Ответ:'
    return tok(text,return_tensors='pt',add_special_tokens=False).to('cuda')

def logits(row,order):
    seq=prompt(row,order)
    raw=model(**seq,use_cache=False,logits_to_keep=1).logits[0,-1].float()
    return torch.stack([raw[ids].logsumexp(0) for ids in letter_ids[:len(order)]])

def predict(limit=None):
    model.eval()
    model.gradient_checkpointing_disable()
    results=[]
    scores={}
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
        for row in held[:limit]:
            order=list(range(len(row['candidates'])))
            shuffled=order.copy()
            random.Random(row['qid']).shuffle(shuffled)
            a=logits(row,order).log_softmax(0).tolist()
            b=logits(row,shuffled).log_softmax(0).tolist()
            values=[a[j]+b[shuffled.index(j)] for j in order]
            pick=max(order,key=values.__getitem__)
            if values[pick]-values[0]<.7:
                pick=0
            c=row['candidates'][pick]
            results.append([row['qid'],c['answer'],c['evidence']])
            if args.predictions_json:
                scores[row['qid']]=[{'date':candidate['answer'],'evidence':candidate['evidence'],'logit':v}
                                    for candidate,v in zip(row['candidates'],values)]
    with args.output.open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['qid','answer','evidence'])
        writer.writerows(results)
    if args.predictions_json:
        args.predictions_json.write_text(json.dumps(scores))
    print('Wrote',len(results),'validation rows',flush=True)

start=time.monotonic()
optimizer.zero_grad(set_to_none=True)
model.train()
order=fit[:args.limit] if args.limit else fit
for i,row in enumerate(order,1):
    ix=list(range(len(row['candidates'])))
    rng.shuffle(ix)
    utility=torch.tensor([row['candidates'][j]['utility'] for j in ix],device='cuda')
    target=(utility/.10).softmax(0)
    with torch.autocast('cuda',dtype=torch.float16):
        raw=logits(row,ix)
        loss=-(target*raw.log_softmax(0)).sum()*row['weight']
    if not torch.isfinite(loss):
        raise ArithmeticError('Nonfinite QLoRA loss')
    scaler.scale(loss/8).backward()
    if i%8==0 or i==len(order):
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(weights,1.)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
    if i%20==0 or i in (1,8,len(order)):
        print(i,'/',len(order),'loss',round(float(loss.detach()),3),'seconds',round(time.monotonic()-start),
              'peak MiB',round(torch.cuda.max_memory_reserved()/2**20),flush=True)
predict(8 if args.limit else None)
