"""Fine-tune a small adapter to select operands from dated posts."""
import argparse
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from compare import read, score
from compact_adaptation import load_reader
import compact_pointer

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('fold',type=int,choices=range(5))
parser.add_argument('--steps',type=int,default=0,help='Limit train examples in a smoke run')
parser.add_argument('--epochs',type=int,default=2)
parser.add_argument('--extra-targets',type=Path)
parser.add_argument('--teacher-answers',type=Path,help='Literal answers with checked document IDs')
parser.add_argument('--verify-proof',action='store_true',help='Check the cited operands or the local text around a number')
parser.add_argument('--base',type=Path,default=root/'token-pair-reranked')
parser.add_argument('--result-dir',type=Path)
parser.add_argument('--pointer',action='store_true',help='Predict publication indices instead of generating an expression')
parser.add_argument('--prediction-adapter',type=Path,help='Read a fitted adapter and run only inference')
args=parser.parse_args()
if args.pointer and (args.teacher_answers or args.verify_proof):
    parser.error('Teacher answers and proof verification are used for expression generation')
k=args.fold
spec=importlib.util.spec_from_file_location('formula_reader',root/'kaggle/program-four/calculate.py')
program=importlib.util.module_from_spec(spec)
spec.loader.exec_module(program)
spec=importlib.util.spec_from_file_location('submission',root/'data/submission.py')
submission=importlib.util.module_from_spec(spec)
spec.loader.exec_module(submission)
train,test=[read(root/'data'/f'{s}.csv') for s in ('train','test')]
questions=pd.concat([train,test])
groups=read(root/'data/train_groups.csv').loc[train.index,'group']
held=json.loads((root/f'kaggle/four-output/four-ids-{k}.json').read_text())
fit=train.index.difference(held)
if k<4:
    assert set(groups.loc[fit]).isdisjoint(groups.loc[held])
else:
    assert set(held)==set(test.index)
pool=json.loads((root/'kaggle/program-input/program-context.json').read_text())
labels=json.loads((root/'kaggle/program-input/program-targets-train.json').read_text())
posts=pd.read_parquet(root/'data/corpus.parquet').set_index('post_id')
stems=[args.base.with_name(f'{args.base.name}{s}.csv') for s in ('-oof','')]
current=pd.concat([read(p) for p in stems])
teachers={}
if args.teacher_answers:
    teachers=json.loads(args.teacher_answers.read_text())
    assert set(teachers)<=set(fit)
    for qid,record in teachers.items():
        row=train.loc[qid]
        ids=record['posts']
        assert row.answer_format=='number' and record['answer']==row.answer
        assert ids and set(map(str,ids))<=set(row.evidence.split())
        assert all(str(posts.at[p,'date'])<=row.asked_at for p in ids)
        if qid not in pool:
            pool[qid]=list(map(int,current.at[qid,'evidence'].split()))
if args.extra_targets:
    extra=json.loads(args.extra_targets.read_text())
    assert set(extra)<=set(fit)
    if k<4:
        assert set(groups.loc[list(extra)]).isdisjoint(groups.loc[held])
    context_base=read(root/'calendar-reader-oof.csv') if args.base==root/'token-pair-reranked' else current
    for qid,formulas in extra.items():
        row=train.loc[qid]
        assert row.answer_format=='number'
        for formula in formulas:
            ids=formula['posts']
            assert ids and all(str(posts.at[p,'date'])<=row.asked_at for p in ids)
            a,b=formula['args']
            if formula.get('report_dates'):
                assert [a,b]==[str(posts.at[p,'date']) for p in ids]
            result,valid=program.compute(f"{formula['op']}({a},{b})",[])
            assert valid and score.correct(float(result),score.norm(row.answer,'number')[0],'number')
        labels.setdefault(qid,[]).extend(formulas)
        if qid not in pool:
            pool[qid]=list(map(int,context_base.at[qid,'evidence'].split()))
fit=[i for i in fit if i in pool]
held=[i for i in held if i in pool]
if args.pointer:
    labels={qid:[rec for rec in records if rec.get('report_dates') and rec['args'][0]<rec['args'][1]]
            for qid,records in labels.items()}
    fit=[qid for qid in fit if labels.get(qid)]
model_dir=root/'nf4-compact'
seed=541+k
rng=np.random.default_rng(seed)
model,tok,vocab=load_reader(model_dir,args.prediction_adapter or model_dir/f'adapter-{k}',
                           seed,train=args.prediction_adapter is None)
if args.pointer:
    pointer_codes,pointer_space=compact_pointer.pointer_tokens(tok,vocab)
trainable=[p for p in model.parameters() if p.requires_grad]
assert len(held)
if args.prediction_adapter is None:
    assert trainable and len(fit)
    optimizer=torch.optim.AdamW(trainable,lr=7e-5,weight_decay=.015)

def prompt(row,ids,limit):
    msg,dates=program.messages(row,ids,posts)
    if args.pointer:
        msg[0]['content']=compact_pointer.instruction
    raw=tok.apply_chat_template(msg,tokenize=False,enable_thinking=False,add_generation_prompt=True)
    ids=vocab.encode(tok.encode(raw,add_special_tokens=False))
    if len(ids)>limit:
        ids=ids[:limit-100]+ids[-100:]
    return ids,dates

def sequence(qid):
    row=train.loc[qid]
    gold=[int(p) for p in row.evidence.split() if str(posts.at[int(p),'date'])<=row.asked_at]
    original=pool[qid][:6]
    supplied=labels.get(qid,[])
    teacher=teachers.get(qid)
    if supplied:
        choose=supplied[int(rng.integers(len(supplied)))]
        source=choose['posts']
    elif teacher:
        source=teacher['posts']
    else:
        source=gold[:2] if rng.random()<.75 else []
    ids=list(dict.fromkeys([*source,*original]))[:6]
    rng.shuffle(ids)
    seq,_=prompt(row,ids,1070)
    if args.pointer:
        a,b=[ids.index(d) for d in source]
        return seq,[pointer_codes[a],pointer_space,pointer_codes[b],vocab.compact[tok.eos_token_id]]
    if teacher and not supplied:
        preferred=list(dict.fromkeys([*teacher['posts'],*gold]))
        refs=' '.join(str(i) for i in [ids.index(p)+1 for p in preferred if p in ids][:5])
        answer=f"{teacher['answer']}|{refs}"
    else:
        answer=program.target(row,qid,ids,labels,rng,True)
    y=vocab.encode(tok.encode(answer+tok.eos_token,add_special_tokens=False))
    return seq,y

started=time.monotonic()
for epoch in range(0 if args.prediction_adapter else args.epochs):
    rows=rng.permutation(fit)
    if args.steps:
        rows=rows[:args.steps]
    model.train()
    optimizer.zero_grad(set_to_none=True)
    for i,qid in enumerate(rows):
        seq,y=sequence(qid)
        x=torch.tensor([seq+y],device='cuda')
        truth=torch.tensor(y,device='cuda')
        with torch.autocast('cuda',dtype=torch.float16):
            raw=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False,
                      logits_to_keep=len(y)+1).logits[0,:-1].float()
            loss=torch.nn.functional.cross_entropy(raw,truth)
        assert torch.isfinite(loss)
        (loss/4).backward()
        if (i+1)%4==0 or i+1==len(rows):
            torch.nn.utils.clip_grad_norm_(trainable,1)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if i%20==0 or i+1==len(rows):
            print(k,epoch,i+1,len(rows),'loss',round(float(loss.detach()),3),
                  'seconds',round(time.monotonic()-started),
                  'peak MiB',round(torch.cuda.max_memory_reserved()/2**20),flush=True)

model.eval()
model.gradient_checkpointing_disable()
model.config.use_cache=True
eos=[vocab.compact[i] for i in (tok.eos_token_id,tok.pad_token_id)]
base=current.loc[held].copy()
pred=base.copy()
raw_predictions=[]
duration_questions=set(json.loads((root/'interval-proposals.json').read_text())) if args.pointer else set()
if args.verify_proof:
    from calculation_proof import verify_formula
    from focus_grounding import proof_score

    def documents(ids):
        return [{'id':p,'date':str(posts.at[p,'date']),'text':posts.at[p,'text']} for p in ids]

    def verified(row,proposed,picks,ids,original,raw,is_formula):
        packet={'date':row.asked_at,'question':row.question,'format':'number',
                'unit':row.unit,'posts':documents(ids)}
        if is_formula:
            return verify_formula(raw,packet,set(map(str,picks)))
        now=proof_score(proposed,packet,documents(picks))
        prior=proof_score(original.answer,packet,documents(list(map(int,original.evidence.split()))))
        return now>=.55 and now>=prior+.035

with torch.inference_mode():
    for qid in held:
        if args.pointer and qid not in duration_questions:
            continue
        row=questions.loc[qid]
        ids=pool[qid][:9]
        seq,dates=prompt(row,ids,1840)
        if args.pointer:
            op=compact_pointer.operator(row.unit)
            options=compact_pointer.pairs(model,seq,dates,pointer_codes,pointer_space,program.compute,op)
            picked=compact_pointer.choose(options,base.at[qid,'answer'],score.norm,score.correct)
            raw_predictions.append(dict(qid=qid,ids=ids,picked=picked,options=options))
            if picked:
                answer,a,b,_=picked
                joined=list(dict.fromkeys([str(ids[a]),str(ids[b]),*base.at[qid,'evidence'].split()]))[:5]
                pred.loc[qid]=[answer,' '.join(joined)]
            continue
        x=torch.tensor([seq],device='cuda')
        out=model.generate(input_ids=x,attention_mask=torch.ones_like(x),do_sample=False,
            max_new_tokens=38,pad_token_id=eos[1],eos_token_id=eos,use_cache=True)[0,len(seq):].tolist()
        decoded=tok.decode([vocab.original[i] for i in out],skip_special_tokens=True)
        a,_,tail=decoded.strip().partition('|')
        try:
            a,used=program.compute(a.strip().lower().replace('−','-'),dates)
        except (ValueError,ArithmeticError):
            a,used='',False
        valid=submission.valid_answer(a,'number')
        picks=list(dict.fromkeys(ids[int(s)-1] for s in program.re.findall(r'(?<!\d)\d{1,2}(?!\d)',tail)
                                 if 0<int(s)<=len(ids)))
        accepted=bool(valid and picks and (verified(row,a,picks,ids,base.loc[qid],decoded,used)
                      if args.verify_proof else used))
        raw_predictions.append(dict(qid=qid,valid=valid,expression=used,answer=a,evidence=picks,accepted=accepted))
        if accepted:
            joined=list(dict.fromkeys([*map(str,picks),*base.at[qid,'evidence'].split()]))[:5]
            pred.loc[qid]=[a,' '.join(joined)]

folder=args.result_dir or root/'checks'
folder.mkdir(parents=True,exist_ok=True)
prefix=folder/f'compact-{"pointer" if args.pointer else "program"}-{k}'
out=prefix.with_suffix('.csv')
pred.to_csv(out)
prefix.with_suffix('.json').write_text(json.dumps(raw_predictions,ensure_ascii=False))
if args.pointer:
    print('Eligible durations',len(raw_predictions),'changes',sum(r['picked'] is not None for r in raw_predictions),flush=True)
else:
    print('Valid answers',sum(r['valid'] for r in raw_predictions),'valid expressions',
          sum(r['valid'] and r['expression'] for r in raw_predictions),'rows',len(pred),flush=True)
if k<4:
    compare_path=prefix.with_name(prefix.name+'-base.csv')
    base.to_csv(compare_path)
    for p in (compare_path,out):
        report=score.run(str(p),[str(root/'data/train.csv')],subset=True)[1]
        print(p.name,report['S'],flush=True)
if not args.steps and args.prediction_adapter is None:
    model.save_pretrained(prefix.with_name(prefix.name+'-adapter'))
