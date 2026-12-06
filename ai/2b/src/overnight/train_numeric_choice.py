"""Teach a compact reader to choose among verified numeric candidates."""
import argparse
import importlib.util
import json
from pathlib import Path
from string import ascii_uppercase
import time

import numpy as np
import pandas as pd
import torch

from calculation_proof import published_date
from compact_adaptation import load_reader
from compact_pointer import events, operator
from compare import compare, read, score
from focus_grounding import proof_score, stems
from numeric_archive_rank import equal


LABELS=ascii_uppercase[:23]
SYSTEM=(
    'Ответь на числовой вопрос по архиву, учитывая дату вопроса и единицы. '
    'Среди вариантов один может быть верным. Для срока проверь, что публикации '
    'описывают нужные начало и конец события. Для числа проверь, к чему оно относится. '
    'Выведи только букву подходящего ответа. Если ни один вариант не подходит, выведи X.'
)


def messages(row,options,posts,snippet_builder):
    documents=list(dict.fromkeys([*(p for v in options for p in v['evidence'][:1]),
                                  *(p for v in options for p in v['pair']),
                                  *(p for v in options for p in v['evidence'][:3])]))[:13]
    place={p:j for j,p in enumerate(documents,1)}
    snippets,_=snippet_builder(row,documents,posts)
    lines=[f'{row.asked_at}. {row.question}',f'Единица: {row.unit}',
           *(s[:212] for s in snippets),'Варианты:']
    for letter,option in zip(LABELS,options):
        references=[str(place[p]) for p in option['evidence'] if p in place][:2]
        pair=option['pair']
        dates=''
        if pair:
            assert len(pair)==2 and all(str(posts.at[p,'date'])<=row.asked_at for p in pair)
            if 'dates' in option:
                dates=', даты из публикаций '+' и '.join(option['dates'])
            else:
                dates=', даты публикаций '+' и '.join(str(posts.at[p,'date']) for p in pair)
        lines.append(f'{letter}: {option["answer"]}. Посты {" ".join(references)}{dates}')
    return [{'role':'system','content':SYSTEM},{'role':'user','content':'\n'.join(lines)}]


def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('fold',type=int,choices=range(5))
    parser.add_argument('--candidates',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    k=args.fold
    root=Path(__file__).resolve().parent
    train,test=[read(root/'data'/f'{name}.csv') for name in ('train','test')]
    questions=pd.concat([train,test])
    groups=read(root/'data/train_groups.csv').loc[train.index,'group']
    held=json.loads((root/f'kaggle/four-output/four-ids-{k}.json').read_text())
    fit=train.index.difference(held)
    if k<4:
        assert set(groups.loc[fit]).isdisjoint(groups.loc[held])
    else:
        assert set(held)==set(test.index)
    candidates=json.loads(args.candidates.read_text())
    assert set(candidates)==set(questions.index[questions.answer_format=='number'])
    fit=[qid for qid in fit if candidates.get(qid)]
    held=[qid for qid in held if candidates.get(qid)]
    base=pd.concat([read(root/f'numeric-archive{s}.csv') for s in ('-oof','')])
    posts=pd.read_parquet(root/'data/corpus.parquet',columns=['date','post_id','text']).set_index('post_id')
    spec=importlib.util.spec_from_file_location('formula_reader',root/'kaggle/program-four/calculate.py')
    reader=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    seed=2963+k
    rng=np.random.default_rng(seed)
    folder=root/'nf4-compact'
    model,tok,vocab=load_reader(folder,folder/f'adapter-{k}',seed,train=True)

    def token(letter):
        ids=vocab.encode(tok.encode(letter,add_special_tokens=False))
        if len(ids)!=1:
            raise ValueError(f'Expected one token for {letter}')
        return ids[0]

    codes=[token(letter) for letter in 'X'+LABELS]
    trainable=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(trainable,lr=6e-5,weight_decay=.015)

    def prompt(row,options):
        chat=messages(row,options,posts,reader.snippets)
        text=tok.apply_chat_template(chat,tokenize=False,enable_thinking=False,add_generation_prompt=True)
        return vocab.encode(tok.encode(text,add_special_tokens=False))

    def probabilities(row,options):
        seq=torch.tensor([prompt(row,options)],device='cuda')
        logits=model(input_ids=seq,attention_mask=torch.ones_like(seq),use_cache=False,
                     logits_to_keep=1).logits[0,-1].float()
        return logits[codes[:1+len(options)]].log_softmax(0)

    def supported(row,alternative,previous):
        get=lambda p:{'date':str(posts.at[p,'date']),'text':posts.at[p,'text']}
        if alternative['pair'] and (op:=operator(row.unit)):
            left,right=alternative['pair']
            sources=[get(p) for p in (left,right)]
            dates=alternative.get('dates') or [p['date'] for p in sources]
            backed=all(published_date(value,{}, {pid:src}) for value,pid,src in zip(dates,(left,right),sources))
            if backed and dates[0]<dates[1]:
                parsed,used=reader.compute(f'{op}(@1,@2)',dates)
                first,last=events(row.question)
                if used and equal(parsed,alternative['answer']) and all(
                        stems(phrase)&stems(doc['text']) for phrase,doc in zip((first,last),sources)):
                    return True
        packet=dict(question=row.question,unit=row.unit,format='number',date=row.asked_at)
        clue=proof_score(alternative['answer'],packet,[get(p) for p in alternative['evidence'][:3]])
        older=proof_score(previous.answer,packet,[get(int(p)) for p in previous.evidence.split()[:3]])
        return clue>=.55 and clue>=older+.035

    model.train()
    optimizer.zero_grad(set_to_none=True)
    started=time.monotonic()
    for i,qid in enumerate(rng.permutation(fit),1):
        row=train.loc[qid]
        options=list(candidates[qid])
        rng.shuffle(options)
        target=[j for j,v in enumerate(options,1) if equal(v['answer'],row.answer)] or [0]
        with torch.autocast('cuda',dtype=torch.float16):
            logp=probabilities(row,options)
            loss=-logp[target].logsumexp(0)*np.sqrt(score.W[row.level])/1.5
        assert torch.isfinite(loss)
        (loss/4).backward()
        if i%4==0 or i==len(fit):
            torch.nn.utils.clip_grad_norm_(trainable,1.)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if i%25==0 or i in (1,len(fit)):
            print(i,'/',len(fit),'loss',round(float(loss.detach()),3),
                  'seconds',round(time.monotonic()-started),flush=True)

    model.eval()
    model.gradient_checkpointing_disable()
    initial=base.loc[held].copy()
    direct=initial.copy()
    checked=initial.copy()
    records=[]
    with torch.inference_mode():
        for qid in held:
            options=candidates[qid]
            previous=initial.loc[qid]
            prob=probabilities(questions.loc[qid],options).exp().cpu().numpy()
            top=int(prob.argmax())
            records.append(dict(qid=qid,p=prob.tolist()))
            if not top:
                continue
            guess=options[top-1]
            if equal(guess['answer'],previous.answer):
                continue
            result=[guess['answer'],' '.join(map(str,guess['evidence']))]
            direct.loc[qid]=result
            old=max((p for p,v in zip(prob[1:],options) if equal(v['answer'],previous.answer)),default=0.)
            if prob[top]>.64 and prob[top]-old>.30 and supported(questions.loc[qid],guess,previous):
                checked.loc[qid]=result
    args.output.mkdir(parents=True,exist_ok=True)
    stem=args.output/f'numeric-choice-{k}'
    reference=stem.with_name(f'{stem.name}-base.csv')
    initial.to_csv(reference)
    for name,pred in (('direct',direct),('checked',checked)):
        result=stem.with_name(f'{stem.name}-{name}.csv')
        pred.to_csv(result)
        if k<4:
            compare(reference,result)
    stem.with_suffix('.json').write_text(json.dumps(records))
    model.save_pretrained(stem.with_name(f'{stem.name}-adapter'))


if __name__=='__main__':
    run()
