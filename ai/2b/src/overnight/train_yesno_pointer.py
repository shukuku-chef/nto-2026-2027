"""Teach the compact reader to choose a yes/no answer and a source."""
import argparse
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from compact_adaptation import load_reader
from compact_pointer import pointer_tokens
from compare import compare, read


LABELS=('yes','no','promised','no_info')
INSTRUCTION=(
    'Ответь на вопрос по архиву на указанную дату. Проверь событие и период в вопросе. '
    'Ответы: 1 да, 2 нет, 3 только обещано, 4 сведений нет. '
    'Напиши номер ответа, затем номер самой важной публикации. '
    'Пример: 2 5. Если сведения отсутствуют, напиши только 4.'
)


def catalogue(qid,base,plans,passages,dated,original,positions):
    prior=list(map(int,base.at[qid,'evidence'].split()))
    search=dated.get(qid,{}).get('rank',[])
    sources=(prior,plans[qid]['rank'][:22], passages[qid]['rank'][:22],
             [int(positions[j]) for j in original if j>=0], [item[0] for item in search])
    votes={}
    for docs,weight in zip(sources,(2.3,1.,.85,1.,.7)):
        for i,pid in enumerate(docs):
            votes[pid]=votes.get(pid,0.)+weight/(3+i)
    return sorted(votes,key=votes.get,reverse=True)[:12]


def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('fold',type=int,choices=range(5))
    parser.add_argument('--dated',type=Path,required=True)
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
    fit=[q for q in fit if train.at[q,'answer_format']=='yesno']
    held=[q for q in held if questions.at[q,'answer_format']=='yesno']
    base=pd.concat([read(root/f'numeric-archive{s}.csv') for s in ('-oof','')])
    posts=pd.read_parquet(root/'data/corpus.parquet',columns=['date','post_id','text']).set_index('post_id')
    sources=[json.loads(path.read_text()) for path in (root/'checks/planned-search-lists.json',
             root/'checks/passage-search-lists.json',args.dated)]
    original=np.load(root.parent/'retrieval-candidates.npz')['idx']
    pools={q:catalogue(q,base,*sources,original[questions.index.get_loc(q)],posts.index)
           for q in fit+held}
    spec=importlib.util.spec_from_file_location('formula_reader',root/'kaggle/program-four/calculate.py')
    reader=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    seed=1485+k
    rng=np.random.default_rng(seed)
    folder=root/'nf4-compact'
    model,tok,vocab=load_reader(folder,folder/f'adapter-{k}',seed,train=True)
    codes,space=pointer_tokens(tok,vocab)
    trainable=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(trainable,lr=6e-5,weight_decay=.015)

    def prompt(row,ids):
        snippets,_=reader.snippets(row,ids,posts)
        question='\n'.join([f'{row.asked_at}. {row.question}',*(s[:310] for s in snippets)])
        chat=[{'role':'system','content':INSTRUCTION},{'role':'user','content':question}]
        text=tok.apply_chat_template(chat,tokenize=False,enable_thinking=False,add_generation_prompt=True)
        return vocab.encode(tok.encode(text,add_special_tokens=False))

    def logits(seq,keep=1):
        x=torch.tensor([seq],device='cuda')
        return model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False,
                     logits_to_keep=keep).logits[0].float()

    model.train()
    optimizer.zero_grad(set_to_none=True)
    started=time.monotonic()
    for i,qid in enumerate(rng.permutation(fit),1):
        row=train.loc[qid]
        gold=[int(p) for p in row.evidence.split() if str(posts.at[int(p),'date'])<=row.asked_at]
        target=rng.choice(gold) if gold else None
        docs=list(dict.fromkeys([*([target] if target is not None else []),*pools[qid]]))[:8]
        rng.shuffle(docs)
        answer=[codes[LABELS.index(row.answer)]]
        if target is not None:
            answer.extend([space,codes[docs.index(target)]])
        seq=prompt(row,docs)
        with torch.autocast('cuda',dtype=torch.float16):
            predicted=logits(seq+answer,len(answer)+1)[:-1]
            loss=torch.nn.functional.cross_entropy(predicted,torch.tensor(answer,device='cuda'))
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
    baseline=base.loc[held].copy()
    joint=baseline.copy()
    evidence=baseline.copy()
    records=[]
    with torch.inference_mode():
        for qid in held:
            docs=pools[qid][:9]
            if not docs:
                continue
            old=baseline.at[qid,'answer']
            old_index=LABELS.index(old) if old in LABELS else None
            seq=prompt(questions.loc[qid],docs)
            prob=logits(seq)[-1,codes[:len(LABELS)]].softmax(0).cpu().numpy()
            best=int(prob.argmax())
            margin=prob[best]-prob[old_index] if old_index is not None else prob[best]
            chosen=best if prob[best]>.68 and margin>.28 else old_index
            index=old_index if old_index is not None else best
            old_citations=baseline.at[qid,'evidence'].split()

            def cites(a):
                return logits([*seq,codes[a],space])[-1,codes[:len(docs)]].softmax(0).cpu().numpy()

            citation=cites(index)
            first=int(citation.argmax())
            if citation[first]>.48 and old_index is not None and old!='no_info':
                refs=list(dict.fromkeys([str(docs[first]),*old_citations]))[:5]
                evidence.at[qid,'evidence']=' '.join(refs)
            joint.loc[qid]=evidence.loc[qid]
            if chosen is not None and chosen!=old_index:
                result=LABELS[chosen]
                references=[] if result=='no_info' else [str(docs[i]) for i in np.argsort(-cites(chosen))[:2]]
                combined=list(dict.fromkeys([*references,*old_citations]))[:5] if references else []
                joint.loc[qid]=[result,' '.join(combined)]
            records.append(dict(qid=qid,ids=docs,answers=prob.tolist(),evidence=citation.tolist()))
    args.output.mkdir(parents=True,exist_ok=True)
    stem=args.output/f'yesno-pointer-{k}'
    baseline.to_csv(stem.with_name(f'{stem.name}-base.csv'))
    for name,pred in [('evidence',evidence),('joint',joint)]:
        output=stem.with_name(f'{stem.name}-{name}.csv')
        pred.to_csv(output)
        if k<4:
            compare(stem.with_name(f'{stem.name}-base.csv'),output)
    stem.with_suffix('.json').write_text(json.dumps(records))
    model.save_pretrained(stem.with_name(f'{stem.name}-adapter'))


if __name__=='__main__':
    run()
