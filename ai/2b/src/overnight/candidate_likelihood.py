"""Score proposed answers as complete strings with the adapted archive reader."""
from pathlib import Path
import argparse
import copy
import json
import os
import torch
import pandas as pd
from peft import PeftModel,prepare_model_for_kbit_training
from transformers import AutoTokenizer,Qwen3_5ForCausalLM
from restricted_reader import adapt_weights
from vocabulary import Vocabulary
from adapt4_data import prompt
from compare import read

def branch(cache,n):
    result=copy.copy(cache)
    result.layers=[]
    for layer in cache.layers:
        obj=copy.copy(layer)
        for key,val in vars(layer).items():
            if isinstance(val,(dict,list)):setattr(obj,key,copy.copy(val))
        result.layers.append(obj)
    result.reorder_cache(torch.zeros(n,dtype=torch.long,device='cuda'))
    return result

def likelihood(model,text,candidates,check):
    inp=torch.tensor([text],device='cuda')
    start=model(input_ids=inp,use_cache=True,logits_to_keep=1)
    first=start.logits[0,-1].float().log_softmax(-1)
    results=[]
    for offset in range(0,len(candidates),4):
        seq=candidates[offset:offset+4]
        cache=branch(start.past_key_values,len(seq))
        scores=[[float(first[s[0]])] for s in seq]
        for j in range(1,max(map(len,seq))):
            prev=torch.tensor([[s[j-1] if j<=len(s) else 0] for s in seq],device='cuda')
            out=model(input_ids=prev,past_key_values=cache,use_cache=True,logits_to_keep=1)
            cache=out.past_key_values
            probs=out.logits[:,-1].float().log_softmax(-1)
            for k,ids in enumerate(seq):
                if j<len(ids):scores[k].append(float(probs[k,ids[j]]))
        if check:
            for ids,actual in zip(seq[:2],scores[:2]):
                x=torch.tensor([text+ids[:-1]],device='cuda')
                expected=model(input_ids=x,use_cache=False,logits_to_keep=len(ids)).logits[0].float().log_softmax(-1)
                diff=(expected[range(len(ids)),ids]-torch.tensor(actual,device='cuda')).abs().max().item()
                print('cached/full maximum log probability difference',round(diff,4),flush=True)
                assert diff<0.7,diff
        results.extend(scores)
    return results

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('fold',type=int)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--limit',type=int,default=0)
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    b=root/'nf4-compact'
    source=root/'kaggle/four-output'
    outputs=root/'kaggle/portable-output'
    q=pd.concat([read(root/'data'/f'{s}.csv') for s in ('train','test')])
    tables=lambda n:pd.concat([read(outputs/(n+s+'.csv')) for s in ('-oof','')]).loc[q.index]
    readers=[tables(n) for n in ('restricted4','restricted4-v1','restricted4-v2','restricted-views-2-ranked')]
    cat=json.loads((root/'four-catalogue.json').read_text())
    cor=pd.read_parquet(root/'data/corpus.parquet').set_index('post_id')
    fixed={'choice':list('abcd'),'yesno':['yes','no'],'status':['done','promised','postponed','cancelled']}
    adapter=b/f'adapter-{args.fold}'
    adapt_weights(source/f'four-adapter-{args.fold}',adapter)
    tok=AutoTokenizer.from_pretrained(b/'tokenizer',local_files_only=True)
    vocab=Vocabulary(json.loads((b/'vocabulary.json').read_text())['ids'],b/'tokenizer/tokenizer.json')
    torch.cuda.set_per_process_memory_fraction(.76)
    model=Qwen3_5ForCausalLM.from_pretrained(b/'runtime-model',dtype=torch.float16,device_map={'':'cuda:0'},attn_implementation='sdpa',local_files_only=True)
    model=PeftModel.from_pretrained(prepare_model_for_kbit_training(model,use_gradient_checkpointing=False),adapter).eval()
    ids=json.loads((source/f'four-ids-{args.fold}.json').read_text())
    output=b/f'likelihood-{args.fold}.jsonl'
    done={json.loads(l)['qid'] for l in output.read_text().splitlines()} if output.exists() else set()
    ids=[i for i in ids if i not in done]
    if args.limit:ids=ids[:args.limit]
    with output.open('a') as f,torch.inference_mode():
        for j,i in enumerate(ids):
            r=q.loc[i]
            evidence=readers[-1].at[i,'evidence'].split()
            docs=[(str(cor.at[int(p),'date']),cor.at[int(p),'text']) for p in evidence]
            assert all(d<=r.asked_at for d,_ in docs)
            rec=cat[i]
            answers=list(dict.fromkeys([t.at[i,'answer'] for t in readers]+fixed.get(r.answer_format,[])+rec['candidates']+['promised','no_info']))
            answers=[a for a in answers if a!='skip']
            text=tok.apply_chat_template(prompt(r,docs,rec['candidates']),tokenize=False,enable_thinking=False,add_generation_prompt=True)
            ctx=tok.encode(text,add_special_tokens=False)
            if len(ctx)>1550:ctx=ctx[:1400]+ctx[-150:]
            seq=[vocab.encode(tok.encode(a+'|',add_special_tokens=False)) for a in answers]
            lp=likelihood(model,vocab.encode(ctx),seq,args.check and j==0)
            f.write(json.dumps({'qid':i,'options':answers,'token_logp':lp})+'\n')
            f.flush()
            if (j+1)%25==0:print('completed',j+1,flush=True)
