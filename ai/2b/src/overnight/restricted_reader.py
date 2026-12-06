"""Generate with the NF4 backbone and a compact Russian archive vocabulary."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import sys
import numpy as np
import pandas as pd
import torch
from peft import PeftModel,prepare_model_for_kbit_training,get_peft_model_state_dict
from safetensors.torch import load_file,save_file
from transformers import AutoTokenizer,GenerationConfig,Qwen3_5Config,Qwen3_5ForCausalLM
from adapt4_data import prompt,parse
from compare import read

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'data'))
import submission

from vocabulary import Vocabulary

def adapt_weights(source,destination):
    destination.mkdir(exist_ok=True,parents=True)
    cfg=json.loads((source/'adapter_config.json').read_text())
    cfg['target_modules']=['gate_proj','up_proj','down_proj']
    (destination/'adapter_config.json').write_text(json.dumps(cfg,indent=2))
    if (destination/'adapter_model.safetensors').exists():return
    old=load_file(str(source/'adapter_model.safetensors'))
    new={k.replace('.model.language_model.','.model.'):v.half() for k,v in old.items()}
    assert len(new)==len(old) and all('.model.language_model.' not in k for k in new)
    target=destination/'adapter_model.tmp'
    save_file(new,str(target),metadata={'format':'pt'})
    target.replace(destination/'adapter_model.safetensors')

def update_evidence(catalogue,reranked):
    for i,rec in catalogue.items():
        first=rec['evidence'].split()
        second=reranked.at[i,'evidence'].split()
        ids=list(dict.fromkeys(second[:3]+first[:2]+second[3:]+first[2:]))
        rec['evidence']=' '.join(ids[:5])

def add_calculations(catalogue,hints):
    for i,rec in catalogue.items():
        rec['notes']=[x for x in hints.get(i,[]) if '(' in x][:4]

def generate_rows(q,catalogue,indices,weights,adapter,tokenizer_dir,kept,log,max_questions=0,view=0,include_notes=False):
    if os.environ.get('NTO_GPU_FRACTION'):
        torch.cuda.set_per_process_memory_fraction(float(os.environ['NTO_GPU_FRACTION']))
    tok=AutoTokenizer.from_pretrained(tokenizer_dir,local_files_only=True)
    vocab=Vocabulary(kept,tokenizer_dir/'tokenizer.json')
    generation=GenerationConfig.from_model_config(Qwen3_5Config.from_pretrained(tokenizer_dir,local_files_only=True))
    original_eos=generation.eos_token_id
    eos=[vocab.compact[i] for i in original_eos] if isinstance(original_eos,list) else vocab.compact[original_eos]
    pad=vocab.compact[tok.pad_token_id]
    base=Qwen3_5ForCausalLM.from_pretrained(weights,dtype=torch.float16,device_map={'':'cuda:0'},
                                             attn_implementation='sdpa',local_files_only=True)
    base=prepare_model_for_kbit_training(base,use_gradient_checkpointing=False)
    m=PeftModel.from_pretrained(base,adapter,is_trainable=False).eval()
    expected=load_file(str(adapter/'adapter_model.safetensors'))
    installed=get_peft_model_state_dict(m,save_embedding_layers=False)
    assert len(expected)==6*base.config.num_hidden_layers and set(installed)==set(expected)
    for name,value in expected.items():
        assert torch.equal(installed[name].detach().to(device='cpu',dtype=value.dtype),value),name
    del expected,installed
    m.config.use_cache=True
    cor=pd.read_parquet(root/'data/corpus.parquet').set_index('post_id')
    done={v['qid'] for v in map(json.loads,log.read_text().splitlines())} if log.exists() else set()
    pending=[i for i in indices if i not in done]
    if max_questions:pending=pending[:max_questions]
    with log.open('a') as f,torch.inference_mode():
        for j,i in enumerate(pending):
            r=q.loc[i];rec=catalogue[i]
            ids=rec['evidence'].split()
            choices=list(rec['candidates'])
            if view==1:
                seed=int.from_bytes(hashlib.sha256((r.question+r.asked_at).encode()).digest()[:8],'little')
                rng=np.random.default_rng(seed)
                rng.shuffle(ids)
                rng.shuffle(choices)
            elif view==2:
                ids.sort(key=lambda pid:str(cor.at[int(pid),'date']))
                choices=[]
            docs=[(str(cor.at[int(pid),'date']),cor.at[int(pid),'text']) for pid in ids]
            assert all(d<=r.asked_at for d,_ in docs)
            messages=prompt(r,docs,choices)
            if (view==1 or include_notes) and rec.get('notes'):
                messages[-1]['content']+='\nПроверь вычисления по постам:\n'+'\n'.join(rec['notes'])
            text=tok.apply_chat_template(messages,tokenize=False,enable_thinking=False,add_generation_prompt=True)
            seq=tok.encode(text,add_special_tokens=False)
            if len(seq)>1550:seq=seq[:1400]+seq[-150:]
            compact=vocab.encode(seq)
            inp=torch.tensor([compact],device='cuda')
            out=m.generate(input_ids=inp,attention_mask=torch.ones_like(inp),max_new_tokens=25,do_sample=False,
                           pad_token_id=pad,eos_token_id=eos,use_cache=True,return_dict_in_generate=True,output_scores=True)
            result=out.sequences[0,len(compact):].tolist()
            ans_ids=[vocab.original[x] for x in result]
            logps=[]
            for step,(token,full) in enumerate(zip(result,ans_ids)):
                piece=tok.decode([full],skip_special_tokens=True)
                if '|' in piece or not piece:break
                logps.append(float(torch.log_softmax(out.scores[step][0].float(),0)[token]))
            confidence=float(np.mean(logps)) if logps else -20.
            top=torch.topk(torch.log_softmax(out.scores[0][0].float(),0),2).values
            margin=float(top[0]-top[1])
            raw=tok.decode(ans_ids,skip_special_tokens=True)
            ans,ev=parse(raw,r,ids,rec['answer'],submission.valid_answer)
            f.write(json.dumps(dict(qid=i,answer=ans,evidence=ev,confidence=confidence,margin=margin))+'\n')
            f.flush()
            if (j+1)%25==0:print('completed',j+1,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('fold',type=int)
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--view',type=int,choices=[0,1,2],default=0)
    parser.add_argument('--strict',action='store_true')
    args=parser.parse_args()
    folder=root/'nf4-compact'
    source=root/'kaggle/four-output'
    q=pd.concat([read(root/'data'/f'{p}.csv') for p in ('train','test')])
    cat=json.loads((root/'four-catalogue.json').read_text())
    if args.strict:
        hints=json.loads((root/'strict-hints.json').read_text())
        direct=pd.concat([read(root/('strict-symbolic'+ext+'.csv')) for ext in ('-oof','')])
        cat={i:dict(answer=r.answer,evidence=r.evidence,candidates=hints.get(i,[])[:8]) for i,r in direct.iterrows()}
    if args.view==1:add_calculations(cat,json.loads((root/'arithmetic-hints.json').read_text()))
    if args.view==2:
        revised=pd.concat([read(root/('restricted-rank'+suffix+'.csv')) for suffix in ('-oof','')])
        update_evidence(cat,revised)
    k=args.fold
    indices=json.loads((source/f'four-ids-{k}.json').read_text())
    adapter=folder/f'adapter-{k}'
    adapt_weights(source/f'four-adapter-{k}',adapter)
    prefix='strict' if args.strict else 'rich'
    if args.view:prefix+=f'-v{args.view}'
    log=folder/f'{prefix}-{k}.jsonl'
    runtime=folder/'runtime-model'
    runtime.mkdir(exist_ok=True)
    for p in (folder/'model').iterdir():
        dest=runtime/p.name
        if not dest.exists():
            dest.symlink_to(folder/'embedding-runtime.safetensors' if p.name=='part-1-0000.safetensors' else p)
    generate_rows(q,cat,indices,runtime,adapter,folder/'tokenizer',
                  json.loads((folder/'vocabulary.json').read_text())['ids'],log,args.limit,args.view)
