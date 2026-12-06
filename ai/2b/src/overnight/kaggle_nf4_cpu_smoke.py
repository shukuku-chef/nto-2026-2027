"""Resume the 2B experiments with the private Kaggle notebook inputs."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def prepare():
    inputs=Path('/kaggle/input')
    output=Path('/kaggle/working')
    work=Path('/kaggle/temp/nto-specialists')
    work.mkdir(parents=True,exist_ok=True)
    fresh=next(inputs.rglob('specialists-input.json')).parent
    previous=next(inputs.rglob('portable-evaluation.json')).parent
    production=next(inputs.rglob('portable-production.json')).parent
    for folder in (previous,production,fresh):
        shutil.copytree(folder/'reference',work/'reference',dirs_exist_ok=True)
    stage=work/'reference/2b/overnight'
    for suffix in ('-oof',''):
        alias=stage/f'best-local{suffix}.csv'
        if not alias.exists():
            alias.symlink_to(stage/f'numeric-archive{suffix}.csv')
    data=next(inputs.rglob('qwen-nf4')).parent/'data'
    (stage/'data').symlink_to(data)
    (stage.parent/'data').symlink_to(data)
    compact=stage/'nf4-compact'
    model=compact/'model'
    remote=next(inputs.rglob('compact-weights'))
    local_index=json.loads((model/'model.safetensors.index.json').read_text())['weight_map']
    remote_index=json.loads((remote/'model.safetensors.index.json').read_text())['weight_map']
    assert set(local_index)==set(remote_index)
    for key,name in local_index.items():
        path=model/name
        if not path.exists():
            path.symlink_to(remote/remote_index[key])
        assert path.resolve()==(remote/remote_index[key]).resolve()
    vocab=next(p for p in inputs.rglob('vocabulary.json') if (p.parent/'text-rows.safetensors').exists())
    shutil.copyfile(vocab,compact/'vocabulary.json')
    (compact/'runtime-model').symlink_to(model)
    adapted=next(inputs.rglob('four-adapter-0')).parent
    (stage/'kaggle/four-output').symlink_to(adapted)
    wheel=next(inputs.rglob('bitsandbytes*.whl'))
    subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps',str(wheel)],check=True)
    sys.path[:0]=[str(stage),str(data)]
    from compare import read, score
    from restricted_reader import adapt_weights
    import pandas as pd
    import submission
    import torch

    adapt_weights(adapted/'four-adapter-2',compact/'adapter-2')
    return stage

import time
import resource
import gc

def dense_checkpoint(stage):
    """Expand packed NF4 using its own codebooks, block scales and nested offset."""
    import torch
    from safetensors.torch import load_file, save_file
    weights=stage/'nf4-compact/model'
    dest=stage/'cpu-dense'
    dest.mkdir(exist_ok=True)
    config=json.loads((weights/'config.json').read_text())
    del config['quantization_config']
    config['dtype']='bfloat16'
    (dest/'config.json').write_text(json.dumps(config))
    mapping=json.loads((weights/'model.safetensors.index.json').read_text())['weight_map']
    names=sorted(set(mapping.values()))
    den={}
    for file in names:
        tensors=load_file(str(weights/file))
        result={}
        for name,value in tensors.items():
            parent=name+'.quant_state.bitsandbytes__nf4'
            if parent in tensors:
                state=json.loads(bytes(tensors[parent].tolist()).decode())
                n0=state['blocksize']
                n1=state['nested_blocksize']
                scales=tensors[name+'.absmax'].view(-1).long()
                outer=tensors[name+'.nested_absmax'].view(-1).float()
                code=tensors[name+'.nested_quant_map'].float()
                scales=code[scales]*outer[torch.arange(len(scales))//n1]+state['nested_offset']
                nf4=tensors[name+'.quant_map'].float()
                assert nf4.numel()==16 and state['quant_type']=='nf4'
                packed=value.view(-1)
                size=__import__('math').prod(state['shape'])
                decoded=torch.empty(size,dtype=torch.bfloat16)
                for k in range(0,len(packed),262144):
                    b=packed[k:k+262144]
                    codes=torch.stack((b>>4,b&15),dim=1).flatten().long()[:size-2*k]
                    pos=torch.arange(2*k,2*k+len(codes))
                    decoded[2*k:2*k+len(codes)]=(nf4[codes]*scales[pos//n0]).to(torch.bfloat16)
                result[name]=decoded.reshape(state['shape'])
            elif '.weight.' not in name:
                assert value.dtype!=torch.uint8,name
                result[name]=value.to(torch.bfloat16) if value.is_floating_point() else value
        assert result
        save_file(result,str(dest/file),metadata={'format':'pt'})
        den.update({name:file for name in result})
    assert set(den)=={key for key in mapping if '.weight.' not in key}
    (dest/'model.safetensors.index.json').write_text(json.dumps({'metadata':{},'weight_map':den}))
    return dest

def bench(stage,mode):
    import torch
    import numpy as np
    import pandas as pd
    from peft import PeftModel
    if mode=='dense':
        import peft.tuners.lora.torchao as torchao_dispatch
        torchao_dispatch.is_torchao_available=lambda: False
    from transformers import AutoTokenizer,Qwen3_5ForCausalLM
    sys.path[:0]=[str(stage),str(stage/'data'),str(stage/'kaggle/program-four')]
    from compare import read
    from train_yesno_pointer import INSTRUCTION,LABELS,catalogue
    from compact_pointer import pointer_tokens
    from vocabulary import Vocabulary
    from calculate import snippets
    torch.set_num_threads(min(4,len(os.sched_getaffinity(0))))
    torch.manual_seed(1487)
    assert not torch.cuda.is_available()
    inp=Path('/kaggle/input')
    out=Path('/kaggle/working')
    folder=stage/'nf4-compact'
    checkpoint=folder/'model' if mode=='native' else dense_checkpoint(stage)
    t0=time.monotonic()
    dtype=torch.float16 if mode=='native' else torch.bfloat16
    model=Qwen3_5ForCausalLM.from_pretrained(checkpoint,dtype=dtype,device_map={'':'cpu'},attn_implementation='sdpa',local_files_only=True)
    count=sum('Linear4bit' in type(m).__name__ for m in model.modules())
    assert (count>0)==(mode=='native'),(count,mode)
    model.config.use_cache=False
    adapter=next(p.parent for p in inp.rglob('adapter_model.safetensors') if 'private-yesno-cpu-adapter' in str(p))
    model=PeftModel.from_pretrained(model,adapter,adapter_name='reference',is_trainable=False).eval()
    tok=AutoTokenizer.from_pretrained(folder/'tokenizer',local_files_only=True)
    vocab=Vocabulary(json.loads((folder/'vocabulary.json').read_text())['ids'],folder/'tokenizer/tokenizer.json')
    codes,space=pointer_tokens(tok,vocab)
    train=read(stage/'data/train.csv')
    gr=read(stage/'data/train_groups.csv').group
    refs=[{'qid': 'q004780bb', 'ids': [14329, 79528, 21695, 14356, 28987, 78487, 55150, 24631, 78457], 'answers': [0.031045150011777878, 0.2879165709018707, 0.6729042530059814, 0.008134031668305397], 'evidence': [0.02851574681699276, 0.28598281741142273, 0.014483471401035786, 0.005223341751843691, 0.006024002097547054, 0.2670818567276001, 0.019280409440398216, 0.008238689042627811, 0.3651697337627411]}, {'qid': 'q00644855', 'ids': [128973, 129366, 128581, 128693, 100829, 126546, 128627, 125690, 124951], 'answers': [0.0008444686536677182, 0.9940366744995117, 0.004716819152235985, 0.0004020986962132156], 'evidence': [0.1880970150232315, 0.2379692941904068, 0.4188840389251709, 0.07831409573554993, 0.016400910913944244, 0.00411270884796977, 0.03194111958146095, 0.023444965481758118, 0.000835842452943325]}]
    held=json.loads((stage/'kaggle/four-output/four-ids-2.json').read_text())
    fit=train.index.difference(held)
    assert not set(gr.loc[fit]).intersection(gr.loc[held])
    base=read(stage/'numeric-archive-oof.csv')
    search=[json.loads((stage/'checks'/f'{s}-search-lists.json').read_text()) for s in ('planned','passage','dated')]
    initial=np.load(stage.parent/'retrieval-candidates.npz')['idx']
    posts=pd.read_parquet(stage/'data/corpus.parquet',columns=['date','post_id','text']).set_index('post_id')
    def sequence(qid,docs):
        row=train.loc[qid]
        assert all(str(posts.at[int(p),'date'])<=row.asked_at for p in docs)
        lines,_=snippets(row,docs,posts)
        question='\n'.join([f'{row.asked_at}. {row.question}',*(s[:310] for s in lines)])
        chat=[dict(role='system',content=INSTRUCTION),dict(role='user',content=question)]
        return vocab.encode(tok.encode(tok.apply_chat_template(chat,tokenize=False,enable_thinking=False,add_generation_prompt=True),add_special_tokens=False))
    def logits(seq,keep=1):
        ids=torch.tensor([seq])
        return model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,logits_to_keep=keep).logits[0].float()
    report={'backend':mode,'native_quant_layers':count,'load_seconds':time.monotonic()-t0,'inference':[]}
    def save():
        report['peak_rss_gib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2
        (out/f'nf4-{mode}-metrics.json').write_text(json.dumps(report,indent=2))
    with torch.inference_mode():
        for ref in refs[:2]:
            qid=ref['qid']
            assert qid in held
            docs=ref['ids']
            seq=sequence(qid,docs)
            t=time.monotonic()
            prob=logits(seq)[-1,codes[:4]].softmax(0).numpy()
            old=base.at[qid,'answer']
            pick=LABELS.index(old) if old in LABELS else int(prob.argmax())
            ev=logits([*seq,codes[pick],space])[-1,codes[:len(docs)]].softmax(0).numpy()
            assert np.isfinite(prob).all() and np.isfinite(ev).all()
            record=dict(qid=qid,tokens=len(seq),duration=time.monotonic()-t,max_error=float(np.max(abs(prob-ref['answers']))),max_cite_error=float(np.max(abs(ev-ref['evidence']))),same_top=int(prob.argmax())==int(np.argmax(ref['answers'])),same_citation=int(ev.argmax())==int(np.argmax(ref['evidence'])))
            report['inference'].append(record);save();print('Held',record,flush=True)
    model.load_adapter(str(folder/'adapter-2'),adapter_name='train_smoke',is_trainable=True)
    model.set_adapter('train_smoke')
    model.requires_grad_(False)
    for name,p in model.named_parameters():
        if '.train_smoke.' in name and 'lora_' in name:
            p.requires_grad_(True)
    trainable=[p for p in model.parameters() if p.requires_grad]
    assert trainable
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    optimizer=torch.optim.AdamW(trainable,lr=6e-5,weight_decay=.015)
    model.train()
    fit=[q for q in fit if train.at[q,'answer_format']=='yesno']
    rng=np.random.default_rng(1487)
    qid=rng.permutation(fit)[0]
    row=train.loc[qid]
    pool=catalogue(qid,base,*search,initial[train.index.get_loc(qid)],posts.index)
    gold=[int(p) for p in row.evidence.split() if str(posts.at[int(p),'date'])<=row.asked_at]
    target=rng.choice(gold) if gold else None
    ids=list(dict.fromkeys([*([target] if target is not None else []),*pool]))[:8]
    rng.shuffle(ids)
    seq=sequence(qid,ids)
    ans=[codes[LABELS.index(row.answer)]]
    if target is not None: ans.extend([space,codes[ids.index(target)]])
    t=time.monotonic()
    pred=logits(seq+ans,len(ans)+1)[:-1]
    loss=torch.nn.functional.cross_entropy(pred,torch.tensor(ans))
    loss.backward()
    grads=[p.grad for p in trainable if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    norm=float(torch.nn.utils.clip_grad_norm_(trainable,1.))
    assert norm>0
    changed=max(trainable,key=lambda p:float(p.grad.abs().max()) if p.grad is not None else -1.)
    before=changed.detach().clone()
    optimizer.step()
    delta=float((changed.detach()-before).abs().max())
    assert delta>0
    report['train']=dict(qid=qid,token_count=len(seq),seconds=time.monotonic()-t,loss=float(loss.detach()),gradient_norm=norm,updated=delta,train_rows=len(fit))
    save();print('Training smoke',report['train'],flush=True)

if __name__=='__main__':
    if len(sys.argv)>1: bench(Path(sys.argv[1]),sys.argv[2])
    else:
        stage=prepare()
        out=Path('/kaggle/working')
        for mode in ('native','dense'):
            with (out/f'nf4-{mode}.log').open('w') as log:
                ret=subprocess.run([sys.executable,'-u',__file__,str(stage),mode],stdout=log,stderr=subprocess.STDOUT).returncode
            print(mode,ret,(out/f'nf4-{mode}.log').read_text()[-1600:],flush=True)
            if ret==0:break
        else: raise RuntimeError('Both CPU backends failed, see logs.')
