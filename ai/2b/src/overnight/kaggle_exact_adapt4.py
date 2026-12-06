"""Compare two excerpts of each publication with a fixed held-fold reader."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import time
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from safetensors.torch import load_file
from transformers import AutoTokenizer

inputs = Path('/kaggle/input')
out = Path('/kaggle/working')
work = Path('/kaggle/temp/nto-context-reader')
work.mkdir(parents=True, exist_ok=True)
root = next(inputs.rglob('specialists-input.json')).parent/'reference/2b/overnight'
data = next(inputs.rglob('qwen-nf4')).parent/'data'
helper = next(inputs.rglob('cpu_moe.py')).parent
sys.path[:0] = [str(root),str(data),str(helper),str(root/'kaggle/program-four')]
import score
from calculation_proof import contains_number, verify_formula
from cpu_moe import ASSETS, RELEASE, decode, prompt, retrieve, serve
from focus_grounding import choose_grounded, stems

try:
    import gguf
except ModuleNotFoundError:
    subprocess.run([sys.executable,'-m','pip','install','-q','gguf==0.18.0'],check=True)
    import gguf

QUANT = 'Qwen3.5-4B-Q4_K_M.gguf'
REVISION = 'e87f176479d0855a907a41277aca2f8ee7a09523'
DIGEST = '00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4'
CUT = re.compile(r'(?<=[.!?])\s+|\n+')


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index('qid')


def adapter_to_gguf(source, model, destination):
    config = json.loads((source / 'adapter_config.json').read_text())
    assert config['peft_type'] == 'LORA' and not config.get('use_dora') and not config.get('use_rslora')
    tensors = load_file(str(source / 'adapter_model.safetensors'))
    base = gguf.GGUFReader(str(model))
    shapes = {t.name: tuple(t.shape.tolist()) for t in base.tensors}
    architecture = base.fields['general.architecture'].contents()
    writer = gguf.GGUFWriter(str(destination), architecture)
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, 'lora')
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, float(config['lora_alpha']))
    installed = {}
    for key, tensor in tensors.items():
        match = re.fullmatch(r'base_model\.model\.model\.(?:language_model\.)?layers\.(\d+)\.mlp\.(gate|up|down)_proj\.lora_([AB])\.weight', key)
        if not match:
            raise ValueError(f'Unsupported adapter tensor {key}')
        layer, name, side = match.groups()
        dest = f'blk.{layer}.ffn_{name}.weight'
        dim_in, dim_out = shapes[dest]
        expected = (config['r'], dim_in) if side == 'A' else (dim_out, config['r'])
        assert tuple(tensor.shape) == expected
        writer.add_tensor(f'{dest}.lora_{side.lower()}', tensor.half().numpy())
        installed.setdefault(dest, set()).add(side)
    assert installed and all(s == {'A', 'B'} for s in installed.values())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print('Packed', len(installed), 'LoRA matrices', flush=True)



from hashlib import file_digest
import submission


def digest(p):
    with p.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()

def pred(table,q):
    return dict(answer=table.at[q,'answer'],evidence=table.at[q,'evidence'].split())

def summary(keys, predictions, gold, groups):
    weights=np.array([gold[q]['_w'] for q in keys])
    vals=np.asarray([[p[q] for p in predictions] for q in keys])
    blocks=[]
    for group in sorted(set(groups.loc[keys])):
        mask=groups.loc[keys].eq(group).to_numpy()
        blocks.append(np.r_[weights[mask].sum(),(vals[mask]*weights[mask,None]).sum(axis=0)])
    blocks=np.array(blocks)
    boot=blocks[np.random.default_rng(42).integers(len(blocks),size=(4000,len(blocks)))].sum(1)
    delta=(boot[:,1:]-boot[:,1:2])/boot[:,:1]
    return dict(n=len(keys),stories=len(blocks),scores=(100*np.average(vals,weights=weights,axis=0)).tolist(),
                delta_vs_incumbent=(100*np.quantile(delta,[.025,.975],axis=0).T).tolist())

def run():
    train=read(data/'train.csv')
    groups=read(data/'train_groups.csv').group
    gold={r['id']:r for r in score.load_gold([str(data/'train.csv')])}
    old=read(root/'numeric-archive-oof.csv')
    archive=next(p.parent for p in inputs.rglob('four-nf4-0.csv') if (p.parent/'four-adapter-0').exists())
    catalogue=next(p for p in inputs.rglob('four-catalogue.json') if p.with_name('adapt4_data.py').exists() and digest(p)==CAT_SHA)
    assert digest(catalogue.with_name('adapt4_data.py'))==PROMPT_SHA
    sys.path.insert(0,str(catalogue.parent))
    from adapt4_data import prompt as trained_prompt, parse as trained_parse
    info=json.loads(catalogue.read_text())
    posts=pd.read_parquet(data/'corpus.parquet',columns=['date','post_id','text']).set_index('post_id')
    raw=[json.loads(line) for line in next(inputs.rglob('context-reader-results.jsonl')).read_text().splitlines()]
    pilot=[r['qid'] for r in raw]
    assert len(set(pilot))==len(pilot)==46
    membership={}
    nf4={}
    for k in range(4):
        ids=json.loads((archive/f'four-ids-{k}.json').read_text())
        assert not set(ids)&set(membership)
        assert set(groups.loc[ids]).isdisjoint(groups.loc[train.index.difference(ids)])
        assert digest(archive/f'four-adapter-{k}'/'adapter_model.safetensors')==ADAPTERS[k]
        membership.update({q:k for q in ids})
        known=read(archive/f'four-nf4-{k}.csv')
        assert set(known.index)==set(ids)
        nf4.update({q:score.score_item(gold[q],pred(known,q))['s'] for q in ids})
    assert set(membership)==set(train.index)
    baseline={q:score.score_item(gold[q],pred(old,q))['s'] for q in train.index}
    formula={r['qid']:r['scores'][1] for r in raw}
    guarded={r['qid']:r['scores'][2] for r in raw}
    assert all(abs(baseline[r['qid']]-r['scores'][0])<1e-8 for r in raw)
    report=dict(methods=['incumbent','formula_q4','guarded_formula_q4','trained_nf4'],
                pilot=summary(pilot,[baseline,formula,guarded,nf4],gold,groups))
    num=train.index[train.answer_format.eq('number')].tolist()
    report['nf4_numeric']=summary(num,[baseline,nf4],gold,groups)
    report['baseline_all']=summary(train.index.tolist(),[baseline,nf4],gold,groups)
    (out/'exact-archive.json').write_text(json.dumps(report,indent=2))
    print('Archived scores',report,flush=True)
    tokenizer_path = next(p.parent for p in inputs.rglob('tokenizer_config.json') if p.parent.name=='Qwen3.5-4B')
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path,local_files_only=True)
    asset, checksum = next(iter(ASSETS.items()))
    repository = f'https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/{REVISION}'
    release = f'https://github.com/ggml-org/llama.cpp/releases/download/{RELEASE}/{asset}'
    with ThreadPoolExecutor(2) as pool:
        a = pool.submit(retrieve,f'{repository}/{QUANT}',work/QUANT,DIGEST)
        b = pool.submit(retrieve,release,work/asset,checksum)
        model, packaged = a.result(),b.result()
    runtime = work/'release'
    with tarfile.open(packaged) as tar:
        tar.extractall(runtime,filter='data')
    binary = next(runtime.rglob('llama-server'))
    adapters = []
    for k in range(4):
        target = work/f'context-fold-{k}.gguf'
        adapter_to_gguf(archive/f'four-adapter-{k}',model,target)
        adapters.extend(['--lora',str(target)])
    libraries = ':'.join(sorted({str(p.parent) for p in runtime.rglob('*.so*')}))
    env = dict(os.environ,LD_LIBRARY_PATH=libraries,GGML_BACKEND_PATH=str(binary.parent),HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    uri = 'http://127.0.0.1:18742'
    threads = str(min(4,len(os.sched_getaffinity(0))))
    cmd = [str(binary),'-m',str(model),*adapters,'--lora-init-without-apply','--host','127.0.0.1','--port','18742',
           '--offline','--no-webui','-ngl','0','-np','1','-c','4096','-b','256','-ub','128','-t',threads,'-tb',threads]


    exact={}
    conservative={}
    matched=[]
    with serve(cmd,env,out/'exact-server.log',uri),(out/'exact-predictions.jsonl').open('w') as stream:
        for q in pilot:
            row=train.loc[q]
            rec=info[q]
            ids=rec['evidence'].split()
            assert 0<len(ids)<=5
            documents=[(str(posts.at[int(p),'date']),posts.at[int(p),'text']) for p in ids]
            assert all(day<=row.asked_at for day,_ in documents)
            text=tokenizer.apply_chat_template(trained_prompt(row,documents,list(rec['candidates'])),tokenize=False,enable_thinking=False,add_generation_prompt=True)
            seq=tokenizer.encode(text,add_special_tokens=False)
            if len(seq)>1550:
                seq=seq[:1400]+seq[-150:]
            payload=dict(prompt=seq,n_predict=25,temperature=0,seed=1821,cache_prompt=True,
                stop=['<|im_end|>'],lora=[dict(id=membership[q],scale=1.)])
            request=Request(uri+'/completion',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
            with urlopen(request,timeout=420) as response:
                generated=json.load(response)['content']
            value,refs=trained_parse(generated,row,ids,rec['answer'],submission.valid_answer)
            new=dict(answer=value,evidence=refs.split())
            prior=pred(old,q)
            packet=dict(question=row.question,unit=row.unit,format=row.answer_format,date=row.asked_at)
            def selected(refs):
                return [dict(text=posts.at[int(p),'text'],date=str(posts.at[int(p),'date'])) for p in refs]
            docs=selected(new['evidence'])
            allow=contains_number(value,row.unit,{int(p):d for p,d in zip(new['evidence'],docs)}) and choose_grounded(value,prior['answer'],packet,docs,selected(prior['evidence']),False)
            pick=new if allow else prior
            exact[q]=score.score_item(gold[q],new)['s']
            conservative[q]=score.score_item(gold[q],pick)['s']
            stream.write(json.dumps(dict(qid=q,fold=membership[q],prediction=new,guarded=pick),ensure_ascii=False)+'\n')
            stream.flush()
            matched.append(q)
            if len(matched)%5==0:
                print('Finished',len(matched),'of',len(pilot),flush=True)
    stats=summary(pilot,[baseline,formula,guarded,nf4,exact,conservative],gold,groups)
    stats['methods']=[*report['methods'],'trained_q4','guarded_trained_q4']
    (out/'exact-pilot.json').write_text(json.dumps(stats,indent=2))
    print(stats,flush=True)

PROMPT_SHA='ef7caa466f8708944459347a75b5793fecbc641958439206a17e4a424e927846'
CAT_SHA='c539bde8e715e7868e9f1630974f1514d2044d40d3983d8e5b72969d06679284'
ADAPTERS=['79fa4606cee5fc2aecc0735d8950d123c5d8494461ddf32d872ebaf6c828d0d6', '3a57de413901ceae6e038fd5be8659bd733ca007403998a83387ce8e5dfcf372', 'bb2157016078741536a35a2366b11ff7a865333fe6c466117246c971bd68adf2', 'bd860001bf2ba7179283c2ec2d9f4a6f264a54aaec71492ed4d1d7cf26df88e0']
run()
