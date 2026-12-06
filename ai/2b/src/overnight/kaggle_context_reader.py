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


def original_excerpt(text, question):
    if len(text) <= 460:
        return text
    relevant = stems(question)
    lines = CUT.split(text)
    top = sorted(lines, key=lambda s: len(stems(s)&relevant)/(1+len(s)/300), reverse=True)[:3]
    return ' '.join(dict.fromkeys([lines[0][:95], *[line[:125] for line in top]])).strip()


def run():
    groups = read(data/'train_groups.csv').group
    gold = {item['id']:item for item in score.load_gold([str(data/'train.csv')])}
    old = read(root/'numeric-archive-oof.csv')
    posts = pd.read_parquet(data/'corpus.parquet',columns=['date','post_id','text']).set_index('post_id')
    packets = json.loads(next(inputs.rglob('context-proof-packets.json')).read_text())
    assert len(packets)==56 and all('target' not in row for row in packets)
    archive = next(inputs.rglob('four-ids-0.json')).parent
    membership = {q:k for k in range(4) for q in json.loads((archive/f'four-ids-{k}.json').read_text())}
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

    def reply(packet):
        messages = prompt(packet,True)
        text = tokenizer.apply_chat_template(messages,tokenize=False,enable_thinking=False,add_generation_prompt=True)
        ids = tokenizer.encode(text,add_special_tokens=False)
        payload = dict(prompt=ids,n_predict=64,temperature=0,seed=1821,cache_prompt=True,
                       stop=['<|im_end|>'],lora=[dict(id=membership[packet['qid']],scale=1.)])
        request = Request(uri+'/completion',data=json.dumps(payload,ensure_ascii=False).encode(),headers={'Content-Type':'application/json'})
        with urlopen(request,timeout=420) as response:
            completion = json.load(response)['content']
        return completion,decode(completion,packet)

    def evaluate(packet, raw, chosen, incumbent):
        if not chosen:
            return incumbent,incumbent
        answer,refs,program = chosen
        ref_list = refs.split()
        proposal = dict(answer=answer,evidence=ref_list)
        sources = {p['id']:p for p in packet['posts'] if str(p['id']) in ref_list}
        check = verify_formula(raw,packet,ref_list) if program else contains_number(answer,packet['unit'],sources)
        originals = [dict(date=str(posts.at[int(i),'date']),text=posts.at[int(i),'text']) for i in incumbent['evidence']]
        if check and sources and choose_grounded(answer,incumbent['answer'],packet,list(sources.values()),originals,program):
            ordered = list(dict.fromkeys([*ref_list,*incumbent['evidence']]))[:5]
            return proposal,dict(answer=answer,evidence=ordered)
        return proposal,incumbent

    start = time.monotonic()
    evaluations = []
    with serve(cmd,env,out/'context-reader-server.log',uri),(out/'context-reader-results.jsonl').open('w') as stream:
        for j, learned in enumerate(packets,1):
            if time.monotonic()-start>9800:
                break
            qid = learned['qid']
            assert all(p['date']<=learned['date'] for p in learned['posts'])
            original = {**learned,'posts':[{**p,'text':original_excerpt(posts.at[p['id'],'text'],learned['question'])} for p in learned['posts']]}
            assert all(len(b['text'])<=len(a['text']) for a,b in zip(original['posts'],learned['posts']))
            previous = dict(answer=old.at[qid,'answer'],evidence=old.at[qid,'evidence'].split())
            versions = dict(original=original,focused=learned)
            replies = {}
            for key in ('original','focused') if j%2 else ('focused','original'):
                version = versions[key]
                if replies and version['posts']==versions[next(iter(replies))]['posts']:
                    replies[key] = next(iter(replies.values()))
                else:
                    replies[key] = reply(version)
            by_version = {key:evaluate(version,*replies[key],previous) for key,version in versions.items()}
            row = gold[qid]
            measures = [score.score_item(row,p)['s'] for p in (previous,*by_version['original'],*by_version['focused'])]
            evaluations.append([groups.at[qid],row['_w'],*measures])
            stream.write(json.dumps(dict(qid=qid,responses=replies,scores=measures),ensure_ascii=False)+'\n')
            stream.flush()
            if j==1 or j%5==0:
                print('Completed paired questions',j,'of',len(packets),'seconds',round(time.monotonic()-start),flush=True)
    weight = np.asarray([r[1] for r in evaluations]); values = np.asarray([r[2:] for r in evaluations])
    means = 100*np.average(values,axis=0,weights=weight)
    totals = {}
    for row,w,val in zip(evaluations,weight,values):
        cell = totals.setdefault(row[0],np.zeros(2))
        cell += w*np.array([1.,val[4]-val[2]])
    clusters = np.array(list(totals.values()))
    boot = clusters[np.random.default_rng(42).integers(len(clusters),size=(2000,len(clusters)))].sum(1)
    result = dict(zip(('incumbent','existing_direct','existing_guarded','focused_direct','focused_guarded'),means.tolist()))
    result.update(n=len(evaluations),stories=len(clusters),focus_delta_ci=(100*np.quantile(boot[:,1]/boot[:,0],[.025,.975])).tolist())
    print(result,flush=True)
    (out/'context-reader-metrics.json').write_text(json.dumps(result,indent=2))


run()
