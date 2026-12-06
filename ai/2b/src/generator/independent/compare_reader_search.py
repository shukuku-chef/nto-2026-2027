"""Compare a frozen CPU reader on two strictly held-out search results."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from hashlib import file_digest,sha256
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


INPUT=Path("/kaggle/input")
OUT=Path("/kaggle/working")/"reader-search-pair"
CACHE=Path("/kaggle/temp")/"grounded-reader-cpu"
MODEL="Qwen3.5-4B-UD-IQ2_M.gguf"
REVISION="e87f176479d0855a907a41277aca2f8ee7a09523"
MODEL_SHA="cb4c45ca42c0d7777667e94e3963f8e59e939b3665098328ce601feb5be129c1"
RELEASE="b12738"
ARCHIVE=f"llama-{RELEASE}-bin-ubuntu-x64.tar.gz"
RUNTIME_SHA="e37941d22b599d528410c81f17d84b6586a2d82ecb2f4840cebc8b83ad9f8fcd"
URI="http://127.0.0.1:18759"
SEED=6157
LIMITS={"heavy/number":10,"heavy/yesno":7,"medium/status":7,"medium/number":8}
FORMATS={"number":'"-"? [0-9]+ ("." [0-9]+)? | "promised" | "no_info"',
         "yesno":'"yes" | "no" | "promised" | "no_info"',
         "status":'"done" | "promised" | "postponed" | "cancelled" | "no_info"'}
WORD=re.compile(r"[а-яa-z0-9]{3,}")
SENTENCES=re.compile(r"(?<=[.!?])\s+|\n+")


def get_file(url,path,expected):
    def digest(p):
        with p.open("rb") as f:
            return file_digest(f,"sha256").hexdigest()
    if path.exists() and digest(path)==expected:
        return path
    temp=path.with_suffix(path.suffix+".part")
    for opts in (["-C","-"],["--http1.1"]):
        task=subprocess.run(["curl","-fLsS","--retry","3","--retry-delay","3","--connect-timeout","20",
                "--max-time","450",*opts,"-o",str(temp),url],check=False)
        if task.returncode==0 and digest(temp)==expected:
            temp.replace(path)
            print("NTO_READER_VERIFIED",path.name,path.stat().st_size,flush=True)
            return path
        temp.unlink(missing_ok=True)
    raise OSError(f"Failed to download and verify {path.name}")


def launch():
    CACHE.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(2) as pool:
        model=pool.submit(get_file,f"https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/{REVISION}/{MODEL}",CACHE/MODEL,MODEL_SHA)
        runtime=pool.submit(get_file,f"https://github.com/ggml-org/llama.cpp/releases/download/{RELEASE}/{ARCHIVE}",CACHE/ARCHIVE,RUNTIME_SHA)
        weight,release=model.result(),runtime.result()
    location=CACHE/"release"
    location.mkdir(exist_ok=True)
    with tarfile.open(release) as t:
        t.extractall(location,filter="data")
    binary=next(location.rglob("llama-server"))
    libs=":".join(sorted({str(p.parent) for p in location.rglob("*.so*")}))
    env=dict(os.environ,LD_LIBRARY_PATH=libs,GGML_BACKEND_PATH=str(binary.parent),HF_HUB_OFFLINE="1")
    threads=str(min(4,len(os.sched_getaffinity(0))))
    cmd=[str(binary),"-m",str(weight),"--host","127.0.0.1","--port","18759","-ngl","0","-np","1",
         "-c","2048","-b","240","-ub","120","-t",threads,"-tb",threads,"--offline","--no-webui"]
    with (CACHE/"server.log").open("w") as log:
        server=subprocess.Popen(cmd,env=env,stdout=log,stderr=log)
    for _ in range(35):
        if server.poll() is not None:
            raise RuntimeError(f"llama-server returned {server.returncode}")
        try:
            with urlopen(URI+"/health",timeout=3):
                return server
        except OSError:
            time.sleep(2)
    server.terminate()
    raise TimeoutError("Local reader failed health checks")


def read(path):
    return pd.read_csv(path,dtype=str,keep_default_na=False).set_index("qid")


def terms(text):
    return {w[:6] for w in WORD.findall(text.lower().replace("ё","е"))}


def complete(row,posts,ids,valid):
    scope=terms(row.question)
    rendered=[]
    for j,p in enumerate(ids,1):
        item=posts.loc[p]
        assert str(item.date)<=row.asked_at
        lines=[s.strip() for s in SENTENCES.split(item.text) if s.strip()]
        best=sorted(range(len(lines)),key=lambda i:(-len(scope&terms(lines[i])),i))[:2]
        excerpt=" ".join(lines[i][:125] for i in sorted(best))[:230]
        rendered.append(f"[{j}] {item.date}. {excerpt}")
    system=("Ответь только по архиву на дату вопроса. Проверяй принадлежность событий и чисел этому объекту. "
            "Дату публикации отличай от даты события. Намерение не означает исполнение. "
            "Если сведений нет, напиши no_info. Формат строки: A | ответ | [номера источников].")
    user=f"Дата: {row.asked_at}\nВопрос: {row.question}\nФормат: {row.answer_format}. Единица: {row.unit or 'нет'}.\n"+"\n".join(rendered)
    prompt=("<|im_start|>system\n"+system+"<|im_end|>\n<|im_start|>user\n"+user+
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    rules=('root ::= "A | " answer " | [" (id ("," id)? ("," id)? ("," id)?)? "]"\n'
           f'answer ::= {FORMATS[row.answer_format]}\nid ::= [1-{len(ids)}]')
    body=dict(prompt=prompt,n_predict=28,temperature=0,grammar=rules,cache_prompt=True)
    req=Request(URI+"/completion",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
    with urlopen(req,timeout=420) as response:
        result=json.load(response)["content"]
    m=re.fullmatch(r"\s*A \| ([^|]+?) \| \[([0-9,]*)\]\s*",result)
    if not m or not valid(m[1],row.answer_format):
        return {"answer":"skip","evidence":[]}
    indices=unique_index(int(i)-1 for i in m[2].split(",") if i)
    return {"answer":m[1],"evidence":[ids[i] for i in indices] if m[1]!="no_info" else []}


def unique_index(values):
    return list(dict.fromkeys(values))


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    data=next(INPUT.rglob("qwen-nf4")).parent/"data"
    previous=next(INPUT.rglob("independent-story-ranks.json")).parent
    adapted=next(p for p in INPUT.rglob("ranks.json") if p.parent.name=="contrastive-retrieval")
    tag=json.loads(adapted.with_name("metrics.json").read_text())["sha256"]
    assert sha256(adapted.read_bytes()).hexdigest()==tag
    new=json.loads(adapted.read_text())
    old=json.loads((previous/"independent-story-ranks.json").read_text())
    sys.path.insert(0,str(data))
    import score
    import submission
    train=read(data/"train.csv").drop(columns=["answer","evidence"])
    groups=read(data/"train_groups.csv").group
    corpus=pd.read_parquet(data/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    rng=np.random.default_rng(SEED)
    records=[]
    used=set()
    for label,limit in LIMITS.items():
        mode,fmt=label.split("/")
        options=train.index[(train.level==mode)&(train.answer_format==fmt)]
        added=0
        for q in rng.permutation(options):
            if groups.at[q] in used:
                continue
            previous_ids=old[q]["expansion"][:4]
            adapted_ids=unique_index(p for pair in zip(new[q]["adapted"],old[q]["expansion"]) for p in pair)[:4]
            if len(previous_ids)!=4 or len(adapted_ids)!=4:
                continue
            assert all(str(corpus.at[p,"date"])<=train.at[q,"asked_at"] for p in set(previous_ids)|set(adapted_ids))
            records.append(dict(qid=q,label=label,previous=previous_ids,adapted=adapted_ids))
            used.add(groups.at[q])
            added+=1
            if added==limit:
                break
        assert added==limit,(label,added)
    packed=json.dumps(records,sort_keys=True).encode()
    print("NTO_READER_PACKETS",len(records),sha256(packed).hexdigest(),flush=True)
    (OUT/"packets.json").write_bytes(packed)

    server=launch()
    path=OUT/"answer-pairs.jsonl"
    predicted=[]
    try:
        for i,rec in enumerate(records):
            q=rec["qid"]
            match=dict(qid=q)
            first,second=("previous","adapted") if i%2==0 else ("adapted","previous")
            match[first]=complete(train.loc[q],corpus,rec[first],submission.valid_answer)
            match[second]=(match[first] if rec[first]==rec[second] else complete(train.loc[q],corpus,rec[second],submission.valid_answer))
            with path.open("a") as out:
                out.write(json.dumps(match)+"\n")
            predicted.append(match)
            print("NTO_READER_ROWS",len(predicted),flush=True)
    finally:
        server.terminate()
        server.wait(timeout=20)
    items={g["id"]:g for g in score.load_gold([str(data/"train.csv")])}
    base=read(previous/"pool-followup-oof.csv")
    by=defaultdict(lambda:defaultdict(list))
    for case,rec in zip(records,predicted,strict=True):
        q=rec["qid"]
        archive=dict(answer=base.at[q,"answer"],evidence=base.at[q,"evidence"].split())
        for arm,pred in {"archive":archive,"previous":rec["previous"],"adapted":rec["adapted"]}.items():
            for scope in ("all",case["label"]):
                by[scope][arm].append(score.score_item(items[q],pred))
    metrics={s:{a:{"S":score.total(rows),"correct":sum(r["a"]>0 for r in rows),"n":len(rows)}
                for a,rows in arms.items()} for s,arms in by.items()}
    (OUT/"metrics.json").write_text(json.dumps({"packet_sha256":sha256(packed).hexdigest(),"retrieval_sha256":tag,
                            "metrics":metrics},indent=2))
    print("NTO_READER_SCORE",metrics["all"],flush=True)


if __name__=="__main__":
    run()
