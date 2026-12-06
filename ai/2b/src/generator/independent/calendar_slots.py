"""Generate calendar programs from two separately scored date pointers."""
import concurrent.futures
from datetime import date
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import time
import urllib.request

import numpy as np
import pandas as pd

INPUT=Path("/kaggle/input")
OUTPUT=Path("/kaggle/working")/"calendar-slots"
CACHE=Path("/tmp/nto-calendar-slots")
MODEL="Qwen3.5-2B-Q5_K_M.gguf"
REVISION="f6d5376be1edb4d416d56da11e5397a961aca8ae"
MODEL_HASH="1885b3a9195f8cc09da9a7a7a75afdc1e8d5cbf9fc4a499c3961dddea37098ac"
TEACHER_MODEL="Qwen3.5-35B-A3B-Q3_K_M.gguf"
TEACHER_REVISION="bc014a17be43adabd7066b7a86075ff935c6a4e2"
TEACHER_HASH="5607c8fcc8b04ada7d1a1152b9a5b6c1e67e6768232c16f6b03d9719d5ab1b2d"
RELEASE="b12738"
RUNTIME=f"llama-{RELEASE}-bin-ubuntu-x64.tar.gz"
RUNTIME_HASH="e37941d22b599d528410c81f17d84b6586a2d82ecb2f4840cebc8b83ad9f8fcd"
CUDA_ASSETS={
    "llama-b12738-bin-ubuntu-cuda-12.8-x64.tar.gz":
        "be91b6573aba9d0efe70886857a4b3080b89aca0ff3f9cf17888cbba3004223d",
    "cudart-llama-b12738-bin-ubuntu-cuda-12.8-x64.tar.gz":
        "73173d702e750ff912e184a47e918e8a77dd2576e312571b07574c4c583450d4",
}
SEED=3905
URL="http://127.0.0.1:18749"
ELAPSED=re.compile(r"между|прош[лё]|с момента|со дня|от момента|от .* до |отделя",re.I)
DATE_PUBLIC=re.compile(r"публикац|опубликов|сообщ|рассказ|писа|новост|объяв")
TOKENS=re.compile(r"[а-яa-z0-9]{3,}",re.I)
SENTENCES=re.compile(r"(?<=[.!?])\s+|\n+")


def load(path):
    frame=pd.read_csv(path,dtype=str,keep_default_na=False).set_index("qid")
    assert frame.index.is_unique
    return frame


def words(s):
    return {i[:6] for i in TOKENS.findall(s.lower().replace("ё","е"))}


def share(query,context):
    return len(query&context)/max(1,len(query))


def duration(a,b,unit):
    if unit=="days":
        return (b-a).days
    months=(b.year-a.year)*12+b.month-a.month-(b.day<a.day)
    return months if unit=="months" else months//12


def download(url,path,expected):
    def hashfile(f):
        with f.open("rb") as stream:
            return file_digest(stream,"sha256").hexdigest()
    if not path.exists() or hashfile(path)!=expected:
        temp=path.with_suffix(path.suffix+".part")
        command=["curl","--http1.1","-fLsS","--retry","3","--retry-all-errors",
                 "--connect-timeout","20","--max-time","1200","-o",str(temp)]
        for attempt in range(3):
            previous=temp.stat().st_size if temp.exists() else 0
            resume=["--continue-at","-"] if previous else []
            proc=subprocess.run([*command,*resume,url],check=False)
            if proc.returncode==0 and hashfile(temp)==expected:
                break
            if proc.returncode==33 or (proc.returncode==0 and temp.exists()):
                temp.unlink(missing_ok=True)
            print("Transfer retry",path.name,attempt+1,proc.returncode,flush=True)
        else:
            raise OSError(f"Could not verify {path.name}")
        temp.replace(path)
    print("Verified",path.name,flush=True)
    return path


def model_server(context=3072,cuda=False,teacher=False):
    CACHE.mkdir(exist_ok=True,parents=True)
    if teacher:
        model,revision,checksum=TEACHER_MODEL,TEACHER_REVISION,TEACHER_HASH
        repo="Qwen3.5-35B-A3B-GGUF"
    else:
        model,revision,checksum=MODEL,REVISION,MODEL_HASH
        repo="Qwen3.5-2B-GGUF"
    assets=CUDA_ASSETS if cuda else {RUNTIME:RUNTIME_HASH}
    with concurrent.futures.ThreadPoolExecutor(1+len(assets)) as pool:
        a=pool.submit(download,f"https://huggingface.co/unsloth/{repo}/resolve/{revision}/{model}?download=true",
                      CACHE/model,checksum)
        files=[pool.submit(download,f"https://github.com/ggml-org/llama.cpp/releases/download/{RELEASE}/{name}",
                           CACHE/name,digest) for name,digest in assets.items()]
        weights,runtimes=a.result(),[future.result() for future in files]
    release=CACHE/("release-cuda" if cuda else "release")
    release.mkdir(exist_ok=True)
    for runtime in runtimes:
        with tarfile.open(runtime) as archive:
            archive.extractall(release,filter="data")
    binary=next(release.rglob("llama-server"))
    libs=":".join(sorted({str(p.parent) for p in release.rglob("*.so*")}))
    env=dict(os.environ,LD_LIBRARY_PATH=libs,GGML_BACKEND_PATH=str(binary.parent))
    threads=min(4,len(os.sched_getaffinity(0)))
    layers = "auto" if cuda and teacher else "99" if cuda else "0"
    command=[str(binary),"-m",str(weights),"--host","127.0.0.1","--port","18749","-ngl",layers,
             "-np","1","-c",str(context),"-b","192","-ub","96","-t",str(threads),"--offline","--no-webui"]
    if cuda and teacher:
        command.extend(("--fit","on","--fit-target","1024"))
    log_path = CACHE/"server.log"
    with log_path.open("w") as log:
        proc=subprocess.Popen(command,env=env,stdout=log,stderr=log)
    for _ in range(60):
        if proc.poll() is not None:
            print("\n".join(log_path.read_text(errors="replace").splitlines()[-25:]),flush=True)
            raise RuntimeError(f"Local model exited with {proc.returncode}")
        try:
            with urllib.request.urlopen(URL+"/health",timeout=3):
                return proc
        except (OSError,ValueError):
            time.sleep(3)
    proc.terminate()
    raise TimeoutError("Local model not ready")


def api(route,data,timeout=420):
    r=urllib.request.Request(URL+route,data=json.dumps(data,ensure_ascii=False).encode(),
                             headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(r,timeout=timeout) as response:
        return json.load(response)


def choose(case,side,tokens):
    values=case["sources"][side]
    labels="ABCDEFGH"[:len(values)]
    lines=[]
    for label,v in zip(labels,values):
        kind="дата публикации" if v["kind"]==0 else "дата из текста"
        lines.append(f'{label} [{v["day"]}, {kind}] {v["snippet"]}')
    role=case["roles"][side]
    target="первого" if side==0 else "второго"
    text=("Выбери публикацию и дату "+target+" события. Смотри соответствие описанию события и отличай дату публикации "
          "от даты, о которой говорится. Верни одну букву.\n"
          f"Весь вопрос: {case['question']}\nСобытие: {role}\n" + "\n".join(lines))
    prompt=("<|im_start|>system\nТы проверяешь датированные источники по истории города.<|im_end|>\n"
            "<|im_start|>user\n"+text+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    ids=[tokens[c] for c in labels]
    out=api("/completion",dict(prompt=prompt,n_predict=1,n_probs=len(ids),temperature=1,min_p=0,
            top_k=0,top_p=1,post_sampling_probs=True,cache_prompt=True,logit_bias=[[t,100.] for t in ids]))
    distribution={token["id"]:token["prob"] for token in out["completion_probabilities"][0]["top_probs"]}
    scores=np.array([distribution.get(t,0.) for t in ids])
    assert scores.sum()>.99
    return scores/scores.sum()


def run():
    OUTPUT.mkdir(exist_ok=True,parents=True)
    root=next(INPUT.rglob("compact_pointer.py")).parent
    data=next(INPUT.rglob("qwen-nf4")).parent/"data"
    bank=next(INPUT.rglob("independent-story-ranks.json")).parent
    sys.path[:0]=[str(data),str(root)]
    import score
    from compact_pointer import events,operator
    from quantities import dates as date_mentions

    train=load(data/"train.csv")
    questions=train.drop(columns=["answer","evidence"])
    groups=load(data/"train_groups.csv").group
    pred=load(bank/"pool-followup-oof.csv")
    ranks=json.loads((bank/"independent-story-ranks.json").read_text())
    corpus=pd.read_parquet(data/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    dates={p:date.fromisoformat(str(d)) for p,d in corpus.date.items()}
    text=corpus.text.to_dict()
    rng=np.random.default_rng(SEED)
    collected=[]
    used=set()
    for k in rng.permutation(questions.index.to_numpy()):
        row=questions.loc[k]
        op=operator(row.unit)
        if row.answer_format!="number" or op is None or not ELAPSED.search(row.question) or groups.at[k] in used:
            continue
        roles=events(row.question)
        if roles[0]==roles[1]:
            continue
        asked=date.fromisoformat(row.asked_at)
        old=list(map(int,pred.at[k,"evidence"].split()))
        ids=list(dict.fromkeys([*old,*ranks[k]["expansion"][:19]]))
        assert all(dates[p]<=asked for p in ids)
        lists=[]
        for i,role in enumerate(roles):
            term=words(role)
            opposite=words(roles[1-i])
            announce=bool(DATE_PUBLIC.search(role.lower()))
            values=[]
            for pos,p in enumerate(ids):
                t=text[p]
                sentences=[s for s in SENTENCES.split(t) if s.strip()]
                best=max(sentences,key=lambda s:share(term,words(s))-.2*share(opposite,words(s)),default="")
                for when,start,kind in date_mentions(t.lower().replace("ё","е"),dates[p]):
                    if when>asked or (kind!=0 and (when.year<2020 or kind in (4,5))):
                        continue
                    snippet=t[max(0,start-88):start+96] if kind else best
                    topic=words(snippet)
                    quality=share(term,topic)-.24*share(opposite,topic)+.20*share(term,words(t))
                    quality+=.13*(kind==0 and announce)+.05*(kind in (1,2) and not announce)-.012*pos
                    values.append(dict(day=str(when),pid=int(p),kind=kind,snippet=snippet[:145],quality=quality))
            values.sort(key=lambda z:-z["quality"])
            selected=[]
            used_dates=set()
            repeats={}
            for value in values:
                key=(value["pid"],value["day"])
                if key in used_dates or repeats.get(key[0],0)>=2:
                    continue
                used_dates.add(key)
                repeats[key[0]]=repeats.get(key[0],0)+1
                selected.append(value)
                if len(selected)==8:
                    break
            lists.append(selected)
        if min(map(len,lists))<3:
            continue
        collected.append(dict(qid=k,question=row.question,roles=roles,unit=op,sources=lists))
        used.add(groups.at[k])
        if len(collected)==30:
            break
    assert len(collected)>=20
    # Only IDs, dates and proof classes leave the runtime as experiment outputs.
    catalogue=[dict(qid=c["qid"],sources=[[{k:v[k] for k in ("day","pid","kind")} for v in role]
                    for role in c["sources"]]) for c in collected]
    packet=OUTPUT/"source-slots.json"
    packet.write_text(json.dumps(catalogue,sort_keys=True))
    with packet.open("rb") as f:
        digest=file_digest(f,"sha256").hexdigest()
    print("NTO_SLOTS_READY",len(collected),digest,flush=True)

    process=model_server()
    gains=[]
    try:
        labels={c:api("/tokenize",dict(content=c,add_special=False))["tokens"] for c in "ABCDEFGH"}
        assert all(len(v)==1 for v in labels.values())
        tokens={c:t[0] for c,t in labels.items()}
        for case in collected:
            x,y=[choose(case,i,tokens) for i in range(2)]
            options={}
            for a,l in zip(case["sources"][0],x):
                for b,r in zip(case["sources"][1],y):
                    start=date.fromisoformat(a["day"])
                    finish=date.fromisoformat(b["day"])
                    if start>=finish:
                        continue
                    answer=str(duration(start,finish,case["unit"]))
                    rank=float(l*r)
                    current=options.get(answer)
                    if current is None or rank>current["mass"]:
                        options[answer]=dict(mass=rank,evidence=list(dict.fromkeys([a["pid"],b["pid"]])),
                                             marginals=[float(l),float(r)],endpoint_dates=[a["day"],b["day"]])
            ranked=sorted(options.items(),key=lambda z:-z[1]["mass"])[:12]
            gains.append(dict(qid=case["qid"],options=ranked))
            (OUTPUT/"predictions.json").write_text(json.dumps(gains))
            if len(gains)%5==0:
                print("NTO_SLOTS_PROGRESS",len(gains),flush=True)
    finally:
        process.terminate()
        process.wait(timeout=20)

    gold={g["id"]:g for g in score.load_gold([str(data/"train.csv")])}
    versions={"archive":[],"direct":[],"guarded":[],"oracle":[]}
    switches={k:0 for k in versions}
    for r in gains:
        k=r["qid"]
        g=gold[k]
        old=score.score_item(g,{"answer":pred.at[k,"answer"],"evidence":pred.at[k,"evidence"].split()})
        ranked=r["options"]
        possible=[score.score_item(g,dict(answer=a,evidence=d["evidence"])) for a,d in ranked]
        direct=possible[0] if possible else old
        threshold=bool(ranked and min(ranked[0][1]["marginals"])>=.64
                       and (len(ranked)==1 or ranked[0][1]["mass"]-.18>ranked[1][1]["mass"]))
        for key,value in [("archive",old),("direct",direct),("guarded",direct if threshold else old),
                          ("oracle",max([old,*possible],key=lambda t:t["s"]))]:
            versions[key].append(value)
            switches[key]+=int(value!=old)
    info={"groups":len(gains),"packet_sha256":digest,"switches":switches,
          "S":{k:score.total(v) for k,v in versions.items()}}
    (OUTPUT/"metrics.json").write_text(json.dumps(info,indent=2))
    print("NTO_SLOTS_METRICS",json.dumps(info),flush=True)


if __name__=="__main__":
    run()
