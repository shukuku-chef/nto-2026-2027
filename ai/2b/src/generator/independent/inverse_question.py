"""Blind comparison of evidence and answers via question reconstruction."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

CONTENT = Path("/content")
DATA = CONTENT/"nto-fourth-linear/assets/reference/2b/overnight/data"
OUT = CONTENT/"inverse-question"
MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
sys.path.insert(0,str(DATA))
import score

WORDS = re.compile(r"[а-яa-z0-9]{3,}",re.I)


def tokens(text):
    return {t[:5] for t in WORDS.findall(text.lower().replace("ё","е"))}


def read(p):
    return pd.read_csv(p,dtype=str,keep_default_na=False).set_index("qid")


def main():
    OUT.mkdir(exist_ok=True)
    pack = json.loads((CONTENT/"independent-numeric/candidate-packs.json").read_text())["expansion"]
    train = read(DATA/"train.csv")
    old = read(CONTENT/"pool-followup-results/pool-followup-oof.csv")
    groups = read(DATA/"train_groups.csv").group
    posts = pd.read_parquet(DATA/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    dates = posts.date.astype(str).to_dict()
    jobs = []
    used = set()
    for level in ("heavy","medium"):
        block = train[(train.level==level)&(train.answer_format=="number")]
        for k,r in block.sample(frac=1,random_state=20261203).iterrows():
            if groups.at[k] in used:
                continue
            before = old.loc[k]
            normalized = score.norm(before.answer,"number")[0]
            options = pack.get(k,{})
            extra = next(((a,d) for a,d in options.items()
                          if a not in score.SPECIAL and
                          not score.correct(score.norm(a,"number")[0],normalized,"number")
                          and d["evidence"]), None)
            if extra is None or not before.evidence:
                continue
            a, d = extra
            refs = list(map(int,before.evidence.split()))
            jobs.append((k,r.question,r.asked_at,r.unit,before.answer,refs,a,d["evidence"]))
            used.add(groups.at[k])
            if len(jobs) == (24 if level=="heavy" else 48):
                break
    assert len(jobs)==48
    (OUT/"manifest.json").write_text(json.dumps([{"qid":k,"a":a,"a_refs":ra,"b":b,"b_refs":rb}
                                               for k,_,_,_,a,ra,b,rb in jobs]))
    print("NTO_INVERSE_SAMPLE",len(jobs),flush=True)

    torch.set_num_threads(3)
    weights = snapshot_download(MODEL,revision=REVISION,allow_patterns=[
            "*.json","*.safetensors","merges.txt","vocab.json"])
    tokenizer = AutoTokenizer.from_pretrained(weights,local_files_only=True)
    reader = AutoModelForCausalLM.from_pretrained(weights,local_files_only=True,
                                                  torch_dtype=torch.float32).eval()
    print("NTO_INVERSE_MODEL_READY",REVISION,flush=True)

    def passage(ids, q, cutoff):
        focus=tokens(q)
        lines=[]
        for p in list(dict.fromkeys(ids))[:4]:
            assert dates[p]<=cutoff
            text=posts.at[p,"text"]
            snippets=re.split(r"(?<=[.!?])\s+|\n+",text)
            best=max(snippets,key=lambda s:len(focus&tokens(s))/(1+len(s)/330))
            lines.append(dates[p]+" "+best[:360])
        return "\n".join(lines)

    @torch.inference_mode()
    def condition(prefix, suffix):
        pre=tokenizer(prefix,add_special_tokens=False).input_ids[-680:]
        tail=tokenizer(" "+suffix,add_special_tokens=False).input_ids
        x=torch.tensor([pre+tail[:-1]],dtype=torch.long)
        result=reader(input_ids=x,use_cache=False,logits_to_keep=len(tail))
        logits=result.logits[0].float()
        y=torch.tensor(tail,dtype=torch.long)
        return float((logits.gather(1,y[:,None]).squeeze(1)-logits.logsumexp(1)).mean())

    decisions=[]
    for k,q,cutoff,unit,a,ra,b,rb in jobs:
        common=passage([*(p for pair in zip(ra[:2],rb[:2]) for p in pair),*ra[:2],*rb[:2]],q,cutoff)
        pair=[]
        for guess,refs in [(a,ra),(b,rb)]:
            proof=passage(refs,q,cutoff)
            prefix=f"Публикации на {cutoff}.\n{proof}\nОтвет"
            no_number=condition(prefix+f": неизвестно.\nВопрос:",q)
            joint=condition(prefix+f": {guess} {unit}.\nВопрос:",q)
            shared=condition(f"Публикации на {cutoff}.\n{common}\nОтвет: {guess} {unit}.\nВопрос:",q)
            direct=condition(f"Публикации на {cutoff}.\n{common}\nВопрос: {q}\nОтвет:",str(guess))
            pair.append(np.array([joint, joint-no_number, shared, direct]))
        delta=(pair[1]-pair[0]).tolist()
        decisions.append({"qid":k,"delta":delta})
        (OUT/"scores.json").write_text(json.dumps(decisions))
        if len(decisions)%8==0:
            print("NTO_INVERSE_PROGRESS",len(decisions),flush=True)

    items={g["id"]:g for g in score.load_gold([str(DATA/"train.csv")])}
    versions={"archive":[],"oracle":[],"reverse_answer":[],"reverse_joint":[],"agree":[],"direct":[]}
    switches={key:0 for key in versions}
    for (k,_,_,_,a,ra,b,rb),decision in zip(jobs,decisions):
        s,t,l,f=decision["delta"]
        p,z=(score.score_item(items[k],{"answer":ans,"evidence":e}) for ans,e in ((a,ra),(b,rb)))
        choices={"archive":False,"oracle":z["s"]>p["s"],"reverse_answer":l>.025,
                 "reverse_joint":s>.035 and t>0,"agree":l>.015 and t>.01 and f>.10,
                 "direct":f>.125}
        for key,pick in choices.items():
            versions[key].append(z if pick else p)
            switches[key]+=int(pick)
    report={"revision":REVISION,"stories":len(used),"switches":switches,
            "scores":{k:score.total(v) for k,v in versions.items()},
            "manifest_sha256":sha256((OUT/"manifest.json").read_bytes()).hexdigest()}
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print("NTO_INVERSE_RESULT",json.dumps(report),flush=True)


if __name__=="__main__":
    main()
