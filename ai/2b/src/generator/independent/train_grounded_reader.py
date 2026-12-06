"""Train a compact reader with dated, independent retrieval and grouped validation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pandas as pd


INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working")/"grounded-reader"
SEED = 6641
CONTEXT = 1180
DOCS = 5
SYSTEM = (
    "Ответь по городскому архиву на дату вопроса. Отличай дату события от даты публикации. "
    "Если требуется вычисление, найди обе величины и используй указанную единицу. "
    "Намерение ещё не означает исполнение. Для статуса пиши done, promised, postponed или cancelled, "
    "для да/нет yes или no, для выбора a, b, c или d, для даты YYYY-MM-DD. "
    "Если сведений нет, пиши no_info. Формат строки: ответ | номера подтверждающих постов через пробел."
)
WORDS = re.compile(r"[а-яa-z0-9]{3,}")
SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def read(path):
    frame=pd.read_csv(path,dtype=str,keep_default_na=False).set_index("qid")
    assert frame.index.is_unique
    return frame


def terms(text):
    return {w[:6] for w in WORDS.findall(text.lower().replace("ё","е"))}


def excerpt(text,question):
    terms_q=terms(question)
    sentences=[s for s in SPLIT.split(text) if s.strip()]
    match=sorted(range(len(sentences)),key=lambda i:(-len(terms_q&terms(sentences[i])),i))[:3]
    return " ".join(sentences[i][:170] for i in sorted(match))[:460]


def unique(ids):
    return list(dict.fromkeys(ids))


def encode_prompt(tokenizer,row,ids,posts):
    head=f"Дата вопроса: {row.asked_at}\nВопрос: {row.question}"
    if row.unit:
        head+=f"\nЕдиница: {row.unit}"
    if row.answer_format=="choice":
        head+="\n"+"\n".join(json.loads(row.options))
    snippets=[]
    for i,p in enumerate(ids,1):
        doc=posts.loc[p]
        assert str(doc.date)<=row.asked_at
        snippets.append(f"[{i}] {doc.date}. {excerpt(doc.text,row.question)}")
    def make(lines):
        messages=[{"role":"system","content":SYSTEM},
                  {"role":"user","content":head+"\n"+"\n".join(lines)}]
        rendered=tokenizer.apply_chat_template(messages,tokenize=False,enable_thinking=False,add_generation_prompt=True)
        return tokenizer.encode(rendered,add_special_tokens=False)
    seq=make(snippets)
    while len(seq)>CONTEXT and max(map(len,snippets),default=0)>100:
        snippets=[s[:int(len(s)*.86)] if len(s)>100 else s for s in snippets]
        seq=make(snippets)
    assert len(seq)<=CONTEXT, len(seq)
    return seq


def decode(raw,row,ids,valid):
    line=raw.split("</think>")[-1].strip().split("\n",1)[0]
    answer,separator,ref=line.partition("|")
    answer=answer.strip(' \t"`*').lower()
    if row.answer_format=="number":
        answer=answer.replace(",",".").replace("−","-")
    if not valid(answer,row.answer_format):
        return "skip",[]
    numbers=[int(x) for x in re.findall(r"\d+",ref)] if separator else []
    refs=unique([ids[i-1] for i in numbers if 1<=i<=len(ids)])[:5]
    return answer,refs if answer not in ("skip","no_info") else []


def paths():
    weights=next(INPUT.rglob("qwen-nf4"))
    support=next(INPUT.rglob("independent-story-ranks.json")).parent
    search=next(p for p in INPUT.rglob("ranks.json") if p.parent.name=="contrastive-retrieval")
    cv=next(INPUT.rglob("four-ids-0.json")).parent
    return weights,weights.parent/"data",support,search,cv


def train_fold(fold):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    weights,data,support,search,cv=paths()
    sys.path[:0]=[str(data),str(next(INPUT.rglob("split_by_ids.py")).parent)]
    from split_by_ids import reader_folds
    import score
    import submission

    torch.manual_seed(SEED+fold)
    torch.cuda.manual_seed_all(SEED+fold)
    rng=np.random.default_rng(SEED+fold)
    train,test=[read(data/f"{part}.csv") for part in ("train","test")]
    question=pd.concat([train,test]).drop(columns=["answer","evidence","level"])
    group=read(data/"train_groups.csv").group.loc[train.index]
    folds=reader_folds(train,group,cv)
    folds.append((np.arange(len(train)),np.arange(len(train),len(question))))
    fit,held=folds[fold]
    annotations={g["id"]:g for g in score.load_gold([str(data/"train.csv")])}
    fit_ids=train.index[fit]
    gold={q:annotations[q] for q in fit_ids}
    expected=json.loads(search.with_name("metrics.json").read_text())["sha256"]
    assert sha256(search.read_bytes()).hexdigest()==expected
    new=json.loads(search.read_text())
    raw=json.loads((support/"independent-story-ranks.json").read_text())
    assert set(raw)==set(new)==set(question.index)
    posts=pd.read_parquet(data/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    tokenizer=AutoTokenizer.from_pretrained(weights,local_files_only=True,padding_side="right")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token=tokenizer.eos_token
    model=Qwen3_5ForConditionalGeneration.from_pretrained(weights,device_map={"":"cuda:0"},
          local_files_only=True,dtype=torch.float16,attn_implementation="sdpa")
    model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True,
         gradient_checkpointing_kwargs={"use_reentrant":False})
    model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=.04,
          target_modules=r".*language_model\.layers\.\d+\.mlp\.(gate_proj|up_proj|down_proj)",task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    model.config.use_cache=False
    trainable=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(trainable,lr=6e-5,weight_decay=.01)

    def training_item(qid,epoch):
        row=question.loc[qid]
        item=gold[qid]
        target=set(item["_G"])
        refs=raw[qid]["raw"][:12]
        # Train on natural contexts and, once per row, force annotated sources into view.
        ids=refs[:DOCS]
        if target and (epoch==0 or not target.intersection(ids)):
            establish=sorted(target,key=lambda p:(refs.index(p) if p in refs else len(refs),p))[:2]
            ids=unique([*establish,*refs])[:DOCS]
        ids=list(rng.permutation(ids)) if ids else []
        seq=encode_prompt(tokenizer,row,ids,posts)
        cite=" ".join(str(i) for i,p in enumerate(ids,1) if p in target)
        suffix=tokenizer.encode(item["answer"]+" | "+cite+tokenizer.eos_token,add_special_tokens=False)
        return seq+suffix,[-100]*len(seq)+suffix,float(np.sqrt(item["_w"]))

    def train_batch(batch):
        width=max(len(s[0]) for s in batch)
        inp=torch.full((len(batch),width),tokenizer.pad_token_id,device="cuda",dtype=torch.long)
        labels=torch.full_like(inp,-100)
        mask=torch.zeros_like(inp)
        for i,(seq,target,w) in enumerate(batch):
            inp[i,:len(seq)]=torch.tensor(seq,device="cuda")
            labels[i,:len(seq)]=torch.tensor(target,device="cuda")
            mask[i,:len(seq)]=1
        positions=(labels[:,1:]!=-100).any(0).nonzero().flatten()
        target=labels[:,positions+1]
        out=model(input_ids=inp,attention_mask=mask,use_cache=False,logits_to_keep=positions)
        tokens=torch.nn.functional.cross_entropy(out.logits.transpose(1,2).float(),target,reduction="none")
        mean=tokens.sum(1)/(target!=-100).sum(1).clamp(min=1)
        importance=torch.tensor([b[2] for b in batch],device="cuda")
        return (mean*importance).sum()/importance.sum()

    for epoch in range(2):
        model.train()
        shuffled=rng.permutation(fit_ids.to_numpy())
        optimizer.zero_grad(set_to_none=True)
        for i in range(0,len(shuffled),2):
            batch=[training_item(qid,epoch) for qid in shuffled[i:i+2]]
            loss=train_batch(batch)
            assert torch.isfinite(loss), (fold,epoch,i)
            (loss/4).backward()
            if (i//2+1)%4==0 or i+2>=len(shuffled):
                torch.nn.utils.clip_grad_norm_(trainable,1.)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if i%100==0:
                print("NTO_GROUNDED_STEP",fold,epoch,i,len(shuffled),float(loss.detach()),flush=True)
    model.save_pretrained(OUT/f"adapter-{fold}")
    model.eval()
    model.gradient_checkpointing_disable()
    model.config.use_cache=True
    base=read(support/"pool-followup-oof.csv")
    cases=[]
    for qid in question.index[held]:
        row=question.loc[qid]
        a,b=new[qid]["adapted"],raw[qid]["expansion"]
        ids=unique(p for pair in zip(a,b) for p in pair)[:DOCS]
        seq=encode_prompt(tokenizer,row,ids,posts)
        x=torch.tensor([seq],device="cuda")
        with torch.inference_mode():
            generated=model.generate(x,attention_mask=torch.ones_like(x),max_new_tokens=28,do_sample=False,
                                     pad_token_id=tokenizer.pad_token_id)
        text=tokenizer.decode(generated[0,len(seq):],skip_special_tokens=True)
        ans,cites=decode(text,row,ids,submission.valid_answer)
        cases.append(dict(qid=qid,answer=ans,evidence=" ".join(map(str,cites))))
        if len(cases)%25==0:
            print("NTO_GROUNDED_HELD",fold,len(cases),flush=True)
    held_path=OUT/f"held-{fold}.csv"
    pd.DataFrame(cases).to_csv(held_path,index=False)
    official=data/("test.csv" if fold==4 else "train.csv")
    held_ids=set(question.index[held])
    errors=submission.validate_rows(submission.read_csv(held_path,["qid","answer","evidence"],exact=True),
                  [r for r in submission.read_csv(official,["qid","answer_format"]) if r["qid"] in held_ids],set(posts.index))
    assert not errors, errors[:5]
    report={"fold":fold,"fit":len(fit),"held":len(held),"sha256":sha256(held_path.read_bytes()).hexdigest(),
            "skips":sum(r["answer"]=="skip" for r in cases)}
    if fold!=4:
        keys=question.index[held]
        report["direct"]=score.summarize([score.score_item(annotations[r["qid"]],dict(answer=r["answer"],evidence=r["evidence"].split())) for r in cases])
        report["archive"]=score.summarize([score.score_item(annotations[k],dict(answer=base.at[k,"answer"],evidence=base.at[k,"evidence"].split())) for k in keys])
    (OUT/f"metrics-{fold}.json").write_text(json.dumps(report,indent=2))
    print("NTO_GROUNDED_FOLD",fold,len(cases),report.get("direct",{}).get("S"),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--worker",type=int)
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    if args.worker is not None:
        train_fold(args.worker)
        return
    import torch
    assert torch.cuda.is_available(), "This training route requires a CUDA slot"
    wheel=next(INPUT.rglob("bitsandbytes*.whl"),None)
    if wheel is not None:
        subprocess.run([sys.executable,"-m","pip","install","--no-index","--no-deps",str(wheel)],check=True)
    device_count=min(2,torch.cuda.device_count())
    # First evaluate one split. Full OOF and test can be enabled by replacing this list.
    selected=[0]
    def worker(device,ids):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(device),OMP_NUM_THREADS="2",HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
        for fold in ids:
            subprocess.run([sys.executable,"-u",__file__,"--worker",str(fold)],env=env,check=True)
    with ThreadPoolExecutor(device_count) as pool:
        jobs=[pool.submit(worker,j,selected[j::device_count]) for j in range(device_count)]
        for job in jobs:
            job.result()


if __name__=="__main__":
    main()
