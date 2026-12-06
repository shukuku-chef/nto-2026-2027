"""Run the frozen 35B reader on a manifest-verified held fold."""

import argparse
from datetime import date
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import pandas as pd

from calendar_slots import INPUT, api, model_server
from isolated_structured_reader import CONSTRAINED_POINTER_PROTOCOL, POINTER_PROTOCOL, constrained_pointer_answer, decide, extract, infer, label_grammar, numeric_grammar, packed_excerpt, pointer_sources, prompt_for, read
from train_structured_reader import cloud_fold, file_hash


FOLDS = ("fold-0","fold-1","fold-2","fold-3")
REASONING_SUFFIX = "<think>\n\n</think>\n\n"


def prepare_fold(profile, budget, constrained_numeric, official, groups, test_questions=None):
    fold = cloud_fold(profile)
    questions = read(fold/"held-questions.csv")
    ranks = json.loads((fold/"context-ranks.json").read_text())["cover-all"]
    assert set(ranks)==set(questions.index) and "answer" not in questions.columns and "evidence" not in questions.columns
    if profile=="official-test":
        assert len(questions)==400 and questions.equals(test_questions)
        assert not set(questions.index)&set(official.index)
        fit_ids = official.index
    else:
        assert len(questions)==200 and questions.equals(official.loc[questions.index,list(questions.columns)])
        fit_ids = official.index.difference(questions.index)
        assert len(fit_ids)==600 and set(groups.loc[fit_ids]).isdisjoint(groups.loc[questions.index])
    manifest = dict(profile=profile, budget=budget, questions=len(questions), constrained_numeric=constrained_numeric,
                    ranking_sha256=file_hash(fold/"context-ranks.json"))
    return fold,questions,ranks,fit_ids,manifest


def reasoned_answer(row, documents, score, dates):
    prompt = prompt_for(row,documents)
    assert prompt.endswith(REASONING_SUFFIX)
    prompt = prompt.removesuffix(REASONING_SUFFIX)+"<think>\n"
    reply = api("/completion",dict(prompt=prompt,n_predict=768,temperature=.2,seed=42,cache_prompt=True,
                                    stop=["<|im_end|>"]))
    _, end, answer = reply.get("content","").rpartition("</think>")
    if not end:
        return None,None,""
    answer = answer.strip()
    direct,checked = decide(row,extract(answer),documents,score,dates,exact=True)
    return direct,checked,answer


def evaluate_fold(prepared, output, official, score, submission, dates, times, body, data, test_variant=None):
    fold,questions,ranks,fit_ids,manifest = prepared
    budget = manifest["budget"]
    constrained_numeric = manifest["constrained_numeric"]
    reasoned = manifest.get("reasoned",False)
    constrained_labels = manifest.get("constrained_labels",False)
    output.mkdir(exist_ok=True,parents=True)
    selections = {}
    for row in questions.itertuples():
        docs = [(pid,times[pid],packed_excerpt(row,body[pid],i)) for i,pid in enumerate(ranks[row.Index][:budget])]
        assert all(day<=date.fromisoformat(row.asked_at) for _,day,_ in docs)
        selections[row.Index] = (row,docs)
    names = ["direct","proof-preferred"]
    if constrained_numeric:
        names.extend(("constrained-direct","constrained-proof"))
    if constrained_labels:
        names.append("constrained-labels")
    if reasoned:
        names.extend(("reasoned-direct","reasoned-checked"))
    predictions = {name:pd.DataFrame(dict(answer="skip",evidence=""),index=questions.index) for name in names}
    errors = 0
    grammar_errors = 0
    label_errors = 0
    reasoned_errors = 0
    reasoned_no_final = 0
    with (output/"generations.jsonl").open("w") as log:
        for i,(key,(row,docs)) in enumerate(selections.items(),1):
            raw,used,error = infer(row,docs)
            errors += bool(error)
            direct,checked = decide(row,extract(raw),used,score,dates,exact=True)
            choices = {"direct":direct,"proof-preferred":checked or direct}
            constrained_raw = None
            if constrained_numeric:
                proposal,proof = None,None
                if row.answer_format=="number":
                    pointers = pointer_sources(used,dates,row.unit)
                    prompt = prompt_for(row,used,pointers=pointers).replace(POINTER_PROTOCOL,CONSTRAINED_POINTER_PROTOCOL,1)
                    grammar = numeric_grammar(row,pointers,len(used))
                    try:
                        payload = dict(prompt=prompt,grammar=grammar,n_predict=72,temperature=0,seed=42,cache_prompt=True)
                        constrained_raw = api("/completion",payload).get("content","")
                        proposal,proof = constrained_pointer_answer(row,constrained_raw,used,pointers,score)
                    except (OSError,ValueError):
                        grammar_errors += 1
                choices["constrained-direct"] = proposal or choices["proof-preferred"]
                choices["constrained-proof"] = proof or choices["proof-preferred"]
            label_raw = None
            if constrained_labels:
                supported = None
                if row.answer_format in ("choice","status","yesno"):
                    payload = dict(prompt=prompt_for(row,used),grammar=label_grammar(row,len(used)),
                                   n_predict=72,temperature=0,seed=42,cache_prompt=True)
                    try:
                        label_raw = api("/completion",payload).get("content","")
                        supported,_ = decide(row,extract(label_raw),used,score,dates,exact=True)
                    except (OSError,ValueError):
                        label_errors += 1
                choices["constrained-labels"] = supported or choices.get("constrained-proof",choices["proof-preferred"])
            reasoned_raw = None
            if reasoned:
                proposal,proof = None,None
                try:
                    proposal,proof,reasoned_raw = reasoned_answer(row,used,score,dates)
                    reasoned_no_final += not bool(reasoned_raw)
                except (OSError,ValueError):
                    reasoned_errors += 1
                fallback = choices.get("constrained-labels",choices.get("constrained-proof",choices["proof-preferred"]))
                accepted = proof if row.answer_format in ("number","date") else proposal
                choices["reasoned-direct"] = proposal or fallback
                choices["reasoned-checked"] = accepted or fallback
            for name,pred in choices.items():
                if pred:
                    predictions[name].loc[key] = pred
            log.write(json.dumps(dict(qid=key,response=raw,candidates=[p for p,_,_ in used],error=error,
                                      constrained_response=constrained_raw,label_response=label_raw,reasoned_response=reasoned_raw),
                                 ensure_ascii=False)+"\n")
            log.flush()
            if i==1 or i%10==0:
                print("Frozen teacher",manifest["profile"],i,"of",len(questions),flush=True)

    if reasoned:
        manifest.update(reasoned_errors=reasoned_errors,reasoned_no_final=reasoned_no_final)
    if constrained_labels:
        manifest["label_errors"] = label_errors
    if test_variant is not None:
        path = output/"test.csv"
        final = predictions[test_variant]
        final.to_csv(path)
        public = submission.read_csv(data/"test.csv",["qid","answer_format"])
        assert not submission.validate_rows(submission.read_csv(path,["qid","answer","evidence"],exact=True),
                                            public,set(body))
        assert all(times[int(pid)]<=date.fromisoformat(questions.at[key,"asked_at"])
                   for key,row in final.iterrows() for pid in row.evidence.split())
        manifest.update(variant=test_variant, prediction_sha256=file_hash(path),
                        inference_errors=errors, grammar_errors=grammar_errors)
        (output/"test-manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
        print(manifest,flush=True)
        return predictions

    with zipfile.ZipFile(output/"story-split.zip","w",compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("reference/2b/data/train.csv",official.loc[fit_ids].to_csv())
        archive.writestr("reference/2b/data/test.csv",(fold/"held-questions.csv").read_bytes())
    gold = {item["id"]:item for item in score.load_gold([str(data/"train.csv")]) if item["id"] in questions.index}
    public = submission.read_csv(fold/"held-questions.csv",["qid","answer_format"])
    manifest.update(inference_errors=errors, grammar_errors=grammar_errors, variants={})
    for name,pred in predictions.items():
        path = output/f"{name}.csv"
        pred.to_csv(path)
        assert not submission.validate_rows(submission.read_csv(path,["qid","answer","evidence"],exact=True),
                                            public,set(body))
        grades = [score.score_item(item,dict(answer=pred.at[key,"answer"],evidence=pred.at[key,"evidence"].split()))
                  for key,item in gold.items()]
        manifest["variants"][name] = dict(S=score.total(grades),correct=sum(r["a"]>0 for r in grades),
                                         sha256=file_hash(path))
    (output/"metrics.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(manifest,flush=True)
    return predictions


def run(profile, budget, preflight=False, constrained_numeric=False, test_variant=None,
        reasoned=False, constrained_labels=False):
    data = next(INPUT.rglob("qwen-nf4")).parent/"data"
    sys.path[:0] = [str(data), str(next(INPUT.rglob("quantities.py")).parent)]
    import score
    import submission
    from quantities import dates

    profiles = FOLDS if profile=="all" else (profile,)
    official = read(data/"train.csv")
    groups = read(data/"train_groups.csv")["group"]
    test_questions = read(data/"test.csv") if profile=="official-test" else None
    if profile=="official-test":
        test_variant = test_variant or ("constrained-proof" if constrained_numeric else "proof-preferred")
        allowed = {"direct","proof-preferred"}
        if constrained_numeric:
            allowed.update(("constrained-direct","constrained-proof"))
        if constrained_labels:
            allowed.add("constrained-labels")
        if reasoned:
            allowed.update(("reasoned-direct","reasoned-checked"))
        if test_variant not in allowed:
            raise ValueError(f"This run does not produce {test_variant}")
    elif test_variant is not None:
        raise ValueError("An explicit test variant requires the official test profile")
    prepared = [prepare_fold(fold,budget,constrained_numeric,official,groups,test_questions) for fold in profiles]
    if profile=="all":
        qids = [key for _,questions,_,_,_ in prepared for key in questions.index]
        group_count = sum(groups.loc[questions.index].nunique() for _,questions,_,_,_ in prepared)
        assert len(qids)==len(set(qids))==800 and set(qids)==set(official.index)
        assert group_count==groups.nunique()
    manifests = [entry[-1] for entry in prepared]
    for manifest in manifests:
        manifest.update(reasoned=reasoned,constrained_labels=constrained_labels)
    if test_variant is not None:
        manifests[0]["variant"] = test_variant
    if preflight:
        for manifest in manifests:
            print(manifest,flush=True)
        return manifests if profile=="all" else manifests[0]

    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("The expanded teacher run requires CUDA")
    devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    for manifest in manifests:
        manifest["cuda_devices"] = devices
    print("Frozen teacher devices",devices,flush=True)
    output = Path("/kaggle/working")/"expanded-frozen-teacher"
    corpus = pd.read_parquet(data/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    times = {key:date.fromisoformat(str(value)) for key,value in corpus.date.items()}
    body = corpus.text.to_dict()
    process = model_server(context=8192,cuda=True,teacher=True)
    fold_predictions = []
    try:
        for name,entry in zip(profiles,prepared,strict=True):
            dest = output/name if profile in ("all","official-test") else output
            fold_predictions.append(evaluate_fold(entry,dest,official,score,submission,dates,times,body,data,test_variant))
    finally:
        process.terminate()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

    if profile=="all":
        all_gold = {item["id"]:item for item in score.load_gold([str(data/"train.csv")])}
        results = {}
        for variant in fold_predictions[0]:
            pred = pd.concat([fold[variant] for fold in fold_predictions],verify_integrity=True).loc[official.index]
            path = output/f"{variant}-oof.csv"
            pred.to_csv(path)
            grades = [score.score_item(item,dict(answer=pred.at[key,"answer"],evidence=pred.at[key,"evidence"].split()))
                      for key,item in all_gold.items()]
            results[variant] = dict(S=score.total(grades),correct=sum(row["a"]>0 for row in grades),sha256=file_hash(path))
        report = dict(questions=len(all_gold),story_groups=group_count,folds=manifests,variants=results)
        (output/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")
        print(report,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the frozen 35B reader or generate official test predictions.")
    parser.add_argument("--fold",choices=(*FOLDS,"all","official-test"),default="fold-0")
    parser.add_argument("--budget",type=int,choices=(32,64),default=64)
    parser.add_argument("--preflight",action="store_true")
    parser.add_argument("--constrained-numeric",action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument("--reasoned",action="store_true")
    parser.add_argument("--constrained-labels",action="store_true")
    parser.add_argument("--test-variant",choices=("direct","proof-preferred","constrained-direct","constrained-proof",
                                                  "constrained-labels","reasoned-direct","reasoned-checked"))
    args = parser.parse_args()
    run(args.fold,args.budget,args.preflight,args.constrained_numeric,args.test_variant,args.reasoned,args.constrained_labels)
