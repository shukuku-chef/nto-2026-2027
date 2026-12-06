"""Fit the compact reader to answer with an executable proof."""

from datetime import date
from hashlib import file_digest, sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from build_structured_supervision import build_supervision
from isolated_reader_vote import pairwise_ci
from isolated_structured_reader import INPUT, context_windows, decide, decide_with_pointers, extract, numeric_window_answer, packed_excerpt, pointer_sources, prompt_for, read, topic_windows, window_answer, words


OUT = Path("/kaggle/working/trained-structured-reader")
SEED = 42
SUPERVISION_SHA = "877e9e1f449e06de4a75a70417d30dab0cdb667ba0b1f218209609aef49ffbca"
PACKED_SUPERVISION_SHA = "c9cbdfac6ac4be5be5dfc20d2ea525b45d0b721cd0cbe3d7cc866044e3451eac"
HELD_CONTEXT_SHA = "eabea055076440775b49c3f741606f3271a9c9ffe574b6aeb73701e6d88880b6"
BASE_MODEL_SHA = "0466f044bdb9c154f53f3a75d057222aeaecf01f97f65b27965a24158fb54d85"
MAX_TOKENS = 4096
UPDATE_BATCH_SIZE = 8


def file_hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def cloud_fold(profile):
    matches=[p.parent for p in INPUT.rglob("context-ranks.json") if p.parent.name==profile]
    if profile=="official-test":
        if len(matches)!=1:
            raise ValueError("Expected one official test context directory")
        folder=matches[0]
        manifest=json.loads((folder/"retrieval-manifest.json").read_text())
        if (manifest["train"],manifest["test"])!=(800,400) or (
                manifest["rankings_sha256"]!=file_hash(folder/"context-ranks.json")):
            raise ValueError("Official test context manifest does not match the stored rankings")
        return folder
    manifest_path=next(INPUT.rglob("expanded-ranked-folds-manifest.json"))
    manifest=json.loads(manifest_path.read_text())
    expected=manifest["folds"][profile]
    if len(matches)>1:
        raise ValueError(f"Ambiguous expanded context directory for {profile}")
    if matches:
        folder=matches[0]
    else:
        archive=manifest_path.parent/manifest["archive"]
        if file_hash(archive)!=manifest["archive_sha256"]:
            raise ValueError("Expanded context archive hash does not match the manifest")
        folder=Path("/tmp")/("structured-contexts-"+manifest["archive_sha256"][:12])/profile
        folder.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(archive) as bundle:
            for name in expected:
                if Path(name).name!=name:
                    raise ValueError(f"Invalid fold member name: {name}")
                (folder/name).write_bytes(bundle.read(f"{profile}/{name}"))
    if any(file_hash(folder/name)!=value for name,value in expected.items()):
        raise ValueError(f"{profile} does not match the expanded context manifest")
    return folder


def check_supervision(path, allow_variant, packed=False):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    digest = file_hash(path)
    counts = len(rows), sum(row["synthetic"] is True for row in rows)
    expected_hash, expected_rows = (PACKED_SUPERVISION_SHA, 628) if packed else (SUPERVISION_SHA, 626)
    if not allow_variant and (digest != expected_hash or counts != (expected_rows, 98)):
        raise ValueError(f"Expected {expected_rows} frozen rows with 98 synthetic examples, got {counts}, sha256={digest}")
    return digest


def read_trace(path, prompts, model_id):
    if not path.exists():
        return []
    entries = []
    expected = iter(prompts.items())
    with path.open("r+b") as stream:
        while line := stream.readline():
            if not line.endswith(b"\n"):
                stream.seek(-len(line), 1)
                stream.truncate()
                break
            entry = json.loads(line)
            item = next(expected, None)
            if item is None:
                raise ValueError(f"Extra generation in {path}")
            key, (_, docs, sequence) = item
            signature = prompt_signature(key, docs, sequence, model_id)
            if not isinstance(entry.get("response"), str) or any(entry.get(k) != v for k,v in signature.items()):
                raise ValueError(f"Trace mismatch for {key} in {path}")
            response = entry["response"]
            if sha256(response.encode()).hexdigest() != entry.get("response_sha256"):
                raise ValueError(f"Damaged response for {key} in {path}")
            entries.append(response)
    return entries


def prompt_signature(key, docs, sequence, model_id):
    tokens = np.asarray(sequence, dtype="<u4").tobytes()
    return dict(qid=key, candidates=[p for p,_,_ in docs], model_id=model_id,
                prompt_sha256=sha256(tokens).hexdigest())


def fit_items(path, tokenizer, official_groups, held_ids, score, *, official_test=False):
    examples = []
    seen = set()
    skipped = 0
    held_groups = set() if official_test else set(official_groups.loc[list(held_ids)])
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = row["qid"]
        assert key not in seen and key not in held_ids and row["story_group"] not in held_groups
        assert row["synthetic"] or official_groups.loc[key] == row["story_group"]
        seen.add(key)
        prompt = tokenizer.encode(row["prompt"], add_special_tokens=False)
        response = tokenizer.encode(json.dumps(row["target"], ensure_ascii=False)+tokenizer.eos_token,
                                    add_special_tokens=False)
        if len(prompt)+len(response)<=MAX_TOKENS:
            weight = np.sqrt(score.W[row["level"]])*(.35 if row["synthetic"] else 1.)
            examples.append((prompt, response, weight))
        else:
            skipped += 1
    print("Training records outside token budget", skipped, flush=True)
    return examples


def evaluation_breakdown(score, gold, predictions, grades, visible_sources):
    segments = {}
    for key, item in gold.items():
        pred = predictions.loc[key]
        grade = grades[key]
        expected, _ = score.norm(item["answer"], item["answer_format"])
        actual, valid = score.norm(pred.answer, item["answer_format"])
        correct = valid and actual != "skip" and score.correct(actual, expected, item["answer_format"])
        sources = list(dict.fromkeys(item["_G"]))
        reachable = [pid for pid in sources if pid in visible_sources[key]]
        reachable_score = score.score_item(item, dict(answer=item["answer"], evidence=reachable))["s"]
        answer_score = score.score_item(item, dict(answer=item["answer"], evidence=pred.evidence.split()))["s"]
        for segment in ("all", f'{item["level"]}/{item["answer_format"]}'):
            row = segments.setdefault(segment, dict(n=0, weight=0., correct=0, grounded=0, skip=0,
                no_visible_gold=0, partial_visible_gold=0, total=0., answer_oracle=0., retrieval_oracle=0.))
            row["n"] += 1
            row["weight"] += grade["w"]
            row["correct"] += correct
            row["grounded"] += correct and grade["grounded"]
            row["skip"] += actual == "skip"
            row["no_visible_gold"] += bool(sources and not reachable)
            row["partial_visible_gold"] += 0 < len(reachable) < min(len(sources), 5)
            row["total"] += grade["w"] * grade["s"]
            row["answer_oracle"] += grade["w"] * answer_score
            row["retrieval_oracle"] += grade["w"] * reachable_score
    for row in segments.values():
        for key in ("total", "answer_oracle", "retrieval_oracle"):
            row[key] = 100 * row[key] / row["weight"]
    return segments


def run(allow_supervision_variant=False, fit_contexts=None, preflight=False, fold_dir=None, context_budget=32,
        official_test=False, prediction_variant="proof-preferred", windows=1, extended_ops=False,
        proof_targets=False, operand_pointers=False, narrow_numeric=False, grouped_numeric=False,
        synthetic_distractors=False, calendar_role_examples=False):
    proof_targets = proof_targets or operand_pointers
    if official_test and fold_dir is None:
        raise ValueError("Official test prediction requires production context rankings")
    if windows not in (1,2) or (prediction_variant=="windowed" and windows!=2):
        raise ValueError("The windowed prediction variant requires two context windows")
    if narrow_numeric and (not operand_pointers or windows != 2 or context_budget != 64):
        raise ValueError("Narrow numeric mode needs pointers and two general windows of 64 sources")
    if prediction_variant=="numeric-consensus" and not narrow_numeric:
        raise ValueError("Numeric consensus needs narrow numeric mode")
    if grouped_numeric and not narrow_numeric:
        raise ValueError("Grouping numeric sources needs narrow numeric mode")
    OUT.mkdir(exist_ok=True, parents=True)
    weights = next(INPUT.rglob("qwen-nf4"))
    data = weights.parent / "data"
    sys.path[:0] = [str(data), str(next(INPUT.rglob("quantities.py")).parent)]
    import score
    import submission
    from quantities import dates

    from transformers import AutoTokenizer
    training_dir = OUT / "supervision"
    held_path=None
    if fold_dir is not None:
        held_path=fold_dir/"held-questions.csv"
        fit_contexts=fold_dir/"train-context-ranks.json"
        allow_supervision_variant=True
    records = build_supervision(training_dir,fit_contexts=fit_contexts,held_path=held_path,
                                context_budget=context_budget,official_test=official_test,extended_ops=extended_ops,
                                proof_targets=proof_targets,operand_pointers=operand_pointers,narrow_numeric=narrow_numeric,
                                synthetic_distractors=synthetic_distractors,calendar_role_examples=calendar_role_examples)
    records_sha = check_supervision(records,allow_supervision_variant or context_budget==64 or extended_ops or proof_targets,
                                    packed=fit_contexts is not None)
    questions = read(training_dir / "held-questions.csv")
    assert len(questions)==(400 if official_test else 200) and "answer" not in questions.columns
    groups = read(data / "train_groups.csv")["group"]
    tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True, padding_side="right")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token=tokenizer.eos_token
    examples = fit_items(records,tokenizer,groups,set(questions.index),score,official_test=official_test)
    assert examples
    print("Structured training examples",len(examples),flush=True)
    if preflight and context_budget==32 and windows==1:
        lengths=[len(prompt)+len(response) for prompt,response,_ in examples]
        stats=dict(records_sha256=records_sha, retained=len(examples), held=len(questions),
                   limit=MAX_TOKENS, lengths=np.quantile(lengths,[.5,.9,1.]).astype(int).tolist())
        (OUT/"token-budget.json").write_text(json.dumps(stats,indent=2)+"\n")
        print(stats,flush=True)
        return

    ranking_path = next(INPUT.rglob("context-ranks.json")) if fold_dir is None else fold_dir/"context-ranks.json"
    if not allow_supervision_variant and file_hash(ranking_path) != HELD_CONTEXT_SHA:
        raise ValueError(f"Unexpected held context rankings: {ranking_path}")
    ordering = json.loads(ranking_path.read_text())["interaction" if fold_dir is None else "cover-all"]
    assert set(questions.index)==set(ordering)
    corpus = pd.read_parquet(data / "corpus.parquet", columns=["post_id","date","text"]).set_index("post_id")
    dates_by_id = {p:date.fromisoformat(str(d)) for p,d in corpus.date.items()}
    bodies = corpus.text.to_dict()
    terms = {}
    if grouped_numeric:
        identifiers = {pid for key in questions.index[questions.answer_format=="number"] for pid in ordering[key][:104]}
        terms = {pid:words(bodies[pid][:1500]) for pid in identifiers}

    prompt_windows = [{} for _ in range(4 if narrow_numeric else 2)]
    held_prompts, alternate_prompts = prompt_windows[:2]
    shortened = [0]*len(prompt_windows)
    def encode(row, docs):
        pointers = pointer_sources(docs, dates, row.unit) if operand_pointers and row.answer_format == "number" else None
        return tokenizer.encode(prompt_for(row,docs,pointers=pointers),add_special_tokens=False)

    for row in questions.itertuples():
        numeric = narrow_numeric and row.answer_format == "number"
        budget, window_count = (32,4) if numeric else (context_budget,windows)
        pages=context_windows(ordering[row.Index],budget,window_count)
        if numeric and grouped_numeric:
            with threadpool_limits(limits=2):
                pages=topic_windows(pages,terms)
        for page,(prompts,pids) in enumerate(zip(prompt_windows,pages)):
            docs = [(p,dates_by_id[p],packed_excerpt(row,bodies[p],i)) for i,p in enumerate(pids)]
            assert all(day<=date.fromisoformat(row.asked_at) for _,day,_ in docs)
            prompt = encode(row, docs)
            initial = len(docs)
            while docs and len(prompt)>MAX_TOKENS:
                docs=docs[:-1]
                prompt = encode(row, docs)
            if len(prompt)>MAX_TOKENS:
                raise ValueError(f"{row.Index} exceeds the token cap without documents")
            shortened[page] += int(len(docs)<initial)
            if page==0 or len(docs)>8:
                prompts[row.Index]=(row,docs,prompt)
    if preflight:
        lengths=[len(prompt)+len(response) for prompt,response,_ in examples]
        stats=dict(records_sha256=records_sha, retained=len(examples), held=len(questions),
            limit=MAX_TOKENS, lengths=np.quantile(lengths,[.5,.9,1.]).astype(int).tolist(),
            source_budget=context_budget, held_shortened=shortened[0],
            extra_window_questions=len(alternate_prompts), extra_window_shortened=shortened[1],
            held_max_tokens=max(len(prompt) for _,_,prompt in held_prompts.values()))
        if narrow_numeric:
            stats["window_questions"] = [len(page) for page in prompt_windows]
            stats["window_shortened"] = shortened
            stats["grouped_numeric"] = grouped_numeric
            numeric_sources = {}
            for page in prompt_windows:
                for key,(row,docs,_) in page.items():
                    if row.answer_format == "number":
                        numeric_sources.setdefault(key,set()).update(pid for pid,_,_ in docs)
            stats["numeric_distinct_sources"] = np.quantile([len(ids) for ids in numeric_sources.values()],
                                                             [0,.5,1.]).astype(int).tolist()
        (OUT/"token-budget.json").write_text(json.dumps(stats,indent=2)+"\n")
        print(stats,flush=True)
        return

    import torch
    assert torch.cuda.is_available()
    try:
        import bitsandbytes
    except ModuleNotFoundError:
        wheel = next(INPUT.rglob("bitsandbytes*.whl"))
        subprocess.run([sys.executable,"-m","pip","install","--no-index","--no-deps",str(wheel)],check=True)
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import Qwen3_5ForConditionalGeneration

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    rng = np.random.default_rng(SEED)
    torch.set_num_threads(2)
    if fold_dir is None:
        shadow = read(next(INPUT.rglob("shadow-trained.csv"))).loc[questions.index]
    else:
        shadow = pd.DataFrame(dict(answer="skip",evidence=""),index=questions.index)

    base_sha = file_hash(weights/"model.safetensors")
    if base_sha != BASE_MODEL_SHA:
        raise ValueError(f"Unexpected base model: {weights}")
    tokenizer_sha = file_hash(weights/"tokenizer.json")
    model=Qwen3_5ForConditionalGeneration.from_pretrained(
        weights,device_map={"":"cuda:0"},local_files_only=True,dtype=torch.float16,attn_implementation="sdpa")
    training_id = sha256(f"structured-v2:{base_sha}:{records_sha}:{tokenizer_sha}:{SEED}".encode()).hexdigest()

    def generate(engine,label,model_id,prompts):
        engine.eval()
        raw,checked,proof_preferred=(shadow.copy() for _ in range(3))
        proposals={}
        trace = OUT/f"generations-{label}.jsonl"
        saved = read_trace(trace, prompts, model_id)
        print(label, "restored", len(saved), "generations", flush=True)
        with torch.inference_mode(), trace.open("a") as log:
            for i,(key,(row,docs,sequence)) in enumerate(prompts.items()):
                if i < len(saved):
                    response = saved[i]
                else:
                    inp=torch.tensor([sequence],device="cuda")
                    output=engine.generate(inp,attention_mask=torch.ones_like(inp),max_new_tokens=144,do_sample=False,
                                           pad_token_id=tokenizer.pad_token_id)
                    response=tokenizer.decode(output[0,len(sequence):],skip_special_tokens=True)
                    entry = prompt_signature(key, docs, sequence, model_id)
                    entry.update(response=response, response_sha256=sha256(response.encode()).hexdigest())
                    log.write(json.dumps(entry, ensure_ascii=False)+"\n")
                    log.flush()
                parsed=extract(response)
                pointer_mode = operand_pointers and row.answer_format == "number"
                if pointer_mode:
                    pointers = pointer_sources(docs, dates, row.unit)
                    raw_answer,checked_answer=decide_with_pointers(row,parsed,docs,pointers,score)
                else:
                    raw_answer,checked_answer=decide(row,parsed,docs,score,dates)
                if raw_answer:
                    raw.loc[key]=raw_answer
                if checked_answer:
                    checked.loc[key]=checked_answer
                if checked_answer or raw_answer:
                    proof_preferred.loc[key]=checked_answer or raw_answer
                    if windows==2:
                        exact = checked_answer if pointer_mode else decide(row,parsed,docs,score,dates,exact=True)[1]
                        proposals[key]=(*(exact or checked_answer or raw_answer),exact is not None)
                if (i+1)%25==0:
                    print(label,i+1,"of",len(prompts),flush=True)
        return {f"{label}-direct":raw,f"{label}-checked":checked,f"{label}-proof-preferred":proof_preferred},proposals

    predictions={} if official_test else generate(model,"original",base_sha,held_prompts)[0]
    model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True,
                                         gradient_checkpointing_kwargs={"use_reentrant":False})
    model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=.04,
        target_modules=r".*language_model\.layers\.\d+\.mlp\.(gate_proj|up_proj|down_proj)",
        task_type="CAUSAL_LM"))
    model.config.use_cache=False
    trainable=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(trainable,lr=6e-5,weight_decay=.01)

    def loss_for(prompt, response):
        ids=torch.tensor([prompt+response],device="cuda")
        # Position len(prompt)-1 predicts the first response token.
        positions=torch.arange(len(prompt)-1, ids.size(1)-1, device="cuda")
        result=model(input_ids=ids,use_cache=False,logits_to_keep=positions)
        return torch.nn.functional.cross_entropy(result.logits[0].float(),ids[0,len(prompt):])

    checkpoints = [OUT/"adapter-epoch-1", OUT/"adapter"]
    start_epoch = 0
    for done in (2, 1):
        checkpoint = checkpoints[done-1]
        if not checkpoint.exists():
            continue
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        state = torch.load(checkpoint/"training.pt", map_location="cpu", weights_only=True)
        adapter = checkpoint/"adapter_model.safetensors"
        if (state["training_id"], state["epoch"], state["adapter_sha"]) != (training_id, done, file_hash(adapter)):
            raise ValueError(f"Incompatible training checkpoint: {checkpoint}")
        set_peft_model_state_dict(model, load_file(str(adapter)))
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["numpy_rng"]
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        start_epoch = done
        break

    for epoch in range(start_epoch,2):
        model.train()
        indices=rng.permutation(len(examples))
        for start in range(0,len(indices),UPDATE_BATCH_SIZE):
            batch=[examples[i] for i in indices[start:start+UPDATE_BATCH_SIZE]]
            total_weight=sum(weight for _,_,weight in batch)
            optimizer.zero_grad(set_to_none=True)
            batch_loss=0.
            for prompt,response,weight in batch:
                loss=loss_for(prompt,response)
                assert torch.isfinite(loss)
                (loss*(weight/total_weight)).backward()
                batch_loss+=float(loss.detach())*weight/total_weight
            torch.nn.utils.clip_grad_norm_(trainable,1.)
            optimizer.step()
            if start%(UPDATE_BATCH_SIZE*10)==0:
                print("Structured train",epoch,start,batch_loss,flush=True)
        with TemporaryDirectory(dir=OUT) as tmp:
            checkpoint = Path(tmp)/"checkpoint"
            model.save_pretrained(checkpoint)
            state = dict(training_id=training_id, epoch=epoch+1, optimizer=optimizer.state_dict(),
                         numpy_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state(), adapter_sha=file_hash(checkpoint/"adapter_model.safetensors"))
            torch.save(state,checkpoint/"training.pt")
            checkpoint.rename(checkpoints[epoch])

    model.gradient_checkpointing_disable()
    model.config.use_cache=True
    adapter_sha = file_hash(checkpoints[-1]/"adapter_model.safetensors")
    model_id=base_sha+":"+adapter_sha
    trained,primary=generate(model,"trained",model_id,held_prompts)
    predictions.update(trained)
    if windows==2:
        _,supplemental=generate(model,"trained-second-window",model_id,alternate_prompts)
        windowed=trained["trained-proof-preferred"].copy()
        for key,(row,docs,_) in alternate_prompts.items():
            tail={pid for pid,_,_ in docs[8:]}
            windowed.loc[key]=window_answer(primary.get(key),supplemental.get(key),tuple(windowed.loc[key]),
                                            tail,row.answer_format,score)
        predictions["trained-windowed"]=windowed
    if narrow_numeric:
        extra_proposals = [generate(model,f"trained-window-{i}",model_id,page)[1]
                           for i,page in enumerate(prompt_windows[2:],3) if page]
        consensus = windowed.copy()
        for key in questions.index[questions.answer_format == "number"]:
            options = [page.get(key) for page in [primary,supplemental,*extra_proposals]]
            consensus.loc[key] = numeric_window_answer(options,tuple(windowed.loc[key]),score)
        predictions["trained-numeric-consensus"] = consensus
    if official_test:
        final=predictions[f"trained-{prediction_variant}"]
        path=OUT/"test.csv"
        final.to_csv(path)
        assert not submission.validate_rows(submission.read_csv(path,["qid","answer","evidence"],exact=True),
            submission.read_csv(data/"test.csv",["qid","answer_format"]),set(bodies))
        assert all(dates_by_id[int(p)]<=date.fromisoformat(questions.at[key,"asked_at"])
                   for key,row in final.iterrows() for p in row.evidence.split())
        manifest=dict(questions=len(final),variant=prediction_variant,source_budget=context_budget,windows=windows,
                      prediction_sha256=file_hash(path),adapter_sha256=adapter_sha,
                      ranks_sha256=file_hash(ranking_path),training_sha256=records_sha)
        if narrow_numeric:
            manifest.update(numeric_source_budget=32,numeric_windows=4,grouped_numeric=grouped_numeric)
        if synthetic_distractors:
            manifest["synthetic_distractors"] = True
        if calendar_role_examples:
            manifest["calendar_role_examples"] = True
        (OUT/"test-manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
        print(manifest,flush=True)
        return

    gold={r["id"]:r for r in score.load_gold([str(data/"train.csv")]) if r["id"] in questions.index}
    summary=dict(fit_examples=len(examples),held=len(gold),source_budget=context_budget,windows=windows,
                 held_shortened=shortened[0],extra_window_questions=len(alternate_prompts),variants={})
    if narrow_numeric:
        summary.update(numeric_source_budget=32,numeric_windows=4,grouped_numeric=grouped_numeric)
    if synthetic_distractors:
        summary["synthetic_distractors"] = True
    if calendar_role_examples:
        summary["calendar_role_examples"] = True
    primary_sources = {key: {pid for pid, _, _ in docs} for key, (_, docs, _) in held_prompts.items()}
    all_sources = primary_sources.copy()
    for key, (_, docs, _) in alternate_prompts.items():
        all_sources[key] = primary_sources[key] | {pid for pid, _, _ in docs}
    extra_sources = all_sources.copy()
    for page in prompt_windows[2:]:
        for key, (_, docs, _) in page.items():
            extra_sources[key] = extra_sources[key] | {pid for pid,_,_ in docs}
    breakdown = {}
    baseline=None
    for name,pred in {"shadow":shadow,**predictions}.items():
        path=OUT/f"{name}.csv"
        pred.to_csv(path)
        assert not submission.validate_rows(submission.read_csv(path,["qid","answer","evidence"],exact=True),
            submission.read_csv(training_dir/"held-questions.csv",["qid","answer_format"]),set(bodies))
        assert all(dates_by_id[int(p)]<=date.fromisoformat(questions.at[key,"asked_at"])
                   for key,row in pred.iterrows() for p in row.evidence.split())
        by_question={key:score.score_item(item,dict(answer=pred.at[key,"answer"],evidence=pred.at[key,"evidence"].split()))
                     for key,item in gold.items()}
        if baseline is None:
            baseline=by_question
        grades=list(by_question.values())
        summary["variants"][name]=dict(S=score.total(grades),correct=sum(row["a"]>0 for row in grades),
                                       paired_ci95=pairwise_ci(baseline,by_question,groups),
                                       sha256=sha256(path.read_bytes()).hexdigest())
        visible = all_sources if name == "trained-windowed" else primary_sources
        if name == "trained-numeric-consensus":
            visible = extra_sources
        breakdown[name] = evaluation_breakdown(score, gold, pred, by_question, visible)
    (OUT/"evaluation-breakdown.json").write_text(json.dumps(breakdown,indent=2)+"\n")
    (OUT/"metrics.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary,flush=True)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-supervision-variant", action="store_true")
    parser.add_argument("--fit-contexts", type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--fold-dir", type=Path)
    parser.add_argument("--context-budget",type=int,choices=(32,64),default=32)
    parser.add_argument("--official-test",action="store_true")
    parser.add_argument("--prediction-variant",choices=("direct","checked","proof-preferred","windowed","numeric-consensus"),default="proof-preferred")
    parser.add_argument("--windows",type=int,choices=(1,2),default=1)
    parser.add_argument("--extended-ops",action="store_true")
    parser.add_argument("--proof-targets",action="store_true")
    parser.add_argument("--operand-pointers",action="store_true")
    parser.add_argument("--narrow-numeric",action="store_true")
    parser.add_argument("--grouped-numeric",action="store_true")
    parser.add_argument("--synthetic-distractors",action="store_true")
    parser.add_argument("--calendar-role-examples",action="store_true")
    args = parser.parse_args()
    run(args.allow_supervision_variant,args.fit_contexts,args.preflight,args.fold_dir,args.context_budget,
        args.official_test,args.prediction_variant,args.windows,args.extended_ops,args.proof_targets,args.operand_pointers,
        args.narrow_numeric,args.grouped_numeric,args.synthetic_distractors,args.calendar_role_examples)
