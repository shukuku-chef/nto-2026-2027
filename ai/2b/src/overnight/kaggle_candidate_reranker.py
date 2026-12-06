"""Test a pretrained reranker on numerical alternatives paired with their sources."""
from collections import defaultdict
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import sys

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

inputs = Path('/kaggle/input')
out = Path('/kaggle/working')
root = next(inputs.rglob('specialists-input.json')).parent / 'reference/2b/overnight'
data = next(inputs.rglob('qwen-nf4')).parent / 'data'
sys.path[:0] = [str(root), str(data)]
import score
from focus_grounding import stems

MODEL = 'Qwen/Qwen3-Reranker-0.6B'
REVISION = 'e61197ed45024b0ed8a2d74b80b4d909f1255473'
SYSTEM = ('Judge whether the Document meets the requirements based on the Query and the Instruct '
          'provided. Note that the answer can only be "yes" or "no".')
INSTRUCTION = ('A question and its proposed numerical answer are supplied. Choose passages that '
               'support that exact answer as of the given date. Check what each number or date '
               'refers to and require both operands if a calculation is needed.')


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index('qid')


def excerpt(text, question):
    if len(text) <= 460:
        return text
    tokens = stems(question)
    sentences = re.split(r'(?<=[.!?])\s+|\n+', text)
    best = sorted(range(len(sentences)), key=lambda i: len(stems(sentences[i]) & tokens) / (1 + len(sentences[i]) / 300), reverse=True)[:2]
    return ' '.join(sentences[i][:220] for i in sorted(best))


def rank_prompts(prompts, max_length=320, batch_size=8):
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32).eval()
    yes, no = (tokenizer.convert_tokens_to_ids(token) for token in ('yes', 'no'))
    head = model.get_output_embeddings().weight[[yes, no]].detach()
    core = torch.ao.quantization.quantize_dynamic(model.model, {torch.nn.Linear}, dtype=torch.qint8)
    del model
    start = tokenizer.encode(f'<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n', add_special_tokens=False)
    end = tokenizer.encode('<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n', add_special_tokens=False)
    available = max_length - len(start) - len(end)
    tokens = tokenizer(prompts, add_special_tokens=False, verbose=False)['input_ids']
    truncated = sum(len(v) > available for v in tokens)
    encoded = [start + v[:available] + end for v in tokens]
    order = sorted(range(len(tokens)), key=lambda i: len(encoded[i]))
    values = np.empty(len(order), dtype=np.float32)
    with torch.inference_mode():
        for j in range(0, len(order), batch_size):
            ix = order[j:j + batch_size]
            batch = tokenizer.pad({'input_ids': [encoded[i] for i in ix]}, padding=True, return_tensors='pt')
            hidden = core(**batch, use_cache=False).last_hidden_state[:, -1]
            logits = torch.nn.functional.linear(hidden, head)
            values[ix] = (logits[:, 0] - logits[:, 1]).cpu().numpy()
            if j % (16 * batch_size) == 0:
                print('Scored', j, 'of', len(order), flush=True)
    return values, truncated


OPERATIONS = {
    8: 'полный интервал между датами',
    11: 'разность двух величин',
    12: 'сумма двух величин',
    13: 'отношение большей величины к меньшей',
    14: 'прирост в процентах между меньшей и большей величинами',
}
TRACE_INSTRUCTION = (
    'Verify the proposed numerical answer using only the documents. If a candidate calculation is shown, '
    'check that both operands refer to the events or quantities in the question before accepting it.'
)
ROLE_INSTRUCTION = (
    'Does the publication support the stated date for this precise event? Use the date of the post for the '
    'time of the report, and the date of the described occurrence for the time of the event. An announced plan '
    'does not establish that the event happened.'
)


def allowed_operations(row):
    from quantities import temporal_unit

    q = row.question.lower().replace('ё','е')
    if temporal_unit(row.unit) and re.search(r'прош|отдел|между|с момента|со дня|от .* до ',q):
        return {8}
    if re.search(r'во сколько раз|отношени',q):
        return {13}
    if re.search(r'%|процент',row.unit.lower()) and re.search(r'вырос|сниз|измен|на сколько',q):
        return {14}
    if re.search(r'на\s*сколько|разниц|прибавк|подорож|подешев',q):
        return {11}
    if re.search(r'сумм|слож|вместе',q):
        return {12}
    return set()


def witness(row, option, posts, allowed):
    from quantities import candidates, clean

    ids = list(dict.fromkeys([*option.get('pair',[]), *option['evidence']]))[:2]
    articles = [(posts.at[p,'text'],date.fromisoformat(str(posts.at[p,'date'])[:10])) for p in ids]
    assert all(str(d)<=row.asked_at for _,d in articles)
    if not ids:
        return [], None
    normalized, valid = score.norm(option['answer'],'number')
    trace = None
    if valid and isinstance(normalized,float) and np.isfinite(normalized) and allowed:
        key=clean(normalized)
        traces=candidates(row,articles,trace_keys={key},rich=True)
        trace=next((x for x in traces.get(key,[]) if x[0] in allowed and
                    x[1]<len(ids) and x[4]<len(ids) and (x[1],x[2])!=(x[4],x[5])),None)
    slices={}
    if trace:
        _,a,x,_,b,y,_=trace
        for p,start in ((a,x),(b,y)):
            slices.setdefault(p,[]).append(start)
    excerpts=[]
    for j,(text,published) in enumerate(articles):
        if j in slices:
            parts=list(dict.fromkeys(' '.join(text[max(0,p-53):p+62].split()) for p in slices[j]))
            fragment=' … '.join(parts)[:233]
        else:
            fragment=excerpt(text,row.question)[:233]
        excerpts.append(f'Источник {j+1}, {published}: {fragment}')
    return excerpts,trace


def run_with_traces():
    destination=out/'arithmetic-trace-reranker'
    destination.mkdir(exist_ok=True,parents=True)
    bank_file=next(inputs.rglob('program-bank-input.json')).with_name('numeric-choice-event-candidates.json')
    bank_raw=bank_file.read_bytes()
    assert sha256(bank_raw).hexdigest()=='6c0c98dddff74047882d1822f2ba691cb0b84752e4b3238f59f9fe66404be4ec'
    bank=json.loads(bank_raw)
    story=next(inputs.rglob('independent-story-ranks.json')).parent
    train,test=[read(data/f'{part}.csv') for part in ('train','test')]
    ref=pd.concat([read(story/f'pool-followup{s}.csv') for s in ('-oof','')])
    groups=read(data/'train_groups.csv').group
    posts=pd.read_parquet(data/'corpus.parquet',columns=['post_id','date','text']).set_index('post_id')
    prompts=[]
    packets={}
    chosen_groups=set()
    for scope,frame,limit in (('heavy',train,24),('medium',train,8),('test',test,8)):
        candidates=sorted(frame.index,key=lambda k:sha256(f'3613/{k}'.encode()).digest())
        n=0
        for qid in candidates:
            row=frame.loc[qid]
            group=groups[qid] if scope!='test' else qid
            if group in chosen_groups or row.answer_format!='number' or (scope!='test' and row.level!=scope):
                continue
            allowed=allowed_operations(row)
            if not allowed:
                continue
            incumbent=ref.loc[qid]
            alternatives=[o for o in bank.get(qid,[]) if o['answer'] not in score.SPECIAL]
            options=[dict(answer=incumbent.answer,evidence=list(map(int,incumbent.evidence.split())))]
            normalized={score.norm(incumbent.answer,'number')[0]}
            for o in alternatives:
                value,valid=score.norm(o['answer'],'number')
                if valid and value not in normalized:
                    options.append(o)
                    normalized.add(value)
                if len(options)>=4:
                    break
            evidence=[witness(row,o,posts,allowed) for o in options]
            if len(evidence)<2 or not any(trace for _,trace in evidence[1:]):
                continue
            positions=[]
            for option,(excerpts,trace) in zip(options,evidence,strict=True):
                query=f'{row.asked_at}. {row.question} Предложенный ответ: {option["answer"]} {row.unit}.'
                prefix=f'<Instruct>: {TRACE_INSTRUCTION}\n<Query>: {query}\n<Document>: '+ '\n'.join(excerpts)
                positions.append([len(prompts),len(prompts)+1] if trace else [len(prompts)]*2)
                prompts.append(prefix)
                if trace:
                    op,a,_,left,b,_,right=trace
                    prompts.append(prefix+f'\nВариант вычисления: {OPERATIONS[op]}. '
                                   f'Источник {a+1}: {left}, источник {b+1}: {right}.')
            packets[qid]=dict(scope=scope,options=options,positions=positions,traces=[x[1] for x in evidence])
            chosen_groups.add(group)
            n+=1
            if n==limit:
                break
    print('Prepared trace comparison',len(packets),len(prompts),flush=True)
    values,truncated=rank_prompts(prompts,max_length=450,batch_size=10)
    gold={g['id']:g for g in score.load_gold([str(data/'train.csv')])}
    by=defaultdict(list)
    for qid,packet in packets.items():
        logits=values[packet.pop('positions')]
        packet['logits']=logits.tolist()
        rank=logits-.40*np.log1p(np.arange(len(logits)))[:,None]
        selected=np.argmax(rank,axis=0)
        guarded=[int(j) if j and rank[j,i]-rank[0,i]>1.4 and rank[j,i]>.8 else 0
                 for i,j in enumerate(selected)]
        packet['selected']=selected.tolist()
        packet['guarded']=guarded
        if qid in gold:
            item=gold[qid]
            scores=[score.score_item(item,opt)['s'] for opt in packet['options']]
            data_row=[item['_w'],scores[0],*(scores[i] for i in selected),*(scores[i] for i in guarded),max(scores)]
            by['all'].append(data_row)
            by[packet['scope']].append(data_row)
    reports={}
    for scope,rows in by.items():
        matrix=np.array(rows)
        rs=matrix[np.random.default_rng(3589).integers(len(rows),size=(1200,len(rows)))]
        delta=100*np.sum(rs[:,:,0]*(rs[:,:,3]-rs[:,:,2]),axis=1)/np.sum(rs[:,:,0],axis=1)
        reports[scope]={
            'rows':len(rows),
            'S':dict(zip(('incumbent','raw','trace','guarded_raw','guarded_trace','oracle'),
                         (100*np.average(matrix[:,1:],axis=0,weights=matrix[:,0])).tolist())),
            'trace_minus_raw_ci':np.quantile(delta,[.025,.975]).tolist(),
        }
    content=json.dumps(packets,sort_keys=True).encode()
    (destination/'predictions.json').write_bytes(content)
    report=dict(scopes=reports,predictions_sha256=sha256(content).hexdigest(),
                truncated_prompts=truncated,n_prompts=len(prompts),n_test=sum(k in test.index for k in packets))
    (destination/'metrics.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)


def run_event_roles():
    from compact_pointer import events

    destination=out/'arithmetic-event-roles'
    destination.mkdir(exist_ok=True,parents=True)
    frozen=next(p for p in inputs.rglob('predictions.json') if p.parent.name=='arithmetic-trace-reranker')
    raw=frozen.read_bytes()
    digest=sha256(raw).hexdigest()
    assert digest==json.loads(frozen.with_name('metrics.json').read_text())['predictions_sha256']
    packets=json.loads(raw)
    questions=pd.concat([read(data/f'{part}.csv') for part in ('train','test')])
    groups=read(data/'train_groups.csv').group
    corpus=pd.read_parquet(data/'corpus.parquet',columns=['post_id','date','text']).set_index('post_id')
    prompts={}
    assigned={}
    for qid,packet in packets.items():
        q=questions.loc[qid]
        left,right=events(q.question)
        if left==right or not re.search(r'\b(?:от|с момента|со дня|с начала)\b.+\bдо\b',q.question,re.I):
            continue
        local={}
        for i,(option,trace) in enumerate(zip(packet['options'],packet['traces'],strict=True)):
            if not trace or trace[0]!=8:
                continue
            ids=list(dict.fromkeys([*option.get('pair',[]),*option['evidence']]))[:2]
            _,p,a,first,r,b,last=trace
            sources=sorted(((first,p,a),(last,r,b)))
            if sources[0][0]>=sources[1][0] or sources[1][0]>q.asked_at:
                continue
            slots=[]
            for role in (left,right):
                for day,idx,offset in sources:
                    doc=corpus.loc[ids[idx]]
                    assert str(doc.date)[:10]<=q.asked_at
                    passage=' '.join(doc.text[max(0,offset-100):offset+130].split())
                    text=(f'<Instruct>: {ROLE_INSTRUCTION}\n<Query>: {role}, дата {day}. '
                          f'Срез архива {q.asked_at}.\n<Document>: Публикация {doc.date}. {passage}')
                    slots.append(prompts.setdefault(text,len(prompts)))
            local[i]=slots
        if local:
            assigned[qid]=local
    assert prompts
    print('Prepared endpoint checks',len(assigned),len(prompts),flush=True)
    values,truncated=rank_prompts(list(prompts),max_length=380,batch_size=10)
    gold={g['id']:g for g in score.load_gold([str(data/'train.csv')])}
    report_rows={}
    observed=[]
    for qid,packet in packets.items():
        n=len(packet['options'])
        base=np.asarray(packet['logits'],dtype=float)[:,0]-.40*np.log1p(np.arange(n))
        revised=base.copy()
        checks={}
        for i,slots in assigned.get(qid,{}).items():
            good_left,bad_left,bad_right,good_right=values[slots]
            delta=float((good_left-bad_left+good_right-bad_right)/2)
            revised[i]+=.45*np.clip(delta,-4.,4.)
            checks[i]=delta
        choices=[int(base.argmax()),int(revised.argmax())]
        fixed=[j if j and v[j]-v[0]>1.4 and v[j]>.8 else 0 for j,v in zip(choices,(base,revised),strict=True)]
        report_rows[qid]=dict(scope=packet['scope'],choices=choices,guarded=fixed,role_margin=checks)
        if qid in gold:
            g=gold[qid]
            scores=[score.score_item(g,opt)['s'] for opt in packet['options']]
            observed.append((qid,[g['_w'],scores[0],*(scores[j] for j in choices),*(scores[j] for j in fixed)]))
    result={}
    for select in ('all','eligible','heavy'):
        selected=[(k,v) for k,v in observed if select=='all' or
                  (k in assigned if select=='eligible' else packets[k]['scope']=='heavy')]
        matrix=np.asarray([v for _,v in selected])
        clusters=defaultdict(lambda:np.zeros(2))
        for k,v in selected:
            clusters[groups[k]]+=v[0]*np.asarray([1.,v[3]-v[2]])
        blocks=np.array(list(clusters.values()))
        resampled=blocks[np.random.default_rng(3589).integers(len(blocks),size=(1200,len(blocks)))].sum(1)
        result[select]=dict(rows=len(selected),
            S=dict(zip(('incumbent','raw','roles','guarded_raw','guarded_roles'),
                       (100*np.maximum(0.,np.average(matrix[:,1:],axis=0,weights=matrix[:,0]))).tolist())),
            paired_ci=np.quantile(100*resampled[:,1]/resampled[:,0],[.025,.975]).tolist())
    payload=json.dumps(report_rows,sort_keys=True).encode()
    (destination/'predictions.json').write_bytes(payload)
    report=dict(scopes=result,truncated_prompts=truncated,n_prompts=len(prompts),
                n_test=sum(k not in gold for k in assigned),prior_sha256=digest,predictions_sha256=sha256(payload).hexdigest())
    (destination/'metrics.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)


def run():
    train = read(data / 'train.csv')
    reference = read(root / 'numeric-archive-oof.csv')
    choices = json.loads((root / 'checks/numeric-choice-event-candidates.json').read_text())
    corpus = pd.read_parquet(data / 'corpus.parquet', columns=['post_id', 'date', 'text']).set_index('post_id')
    rng = random.Random(1659)
    sampled = []
    for level, count in (('heavy', 72), ('medium', 28)):
        eligible = train.index[(train.level == level) & (train.answer_format == 'number')].tolist()
        rng.shuffle(eligible)
        sampled.extend(eligible[:count])
    packets = {}
    prompts = []
    for qid in sampled:
        row = train.loc[qid]
        old = reference.loc[qid]
        old_option = dict(answer=old.answer, evidence=list(map(int, old.evidence.split())), pair=[])
        alternatives = [c for c in choices.get(qid, []) if c['answer'] != old.answer and c['answer'] not in score.SPECIAL][:6]
        records = [old_option, *alternatives]
        ids_for_prompt = []
        for opt in records:
            evidence = list(dict.fromkeys([*opt['pair'], *opt['evidence']]))[:2]
            parts = []
            for p in evidence:
                article = corpus.loc[p]
                assert str(article.date) <= row.asked_at
                parts.append(f'Дата публикации {article.date}. {excerpt(article.text, row.question)}')
            query = f'{row.asked_at}. {row.question} Предложенный ответ: {opt["answer"]} {row.unit}.'
            if 'dates' in opt:
                query += ' Даты событий: ' + ', '.join(opt['dates']) + '.'
            document = '\n'.join(parts)
            ids_for_prompt.append(len(prompts))
            prompts.append(f'<Instruct>: {INSTRUCTION}\n<Query>: {query}\n<Document>: {document}')
        packets[qid] = (records, ids_for_prompt)
    print('Prepared', len(prompts), 'candidate and publication packets', flush=True)
    values,_ = rank_prompts(prompts)
    gold = {item['id']: item for item in score.load_gold([str(data / 'train.csv')])}
    groups = read(data / 'train_groups.csv').group
    rows = []
    stats = []
    for qid, (options, positions) in packets.items():
        rank = values[positions] - .40 * np.log1p(np.arange(len(options)))
        best = int(rank.argmax())
        chosen = best if best and rank[best] - rank[0] > 1.4 and rank[best] > .8 else 0
        item = gold[qid]
        pair_scores = [score.score_item(item, opt)['s'] for opt in options]
        target = score.norm(item['answer'], 'number')[0]
        correct = [i for i, opt in enumerate(options) if score.correct(score.norm(opt['answer'], 'number')[0], target, 'number')]
        ordered = np.argsort(-rank, kind='stable')
        first = next((k + 1 for k, i in enumerate(ordered) if i in correct), None)
        records = dict(qid=qid, options=options, logits=values[positions].tolist(), picked=best, guarded=chosen,
                       correct=correct, rank_of_correct=first)
        rows.append(records)
        stats.append([groups.at[qid], item['_w'], pair_scores[0], pair_scores[best], pair_scores[chosen],
                      bool(correct), 1 / first if first else 0, bool(chosen)])
    w = np.array([s[1] for s in stats])
    vals = np.array([s[2:] for s in stats], dtype=float)
    reasons = np.average(vals, weights=w, axis=0)
    story = {}
    for s in stats:
        buffer = story.setdefault(s[0], np.zeros(2))
        buffer += s[1] * np.array([1., s[4] - s[2]])
    blocks = np.array(list(story.values()))
    boot = np.random.default_rng(42).integers(len(blocks), size=(2000, len(blocks)))
    values_boot = blocks[boot].sum(1)
    band = 100 * np.quantile(values_boot[:, 1] / values_boot[:, 0], [.025, .975])
    metrics = dict(n=len(stats), stories=len(story), baseline=100 * reasons[0], direct=100 * reasons[1],
                   guarded=100 * reasons[2], candidate_coverage=reasons[3], reciprocal_rank=reasons[4],
                   guarded_rate=reasons[5], interval=band.tolist())
    print(metrics, flush=True)
    (out / 'candidate-reranker-items.json').write_text(json.dumps(rows, ensure_ascii=False))
    (out / 'candidate-reranker-metrics.json').write_text(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    run()
