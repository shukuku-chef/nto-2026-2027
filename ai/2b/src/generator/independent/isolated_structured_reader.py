"""Read the expanded evidence pool with a local model and check numeric operations."""

from collections import Counter
from datetime import date
from hashlib import sha256
import io
from itertools import zip_longest
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd

from calendar_slots import INPUT, api, model_server


OUT = Path("/kaggle/working/isolated-structured-reader")
WORD = re.compile(r"[а-яa-z0-9]{3,}",re.I)
NUMBER = re.compile(r"(?<![\d.,])-?(?:\d{1,3}(?:[ \xa0]\d{3})+|\d+)(?:[,.]\d+)?")
SENTENCES = re.compile(r"(?<=[.!?…])\s+|\n+")
INTENT = (
    ("increase", r"на сколько процентов|на какой процент|процент(?:ный|ного)? рост"),
    ("ratio", r"во сколько раз|отношение .* к "),
    ("add", r"\bсуммарно\b|в общей сложности|вместе состав|чему равна сумма"),
    ("sub", r"на сколько .{0,85}(?:больше|меньше|дороже|дешевле|вырос|снизил|отлича)|"
            r"разница между|насколько .{0,85}(?:больше|меньше|отлича)"),
    ("interval", r"сколько .{0,35}(?:прошло|минуло|отделя)|через сколько .* после|"
                 r"сколько (?:полных )?(?:дней|недель|месяцев|лет) между"),
)
PROTOCOL = ('Верни ровно один JSON с ключами answer, citations, op, operands. '
            'citations это список номеров сообщений. op один из literal, add, sub, ratio, increase, days, weeks, months, years. '
            'operands это список двух чисел для расчета или пустой список для literal. Для интервала нужны две даты YYYY-MM-DD. '
            'Если ответа нет, напиши no_info и пустые списки. Используй даты и числа только из данных ниже.')
POINTER_PROTOCOL = ('Верни JSON с ключами answer, citations, op, operands. Ссылки citations указывают номера сообщений. '
    'Списки N и D под сообщением содержат числа и даты по порядку. Метка 3n2 означает второе число N сообщения 3. '
    'Метка 3d1 означает первую дату D сообщения 3. '
    'В operands укажи метки нужных величин, например ["2n1","5n1"]. '
    'Операции: literal (одна метка), add, sub, ratio, increase, days, weeks, months, years (две метки). '
    'Для no_info или promised оставь operands пустым. Все метки должны принадлежать указанным сообщениям.')
CONSTRAINED_POINTER_PROTOCOL = ('Используй публикации на дату вопроса. Верни JSON с op и operands. '
    'N содержит числа, D содержит даты в порядке списка. Например, 3n2 это второе число N сообщения 3. '
    'Операции: literal для одного числа, add, sub, ratio, increase для двух чисел, '
    'days, weeks, months, years для двух дат. Для no_info или skip оставь operands пустым. '
    'Для promised добавь cite с номером публикации о плане и оставь operands пустым.')
FORMATS = {"number":"число в указанных единицах", "date":"дата YYYY-MM-DD", "yesno":"yes или no",
           "choice":"буква a, b, c или d", "status":"done, promised, postponed или cancelled"}


def read(path):
    return pd.read_csv(path,dtype=str,keep_default_na=False).set_index("qid",verify_integrity=True)


def words(text):
    return {word[:5] for word in WORD.findall(text.lower().replace("ё","е"))}


def expected_operation(question):
    normalized=question.lower().replace("ё","е")
    return next((op for op,pattern in INTENT if re.search(pattern,normalized)),None)


def excerpts(question,text,fmt):
    q=words(question)
    lines=[x.strip() for x in SENTENCES.split(text[:5000]) if x.strip()]
    if not lines:
        return ""
    def relevance(line):
        support=.15 if fmt in ("number","date") and NUMBER.search(line) else 0
        terms=words(line)
        return len(q&terms)/max(1,len(q))+support
    tops=sorted(range(len(lines)),key=lambda i:(-relevance(lines[i]),i))[:2]
    return " ".join(lines[i][:225] for i in sorted(tops))[:380]


def compact_excerpt(question,text,fmt,width=100):
    snippet=excerpts(question,text,fmt)
    if len(snippet)<=width:
        return snippet
    subject=words(question)
    offsets=list(range(0,len(snippet)-width,width//3))+[len(snippet)-width]
    def quality(start):
        context=snippet[start:start+width]
        hit=bool(NUMBER.search(context))
        return len(subject & words(context))+.45*(hit and fmt in ("number","date"))
    start=max(offsets,key=quality)
    return snippet[start:start+width].strip()


def packed_excerpt(row,text,rank):
    width=160 if rank<8 else 105 if rank<32 else 72
    return compact_excerpt(row.question,text,row.answer_format,width)


def context_windows(ranking,budget,count):
    head=ranking[:budget]
    pages=[head]
    start=budget
    for _ in range(1,count):
        tail=ranking[start:start+budget-8]
        if not tail:
            break
        pages.append(head[:8]+tail)
        start+=len(tail)
    return pages


def topic_windows(pages, terms, day_index=None):
    tail = [pid for page in pages for pid in page[8:]]
    if len(pages)<2 or not tail:
        return pages
    counts = Counter(token for pid in tail for token in terms[pid])
    idf = {token:np.log((len(tail)+1)/(freq+1)) for token,freq in counts.items() if 1<freq<=len(tail)//2}
    columns = {token:i for i,token in enumerate(sorted(idf))}
    features = np.zeros((len(tail),len(columns)),dtype=np.float32)
    for row,pid in enumerate(tail):
        for token in terms[pid]:
            if token in columns:
                features[row,columns[token]] = idf[token]
    features /= np.maximum(1e-6,np.linalg.norm(features,axis=1,keepdims=True))
    similarity = features@features.T
    if day_index is not None:
        days = np.asarray([day_index[pid] for pid in tail])
        similarity += .10*np.exp(-np.abs(days[:,None]-days[None,:])/14)
    np.fill_diagonal(similarity,0)
    groups = np.repeat(np.arange(len(pages)),[max(0,len(page)-8) for page in pages])
    index = np.arange(len(tail))
    for _ in range(24):
        affinity = np.column_stack([similarity[:,groups==g].sum(axis=1) for g in range(len(pages))])
        gain = affinity[:,groups]-affinity[index,groups,None]
        swap = gain+gain.T-2*similarity
        swap[groups[:,None]==groups[None,:]] = -np.inf
        a,b = np.unravel_index(np.argmax(swap),swap.shape)
        if swap[a,b] <= 1e-5:
            break
        groups[a],groups[b] = groups[b],groups[a]
    return [page[:8]+[pid for i,pid in enumerate(tail) if groups[i]==g] for g,page in enumerate(pages)]


def window_answer(primary,second,fallback,tail,answer_format,score):
    if second is None:
        return fallback
    second_answer,second_refs,second_exact=second
    if primary is None:
        return second_answer,second_refs
    first_answer,first_refs,first_exact=primary
    a,valid_a=score.norm(first_answer,answer_format)
    b,valid_b=score.norm(second_answer,answer_format)
    agree=valid_a and valid_b and (math.isclose(a,b,rel_tol=.001) if isinstance(a,float) and isinstance(b,float) else a==b)
    if agree and second_exact and not first_exact:
        refs=list(dict.fromkeys([*second_refs.split(),*first_refs.split()]))
        return second_answer," ".join(refs[:5])
    if agree and set(first_refs.split())&set(second_refs.split()):
        refs=list(dict.fromkeys([*first_refs.split(),*second_refs.split()]))
        return first_answer," ".join(refs[:5])
    if second_exact and not first_exact and any(int(pid) in tail for pid in second_refs.split()):
        return second_answer,second_refs
    return first_answer,first_refs


def numeric_window_answer(proposals, fallback, score):
    groups = []
    for proposal in proposals:
        if not proposal or not proposal[2] or not proposal[1]:
            continue
        value, valid = score.norm(proposal[0], "number")
        if not valid or not isinstance(value, float):
            continue
        match = next((items for answer, items in groups if math.isclose(value, answer, rel_tol=.001)), None)
        if match is None:
            match = []
            groups.append((value, match))
        match.append((proposal[0], proposal[1].split()))
    supported = []
    for _, items in groups:
        pairs = [(left, right) for i, left in enumerate(items) for right in items[i+1:]
                 if left[1][0] not in right[1][:2] and right[1][0] not in left[1][:2]]
        if pairs:
            supported.append(pairs[0])
    if len(supported) != 1:
        return fallback
    left, right = supported[0]
    refs = dict.fromkeys([left[1][0], right[1][0], *left[1], *right[1]])
    return left[0], " ".join(list(refs)[:5])


def sources_for(key,original,broad,neighbors,reader_pool=None):
    if reader_pool is None:
        return list(dict.fromkeys([*original[:3],*broad["temporal"][key][:3],*neighbors[key][:2],
                                   *broad["temporal"][key][3:8]]))[:8]
    channels=[broad["temporal"][key],neighbors[key],broad["lexical"][key],
              reader_pool[key]["sources"],broad["e5"][key]]
    interleaved=[p for group in zip_longest(*channels) for p in group if p is not None]
    return list(dict.fromkeys([*original[:3],*interleaved]))[:64]


def pointer_sources(documents, dates, unit):
    pointers = {}
    include_dates = re.search(r"дн|день|сут|недел|месяц|лет|год", unit.lower())
    for i, (_, day, fragment) in enumerate(documents, 1):
        numbers = sorted(v for v in quantities(fragment) if math.isfinite(v))
        if len(numbers) > 8:
            numbers = numbers[:4] + numbers[-4:]
        for j, number in enumerate(numbers, 1):
            pointers[f"{i}n{j}"] = (i, number)
        if include_dates:
            days = dict.fromkeys([day, *(value for value, _, kind in dates(fragment.lower(), day) if kind <= 3)])
            for j, value in enumerate(list(days)[:3], 1):
                pointers[f"{i}d{j}"] = (i, value.isoformat())
    return pointers


def prompt_for(row, documents, demonstrations=(), pointers=None):
    text=f"Дата вопроса {row.asked_at}\nВопрос {row.question}\nФормат ответа {FORMATS[row.answer_format]}."
    if row.unit:
        text+=f" Единица {row.unit}."
    if row.answer_format=="choice":
        text+="\n"+ "\n".join(json.loads(row.options))
    sources=[f"[{i+1}] {day.isoformat()} {fragment}" for i,(_,day,fragment) in enumerate(documents)]
    if pointers is not None:
        numbers = [[] for _ in sources]
        dates = [[] for _ in sources]
        for position, value in pointers.values():
            if isinstance(value, float):
                numbers[position-1].append(f"{value:.12g}")
            else:
                dates[position-1].append(value)
        for i, (values, days) in enumerate(zip(numbers, dates)):
            if values:
                sources[i] += "\nN: " + "|".join(values)
            if days:
                sources[i] += "\nD: " + "|".join(days)
    intro="\n\n".join(demonstrations)
    if intro:
        intro+="\n\nНовый вопрос\n"
    protocol = POINTER_PROTOCOL if pointers is not None else PROTOCOL
    return ("<|im_start|>system\n"+protocol+"<|im_end|>\n<|im_start|>user\n"+
            intro+text+"\n"+"\n".join(sources)+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def extract(raw):
    object_match=re.search(r"\{.*?\}",raw,re.S)
    if not object_match:
        return {}
    try:
        answer=json.loads(object_match[0])
    except json.JSONDecodeError:
        return {}
    return answer if isinstance(answer,dict) else {}


def quantities(text):
    found=set()
    for hit in NUMBER.finditer(text):
        val=float("".join(hit[0].split()).replace(",","."))
        found.add(val)
        tail=text[hit.end():hit.end()+15].lower().lstrip()
        for prefix,mult in (("тыс",1000),("млн",1e6),("миллион",1e6),("млрд",1e9),("миллиард",1e9)):
            if tail.startswith(prefix):
                found.add(val*mult)
                break
    return found


def contains_quantity(value, quantities_found, score, exact=False):
    if exact:
        return any(math.isclose(value, observed, rel_tol=1e-12) for observed in quantities_found)
    return any(score.correct(value, observed, "number") for observed in quantities_found)


def interval_operation(unit):
    return next((mode for mode, pattern in (("days",r"дн|день|сут"),("weeks",r"недел"),
                 ("months",r"месяц"),("years",r"лет|год")) if re.search(pattern,unit.lower())),None)


def execute(op, operands, quantities_found, possible_days, score, unit, *, exact=False):
    if not isinstance(operands,list) or len(operands)!=2:
        return None
    if op in ("days","weeks","months","years"):
        if op!=interval_operation(unit):
            return None
        try:
            a,b=sorted(date.fromisoformat(str(x)) for x in operands)
        except ValueError:
            return None
        if a not in possible_days or b not in possible_days:
            return None
        months=(b.year-a.year)*12+b.month-a.month-(b.day<a.day)
        return {"days":(b-a).days,"weeks":(b-a).days//7,"months":months,"years":months//12}[op]
    try:
        a,b=(float(str(x).replace(",",".")) for x in operands)
    except ValueError:
        return None
    if not all(math.isfinite(x) and contains_quantity(x, quantities_found, score, exact) for x in (a,b)):
        return None
    if op=="add":
        return a+b
    if op=="sub":
        return abs(a-b)
    if op=="ratio" and b:
        return a/b
    if op=="increase" and b:
        return (a/b-1)*100
    return None


def decide(row,result,documents,score,dates, *, exact=False):
    evidence=result.get("citations",[])
    numbers=[i for i in evidence if type(i) is int and 1<=i<=len(documents)] if isinstance(evidence,list) else []
    cited=[documents[i-1] for i in dict.fromkeys(numbers)]
    if exact:
        cited=cited[:5]
    refs=[p for p,_,_ in cited[:5]]
    answer,valid=score.norm(result.get("answer","skip"),row.answer_format)
    if not valid or answer=="skip":
        return None,None
    if isinstance(answer,float) and not math.isfinite(answer):
        return None,None
    if answer=="no_info":
        return ("no_info",""),None
    if not refs:
        return None,None
    spoken=str(answer) if not isinstance(answer,float) else format(answer,".10g")
    response=(spoken," ".join(str(p) for p in refs))
    if row.answer_format not in ("number","date"):
        return response,None
    atoms={v for _,_,fragment in cited for v in quantities(fragment)}
    possible={value for _,day,text in cited for value,_,k in dates(text.lower(),day) if k<=3}
    if row.answer_format=="date":
        try:
            date.fromisoformat(spoken)
        except ValueError:
            return None,None
        return response,response if spoken in {d.isoformat() for d in possible} else None
    op=result.get("op")
    computed=execute(op,result.get("operands",[]),atoms,possible,score,row.unit,exact=exact)
    if computed is not None and math.isfinite(computed):
        return response,(format(computed,".10g"),response[1])
    grounded=isinstance(answer,float) and math.isfinite(answer) and contains_quantity(answer,atoms,score,exact)
    return response,response if grounded and op in (None,"literal") else None


def decide_with_pointers(row, result, documents, pointers, score):
    op = result.get("op")
    operands = result.get("operands")
    citations = result.get("citations")
    if not isinstance(operands, list) or not isinstance(citations, list):
        return None, None
    if any(type(i) is not int or not 1 <= i <= len(documents) for i in citations):
        return None, None
    positions = list(dict.fromkeys(citations))[:5]
    refs = " ".join(str(documents[i-1][0]) for i in positions)
    answer, valid = score.norm(result.get("answer", "skip"), "number")
    if valid and not operands and (answer == "no_info" and not refs or answer == "promised" and refs):
        return (answer, refs), None
    if not all(isinstance(name, str) and name in pointers for name in operands):
        return None, None
    if len(operands) != len(set(operands)) or any(pointers[name][0] not in positions for name in operands):
        return None, None
    values = [pointers[name][1] for name in operands]
    numbers = {v for v in values if isinstance(v, float)}
    days = {date.fromisoformat(v) for v in values if isinstance(v, str)}
    intent = expected_operation(row.question)
    if intent == "interval":
        if op not in ("days", "weeks", "months", "years"):
            return None, None
    elif intent is not None and op != intent:
        return None, None
    value = values[0] if op == "literal" and len(values) == 1 and numbers else execute(
        op, values, numbers, days, score, row.unit, exact=True)
    if value is None or not math.isfinite(value):
        return None, None
    supporting = dict.fromkeys([*(pointers[name][0] for name in operands), *positions])
    proof_refs = " ".join(str(documents[i-1][0]) for i in supporting)
    proof = (format(value, ".10g"), proof_refs)
    return proof, proof


def numeric_grammar(row, pointers, source_count):
    literal = json.dumps
    operations = []
    rules = []
    intent = expected_operation(row.question)
    numbers = [key for key, (_, value) in pointers.items() if isinstance(value, float)]
    days = [key for key, (_, value) in pointers.items() if isinstance(value, str)]

    def fields(op, operands):
        return literal(json.dumps(op))+" "+literal(',"operands":[')+" "+operands+" "+literal("]")

    def label_rules(kind, labels, node=1):
        if len(labels)==1:
            return literal(json.dumps(labels[0])),None
        mid = len(labels)//2
        first, first_pair = label_rules(kind,labels[:mid],node*2)
        second, second_pair = label_rules(kind,labels[mid:],node*2+1)
        single = f"{kind}-id-{node}"
        pair = f"{kind}-pair-{node}"
        rules.append(f"{single} ::= {first} | {second}")
        patterns = [f'{first} "," {second}',f'{second} "," {first}']
        patterns.extend(name for name in (first_pair,second_pair) if name)
        rules.append(pair+" ::= "+" | ".join(patterns))
        return single,pair

    if numbers and intent != "interval":
        number, number_pair = label_rules("number",numbers)
        if intent is None:
            operations.append(fields("literal",number))
        if number_pair:
            for op in ("add","sub","ratio","increase"):
                if intent in (None,op):
                    operations.append(fields(op,number_pair))
    elapsed = interval_operation(row.unit)
    if elapsed and len(days)>1 and intent in (None,"interval"):
        _, date_pair = label_rules("date",days)
        operations.append(fields(elapsed,date_pair))
    for op in ("no_info","skip"):
        operations.append(fields(op,""))
    if source_count:
        rules.append("source-id ::= "+" | ".join(literal(str(i)) for i in range(1,source_count+1)))
        operations.append(literal('"promised","operands":[],"cite":')+" source-id")
    root = "root ::= "+literal('{"op":')+" operation "+literal("}")+" [ \\n\\t]*"
    return "\n".join([root,"operation ::= "+" | ".join(operations),*rules])


def constrained_pointer_answer(row, raw, docs, pointers, score):
    result = extract(raw)
    op = result.get("op")
    labels = result.get("operands")
    if not isinstance(labels,list) or not all(isinstance(label,str) and label in pointers for label in labels):
        return None,None
    if op in ("no_info","skip"):
        return ((op,""),None) if not labels else (None,None)
    if op=="promised":
        position = result.get("cite")
        if not labels and type(position) is int and 1<=position<=len(docs):
            return ("promised",str(docs[position-1][0])),None
        return None,None
    trial = dict(op=op,operands=labels,citations=[pointers[label][0] for label in labels])
    return decide_with_pointers(row,trial,docs,pointers,score)


def label_grammar(row, source_count):
    tail = ',"op":"literal","operands":[]}'
    empty = [json.dumps(dict(answer=answer,citations=[],op="literal",operands=[]),separators=(",",":"))
             for answer in ("no_info","skip")]
    roots = [json.dumps(value) for value in empty]
    rules = []
    if source_count:
        labels = {"yesno":"yes no promised".split(),"status":"done promised postponed cancelled".split()}
        if row.answer_format=="choice":
            answers = [*"abcd"[:len(json.loads(row.options))],"promised"]
        else:
            answers = labels[row.answer_format]
        rules.append("label ::= "+" | ".join(json.dumps(json.dumps(answer)) for answer in answers))
        rules.append("source-id ::= "+" | ".join(json.dumps(str(i)) for i in range(1,source_count+1)))
        fields = (json.dumps('{"answer":')+" label "+json.dumps(',"citations":[')+
                  ' source-id ("," source-id){0,4} '+json.dumps("]"+tail))
        roots.append(fields)
    return "\n".join(["root ::= ("+" | ".join(roots)+") [ \\n\\t]*",*rules])


def infer(row,documents,demonstrations=()):
    remaining=documents
    for attempt in range(2):
        try:
            reply=api("/completion",dict(prompt=prompt_for(row,remaining,demonstrations),n_predict=144,temperature=.05,
                                         seed=42,cache_prompt=True,stop=["<|im_end|>"]))
            return reply.get("content",""),remaining,""
        except (OSError,ValueError) as error:
            if attempt==1:
                return "",remaining,type(error).__name__
            if len(remaining)>16:
                remaining=remaining[:16]
    raise AssertionError("unreachable inference state")


def run(long_context=False,cuda=False,packed=False,few_shot=False,teacher=False):
    output=OUT.with_name("isolated-long-context") if long_context else OUT
    if packed:
        output=OUT.with_name("isolated-packed-reader")
    if few_shot:
        output=OUT.with_name("isolated-demonstrated-reader")
    if cuda:
        output=output.with_name(output.name+"-cuda")
    if teacher:
        output=output.with_name(output.name+"-teacher")
    output.mkdir(exist_ok=True,parents=True)
    data=next(INPUT.rglob("qwen-nf4")).parent/"data"
    sys.path[:0]=[str(data),str(next(INPUT.rglob("quantities.py")).parent)]
    import score
    import submission
    from quantities import dates

    broad_path=next(INPUT.rglob("rankings.json"))
    broad=json.loads(broad_path.read_text())
    near=json.loads(next(INPUT.rglob("neighbors.json")).read_text())
    reader_pool=json.loads(next(INPUT.rglob("pools.json")).read_text()) if long_context else None
    packing=json.loads(next(INPUT.rglob("context-ranks.json")).read_text())["interaction"] if packed else None
    with zipfile.ZipFile(next(INPUT.rglob("isolated-readers.zip"))) as bundle:
        held_bytes=bundle.read("reference/2b/data/test.csv")
        questions=read(io.BytesIO(held_bytes))
        fit=read(io.BytesIO(bundle.read("reference/2b/data/train.csv"))) if few_shot else None
    assert len(questions)==200 and "answer" not in questions.columns
    assert set(broad["temporal"])==set(near["several-anchors"])==set(questions.index)
    (output/"held-questions.csv").write_bytes(held_bytes)
    shadow=read(next(INPUT.rglob("shadow-trained.csv"))).loc[questions.index]
    corpus=pd.read_parquet(data/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    times={p:date.fromisoformat(str(d)) for p,d in corpus.date.items()}
    bodies=corpus.text.to_dict()
    tasks={}
    for row in questions.itertuples():
        key=row.Index
        original=[int(p) for p in shadow.at[key,"evidence"].split()]
        ordered=packing[key][:32] if packed else sources_for(key,original,broad,near["several-anchors"],reader_pool)
        assert all(times[p]<=date.fromisoformat(row.asked_at) for p in ordered)
        documents=[]
        for rank,p in enumerate(ordered):
            if packed:
                body=packed_excerpt(row,bodies[p],rank)
            elif long_context:
                body=compact_excerpt(row.question,bodies[p],row.answer_format)
            else:
                body=excerpts(row.question,bodies[p],row.answer_format)
            documents.append((p,times[p],body))
        tasks[key]=(row,documents)
    examples={}
    if few_shot:
        from isolated_reader_demonstrations import pick_demonstrations

        examples=pick_demonstrations(INPUT,data,fit,questions,bodies,times,score,dates,excerpts,quantities,execute)
    proc=model_server(context=8192 if long_context or packed else 3072,cuda=cuda,teacher=teacher)
    direct,checked=shadow.copy(),shadow.copy()
    errors=0
    try:
        with (output/"generations.jsonl").open("w") as log:
            for i,(key,(row,docs)) in enumerate(tasks.items()):
                raw,used,error=infer(row,docs,examples.get(key,()))
                errors+=bool(error)
                direct_answer,checked_answer=decide(row,extract(raw),used,score,dates)
                if direct_answer:
                    direct.loc[key]=direct_answer
                if checked_answer:
                    checked.loc[key]=checked_answer
                log.write(json.dumps(dict(qid=key,response=raw,candidates=[p for p,_,_ in used],error=error),
                                     ensure_ascii=False)+"\n")
                log.flush()
                if (i+1)%10==0:
                    print("Read questions",i+1,"of",len(tasks),flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    gold={r["id"]:r for r in score.load_gold([str(data/"train.csv")]) if r["id"] in questions.index}
    results={"inference_errors":errors}
    for name,pred in (("shadow",shadow),("direct",direct),("checked",checked)):
        path=output/f"{name}.csv"
        pred.to_csv(path)
        assert not submission.validate_rows(submission.read_csv(path,["qid","answer","evidence"],exact=True),
            submission.read_csv(output/"held-questions.csv",["qid","answer_format"]),set(bodies))
        grade=[score.score_item(item,dict(answer=pred.at[key,"answer"],evidence=pred.at[key,"evidence"].split()))
               for key,item in gold.items()]
        results[name]=dict(S=score.total(grade),correct=sum(x["a"]>0 for x in grade),
                           changes=int((pred!=shadow).any(axis=1).sum()),sha256=sha256(path.read_bytes()).hexdigest())
    (output/"metrics.json").write_text(json.dumps(results,indent=2)+"\n")
    print(results,flush=True)


if __name__=="__main__":
    run(long_context="--long-context" in sys.argv,cuda="--cuda" in sys.argv,packed="--packed" in sys.argv,
        few_shot="--few-shot" in sys.argv,teacher="--teacher" in sys.argv)
