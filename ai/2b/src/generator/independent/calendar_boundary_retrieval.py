from collections import Counter,defaultdict
from datetime import date
from functools import lru_cache
from itertools import zip_longest
from pathlib import Path
import re,sys,json
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from hashlib import sha256

inp=Path('/kaggle/input');out=Path('/kaggle/working/calendar-boundary-diverse');out.mkdir(exist_ok=True)
data=next(inp.rglob('qwen-nf4')).parent/'data'
root=next(inp.rglob('specialists-input.json')).parent/'reference/2b/overnight'
sys.path[:0]=[str(root),str(data)]
import score
from quantities import dates
from compact_pointer import events,operator
from focus_grounding import stems
interval=re.compile(r'прош|отдел|между|после|перед|до |спустя|раньше|позже|длил|от |с момента|занял')
announce=re.compile(r'анонс|сообщ|объяв|перв.{0,18}(?:новост|публик|упомин|извест)|стало известно|рассказ|впервые|написал')
start=re.compile(r'заработ|начал|начн|пустил|откр|старт|запуст|линии|регулярн')
final=re.compile(r'последн|финальн|заверш|оконча|закрыти|конц[ауе]')
def read(p):return pd.read_csv(p,dtype=str,keep_default_na=False).set_index('qid')
def elapsed(a,b,unit):
    if unit=='days':return (b-a).days
    m=(b.year-a.year)*12+b.month-a.month-int(b.day<a.day)
    return m if unit=='months' else m//12
def ok(x,y):return score.correct(score.norm(str(x),'number')[0],score.norm(str(y),'number')[0],'number')
def main():
    train,test=(read(data/f'{s}.csv') for s in ('train','test'))
    questions=pd.concat([train,test]).drop(columns=['answer','evidence','level'])
    raw=json.loads(next(p for p in inp.rglob('ranks.json') if p.parent.name=='contrastive-retrieval').read_bytes())
    bg=json.loads(next(p for p in inp.rglob('ranks.json') if p.parent.name=='trained-background-merge').read_bytes())
    posts=pd.read_parquet(data/'corpus.parquet',columns=['date','post_id','text']).set_index('post_id')
    datesof=posts.date.astype(str).to_dict()
    @lru_cache(maxsize=24000)
    def parse(pid):
        pub=date.fromisoformat(datesof[pid]);text=posts.at[pid,'text'].lower().replace('ё','е')
        mentions=[(pub,'pub',stems(text),False)]
        for line in re.split(r'(?<=[.!?])\s+|\n+',text):
            entries=[(d,pos,k) for d,pos,k in dates(line,pub) if k in (1,2,3) and abs((d-pub).days)<=850]
            for d,pos,k in entries:
                context=line[max(0,pos-90):pos+100]
                bound=bool(re.search(r'(?:\bдо|\bпо|вплоть до|закончится|завершится|—|–|-)\s*$',line[max(0,pos-35):pos]) or final.search(context))
                mentions.append((d,'end' if bound else 'date',stems(context),bool(start.search(context))))
        return mentions
    def shortlist(row,ids,typed=False,diverse=False):
        words=stems(row.question);left,right=read_boundaries(row.question) if typed else events(row.question.lower())
        report_head=re.compile(r"^\s*(?:(?:перв\w*|последн\w*)\s+)?(?:новост|сообщени|публикаци|объявлени|извести)\w*")
        planned_head=re.compile(r"^\s*(?:(?:первоначальн\w*|перв\w*)\s+)?(?:объявленн\w*\s+дат|планов\w*\s+дат|назначенн\w*\s+дат|срок)")
        left_report=bool(report_head.search(left))
        right_report=bool(report_head.search(right))
        left_plan=bool(planned_head.search(left))
        right_plan=bool(planned_head.search(right))
        l,r=stems(left),stems(right)
        cue=bool(announce.search(row.question.lower()));wantsend=bool(final.search(row.question.lower()))
        cut=date.fromisoformat(row.asked_at)
        first=[];last=[]
        for rank,p in enumerate(ids):
            records=parse(p); pub=records[0][0]
            assert pub<=cut
            local=records[0][2]
            leftscore=len(local&l)/max(1,len(l))+.30*len(local&words)/max(1,len(words))+.16/(1+rank*.1)
            if not (typed and left_plan):
                first.append((leftscore,pub,p,'pub'))
            if typed and not left_report:
                for d,kind,near,actual in records[1:]:
                    if d > cut:
                        continue
                    if not left_plan and d > pub:
                        continue
                    overlap=len(near&l)/max(1,len(l))
                    if overlap==0:
                        continue
                    strength=overlap+.20*len(local&words)/max(1,len(words))+.16/(1+rank*.1)
                    if actual and not left_plan:
                        strength+=.13
                    if left_plan and d>=pub:
                        strength+=.13
                    first.append((strength,d,p,kind))
            for d,kind,near,actual in records:
                if typed and ((right_report and kind!="pub") or (right_plan and kind=="pub")):
                    continue
                if d>cut and not((wantsend and kind=='end' or typed and right_plan) and (d-cut).days<=366):continue
                if typed and not right_plan and not right_report and kind!="pub" and d>pub and not wantsend:
                    continue
                match=len(near&r)/max(1,len(r))+.25*len(local&words)/max(1,len(words))+.15/(1+rank*.1)
                if kind=='pub' and not (typed and right_report):match-=.13
                if kind=='end' and wantsend:match+=.38
                if actual and not wantsend:match+=.25
                last.append((match,d,p,kind))
        first.sort(reverse=True);last.sort(reverse=True)
        if cue and first and (not typed or left_report):
            # earliest adequately matching publication, ordered independently of the endpoint
            near=[x for x in first if x[0]>=first[0][0]-.10]
            earliest=min(x[1] for x in near)
            first=sorted([(v+.20*(d==earliest),d,p,k) for v,d,p,k in first],reverse=True)
        seen = {}
        def endpoints(values, size):
            if not diverse:
                return values[:size]
            return [entry for entry in values if entry[3] == "pub"][:size] + [
                entry for entry in values if entry[3] != "pub"
            ][:size]

        for ls, a, p1, left_kind in endpoints(first, 12):
            for rs, b, p2, right_kind in endpoints(last, 24):
                if p1 == p2 or a >= b:
                    continue
                count = elapsed(a, b, operator(row.unit))
                weight = min(ls, rs) + .6 * (ls + rs)
                kind = (left_kind, right_kind) if diverse else ("", right_kind)
                key = (count, kind) if diverse else count
                option = (weight, count, p1, p2, kind)
                if key not in seen or weight > seen[key][0]:
                    seen[key] = option
        ranked = sorted(seen.values(), reverse=True)
        if not diverse:
            return [(w,n,a,b,kind[1]) for w,n,a,b,kind in ranked]
        selected = {}
        def take(items, size):
            count = 0
            for row in items:
                if row[1] in selected:
                    continue
                selected[row[1]] = row
                count += 1
                if count >= size:
                    break
        take(ranked, 3)
        take((row for row in ranked if row[-1] == ("pub","pub")), 3)
        take((row for row in ranked if row[-1][0] != "pub"), 4)
        take(ranked, max(0, 10-len(selected))) if len(selected)<10 else None
        return [(w,n,a,b,"/".join(kind)) for w,n,a,b,kind in selected.values()]

    # Match the retrieval budget and keep the interval extractor fixed.
    vectorizer = TfidfVectorizer(
        analyzer=lambda text: list(stems(text)), min_df=2, norm="l2", dtype=np.float32,
    )
    lexical = vectorizer.fit_transform(posts.text)
    post_ids = posts.index.to_numpy()
    stamps = np.array([datesof[pid] for pid in post_ids])
    frequencies = vectorizer.vocabulary_
    idf = vectorizer.idf_
    baseline = pd.concat([read(p) for p in (next(inp.rglob("pool-followup-oof.csv")),
                                           next(inp.rglob("pool-followup.csv")))])
    bank_files = {name: {} for name in ("control", "boundary", "bridge", "typed", "typed_bridge", "diverse")}
    patterns = re.compile(r"\s+до\s+(?=(?:дня|момента|известия|новости|сообщения|начала|даты)\b)"
                          r"|\s+и\s+(?=(?:сообщени|новост|объявлени)\w*)")

    def top(scores, valid, size):
        if len(valid) > size:
            valid = valid[np.argpartition(-scores[valid], size - 1)[:size]]
        return valid[np.lexsort((valid, -scores[valid]))]

    def read_boundaries(question):
        pieces = patterns.split(question.lower(), maxsplit=1)
        if len(pieces) == 1:
            return events(question.lower())
        left = re.split(r"\b(?:между|от|с момента|со дня)\b", pieces[0], maxsplit=1)[-1]
        return [left, pieces[1]]

    def sources_for(row, seed):
        left, right = read_boundaries(row.question)
        own = [" ".join(sorted(stems(s))) for s in (left, right, row.question)]
        query = vectorizer.transform(own)
        similarity = (lexical @ query.T).toarray()
        valid = np.flatnonzero(stamps <= row.asked_at)
        # Repeated rare stems near the current documents act as optional topic anchors.
        seen = Counter()
        for pid in seed[:10]:
            seen.update(set(parse(pid)[0][2]))
        original = stems(row.question)
        shared = sorted(
            (w for w, count in seen.items() if count >= 2 and w not in original and w in frequencies),
            key=lambda w: (-idf[frequencies[w]] * min(seen[w], 4), w),
        )[:8]
        aliases = (lexical @ vectorizer.transform([" ".join(shared)]).T).toarray().ravel()
        results = {}
        for label in ("boundary", "bridge"):
            sides = []
            for side in range(2):
                strength = .72 * similarity[:, side] + .28 * similarity[:, 2] - .12 * similarity[:, 1-side]
                if label == "bridge":
                    strength = strength + .24 * aliases
                best = top(strength, valid, 120)
                distinct = []
                by_day = Counter()
                for j in best:
                    if by_day[stamps[j]] >= 3:
                        continue
                    distinct.append(int(post_ids[j]))
                    by_day[stamps[j]] += 1
                    if len(distinct) == 16:
                        break
                sides.append(distinct)
            cross = [pid for pair in zip_longest(*sides) for pid in pair if pid is not None]
            results[label] = list(dict.fromkeys([*seed[:16], *cross, *seed]))[:48]
        return results

    gold = {g["id"]: g for g in score.load_gold([str(data/"train.csv")])}
    old = {key: score.score_item(item, dict(answer=baseline.at[key,"answer"],
                                            evidence=baseline.at[key,"evidence"].split()))
           for key, item in gold.items()}
    counters = {name: Counter() for name in bank_files}
    gains = {name: {} for name in bank_files}
    for key, row in questions.iterrows():
        if row.answer_format != "number" or not operator(row.unit) or not interval.search(row.question.lower()):
            continue
        interleaved = [pid for pair in zip_longest(raw[key]["adapted"][:48], bg[key]["background"][:48])
                       for pid in pair if pid is not None]
        seed = list(dict.fromkeys(interleaved))
        variants = {"control": seed[:48], **sources_for(row, seed)}
        variants.update(typed=variants["control"], typed_bridge=variants["bridge"], diverse=variants["control"])
        for name, ids in variants.items():
            chosen = shortlist(row, ids, typed=name.startswith("typed") or name=="diverse", diverse=name=="diverse")[:10]
            bank_files[name][key] = [[str(answer), [a,b], kind] for _,answer,a,b,kind in chosen]
            if key not in gold:
                continue
            item = gold[key]
            correct = [row for row in chosen if ok(row[1], item["answer"])]
            refs = set(item["_G"])
            counts = counters[name]
            counts["n"] += 1
            counts["retrieved_gold"] += len(set(ids) & refs)
            counts["answer_at_10"] += bool(correct)
            counts["paired_gold_at_10"] += any({a,b} <= refs for _,_,a,b,_ in correct)
            counts["top_1"] += bool(correct and chosen[0] == correct[0])
            rows = [score.score_item(item, dict(answer=ans, evidence=[a,b]))
                    for ans, (a,b), unused in bank_files[name][key]]
            gains[name][key] = max([old[key], *rows], key=lambda x:x["s"])
    report = {}
    for name in bank_files:
        artifact = json.dumps(bank_files[name], sort_keys=True).encode()
        (out/f"{name}-bank.json").write_bytes(artifact)
        report[name] = dict(counters[name], sha256=sha256(artifact).hexdigest(),
                            oracle=score.total(list((old | gains[name]).values())),
                            test=sum(key in test.index for key in bank_files[name]))
    (out/"report.json").write_text(json.dumps(report,indent=2))
    print(report, flush=True)

if __name__ == "__main__":
    main()
