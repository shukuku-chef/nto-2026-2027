"""Cross-fit evidence-only policies for queries that name two events."""

from hashlib import sha256
from itertools import permutations
import json
from math import log, sqrt
from pathlib import Path
import re
import sys
from collections import Counter

import numpy as np
import pandas as pd

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/evidence-facets-preserved")
SENTENCE = re.compile(r"(?<=[.!?…])\s+|\n+")
LEFT = re.compile(r"\b(?:между|с момента|со дня|от момента|от|с начала)\s+")
RIGHT = re.compile(
    r"\s+до\s+(?=(?:дня|момента|известия|новост\w*|сообщени\w*|публикаци\w*|"
    r"объявлени\w*|начала|даты|перв\w*\s+(?:новост\w*|сообщени\w*)))"
    r"|\s+и\s+(?=(?:новост\w*|сообщени\w*|публикаци\w*|объявлени\w*|"
    r"момент\w*|днем\b|тем,?\s+что))"
)
JOINT = re.compile(r"\s+(?:и при этом|а также|и одновременно)\s+")
WORD = re.compile(r"[а-яa-z0-9]{3,}")
STOP = set("каког какие какой когда дата числ месяц годом года уже прошло сколь "
           "между сообщ новос такое время после начал всего марта такое этого было дали нужно".split())
REPORT = re.compile(r"^\s*(?:перв\w*\s+)?(?:новост|сообщени|публикаци|извести)")
RESULT = re.compile(r"\b(?:состоя\w*|прошли|произош\w*|начал\w*|заверш\w*|вышл\w*|запусти\w*|открыл\w*)\b")


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index("qid", verify_integrity=True)


def normalize(text):
    return text.lower().replace("ё", "е")


def topic(text):
    return {word[:5] for word in WORD.findall(text)} - STOP


def facets(question, fmt, answer):
    text = normalize(question)
    left = LEFT.search(text)
    if left:
        right = RIGHT.search(text, left.end())
        if right:
            return text[left.end():right.start()], text[right.end():]
    if fmt == "yesno" and answer == "yes":
        parts = JOINT.split(text, maxsplit=1)
        if len(parts) == 2:
            return tuple(parts)
    return ()


def ranking(folder, checksum):
    file = next(p for p in INPUT.rglob("ranks.json") if p.parent.name == folder)
    data = file.read_bytes()
    assert sha256(data).hexdigest() == json.loads(file.with_name("metrics.json").read_bytes())[checksum]
    return json.loads(data)


def windows(article):
    sentences = [s for s in SENTENCE.split(article) if s.strip()]
    return [(line[:420], topic(line[:420])) for i in range(len(sentences))
            for line in (sentences[i], " ".join(sentences[i:i+2]))]


def proposal(clauses, refs, ordered, posts, balance):
    terms = [topic(c) for c in clauses]
    if any(len(side) < 2 for side in terms):
        return None
    content = {p: normalize(posts.at[p, "text"]) for p in ordered}
    counts = Counter(token for body in content.values() for token in topic(body))
    weights = [{token: 1 + log((len(content)+1)/(counts[token]+1)) for token in sorted(side)} for side in terms]
    strength = [{}, {}]
    context = {}
    for j, p in enumerate(ordered, 1):
        spans = windows(content[p])
        context[p] = topic(content[p][:650])
        for i, own in enumerate(weights):
            total = sum(own.values())
            joint = sum(own[w] for w in sorted(own.keys() & topic(content[p]))) / total
            candidates = []
            for line, tokens in spans:
                match = own.keys() & tokens
                if len(match) < 2:
                    continue
                independent = (match - weights[1-i].keys())
                component = sum(own[w] for w in sorted(match)) / total
                explicit = bool(RESULT.search(line)) and not REPORT.search(clauses[i])
                candidates.append(component + .05 * bool(independent) + .05 * explicit)
            if candidates:
                strength[i][p] = .76 * max(candidates) + .18 * joint + .06 / sqrt(j)
    first, second = [sorted(v, key=lambda p: (-v[p], p))[:7] for v in strength]
    if not first or not second:
        return None

    def aggregate(a, b):
        left, right = strength[0][a], strength[1][b]
        redundant = len(context[a] & context[b]) / max(1, len(context[a] | context[b]))
        crossed = max(0, strength[1].get(a, 0) - right) + max(0, strength[0].get(b, 0) - left)
        return .43 * (left + right) + .14 * min(left, right) - balance * (redundant + crossed)

    pairs = [(aggregate(a,b), a,b) for a,b in permutations(set(first + second), 2)
             if a in first and b in second]
    if not pairs:
        return None
    quality, a, b = max(pairs)
    old = max((aggregate(x,y) for x,y in permutations(refs, 2)
               if x in strength[0] and y in strength[1]), default=0.0)
    return quality - old, min(strength[0][a], strength[1][b]), [a,b]


def one_missing_witness(key, answer, prior, banks):
    """Propose a new witness only when the other endpoint is already cited."""
    if not re.fullmatch(r"[0-9]+(?:[.,][0-9]+)?", answer):
        return None
    target = float(answer.replace(",", "."))
    old = set(prior)
    voters = {}
    for family, bank in banks.items():
        for rank, (value, pair, _) in enumerate(bank.get(key, []), 1):
            sources = set(map(int, pair))
            overlap = sources & old
            novel = sources - old
            if len(overlap) != 1 or len(novel) != 1 or float(value) != target:
                continue
            pid = next(iter(novel))
            anchor = next(iter(overlap))
            record = voters.setdefault((anchor, pid), {})
            record[family] = max(record.get(family, 0), 1 / rank)
    if not voters:
        return None
    edge, memory = max(voters.items(), key=lambda item: (len(item[1]), sum(item[1].values()), -item[0][1]))
    anchor, pid = edge
    consensus = min(.60, .12 * len(memory) + .08 * sum(memory.values()))
    return consensus, 1 / (1 + prior.index(anchor)), pid


def paired(before, after, groups):
    entries = pd.DataFrame(
        [(groups.at[k], r["w"], r["w"] * (after[k]["s"] - r["s"])) for k,r in before.items()],
        columns=["g","w","delta"],
    ).groupby("g").sum().to_numpy()
    idx = np.random.default_rng(42).integers(len(entries), size=(4000, len(entries)))
    w, delta = entries[idx].sum(axis=1).T
    return np.quantile(100 * delta / w, [.025,.975]).tolist()


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    data = next(INPUT.rglob("qwen-nf4")).parent / "data"
    story = next(INPUT.rglob("independent-story-ranks.json")).parent
    sys.path[:0] = [str(data), str(next(INPUT.rglob("split_by_ids.py")).parent)]
    import score
    import submission
    from split_by_ids import reader_folds

    first = ranking("contrastive-retrieval", "sha256")
    second = ranking("local-window-retrieval", "ranks_sha256")
    train, test = [read(data / f"{part}.csv") for part in ("train","test")]
    groups = read(data / "train_groups.csv")["group"].loc[train.index]
    folds = reader_folds(train, groups, next(INPUT.rglob("four-ids-0.json")).parent)
    frozen = [story / f"pool-followup{suffix}.csv" for suffix in ("-oof","")]
    archive = pd.concat([read(p) for p in frozen])
    rows = pd.concat([train,test]).drop(columns=["answer","evidence","level"])
    posts = pd.read_parquet(data / "corpus.parquet", columns=["post_id","date","text"]).set_index("post_id")
    dates = posts.date.astype(str).str[:10]
    records = {}
    variants = {name: {} for name in ("plain", "complement", "keep_prefix", "one_missing")}
    banks = {name: json.loads(next(INPUT.rglob(f"{name}-bank.json")).read_bytes())
             for name in ("typed", "bridge", "diverse")}
    for row in rows.itertuples():
        k = row.Index
        clauses = facets(row.question, row.answer_format, archive.at[k,"answer"])
        prior = list(map(int, archive.at[k,"evidence"].split()))
        if not prior:
            continue
        records[k] = {}
        paired_offer = one_missing_witness(k, archive.at[k,"answer"], prior, banks)
        if paired_offer:
            gain, support, pid = paired_offer
            assert dates.at[pid] <= row.asked_at
            variants["one_missing"][k] = (gain, support, list(dict.fromkeys([*prior[:3], pid, *prior[3:]]))[:5])
            records[k]["one_missing"] = (gain, support, pid)
        if not clauses:
            if not records[k]:
                del records[k]
            continue
        candidates = [p for pair in zip(first[k]["adapted"][:24],second[k]["background"][:24])
                      for p in pair]
        ordered = list(dict.fromkeys([*prior, *map(int, candidates)]))[:32]
        assert all(dates.at[p] <= row.asked_at for p in ordered)
        for label, amount in (("plain",0.),("complement",.18)):
            offer = proposal(clauses, prior, ordered, posts, amount)
            if not offer:
                continue
            gain, support, pair_ids = offer
            new = list(dict.fromkeys([*pair_ids, *prior]))[:5]
            variants[label][k] = (gain, support, new)
            records[k][label] = (gain,support,pair_ids)
            if label == "complement":
                reused = list(dict.fromkeys([*prior[:3], *pair_ids, *prior[3:]]))[:5]
                variants["keep_prefix"][k] = (gain, support, reused)
    path = OUT / "candidates.json"
    path.write_text(json.dumps(records, sort_keys=True))
    truth = {item["id"]: item for item in score.load_gold([str(data/"train.csv")])}
    old = {k: score.score_item(item, dict(answer=archive.at[k,"answer"], evidence=archive.at[k,"evidence"].split()))
           for k,item in truth.items()}
    report = {"offers": {name: {part:sum(k in sub.index for k in options) for part,sub in (("train",train),("test",test))}
                         for name,options in variants.items()},
              "scope": {part:sum(k in sub.index for k in records) for part,sub in (("train",train),("test",test))},
              "baseline": score.total(list(old.values())), "candidates_sha256": sha256(path.read_bytes()).hexdigest(),
              "input_sha256": [sha256(p.read_bytes()).hexdigest() for p in frozen], "arms": {}}
    policies = [(margin, support) for margin in (.0,.06,.12,.20) for support in (.22,.32,.44)]

    for name, options in variants.items():
        frame = archive.copy()
        local = []
        updates = {k: score.score_item(truth[k], dict(answer=archive.at[k,"answer"], evidence=new))
                   for k,(_, _,new) in options.items() if k in truth}

        for fold, (fit, held) in enumerate([*folds, (np.arange(len(train)), None)]):
            fit_ids = train.index[fit]
            selected = train.index[held] if held is not None else test.index
            def gate(keys, rule):
                margin, coverage = rule
                return [k for k in keys if k in options and options[k][0] > margin and options[k][1] > coverage]
            def utility(rule):
                accepted = gate(fit_ids, rule)
                if len({groups.at[k] for k in accepted}) < 3:
                    return -1
                return sum(old[k]["w"] * (updates[k]["s"] - old[k]["s"]) for k in accepted)
            chosen = max(policies, key=utility)
            applied = gate(selected, chosen) if utility(chosen) > 0 else []
            for k in applied:
                frame.at[k,"evidence"] = " ".join(map(str, options[k][2]))
            local.append(dict(fold=fold, accepted=len(applied), policy=chosen if utility(chosen)>0 else None))
        after = {k: score.score_item(item, dict(answer=frame.at[k,"answer"], evidence=frame.at[k,"evidence"].split()))
                 for k,item in truth.items()}
        paired_ci = paired(old, after, groups)
        direct = old | updates
        stats = dict(score=score.total(list(after.values())), ungated=score.total(list(direct.values())),
                     paired_group_ci=paired_ci, policies=local, files={})
        for part, sub in (("train",train),("test",test)):
            pred = frame.loc[sub.index]
            path = OUT / f"{name}-{part}.csv"
            pred.to_csv(path)
            parsed = submission.read_csv(path, ["qid","answer","evidence"], exact=True)
            assert pred["answer"].equals(archive.loc[sub.index,"answer"])
            assert not submission.validate_rows(parsed, submission.read_csv(data/f"{part}.csv",["qid","answer_format"]),set(posts.index))
            assert all(dates.at[int(pid)] <= sub.at[k,"asked_at"] for k,refs in pred.evidence.items() for pid in refs.split())
            stats["files"][part] = dict(sha256=sha256(path.read_bytes()).hexdigest(),
                                        changed=int(pred.ne(archive.loc[sub.index]).any(axis=1).sum()))
        report["arms"][name] = stats
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    run()
