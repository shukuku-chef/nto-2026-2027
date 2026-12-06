"""Answer comparative choices by reading the two quantities independently."""

from argparse import ArgumentParser
from collections import defaultdict
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from extractive_operands import REVISION, context, read, score_pairs, unique


INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/choice-comparison-roles")
LABEL = re.compile(r"^\s*[abcdабвг]\s*[:.)]\s*", re.I)
SIDES = re.compile(r"^(.+?)(?:\s+[-—–]\s*|:\s*)(.+?)\s+или\s+(.+)$", re.I)
HIGH = re.compile(r"\b(?:больш\w*|выше|дороже|крупнее|дольше)\b")
LOW = re.compile(r"\b(?:меньш\w*|ниже|дешевле|короче)\b")
TIE = re.compile(r"одинаков|поровну|равн(?:о|ая|ые)")
EXCLUDE = re.compile(r"\b(?:нет|нигде|не\s+(?:был\w*|стало|проигра\w*))\b")
WORD = re.compile(r"[а-яa-z0-9]{3,}")
MATCH_SCORE = re.compile(r"(?<![\d:])([0-9])\s*[:–—]\s*([0-9])(?![\d:])")
SCORING_CONTEXT = re.compile(r"сч[её]т|проигра|обыгра|побед|поражен")
KINDS = {
    "рубли": (r"ценник|цен[ауе]\b|налог|дороже|дешев|стоимо", r"руб|₽|р\."),
    "люди": (r"ученик|участник|народу|людей|жител|посетител|эваку",
             r"челове|людей|ученик|участник|жител|посетител|эвакуир"),
    "адреса": (r"адрес|площадок", r"адрес|площад"),
    "разы": (r"число раз|раз по сравнени", r"раз(?:а|ов)?\b"),
    "игры": (r"больше игр|меньше игр", r"игр(?:ы|ах)?\b|матч"),
}
ALIASES = {"школ": ("школ", "учебн"), "больниц": ("клиник", "больниц"),
           "нынеш": ("нынеш", "текущ"), "прошл": ("прошл", "предыд"), "кубок": ("кубк", "кубок")}


def terms(text):
    head = text.lower().replace("ё", "е")
    return {next((key for key, prefixes in ALIASES.items() if w.startswith(prefixes)), w[:5])
            for w in WORD.findall(head)}


def comparison(question, options):
    head = question.lower().replace("ё", "е").split("?", 1)[0].strip()
    parsed = SIDES.fullmatch(head)
    if not parsed:
        return None
    premise, *sides = parsed.groups()
    high, low = HIGH.search(premise), LOW.search(premise)
    if bool(high) == bool(low):
        return None
    if re.search(r"разниц\w*\s+мяч|разниц\w*\s+шайб", premise):
        kind = "счёт"
    else:
        kind = next((name for name, (pattern, _) in KINDS.items() if re.search(pattern, premise)), None)
    if not kind:
        return None
    labels = "abcd"
    equal = [label for label, option in zip(labels, options) if TIE.search(option)]
    allowed = [(label, terms(option)) for label, option in zip(labels, options)
               if label not in equal and not EXCLUDE.search(option)]
    needles = [terms(side) for side in sides]
    paired = []
    for own, rival in (needles, needles[::-1]):
        matches = [(len(words & (own - rival)), label) for label, words in allowed]
        best = max((value for value, _ in matches), default=0)
        paired.append([label for value, label in matches if value == best and value > 0])
    if any(len(side) != 1 for side in paired) or paired[0] == paired[1] or len(equal) > 1:
        return None
    pivot = high or low
    clue = (premise[:pivot.start()] + premise[pivot.end():]).strip()
    prompts = [f"Какое значение указано? {clue}. {side}?" for side in sides]
    take = (paired[int(bool(low))][0], paired[int(bool(high))][0], equal[0] if equal else None)
    return kind, prompts, take, needles


def typed_spans(document, kind, quantity):
    body = document.index(". ") + 2
    if kind == "счёт":
        return [(str(abs(int(m[1]) - int(m[2]))), m.start(), m.end())
                for m in MATCH_SCORE.finditer(document, body)
                if SCORING_CONTEXT.search(document[max(body, m.start() - 55):m.end() + 30])]
    tag = KINDS[kind][1]
    return unique((format(value, ".9g"), lo, hi)
                  for value, lo, hi in quantity(document, "")
                  if lo >= body and 0 <= value < 1e10
                  and re.match(r"[\s,.:]*?(?:(?:тыс\w*|млн|миллион\w*)[\s.]*)?(?:" + tag + ")",
                               document[hi:hi + 35]))


def locate_mentions(scores, sections, questions, documents):
    located = {}
    for (qid, side, pid), ranked in scores.items():
        own, rival = questions[qid][side], questions[qid][1 - side]
        text = documents[qid, side, pid]
        rows = []
        for (value, lo, hi), confidence in ranked:
            for start, end, sentence in sections[qid, side, pid]:
                if start <= lo < hi <= end:
                    words = terms(text[max(start, lo - 65):min(end, hi + 65)])
                    affinity = len(words & (own - rival)) - len(words & (rival - own))
                    rows.append(((value, (sentence, lo - start, hi - start), affinity), confidence))
                    break
        located[qid, side, pid] = rows
    return located


def offers(key, rankings, found, labels, mention_offsets=False):
    sides = []
    for side, docs in enumerate(rankings):
        records = []
        for rank, p in enumerate(docs):
            for value, logit in found.get((key, side, p), []):
                number, position, affinity = value if mention_offsets else (value, None, 0)
                records.append((float(number), p, logit - .095 * rank, position, affinity))
        sides.append(sorted(records, key=lambda x: -x[2])[:10])
    best = {}
    for x, p, a, left, lmatch in sides[0]:
        for y, q, b, right, rmatch in sides[1]:
            if p == q:
                ambiguous = x == y
                if mention_offsets:
                    ambiguous = left == right or min(lmatch, rmatch) < 0 or lmatch + rmatch == 0
                if ambiguous:
                    continue
            label = labels[0 if x > y else 1 if x < y else 2]
            if label is None:
                continue
            strength = min(a, b) + .25 * max(a, b)
            if label not in best or strength > best[label]["support"]:
                best[label] = dict(answer=label, evidence=unique([p, q]), support=float(strength), values=[x, y])
    return sorted(best.values(), key=lambda x: -x["support"])


def run(mention_offsets=False):
    output = OUT.with_name("choice-comparison-mentions") if mention_offsets else OUT
    output.mkdir(exist_ok=True, parents=True)
    data = next(INPUT.rglob("qwen-nf4")).parent / "data"
    story = next(INPUT.rglob("independent-story-ranks.json")).parent
    sys.path[:0] = [str(data), str(next(INPUT.rglob("focus_grounding.py")).parent)]
    from focus_grounding import quantity_spans
    import score
    import submission

    rank_file = next(p for p in INPUT.rglob("ranks.json") if p.parent.name == "trained-background-merge")
    blob = rank_file.read_bytes()
    retrieval_hash = sha256(blob).hexdigest()
    assert retrieval_hash == json.loads(rank_file.with_name("metrics.json").read_bytes())["sha256"]["ranks"]
    ranks = json.loads(blob)
    train, test = [read(data / f"{part}.csv") for part in ("train", "test")]
    groups = read(data / "train_groups.csv").group.loc[train.index]
    rows = pd.concat([train, test]).drop(columns=["answer", "evidence", "level"])
    baseline = pd.concat([read(story / f"pool-followup{suffix}.csv") for suffix in ("-oof", "")])
    posts = pd.read_parquet(data / "corpus.parquet", columns=["post_id", "date", "text"]).set_index("post_id")
    days = {p: date.fromisoformat(str(d)[:10]) for p, d in posts.date.items()}
    tasks, packets = [], {}
    questions, documents, sections = {}, {}, {}
    for row in rows.itertuples():
        if row.answer_format != "choice":
            continue
        opts = [LABEL.sub("", opt).lower().replace("ё", "е") for opt in json.loads(row.options)]
        parsed = comparison(row.question, opts)
        if not parsed:
            continue
        kind, prompts, labels, needles = parsed
        qid = row.Index
        docs = ranks[qid]["background"][:12]
        assert all(days[p] <= date.fromisoformat(row.asked_at) for p in docs)
        packets[qid] = (docs, labels)
        questions[qid] = needles
        for side, question in enumerate(prompts):
            for p in docs:
                source = posts.at[p, "text"]
                if mention_offsets:
                    document, bounds = context(source, question, days[p], terms, positions=True)
                    documents[qid, side, p] = document
                    sections[qid, side, p] = bounds
                else:
                    document = context(source, question, days[p], terms)
                spans = typed_spans(document, kind, quantity_spans)
                if spans:
                    tasks.append(((qid, side, p), question, document, spans))
    print("NTO_CHOICE_COMPARISON_READY", len(packets), len(tasks), flush=True)
    found = score_pairs(tasks, span_limit=3, mention_offsets=mention_offsets) if tasks else {}
    if mention_offsets:
        found = locate_mentions(found, sections, questions, documents)
    candidates = {key: offers(key, (docs, docs), found, labels, mention_offsets)[:2]
                  for key, (docs, labels) in packets.items()}
    arms = {name: baseline.copy() for name in ("direct", "changed_only", "guarded")}
    for key, values in candidates.items():
        if not values:
            continue
        best = values[0]
        refs = unique([*best["evidence"], *map(int, baseline.at[key, "evidence"].split())])[:5]
        selected = best["answer"], " ".join(map(str, refs))
        arms["direct"].loc[key] = selected
        if selected[0] != baseline.at[key, "answer"]:
            arms["changed_only"].loc[key] = selected
        if len(values) == 2 and best["support"] >= -.75 and best["support"] - values[1]["support"] >= .65:
            arms["guarded"].loc[key] = selected

    gold = {item["id"]: item for item in score.load_gold([str(data / "train.csv")])}

    def measure(frame):
        return {key: score.score_item(item, dict(answer=frame.at[key, "answer"],
                                               evidence=frame.at[key, "evidence"].split()))
                for key, item in gold.items()}

    prior = measure(baseline)
    scope = train.index.intersection(packets)
    info = dict(baseline=score.total(prior.values()), train_scope=len(scope), test_scope=len(packets) - len(scope),
                with_pair=sum(bool(candidates[key]) for key in scope), retrieval_sha256=retrieval_hash,
                qa_revision=REVISION, mention_offsets=mention_offsets, seed=3754, arms={})
    for name, frame in arms.items():
        after = measure(frame)
        clusters = defaultdict(lambda: np.zeros(2))
        for key, row in prior.items():
            clusters[groups[key]] += row["w"] * np.array([after[key]["s"] - row["s"], 1.])
        a = np.array(list(clusters.values()))
        resampled = a[np.random.default_rng(3754).integers(len(a), size=(1200, len(a)))].sum(1)
        info["arms"][name] = dict(S=score.total(after.values()), files={},
                                 CI=np.quantile(100 * resampled[:, 0] / resampled[:, 1], [.025, .975]).tolist())
        for part, table in (("train", train), ("test", test)):
            path = output / f"{name}-{part}.csv"
            out = frame.loc[table.index]
            out.to_csv(path)
            assert not submission.validate_rows(submission.read_csv(path, ["qid", "answer", "evidence"], exact=True),
                submission.read_csv(data / f"{part}.csv", ["qid", "answer_format"]), set(posts.index))
            assert all(days[int(p)] <= date.fromisoformat(table.at[key, "asked_at"])
                       for key, refs in out.evidence.items() for p in refs.split())
            if part == "test":
                assert out.index.equals(read(data / "sample_submission.csv").index)
            info["arms"][name]["files"][part] = dict(sha256=sha256(path.read_bytes()).hexdigest(),
                changes=int(out.ne(baseline.loc[table.index]).any(axis=1).sum()))
    blob = json.dumps(candidates, sort_keys=True).encode()
    (output / "candidates.json").write_bytes(blob)
    info["candidates_sha256"] = sha256(blob).hexdigest()
    (output / "metrics.json").write_text(json.dumps(info, indent=2))
    print("NTO_CHOICE_COMPARISON_RESULT", info, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--mention-offsets", action="store_true")
    args = parser.parse_args([] if "ipykernel" in sys.modules else None)
    with threadpool_limits(4):
        run(args.mention_offsets)
