"""Reproduce supported arithmetic questions with counterfactual source numbers."""

from datetime import date
import io
import json
import operator
from pathlib import Path
import random
import re
import sys
from tempfile import TemporaryDirectory
import zipfile

import pandas as pd

from isolated_program_selection import AllAnswers, INPUT, read


OUT = INPUT.parent / "working" / "synthetic-operands"
OPERATORS = {11: ("difference", lambda x, y: abs(x - y)), 12: ("sum", operator.add)}
WORD_DIGITS = re.compile(r"\d{1,3}(?:[ \xa0]\d{3})+|\d+(?:[,.]\d+)?")
QUESTION_ARITHMETIC = re.compile(r"разниц|наскольк|на сколько|суммар|вместе|в сумме|обоих", re.I)
MENTION = re.compile(
    r"(?<![\d.,])(\d{1,3}(?:[ \xa0]\d{3})+|\d+(?:[,.]\d+)?)\s*"
    r"(руб\w*|₽|человек\w*|людей|жител\w*|детей|сем\w*|машиномест\w*|мест\w*|"
    r"км|мм|см|метр\w*|тонн\w*|гектар\w*|минут\w*|процент\w*|%)(?![а-яa-z0-9])", re.I,
)
ANCHOR_WORD = re.compile(r"[а-яё]{3,}", re.I)


def number(text):
    return float("".join(text.split()).replace(",", "."))


def render(value, example):
    if value == int(value):
        return str(int(value))
    return format(value, ".8g").replace(".", "," if "," in example else ".")


def clean_programs(row, sources, corpus, mentions, score):
    documents = [corpus[p] for p in sources]
    derivations = mentions(row, documents, trace_keys=AllAnswers(), rich=True)
    target, valid = score.norm(row.answer, "number")
    if not valid or not isinstance(target, float):
        return {}
    checked = {}
    for candidate, plans in derivations.items():
        value, valid = score.norm(candidate, "number")
        if not valid or not score.correct(value, target, "number"):
            continue
        for op, lead, start, first, back, end, second in plans:
            if op not in OPERATORS or lead == len(sources) or back == len(sources):
                continue
            operands = []
            for idx, pos, value_text in ((lead, start, first), (back, end, second)):
                text, _ = documents[idx]
                span = WORD_DIGITS.match(text, pos)
                expected = float(value_text)
                if span is None or span.start() > 0 and text[span.start() - 1] == "-":
                    break
                if number(span[0]) != expected or expected <= 0:
                    break
                if sum(number(hit[0]) == expected for hit in WORD_DIGITS.finditer(text)) != 1:
                    break
                operands.append((sources[idx], span.start(), span.end(), expected, span[0]))
            if len(operands) != 2 or operands[0][:3] == operands[1][:3]:
                continue
            if operands[0][0] == operands[1][0]:
                left, right = sorted(operands, key=lambda x: x[1])
                if left[2] > right[1]:
                    continue
            name, execute = OPERATORS[op]
            if not score.correct(execute(operands[0][3], operands[1][3]), target, "number"):
                continue
            canonical = (name, tuple(sorted(o[3] for o in operands)))
            checked.setdefault(canonical, operands)
    return checked


def change_program(row, choice, corpus, rng):
    (op, _), operands = choice
    _, execute = next(value for value in OPERATORS.values() if value[0] == op)
    original = [sample[3] for sample in operands]
    results = []
    for index in range(4):
        fresh = original.copy()
        side = index % 2
        delta = max(1, round(.07 * fresh[side])) * rng.choice((1, 2, 3))
        fresh[side] += delta
        answer = execute(*fresh)
        if answer == execute(*original):
            continue
        if op == "difference" and (original[0] - original[1]) * (fresh[0] - fresh[1]) <= 0:
            continue
        snippets = {}
        for j, (pid, start, end, _, literal) in enumerate(operands):
            if j != side:
                token = literal
            else:
                token = render(fresh[j], literal)
            snippets.setdefault(pid, []).append((start, end, token))
        texts = {}
        for pid, replacements in snippets.items():
            text = corpus[pid][0]
            for start, end, token in sorted(replacements, reverse=True):
                text = text[:start] + token + text[end:]
            texts[pid] = text
        results.append(dict(parent=row.Index, variant=index, question=row.question, unit=row.unit, op=op,
                            operands=fresh, answer=render(answer, ""), evidence=list(texts), passages=texts))
    return results


def extract_mentions(pid, text):
    source = text.lower()
    for hit in MENTION.finditer(source):
        value = number(hit[1])
        before = source[max(0, hit.start() - 70):hit.start()]
        before = re.split(r"\n|[.!?;:]", before)[-1]
        before = WORD_DIGITS.split(before)[-1]
        words = ANCHOR_WORD.findall(before)
        if len(words) < 2 or value <= 0:
            continue
        anchor = " ".join(words[-5:])
        unit = hit[2].lower()
        if unit.startswith(("человек","людей","жител","детей")):
            unit = "человек"
        elif unit.startswith(("руб","₽")):
            unit = "рублей"
        elif unit.startswith(("процент","%")):
            unit = "%"
        else:
            unit = unit[:4]
        yield unit, dict(pid=pid, value=value, start=hit.start(), end=hit.end(), anchor=anchor)


def constructed_questions(sources, corpus, group, rng):
    mentions = {}
    for pid in sources:
        for unit, item in extract_mentions(pid, corpus[pid][0]):
            mentions.setdefault(unit, []).append(item)
    available = []
    for unit, options in mentions.items():
        for i, left in enumerate(options):
            for right in options[i + 1:]:
                if left["value"] == right["value"] or left["anchor"] == right["anchor"]:
                    continue
                if left["pid"] == right["pid"] and left["end"] + 8 > right["start"]:
                    continue
                available.append((unit, left, right))
    if not available:
        return []
    unit, left, right = rng.choice(available)
    phrases = f"рядом с фразами «{left['anchor']}» и «{right['anchor']}»"
    formulae = (("difference", f"На сколько отличаются величины {phrases}?", abs(left["value"] - right["value"])),
                ("sum", f"Чему равна сумма величин {phrases}?", left["value"] + right["value"]))
    source_ids = list(dict.fromkeys((left["pid"], right["pid"])))
    return [dict(question=q, op=op, source_spans=[left,right], answer=render(a, ""), unit=unit,
                 evidence=source_ids, passages={pid:corpus[pid][0] for pid in source_ids}, story_group=group)
            for op, q, a in formulae]


def run(expand=False):
    output = OUT.with_name("synthetic-operand-pairs") if expand else OUT
    output.mkdir(exist_ok=True, parents=True)
    data = next(INPUT.rglob("qwen-nf4")).parent / "data"
    sys.path[:0] = [str(data), str(next(INPUT.rglob("quantities.py")).parent)]
    import score
    from quantities import candidates

    with zipfile.ZipFile(next(INPUT.rglob("isolated-readers.zip"))) as bundle:
        fit_bytes, held_bytes = [bundle.read("reference/2b/data/" + p) for p in ("train.csv","test.csv")]
    train, held = read(io.BytesIO(fit_bytes)), read(io.BytesIO(held_bytes))
    assert len(train) == 600 and len(held) == 200 and "answer" not in held.columns
    groups = read(data / "train_groups.csv")["group"]
    assert set(groups.loc[train.index]).isdisjoint(groups.loc[held.index])
    with TemporaryDirectory() as temp:
        path = Path(temp) / "train.csv"
        path.write_bytes(fit_bytes)
        gold = {item["id"]: item for item in score.load_gold([str(path)])}
    posts = pd.read_parquet(data / "corpus.parquet", columns=["post_id", "date", "text"])
    corpus = {int(p): (text, date.fromisoformat(str(d))) for p, d, text in posts.itertuples(index=False, name=None)}
    example_count = options_count = fitting = 0
    families = {}
    rng = random.Random(42)
    with (output / "train.jsonl").open("w") as file:
        for row in train.itertuples():
            if row.answer_format != "number" or not QUESTION_ARITHMETIC.search(row.question):
                continue
            if WORD_DIGITS.search(row.question):
                continue
            cutoff = date.fromisoformat(row.asked_at)
            sources = [p for p in gold[row.Index]["_G"] if corpus[p][1] <= cutoff]
            if not sources:
                continue
            options_count += 1
            choices = clean_programs(row, sources, corpus, candidates, score)
            if len(choices) != 1:
                continue
            fitting += 1
            for sample in change_program(row, next(iter(choices.items())), corpus, rng):
                family = sample["op"]
                families[family] = families.get(family, 0) + 1
                sample["story_group"] = groups[row.Index]
                file.write(json.dumps(sample, ensure_ascii=False) + "\n")
                example_count += 1
    metrics = dict(eligible_fit_questions=options_count, unique_programs=fitting,
                   generated_examples=example_count, families=families)
    if expand:
        sources = {}
        for key, item in gold.items():
            group = groups[key]
            for pid in item["_G"]:
                sources.setdefault(group, set()).add(pid)
        constructed = []
        with (output / "constructed.jsonl").open("w") as file:
            for group, ids in sources.items():
                for sample in constructed_questions(sorted(ids), corpus, group, rng):
                    file.write(json.dumps(sample, ensure_ascii=False) + "\n")
                    constructed.append(sample)
        metrics.update(constructed_examples=len(constructed),
                       constructed_sources=len({p for row in constructed for p in row["evidence"]}),
                       constructed_groups=len({row["story_group"] for row in constructed}),
                       cross_document_examples=sum(len(row["evidence"])==2 for row in constructed))
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics, flush=True)


if __name__ == "__main__":
    run(expand="--expand" in sys.argv)
