"""Compare typed quantity proofs on the same sources of the reserved stories."""

from collections import defaultdict
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import zipfile

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/isolated-typed-quantities")
TOKEN = re.compile(r"[а-яa-z0-9]{3,}")
STOP = set("скольк после через первы всего когда между того этом котор каког како после ранее срок новос день дней время месяц сообщ этого чисел каких челов".split())
QUANTITY = re.compile(
    r"(?<![\d.,])(\d{1,3}(?:[ \xa0]\d{3})+|\d+(?:[,.]\d+)?)"
    r"\s*(?:(тыс(?:\.|яч\w*)|млн|миллион\w*|млрд|миллиард\w*)\s*)?"
    r"(руб\w*|₽|человек\w*|людей|сем\w*|площад\w*|адрес\w*|"
    r"мест\w*|машиномест\w*|км|мм|см|метр\w*|м²|га|гектар\w*|минут\w*|"
    r"тонн\w*|медал\w*|пар\w*|машин\w*|процент\w*|%)(?![а-яa-z0-9])",
)
WEIGHT = {"тыс": 1000, "млн": 1e6, "мил": 1e6, "млр": 1e9}
ROLE_WORDS = re.compile(r"собрали|участвовал|составил|насчит|потрат|обойд|стоит|вместим|рассчитан|достиг")
TOTAL = re.compile(r"в общей сложности|всего за|совокупн")
PART = re.compile(r"из них|в том числе|включая|часть")


def read(value):
    return pd.read_csv(value, dtype=str, keep_default_na=False).set_index("qid", verify_integrity=True)


def normalize(text):
    return text.lower().replace("ё", "е")


def tokens(text):
    return {word[:5] for word in TOKEN.findall(normalize(text))} - STOP


def unit_kind(text):
    text = normalize(text).strip()
    patterns = (
        ("money", r"руб|₽"), ("length_milli", r"^мм"), ("length_centi", r"^см"),
        ("length_kilo", r"^км"), ("area", r"м²|кв\.?\s*м|гектар|^га"),
        ("length", r"метр|^м$"), ("time", r"минут"), ("people", r"человек|людей|зрител|пассажир"),
        ("families", r"^сем"), ("spots", r"площадок|площадк|адрес"), ("seats", r"машиномест|^мест"),
        ("weight", r"тонн"), ("medals", r"медал"), ("pairs", r"^пар"), ("cars", r"^машин"),
        ("percent", r"процент|%"),
    )
    return next((kind for kind, pattern in patterns if re.search(pattern, text)), None)


def scale(text):
    text = text.strip().lower()
    if text.startswith("миллиард"):
        return 1e9
    return WEIGHT.get(text[:3], 1)


def task(row):
    text = normalize(row.question)
    if row.answer_format != "number":
        return None
    if re.search(r"во\s+сколько\s+раз", text):
        return "ratio"
    if re.search(r"(?:насколько|на сколько|разниц\w*).*(?:больше|меньше|дороже|дешевле|вырос|снизил|увелич|сократ)|прибавк", text):
        return "difference"
    if re.search(r"вместе|суммарно|сумма|в обоих|в двух", text):
        return "sum"
    if unit_kind(row.unit) and not re.search(r"между|прошло|по сравнению|раньше|позже|в среднем", text):
        return "literal"
    return None


def scopes(text):
    text = normalize(text)
    parts = re.split(r"\s+чем\s+|\s+по сравнению с\s+|\s+относительно\s+|\s+против\s+", text, maxsplit=1)
    return [tokens(part) for part in parts] if len(parts) == 2 else [tokens(text), set()]


def candidate_programs(row, mode, evidence, corpus):
    desired = unit_kind(row.unit)
    desired_scale = scale(row.unit)
    requirement = tokens(row.question)
    left, right = scopes(row.question)
    numeric = []
    for rank, pid in enumerate(evidence):
        text = normalize(corpus[pid][:1800])
        for match in QUANTITY.finditer(text):
            number, unit = match[1], match[3]
            consumed = unit_kind(unit)
            if not consumed or (desired and consumed != desired and mode != "ratio"):
                continue
            value = float(re.sub(r"\s", "", number).replace(",", ".")) * scale(match[2] or "") / desired_scale
            near = text[max(0, match.start() - 85):match.end() + 85]
            local = tokens(near)
            overlap = len(requirement & local)
            if overlap == 0 or value < 0:
                continue
            seed = overlap + .8 * bool(ROLE_WORDS.search(near)) + 1 / (1 + rank) - .5 * bool(PART.search(near[:85]))
            extra = (len(left & local), len(right & local), bool(TOTAL.search(near)), bool(PART.search(near[:85])),
                     bool(ROLE_WORDS.search(near)), int(rank), match.start())
            numeric.append((seed, value, pid, consumed, extra))
    numeric.sort(key=lambda hit: (-hit[0], hit[2], hit[1]))
    numeric = numeric[:25]
    distinct = {}
    def add(amount, a, b=None):
        if not math.isfinite(amount) or amount < 0:
            return
        pids = [a[2]] if b is None or b[2] == a[2] else [a[2], b[2]]
        a_role = a[4]
        b_role = b[4] if b else a_role
        common = [a[0], b[0] if b else 0, len(pids), math.log1p(amount), len(numeric),
                  mode == "literal", mode == "ratio", mode == "sum", desired is not None, a_role[-2], b_role[-2]]
        extras = [a_role[0], b_role[1], a_role[0] + b_role[1] - a_role[1] - b_role[0],
                  a_role[2], b_role[2], a_role[3], b_role[3], a_role[4], b_role[4],
                  math.log1p(abs(a_role[-1] - b_role[-1])) if len(pids) == 1 else 0.0]
        key = (format(amount, ".10g"), tuple(pids))
        pair = (key[0], pids, common, extras)
        if key not in distinct or common[:2] > distinct[key][2][:2]:
            distinct[key] = pair

    for i, a in enumerate(numeric):
        if mode == "literal":
            add(a[1], a)
            continue
        for b in numeric[i + 1:]:
            if a[3] != b[3] or (a[1] == b[1] and a[2] == b[2]):
                continue
            if mode == "ratio" and min(a[1], b[1]) > 0:
                add(max(a[1], b[1]) / min(a[1], b[1]), a, b)
            elif mode == "difference":
                add(abs(a[1] - b[1]), a, b)
            elif mode == "sum":
                add(a[1] + b[1], a, b)
    return list(distinct.values())


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    data = next(INPUT.rglob("qwen-nf4")).parent / "data"
    archive = next(INPUT.rglob("isolated-readers.zip"))
    shadow_file = next(INPUT.rglob("shadow-trained.csv"))
    sys.path.insert(0, str(data))
    import score
    import submission

    with zipfile.ZipFile(archive) as z:
        train_bytes, held_bytes = [z.read(f"reference/2b/data/{part}.csv") for part in ("train", "test")]
        train_evidence = read(io.BytesIO(z.read("reference/2b/overnight/grounded-support-oof.csv")))
    train, held = [read(io.BytesIO(raw)) for raw in (train_bytes, held_bytes)]
    groups = read(data / "train_groups.csv")["group"]
    assert len(train) == 600 and len(held) == 200 and "answer" not in held.columns
    assert set(train.index).isdisjoint(held.index) and set(groups.loc[train.index]).isdisjoint(groups.loc[held.index])
    assert set(train.index) == set(train_evidence.index)
    (OUT / "held-questions.csv").write_bytes(held_bytes)
    shadow = read(shadow_file).loc[held.index]
    with TemporaryDirectory() as working:
        fit_file = Path(working) / "train.csv"
        fit_file.write_bytes(train_bytes)
        fit_gold = {item["id"]: item for item in score.load_gold([str(fit_file)])}
    corpus = pd.read_parquet(data / "corpus.parquet", columns=["post_id", "date", "text"]).set_index("post_id")
    days = corpus.date.astype(str).to_dict()
    posts = corpus.text.to_dict()
    banks = {}
    for frame, predictions in ((train, train_evidence), (held, shadow)):
        for qid, row in frame.iterrows():
            if not (mode := task(row)):
                continue
            evidence = [int(pid) for pid in predictions.at[qid, "evidence"].split() if days[int(pid)] <= row.asked_at]
            if candidates := candidate_programs(row, mode, evidence, posts):
                banks[qid] = candidates

    output = {}
    for extra in (False, True):
        def features(qid):
            return [x + (additional if extra else []) for _, _, x, additional in banks[qid]]
        X, y, w = [], [], []
        for qid in sorted(set(train.index) & banks.keys()):
            X.extend(features(qid))
            y.extend(score.score_item(fit_gold[qid], dict(answer=value, evidence=refs))["s"]
                     for value, refs, _, _ in banks[qid])
            w.extend([fit_gold[qid]["_w"] / len(banks[qid])] * len(banks[qid]))
        model = HistGradientBoostingRegressor(max_iter=100, learning_rate=.055, max_leaf_nodes=9,
                                              min_samples_leaf=55, l2_regularization=1.5, random_state=42)
        direct, guarded = shadow.copy(), shadow.copy()
        with threadpool_limits(limits=2):
            model.fit(X, y, sample_weight=np.asarray(w) / np.mean(w))
            for qid in sorted(set(held.index) & banks.keys()):
                quality = model.predict(features(qid))
                i = int(np.argmax(quality))
                value, refs, _, _ = banks[qid][i]
                result = [value, " ".join(map(str, refs))]
                direct.loc[qid] = result
                if quality[i] >= .72:
                    guarded.loc[qid] = result
        prefix = "roles" if extra else "control"
        output[f"{prefix}-direct"] = direct
        output[f"{prefix}-guarded"] = guarded
    labels = {item["id"]: item for item in score.load_gold([str(data / "train.csv")]) if item["id"] in held.index}
    def score_all(table):
        return {key: score.score_item(item, dict(answer=table.at[key, "answer"], evidence=table.at[key, "evidence"].split()))
                for key, item in labels.items()}
    baseline = score_all(shadow)
    reachable = sum(any(score.score_item(labels[key], dict(answer=value, evidence=refs))["a"] > 0
                        for value, refs, _, _ in banks[key]) for key in set(held.index) & banks.keys())
    metrics = dict(baseline=score.total(list(baseline.values())),
                   candidates={"train": int(train.index.isin(banks).sum()), "held": int(held.index.isin(banks).sum()),
                               "held_contains_correct_answer": reachable}, arms={})
    for name, result in output.items():
        path = OUT / f"{name}.csv"
        result.to_csv(path)
        assert not submission.validate_rows(submission.read_csv(path, ["qid", "answer", "evidence"], exact=True),
            submission.read_csv(OUT / "held-questions.csv", ["qid", "answer_format"]), set(days))
        updated = score_all(result)
        metrics["arms"][name] = dict(S=score.total(list(updated.values())),
            changes=int((result != shadow).any(axis=1).sum()), sha256=sha256(path.read_bytes()).hexdigest())
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics, flush=True)


if __name__ == "__main__":
    run()
