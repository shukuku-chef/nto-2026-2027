"""Fit calendar endpoint ranking on the isolated 600-question split."""

from datetime import date
from hashlib import sha256
import io
from itertools import zip_longest
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import zipfile

import numpy as np
import pandas as pd
import torch

from calendar_pair_rank import (
    ELAPSED, INPUT, SEED, UNIT, labels, pairs, predict, read, train_ranker,
)


OUT = INPUT.parent / "working" / "isolated-calendar-pairs"
UNITS = {**UNIT, "сут": "days", "сутки": "days", "суток": "days", "неделя": "weeks",
         "неделю": "weeks", "месяца": "months", "полных лет": "years"}
READERS = ("grounded-support", "timeline", "quantities", "clauses")


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    data = next(INPUT.rglob("qwen-nf4")).parent / "data"
    sys.path[:0] = [str(data), str(next(INPUT.rglob("quantities.py")).parent),
                    str(next(INPUT.rglob("compact_pointer.py")).parent)]
    import score
    import submission
    from quantities import dates
    from compact_pointer import events

    def published_only(text, published):
        yield published, 0, 0

    def unpack(z, name):
        return read(io.BytesIO(z.read(name)))

    with zipfile.ZipFile(next(INPUT.rglob("isolated-readers.zip"))) as z:
        train_path, test_path = ("reference/2b/data/" + p for p in ("train.csv", "test.csv"))
        train, held = unpack(z, train_path), unpack(z, test_path)
        (OUT / "held-questions.csv").write_bytes(z.read(test_path))
        refs = {suffix: [unpack(z, f"reference/2b/overnight/{reader}{suffix}.csv")
                         for reader in READERS] for suffix in ("-oof", "")}
        with TemporaryDirectory() as temp:
            path = Path(temp) / "train.csv"
            path.write_bytes(z.read(train_path))
            fit_gold = {item["id"]: item for item in score.load_gold([str(path)])}
    groups = read(data / "train_groups.csv")["group"]
    assert len(train) == 600 and len(held) == 200 and "answer" not in held.columns
    assert set(groups.loc[train.index]).isdisjoint(groups.loc[held.index])
    assert set(fit_gold) == set(train.index)
    assert all(set(table.index) == set(part.index) for suffix, part in (("-oof", train), ("", held))
               for table in refs[suffix])
    shadow = read(next(INPUT.rglob("shadow-trained.csv"))).loc[held.index]
    posts = pd.read_parquet(data / "corpus.parquet", columns=["post_id", "date", "text"]).set_index("post_id")
    times = {key: date.fromisoformat(str(value)) for key, value in posts.date.items()}
    queries, sources = {}, {}
    for suffix, questions in (("-oof", train), ("", held)):
        for row in questions.itertuples():
            unit = UNITS.get(row.unit.lower().strip())
            if row.answer_format != "number" or unit is None:
                continue
            row = row._replace(unit=unit)
            cutoff = date.fromisoformat(row.asked_at)
            lists = [table.at[row.Index, "evidence"].split() for table in refs[suffix]]
            ordered = dict.fromkeys(int(pid) for round_ids in zip_longest(*lists) for pid in round_ids if pid)
            queries[row.Index] = row
            sources[row.Index] = [pid for pid in ordered if times[pid] <= cutoff][:24]
    print("Calendar split", len(set(train.index) & queries.keys()), len(set(held.index) & queries.keys()), flush=True)

    torch.set_num_threads(2)
    metrics, outputs = {}, {}
    for name, extract in (("publication", published_only), ("event", dates)):
        packets = {key: pairs(row, sources[key], posts, times, (extract, events))
                   for key, row in queries.items()}
        targets = {key: target for key in fit_gold if key in packets
                   if (target := labels(packets[key], fit_gold[key], score)) is not None}
        weights = {key: float(np.sqrt(fit_gold[key]["_w"])) for key in targets}
        direct, guarded = shadow.copy(), shadow.copy()
        if targets:
            model = train_ranker(list(targets), packets, targets, weights, SEED)
            for key in set(held.index) & packets.keys():
                result = predict(model, packets[key], shadow.at[key, "answer"])
                if result is None:
                    continue
                pick, margin, advantage = result
                prediction = [pick["answer"], " ".join(map(str, pick["evidence"]))]
                direct.loc[key] = prediction
                if ELAPSED.search(queries[key].question.lower()) and margin >= .10 and advantage >= .18:
                    guarded.loc[key] = prediction
        outputs[f"{name}-direct"], outputs[f"{name}-guarded"] = direct, guarded
        metrics[name] = dict(labeled_train_pairs=len(targets),
                             held_with_pairs=sum(packets[key] is not None for key in held.index if key in packets))
    gold = {item["id"]: item for item in score.load_gold([str(data / "train.csv")]) if item["id"] in held.index}
    def assess(frame, keys):
        rows = [score.score_item(gold[key], dict(answer=frame.at[key, "answer"],
                                               evidence=frame.at[key, "evidence"].split())) for key in keys]
        return dict(S=score.total(rows), accepted=sum(row["a"] > 0 for row in rows), n=len(rows))
    focus = [key for key in gold if key in queries and gold[key]["level"] in ("medium", "heavy")]
    metrics["scores"] = {}
    for name, table in {"shadow": shadow, **outputs}.items():
        path = OUT / f"{name}.csv"
        table.to_csv(path)
        assert not submission.validate_rows(submission.read_csv(path, ["qid", "answer", "evidence"], exact=True),
            submission.read_csv(OUT / "held-questions.csv", ["qid", "answer_format"]), set(times))
        metrics["scores"][name] = dict(full=assess(table, gold), intervals=assess(table, focus),
            changes=int((table != shadow).any(axis=1).sum()), sha256=sha256(path.read_bytes()).hexdigest())
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics, flush=True)


if __name__ == "__main__":
    run()
