"""Check whether a verifier can reorder existing yes/no citations."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working/yesno-citation-order")
SEED = 9108


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index("qid", verify_integrity=True)


def reorder(previous, proposed):
    old = previous.split()
    selected = [str(post) for post in proposed if str(post) in old]
    return " ".join(dict.fromkeys([*selected, *old]))


def run():
    OUTPUT.mkdir(exist_ok=True, parents=True)
    data = next(INPUT.rglob("qwen-nf4")).parent / "data"
    story = next(INPUT.rglob("independent-story-ranks.json")).parent
    support_path = next(p for p in INPUT.rglob("predictions.json") if p.parent.name == "yesno-source-support")
    expected = json.loads(support_path.with_name("metrics.json").read_bytes())["predictions_sha256"]
    blob = support_path.read_bytes()
    assert sha256(blob).hexdigest() == expected
    predictions = json.loads(blob)
    sys.path.insert(0, str(data))
    import score
    import submission

    train, test = [read(data / f"{part}.csv") for part in ("train", "test")]
    groups = read(data / "train_groups.csv").group.loc[train.index]
    base = pd.concat([read(story / f"pool-followup{suffix}.csv") for suffix in ("-oof", "")])
    specs = pd.concat([train.answer_format, test.answer_format])
    assert set(predictions) == set(specs.index[specs.eq("yesno")])
    posts = pd.read_parquet(data / "corpus.parquet", columns=["post_id", "date"])
    dates = {p: str(d)[:10] for p, d in zip(posts.post_id, posts.date, strict=True)}
    gold = {item["id"]: item for item in score.load_gold([str(data / "train.csv")])}

    def evaluate(frame):
        return {k: score.score_item(item, dict(answer=frame.at[k, "answer"], evidence=frame.at[k, "evidence"].split()))
                for k, item in gold.items()}

    old_scores = evaluate(base)
    report = {"baseline": score.total(old_scores.values()), "predictions_sha256": expected, "arms": {}}
    for mode in ("answer", "support", "agreement"):
        frame = base.copy()
        for k, options in predictions.items():
            old = base.loc[k]
            method = "support" if mode == "agreement" else mode
            guess, _, probability = options[method]
            if guess["answer"] != old.answer or max(probability) < .68:
                continue
            if mode == "agreement" and options["answer"][0]["answer"] != old.answer:
                continue
            frame.at[k, "evidence"] = reorder(old.evidence, guess["evidence"])
        files = {}
        for part, questions in (("train", train), ("test", test)):
            out = frame.loc[questions.index]
            path = OUTPUT / f"{mode}-{part}.csv"
            out.to_csv(path)
            assert out.answer.equals(base.loc[out.index, "answer"])
            for k, refs in out.evidence.items():
                assert set(refs.split()) == set(base.at[k, "evidence"].split())
                assert all(dates[int(p)] <= questions.at[k, "asked_at"] for p in refs.split())
            assert not submission.validate_rows(submission.read_csv(path, ["qid", "answer", "evidence"], exact=True),
                submission.read_csv(data / f"{part}.csv", ["qid", "answer_format"]), set(dates))
            if part == "test":
                assert out.index.equals(read(data / "sample_submission.csv").index)
            files[part] = dict(changes=int(out.evidence.ne(base.loc[out.index, "evidence"]).sum()),
                               sha256=sha256(path.read_bytes()).hexdigest())
        scores = evaluate(frame)
        groups_gain = defaultdict(lambda: np.zeros(2))
        for k, base_score in old_scores.items():
            groups_gain[groups[k]] += base_score["w"] * np.array([scores[k]["s"] - base_score["s"], 1.])
        blocks = np.array(list(groups_gain.values()))
        sampled = blocks[np.random.default_rng(SEED).integers(len(blocks), size=(1200, len(blocks)))].sum(1)
        report["arms"][mode] = dict(S=score.total(scores.values()), files=files,
                                    CI=np.quantile(100 * sampled[:, 0] / sampled[:, 1], [.025, .975]).tolist())
    (OUTPUT / "metrics.json").write_text(json.dumps(report, indent=2))
    print("NTO_YESNO_CITATION_ORDER", {mode: r["S"] for mode, r in report["arms"].items()}, flush=True)


if __name__ == "__main__":
    run()
