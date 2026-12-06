"""Use two restoration reports for questions about whether an object returned."""

from collections import defaultdict
import csv
import json
import re

import pyarrow.parquet as pq

from check_first_report import DATA, HERE, digest, read
from replay_against_latest import run as replay

BANK = HERE / "status-entity-signatures/entity-signatures"
BASE = HERE / "status-opening-phase/latest"
OUT = HERE / "status-returned-object"
ASK = re.compile(r"снова\s+на\s+месте|вернул(?:ся|ась|ось|ись)\s+ли", re.I)
ASSERT = re.compile(r"\b(?:вернул(?:ся|ась|ось|ись)|вернули|восстановил\w*|восстановлен\w*|закончили\s+(?:работ\w*\s+над\s+)?(?:граффити|рисун\w*|роспис\w*))\b", re.I)
HISTORICAL = re.compile(r"по\s+состоянию\s+на|на\s+момент|входил\s+ли", re.I)


def run():
    path = BANK / "offers.json"
    assert digest(path) == json.loads((BANK / "run.json").read_text())["sha256"]
    offers = json.loads(path.read_bytes())
    ids = {int(p) for row in offers.values() for _, _, a, b, signature in row["archive_anchors"]
           for p in (a, b) if signature[0] == "art"}
    table = pq.read_table(DATA / "corpus.parquet", columns=["post_id", "date", "text"],
                          filters=[("post_id", "in", sorted(ids))])
    docs = {row["post_id"]: row for row in table.to_pylist()}
    OUT.mkdir(exist_ok=True)
    inputs, proposals = [], []
    for part in ("train", "test"):
        source = BASE / f"{part}.csv"
        questions = read(DATA / f"{part}.csv")
        baseline = read(source)
        inputs.append(source)
        frame = baseline.copy()
        for key in baseline.keys() & offers.keys():
            question = questions[key]
            text = question["question"]
            if question["answer_format"] != "status" or HISTORICAL.search(text) or not ASK.search(text):
                continue
            corroboration = defaultdict(set)
            for _, _, before, after, signature in offers[key]["archive_anchors"]:
                if signature[0] != "art" or not ASSERT.search(docs[after]["text"]):
                    continue
                if str(docs[before]["date"]) < str(docs[after]["date"]) <= question["asked_at"]:
                    corroboration[(before, tuple(signature))].add(after)
            confirmed = [(before, posts) for (before, _), posts in corroboration.items() if len(posts) >= 2]
            if len(confirmed) != 1:
                continue
            before, posts = confirmed[0]
            refs = list(dict.fromkeys([*sorted(posts), before, *baseline[key]["evidence"].split()]))
            frame[key] = dict(qid=key, answer="done", evidence=" ".join(map(str, refs[:5])))
        proposal = OUT / f"source-{part}.csv"
        proposals.append(proposal)
        with proposal.open("w", newline="") as file:
            writer = csv.DictWriter(file, ["qid", "answer", "evidence"], lineterminator="\n")
            writer.writeheader()
            writer.writerows(frame.values())
    replay(inputs, inputs, proposals, OUT / "latest")


if __name__ == "__main__":
    run()
