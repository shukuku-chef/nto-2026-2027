"""Use an explicit ticket price when the question has no direction qualifier."""

import csv
import json
from pathlib import Path
import re

import pyarrow.parquet as pq

from check_first_report import DATA, HERE, digest, read
from replay_against_latest import run as replay

ROOT = HERE / "trip-destination-fare"
CURRENT = ROOT / "after-schedules"
BANK = ROOT / "results/trip-fare"
OUT = ROOT / "nominal-fare"
DIRECTION = re.compile(r"в\s+одну\s+сторону|туда\s+и\s+обратно|в\s+обе\s+стороны|обратн\w*\s+билет")
PRICE = re.compile(r"\b(?:цен[аы]|стоимость)\s+билета\s*(?:[—–:-]\s*)?(\d+(?:\s\d{3})*)\s+руб")
RETURN = re.compile(r"туда\s+и\s+обратно|в\s+обе\s+стороны|за\s+две\s+поездки")


def run():
    path = BANK / "candidates.json"
    assert digest(path) == json.loads((BANK / "metrics.json").read_text())["hashes"]["candidates"]
    offers = json.loads(path.read_text())
    ids = {int(source) for row in offers.values()
           for value in row["full_archive"]["answers"] for source in value[2:4]}
    table = pq.read_table(DATA / "corpus.parquet", columns=["post_id", "date", "text"],
                          filters=[("post_id", "in", sorted(ids))])
    docs = {row["post_id"]: row for row in table.to_pylist()}
    OUT.mkdir(exist_ok=True)
    inputs, proposals = [], []
    for part in ("train", "test"):
        source = CURRENT / f"{part}.csv"
        questions = read(DATA / f"{part}.csv")
        baseline = read(source)
        inputs.append(source)
        frame = baseline.copy()
        for key in baseline.keys() & offers.keys():
            question = questions[key]
            if question["answer_format"] != "number" or DIRECTION.search(question["question"].lower()):
                continue
            candidates = offers[key]["full_archive"]["answers"]
            if len({item[0] for item in candidates}) != 1:
                continue
            value, _, history, fare, explicit, _ = candidates[0]
            text = docs[fare]["text"].lower()
            reported = {int(re.sub(r"\s", "", m)) for m in PRICE.findall(text)}
            if explicit != 1 or reported != {value} or RETURN.search(text):
                continue
            assert str(docs[history]["date"]) < str(docs[fare]["date"]) <= question["asked_at"]
            refs = list(dict.fromkeys([str(fare), str(history), *baseline[key]["evidence"].split()]))[:5]
            frame[key] = dict(qid=key, answer=str(value), evidence=" ".join(refs))
        proposal = OUT / f"source-{part}.csv"
        proposals.append(proposal)
        with proposal.open("w", newline="") as file:
            writer = csv.DictWriter(file, ["qid", "answer", "evidence"], lineterminator="\n")
            writer.writeheader()
            writer.writerows(frame.values())
    replay(inputs, inputs, proposals, OUT / "latest")


if __name__ == "__main__":
    run()
