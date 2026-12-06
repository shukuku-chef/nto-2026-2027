"""Audit where alternative numerical answers enter the retained bank."""

from argparse import ArgumentParser
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

from replay_choice_comparison import ROOT, read


def retrieval_coverage(path):
    root=ROOT/"generator"/"independent"
    dense=root/"contrastive-retrieval"/"contrastive-retrieval"/"ranks.json"
    local=root/"local-window-retrieval"/"local-window-retrieval"/"ranks.json"
    files=((path,"diagnostic_sha256"),(dense,"sha256"),(local,"ranks_sha256"))
    inputs=[]
    for file,key in files:
        raw=file.read_bytes()
        assert sha256(raw).hexdigest()==json.loads(file.with_name("metrics.json").read_bytes())[key]
        inputs.append(json.loads(raw))
    return inputs


def report(predictions, bank_path, frontier=None):
    data = ROOT / "data"
    sys.path.insert(0,str(data))
    import score

    gold_path = data / "train.csv"
    gold = score.load_gold([str(gold_path)])
    current = read(predictions)
    assert set(current) == {row["id"] for row in gold}
    payload = gzip.decompress(bank_path.read_bytes())
    bank = json.loads(payload)
    result = {}
    coverage = retrieval_coverage(frontier) if frontier else None

    for level in ("medium","heavy"):
        counts = Counter()
        for item in gold:
            if item["answer_format"] != "number" or item["level"] != level:
                continue
            qid = item["id"]
            answer,_ = score.norm(item["answer"],"number")

            def correct(value):
                normalized, valid = score.norm(value,"number")
                return valid and score.correct(normalized,answer,"number")

            if correct(current[qid]["answer"]):
                continue
            counts["incumbent_wrong"] += 1
            if coverage:
                diagnosis,dense,local=coverage
                available=not diagnosis[qid]["still_missing"]
                annotated=set(item["_G"])
                offered=set(dense[qid]["adapted"][:48]+local[qid]["background"][:48])
                found=len(annotated&offered)
                counts["in_practical_pool"]+=available
                counts["in_practical_pool_with_source"]+=available and found>0
                counts["missing_answer_with_source"]+=not available and found>0
                counts["missing_answer_without_source"]+=not available and not found
                counts["two_sources_in_retrieval"]+=found>=2
            options = bank.get(qid,[])
            ranks = [i for i,record in enumerate(options,1) if correct(record["answer"])]
            counts["available"] += bool(ranks)
            counts["first_five"] += bool(ranks and ranks[0] <= 5)
            paired = [record for record in options if len(set(record["pair"])) == 2]
            proven = [i for i,record in enumerate(paired,1)
                      if correct(record["answer"]) and set(record["pair"]) <= set(item["_G"])]
            counts["two_annotated_sources"] += bool(proven)
            counts["two_annotated_sources_below_ten"] += bool(proven and proven[0] > 10)
        result[level] = dict(counts)

    return {"by_level":result,
            "sha256":{"bank_uncompressed":sha256(payload).hexdigest(),
                      "predictions":sha256(predictions.read_bytes()).hexdigest(),
                      "gold":sha256(gold_path.read_bytes()).hexdigest()}}


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("predictions",type=Path)
    parser.add_argument("--bank",type=Path,default=ROOT / "overnight" / "checks" / "numeric-choice-event-candidates.json.gz")
    parser.add_argument("--frontier",type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.predictions,args.bank,args.frontier),indent=2))
