"""Replay structural choice checks without copying a different base CSV."""

from argparse import ArgumentParser
from hashlib import sha256
import json

from replay_choice_comparison import ROOT
from replay_explicit_math import replay


if __name__=="__main__":
    parser=ArgumentParser()
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--year-tail",action="store_true")
    group.add_argument("--inverse-score",action="store_true")
    args=parser.parse_args()
    work=ROOT/"generator"/"independent"
    seed=work/"calendar-clock-seasonal-publications"/"calendar-clock-seasonal-publications"/"arithmetic-overlay"
    trial=work/"choice-premise-and-schedule"/"choice-premise-and-schedule"
    mode="agreed"
    if args.inverse_score:
        seed=work/"choice-premise-retrieval"/"choice-premise-retrieval"/"choice-overlay"
        trial=work/"inverse-match-score"/"results"/"inverse-match-score"
        manifest=json.loads((trial/"metrics.json").read_bytes())["hashes"]
        raw=(trial/"candidates.json").read_bytes()
        assert sha256(raw).hexdigest()==manifest["candidates"]
        candidates={qid:(r["inverse"][0][0],r["inverse"][0][2])
                    for qid,r in json.loads(raw).items() if r["inverse"]}
        replay(seed,trial,"inverse",candidates,manifest=manifest,answer_format="choice",directory="choice-overlay")
        raise SystemExit
    elif args.year_tail:
        seed=trial/"choice-overlay"
        trial=work/"choice-premise-retrieval"/"choice-premise-retrieval"
        mode="year_tail"
    raw=(trial/"candidates.json").read_bytes()
    report=json.loads((trial/"metrics.json").read_bytes())
    assert sha256(raw).hexdigest()==report["candidates_sha256"]
    candidates={qid:r["options"][mode] for qid,r in json.loads(raw).items() if r["options"][mode]}
    replay(seed,trial,mode,candidates,answer_format="choice",directory="choice-overlay")
