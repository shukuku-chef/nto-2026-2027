"""Replay narrow arithmetic candidates on the latest grouped predictions."""

from argparse import ArgumentParser
import csv
from hashlib import sha256
import json

from replay_choice_comparison import FIELDS, ROOT, read, score_pair


def replay(seed, trial, mode, candidates, manifest=None, answer_format="number", directory="arithmetic-overlay"):
    destination=trial/directory
    destination.mkdir(exist_ok=True)
    report=None if manifest else json.loads((trial/"metrics.json").read_bytes())
    stats={"assessment":"Retrospective rule prompted by the same labeled train corpus."}
    for part in ("train","test"):
        previous=seed/f"{part}.csv"
        proposed=trial/(f"{mode}-{part}.csv" if mode else f"{part}.csv")
        if manifest:
            expected=manifest[proposed.name]
        else:
            arm=report if "files" in report else report["arms"][mode]
            hashes=arm["files"] if "files" in arm else arm["parts"]
            expected=hashes[part]["sha256"]
        assert sha256(proposed.read_bytes()).hexdigest()==expected
        rows,direct=map(read,(previous,proposed))
        questions=read(ROOT/"data"/f"{part}.csv")
        order=read(ROOT/"data"/"sample_submission.csv") if part=="test" else questions
        assert list(rows)==list(direct)==list(order)
        changed=0
        for qid in rows.keys()&candidates.keys():
            answer,proof=candidates[qid]
            refs=[str(p) for p in (proof if isinstance(proof,list) else [proof])]
            assert questions[qid]["answer_format"]==answer_format
            assert 0<len(set(refs))==len(refs)<=5
            assert direct[qid]["answer"]==answer and direct[qid]["evidence"].split()[:len(refs)]==refs
            row=dict(qid=qid,answer=answer,evidence=" ".join(refs))
            changed+=row!=rows[qid]
            rows[qid]=row
        path=destination/f"{part}.csv"
        with path.open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=FIELDS,lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows.values())
        stats[part]=dict(changes=changed,sha256=sha256(path.read_bytes()).hexdigest(),
                         sources={str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest()
                                  for p in (previous,proposed)})
    stats.update(score_pair(seed/"train.csv",destination/"train.csv"))
    (destination/"metrics.json").write_text(json.dumps(stats,indent=2)+"\n")
    print(stats["before"],stats["after"],stats["paired_story_ci"])


if __name__=="__main__":
    parser=ArgumentParser()
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--statement",action="store_true")
    mode.add_argument("--tender",action="store_true")
    mode.add_argument("--closure",action="store_true")
    mode.add_argument("--announced",action="store_true")
    mode.add_argument("--seasonal",action="store_true")
    mode.add_argument("--anniversary",action="store_true")
    args=parser.parse_args()
    work=ROOT/"generator"/"independent"
    trial=work/"family-fare"/"transit"
    seed=work/"date-ticket-transfer"/"adjacent"/"date-overlay"
    if args.anniversary:
        seed=work/"inverse-match-score"/"results"/"inverse-match-score"/"choice-overlay"
        trial=work/"anniversary-benefits"/"minutes-today"
        report=json.loads((trial/"manifest.json").read_bytes())
        manifest=report["sha256"]
        rows=(trial/"candidates.json").read_bytes()
        assert sha256(rows).hexdigest()==manifest["candidates.json"]
        candidates={qid:(r[0]["answer"],r[0]["evidence"])
                    for qid,r in json.loads(rows).items() if r and set(r[0]["clocks"])=={"meeting_relative"}}
        replay(seed,trial,"",candidates,manifest=manifest)
    elif args.announced or args.seasonal:
        announced=work/"calendar-clock-announced-months"/"calendar-clock-announced-months"
        seed=announced/"arithmetic-overlay" if args.seasonal else work/"repeat-closure"/"arithmetic-overlay"
        trial=(work/"calendar-clock-seasonal-publications"/"calendar-clock-seasonal-publications"
               if args.seasonal else announced)
        name="seasonal_publications" if args.seasonal else "announced_months"
        raw=(trial/"candidates.json").read_bytes()
        assert sha256(raw).hexdigest()==json.loads((trial/"metrics.json").read_bytes())["candidate_sha256"]
        rows=json.loads(raw)
        candidates={qid:(str(r[name][0][0]),r[name][0][2]) for qid,r in rows.items() if r[name]}
        replay(seed,trial,name,candidates)
    elif args.closure:
        seed=work/"repeat-tender"/"linked"/"arithmetic-overlay"
        trial=work/"repeat-closure"
        manifest={line.split()[1]:line.split()[0] for line in (trial/"SHA256SUMS").read_text().splitlines()}
        for name,value in manifest.items():
            assert sha256((trial/name).read_bytes()).hexdigest()==value
        rows=json.loads((trial/"closure-bank.json").read_bytes())
        candidates={qid:(r[0]["answer"],r[0]["evidence"]) for qid,r in rows.items() if r}
        replay(seed,trial,"closure-independent",candidates,manifest=manifest)
    elif args.tender:
        seed=work/"scoped-statement-math"/"scoped-statement-math"/"arithmetic-overlay"
        trial=work/"repeat-tender"/"linked"
        raw=(trial/"predictions.json").read_bytes()
        assert sha256(raw).hexdigest()==json.loads((trial/"metrics.json").read_bytes())["hash"]
        candidates={qid:(r["ranked"][0][1],r["ranked"][0][2:])
                    for qid,r in json.loads(raw).items() if r["ranked"]}
        replay(seed,trial,"tender",candidates)
    elif args.statement:
        seed=trial/"arithmetic-overlay"
        trial=work/"scoped-statement-math"/"scoped-statement-math"
        raw=(trial/"candidates.json").read_bytes()
        assert sha256(raw).hexdigest()==json.loads((trial/"metrics.json").read_bytes())["candidates_sha256"]
        candidates={qid:r["options"]["agreed"][0][:2] for qid,r in json.loads(raw).items() if r["options"]["agreed"]}
        replay(seed,trial,"agreed",candidates)
    else:
        raw=(trial/"decisions.json").read_bytes()
        assert sha256(raw).hexdigest()=="23cf35dbd88de11ac821ddd062bfc2bdbbb133903b4aca2ce3c40ff0e6903fd1"
        candidates={qid:r["kept"][0] for qid,r in json.loads(raw).items() if r["accepted"]}
        replay(seed,trial,"family-transit",candidates)
