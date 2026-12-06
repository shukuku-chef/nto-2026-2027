"""Measure reachable gold citations under several fixed context layouts."""

import argparse
import json
from pathlib import Path
import sys

import pandas as pd
from threadpoolctl import threadpool_limits

from isolated_structured_reader import context_windows, read, topic_windows, words


def run(data, ranking_dir, output, grouped=False):
    sys.path.insert(0,str(data))
    import score

    items = {item["id"]:item for item in score.load_gold([str(data/"train.csv")])}
    subsets = {"all":list(items), "number":[key for key, item in items.items() if item["answer_format"]=="number"]}
    subsets["medium-heavy-number"] = [key for key in subsets["number"] if items[key]["level"] in ("medium","heavy")]
    ranks = {}
    for i in range(4):
        folder = ranking_dir/f"fold-{i}"
        values = json.loads((folder/"context-ranks.json").read_text())["cover-all"]
        held = read(folder/"held-questions.csv")
        assert len(values)==200 and set(values)==set(held.index) and not set(ranks)&set(values)
        ranks.update(values)
    assert set(ranks)==set(items)

    layouts = [(str(narrow),narrow,False,False) for narrow in (0,4,5)]
    if grouped:
        layouts.extend((("4-topics",4,True,False),("4-topics-dates",4,True,True)))
        relevant = {pid for key in subsets["number"] for pid in ranks[key][:104]}
        corpus = pd.read_parquet(data/"corpus.parquet",columns=["post_id","date","text"])
        corpus = corpus[corpus.post_id.isin(relevant)].set_index("post_id")
        terms = {pid:words(text[:1500]) for pid,text in corpus.text.items()}
        days = pd.to_datetime(corpus.date).to_numpy(dtype="datetime64[D]").astype(int)
        day_index = dict(zip(corpus.index,days))

    report = {}
    for name,narrow,reorder,use_dates in layouts:
        union, single = {}, {}
        for key,item in items.items():
            numeric = narrow and item["answer_format"]=="number"
            pages = context_windows(ranks[key],32 if numeric else 64,narrow if numeric else 2)
            if numeric and reorder:
                before = set(pid for page in pages for pid in page)
                with threadpool_limits(limits=2):
                    pages = topic_windows(pages,terms,day_index if use_dates else None)
                assert before==set(pid for page in pages for pid in page)
            visible = [set(page) for page in pages]
            truth = item["_G"]
            def grade(sources):
                refs = [pid for pid in truth if pid in sources]
                return score.score_item(item,dict(answer=item["answer"],evidence=refs))
            union[key] = grade(set().union(*visible))
            single[key] = max((grade(page) for page in visible),key=lambda row:row["s"])
        report[name] = {subset:dict(n=len(keys),any_window=score.total([union[key] for key in keys]),
            one_window=score.total([single[key] for key in keys])) for subset,keys in subsets.items()}
    output.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data","rankings","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--grouped",action="store_true")
    args = parser.parse_args()
    run(args.data,args.rankings,args.output,args.grouped)
