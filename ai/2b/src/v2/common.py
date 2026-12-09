"""Shared utilities, data loading, CV splits, and evaluation for Task 2B v2 pipeline."""
from __future__ import annotations

import collections
import csv
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[4]
DATA_DIR = REPO_ROOT / "ai" / "2b" / "data"
RUNS_DIR = REPO_ROOT / "runs" / "v2"

sys.path.insert(0, str(DATA_DIR))
import score as official_score  # noqa: E402
import submission as official_submission  # noqa: E402


TOKEN_RE = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)
RUS_STOPWORDS = {
    "и", "в", "во", "не", "что", "он", "на", "я", "с", "со", "как", "а", "то",
    "все", "она", "так", "его", "но", "да", "ты", "к", "у", "же", "вы", "за",
    "бы", "по", "только", "ее", "мне", "было", "вот", "от", "меня", "еще",
    "нет", "о", "из", "ему", "теперь", "когда", "даже", "ну", "вдруг", "ли",
    "если", "уже", "или", "ни", "быть", "был", "него", "до", "вас", "нибудь",
    "опять", "уж", "вам", "ведь", "там", "потом", "себя", "ничего", "ей",
    "может", "они", "тут", "где", "есть", "надо", "ней", "для", "мы", "тебя",
    "их", "чем", "была", "сам", "чтоб", "без", "будто", "чего", "раз", "тоже",
    "себе", "под", "будет", "ж", "тогда", "кто", "этот", "того", "потому",
    "этого", "какой", "совсем", "ним", "здесь", "этом", "один", "почти", "мой",
    "тем", "чтобы", "нее", "сейчас", "были", "куда", "зачем", "всех", "никогда",
    "можно", "при", "наконец", "два", "об", "другой", "хоть", "после", "над",
    "больше", "тот", "через", "эти", "нас", "про", "всего", "них", "какая",
    "много", "разве", "три", "эту", "моя", "впрочем", "хорошо", "свою", "этой",
    "перед", "иногда", "лучше", "чуть", "том", "нельзя", "такой", "им", "более",
    "всегда", "конечно", "всю", "между", "это", "который", "которая", "которые",
    "которых", "которого", "которой", "котором", "которую", "ссылка", "имя", "ник",
    "телефон",
}


class FastLemmatizer:
    """Cached pymorphy3 lemmatizer for Russian + passthrough for Latin/numbers."""

    def __init__(self) -> None:
        import pymorphy3
        self._morph = pymorphy3.MorphAnalyzer()
        self._cache: dict[str, str] = {}

    def lemmatize_word(self, w: str) -> str:
        w = w.lower().replace("ё", "е")
        if w in self._cache:
            return self._cache[w]
        if w.isdigit() or len(w) <= 2 or not ("а" <= w[0] <= "я"):
            self._cache[w] = w
            return w
        lemma = self._morph.parse(w)[0].normal_form.replace("ё", "е")
        self._cache[w] = lemma
        return lemma

    def tokenize(self, text: str, drop_stop: bool = True) -> list[str]:
        raw = TOKEN_RE.findall(str(text).lower().replace("ё", "е"))
        out = []
        for w in raw:
            if len(w) == 1 and not w.isdigit():
                continue
            if drop_stop and w in RUS_STOPWORDS:
                continue
            lem = self.lemmatize_word(w)
            if drop_stop and lem in RUS_STOPWORDS:
                continue
            out.append(lem)
        return out


def date_to_int(date_str: str) -> int:
    """Convert YYYY-MM-DD (or timestamp string) to YYYYMMDD int for fast comparison."""
    s = str(date_str)[:10]
    return int(s[0:4]) * 10000 + int(s[5:7]) * 100 + int(s[8:10])


def load_train() -> pd.DataFrame:
    train = pd.read_csv(DATA_DIR / "train.csv")
    groups = pd.read_csv(DATA_DIR / "train_groups.csv")
    df = train.merge(groups, on="qid", how="left")
    df["asked_int"] = df["asked_at"].map(date_to_int)
    df["gold_evidence"] = df["evidence"].fillna("").apply(
        lambda s: [int(x) for x in str(s).split()]
    )
    return df


def load_test() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "test.csv")
    df["asked_int"] = df["asked_at"].map(date_to_int)
    return df


def load_corpus() -> pd.DataFrame:
    df = pd.read_parquet(DATA_DIR / "corpus.parquet")
    df["date_str"] = df["date"].astype(str).str.slice(0, 10)
    df["date_int"] = df["date_str"].map(date_to_int)
    return df


def make_group_folds(train_df: pd.DataFrame, n_splits: int = 4, seed: int = 42) -> np.ndarray:
    """Deterministic StratifiedGroupKFold by train_groups.csv stratified on level+format."""
    from sklearn.model_selection import StratifiedGroupKFold

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    strat_y = (train_df["level"].astype(str) + "_" + train_df["answer_format"].astype(str)).values
    folds = np.zeros(len(train_df), dtype=int)
    for fold, (_, val_idx) in enumerate(sgkf.split(train_df, strat_y, groups=train_df["group"].values)):
        folds[val_idx] = fold
    return folds


def evaluate_predictions(
    preds: dict[str, dict[str, Any]],
    subset: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Evaluate predictions dict {qid: {'answer': str, 'evidence': list[int]}} with official score.py."""
    items = official_score.load_gold([str(DATA_DIR / "train.csv")])
    if subset:
        items = [it for it in items if it["id"] in preds]
    rows = [official_score.score_item(it, preds.get(it["id"])) for it in items]
    sm = official_score.summarize(rows, boot=0)

    # Breakdown by level x format
    by_lf: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    q_fmt = {it["id"]: it["answer_format"] for it in items}
    for r in rows:
        key = f"{r['level']}/{q_fmt[r['qid']]}"
        by_lf[key].append(r)

    lf_summary = {}
    total_w = sum(r["w"] for r in rows)
    for key, grp in sorted(by_lf.items()):
        gw = sum(r["w"] for r in grp)
        g_s = 100.0 * sum(r["w"] * r["s"] for r in grp) / gw
        loss_pts = 100.0 * sum(r["w"] * (1.0 - r["s"]) for r in grp) / total_w
        acc = sum(1 for r in grp if r["a"] > 0) / len(grp)
        mean_e = sum(r["e"] for r in grp) / len(grp)
        lf_summary[key] = {
            "n": len(grp),
            "S": round(g_s, 2),
            "acc": round(100.0 * acc, 1),
            "ap5": round(100.0 * mean_e, 1),
            "loss_pts": round(loss_pts, 2),
        }
    sm["by_level_format"] = lf_summary

    if verbose:
        print(f"\n=== Official Score S = {sm['S']:.4f} (raw {sm['S_raw']:.4f}, n={sm['n']}, skip={sm['skip']}, invalid={sm['invalid']}) ===")
        for lvl in ("light", "medium", "heavy"):
            print(f"  {lvl:6s}: S={sm['level'][lvl]:6.2f}  mean_a={sm['a_level'][lvl]:5.2f}  mean_e={sm['e_level'][lvl]:5.2f}")
        print("\n  Breakdown (sorted by loss_pts desc):")
        for k, v in sorted(lf_summary.items(), key=lambda kv: -kv[1]["loss_pts"]):
            print(f"    {k:15s} n={v['n']:3d}  S={v['S']:6.2f}  acc={v['acc']:5.1f}%  AP@5={v['ap5']:5.1f}%  loss={v['loss_pts']:5.2f} pts")
    return sm


def write_submission(preds: dict[str, dict[str, Any]], qids: list[str], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid", "answer", "evidence"])
        for qid in qids:
            p = preds.get(qid, {"answer": "skip", "evidence": []})
            ans = str(p.get("answer", "skip")).strip()
            ev = p.get("evidence", [])
            ev_str = " ".join(str(int(x)) for x in ev[:5])
            w.writerow([qid, ans, ev_str])


def validate_submission_csv(csv_path: Path, is_test: bool = True) -> bool:
    q_path = DATA_DIR / ("test.csv" if is_test else "train.csv")
    c_path = DATA_DIR / "corpus.parquet"
    rc = official_submission.main([str(csv_path), "--questions", str(q_path), "--corpus", str(c_path)])
    return rc == 0
