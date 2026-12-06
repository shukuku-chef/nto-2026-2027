"""Recover recurring wording from labeled examples belonging to different stories."""
import re
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher

WORD = re.compile(r"[а-яёa-z]+|\d+|[^\w\s]", re.I)


def tokens(text):
    return WORD.findall(text.lower().replace("ё", "е"))


@dataclass(frozen=True)
class Pattern:
    label: str
    fmt: str
    unit: str
    parts: tuple
    # None stands for an unknown contiguous fragment of at least one token.

    def match(self, words):
        pieces = [r"(.+?)" if part is None else re.escape(part) for part in self.parts]
        return re.fullmatch(" ".join(pieces), " ".join(words))

    def render(self, slots):
        if len(slots) != self.parts.count(None):
            raise ValueError("Wrong number of slots")
        values = iter(slots)
        return " ".join(next(values) if p is None else p for p in self.parts)


def align(a, b):
    parts = []
    pos_a = pos_b = 0
    for start_a, start_b, size in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
        if start_a != pos_a or start_b != pos_b:
            # Empty alternatives have a different grammar and are left separate.
            if start_a == pos_a or start_b == pos_b:
                return ()
            parts.append(None)
        parts.extend(a[start_a:start_a + size])
        pos_a, pos_b = start_a + size, start_b + size
    fixed = [t for t in parts if t and t.isalpha()]
    if parts.count(None) > 4 or len(fixed) < 4 or len(parts) - parts.count(None) < .35 * max(len(a), len(b)):
        return ()
    return tuple(parts)


def fit(examples):
    patterns = set()
    for i, a in enumerate(examples):
        for b in examples[:i]:
            if a["story"] == b["story"] or (a["type"], a["answer_format"], a["unit"]) != (b["type"], b["answer_format"], b["unit"]):
                continue
            parts = align(tokens(a["question"]), tokens(b["question"]))
            if parts:
                patterns.add(Pattern(a["type"], a["answer_format"], a["unit"], parts))
    return sorted(patterns, key=lambda p: (-sum(x is not None for x in p.parts), p.label, repr(p.parts)))


def recover(row, patterns):
    words = tokens(row["question"])
    for p in patterns:
        if p.fmt == row["answer_format"] and p.unit == row["unit"]:
            m = p.match(words)
            if m:
                assert p.render(m.groups()) == " ".join(words)
                return p.label
    return None


def audit(rows, labels, groups):
    by_id = {r["id"]: r["type"] for r in labels}
    examples = []
    for k, label in by_id.items():
        ex = rows.loc[k].to_dict()
        ex.update(type=label, id=k, story=groups.at[k])
        examples.append(ex)
    results, outcome = {}, Counter()
    # Fit once per held story, excluding every annotated row of that story.
    annotated_stories = {e["story"] for e in examples}
    full_patterns = fit(examples)
    for story, held in rows.groupby(groups):
        fit_rows = [e for e in examples if e["story"] != story]
        patterns = fit(fit_rows) if story in annotated_stories else full_patterns
        for k,r in held.iterrows():
            guess = recover(r,patterns)
            z = results.setdefault(r.level,Counter())
            z["rows"] += 1
            z["matched"] += guess is not None
            if k in by_id:
                z["annotated"] += 1
                z["annotated_matched"] += guess is not None
                z["correct_type"] += guess == by_id[k]
                votes = Counter(e["type"] for e in fit_rows if e["answer_format"]==r.answer_format and e["unit"]==r.unit)
                if guess:
                    z["majority_correct_on_matched"] += bool(votes and votes.most_common(1)[0][0]==by_id[k])
                outcome[(by_id[k],guess or "unknown")]+=1
    final=full_patterns
    return dict(train_by_level=results,patterns=len(final),annotated_types=len(set(by_id.values())),
                confusion={a+" -> "+b:n for (a,b),n in outcome.items()}),final
