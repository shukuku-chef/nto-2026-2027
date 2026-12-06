"""Find sources for numerical operands before constructing formulas."""

from itertools import zip_longest
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from threadpoolctl import threadpool_limits


_NUMBER = re.compile(r"\d+(?:[,.]\d+)?")
_WORD = re.compile(r"[а-яa-z]{3,}", re.I)
_STOP = set("скольк какой между какую после перед откуда вопрос пример время конце через спроси".split())
_UNIT_PATTERNS = (
    (r"руб|₽", r"руб|₽|тысяч|миллион"),
    (r"челов|люде|жител|пассаж", r"челов|люде|жител|пассаж"),
    (r"минут|час|дней|суток|месяц|лет", r"минут|час|дн|сут|месяц|года|лет"),
    (r"процен|%", r"процен|%"),
    (r"метр|км|мм|см", r"метр|км|мм|см"),
)


def _words(text):
    return {word[:5] for word in _WORD.findall(text.lower().replace("ё", "е"))} - _STOP


def _nearest(similarity, limit):
    selected = np.argpartition(-similarity, limit - 1)[:limit]
    selected = selected[np.lexsort((selected, -similarity[selected]))]
    return selected[np.isfinite(similarity[selected])]


def prospect_sources(input_path, data, corpus, rows, current, question_roles, encode_fragments):
    vector_path = next(input_path.rglob("archive-vectors.npy"))
    all_questions = pd.read_csv(data / "train.csv", usecols=["qid"], dtype=str).qid.tolist()
    position = {key: i for i, key in enumerate(all_questions)}
    vectors = np.load(vector_path, mmap_mode="r")
    docs = vectors[len(all_questions):]
    assert len(docs) == len(corpus) and len(docs) > 128
    corpus_ids = corpus.index.to_numpy()
    stamp = pd.to_datetime(corpus.date).to_numpy(dtype="datetime64[D]")
    bodies = corpus.text.to_numpy()
    sides = {key: question_roles(row.question) for key, row in rows.items()}
    phrases = list(dict.fromkeys("query: " + side for roles in sides.values() for side in roles))
    encoded = encode_fragments(phrases)
    alternatives = {name: {} for name in ("dense-quantity", "role-quantity")}
    keys = list(rows)
    with threadpool_limits(limits=3):
        for start in range(0, len(keys), 12):
            batch = keys[start:start + 12]
            head = vectors[[position[key] for key in batch]] @ docs.T
            query = np.asarray([encoded["query: " + side] for key in batch for side in sides[key]])
            role_cos = (query @ docs.T).reshape(len(batch), 2, len(docs))
            for idx, key in enumerate(batch):
                row = rows[key]
                permitted = stamp <= np.datetime64(row.asked_at)
                full = head[idx]
                full[~permitted] = -np.inf
                scope = .40 * full + .60 * role_cos[idx]
                selected = _nearest(full, 80)
                role_lists = [_nearest(score, 80) for score in scope]
                base = current[key]
                phrases_for_role = list(map(_words, sides[key]))
                unit = row.unit.lower()
                cue = next((re.compile(body) for key_unit, body in _UNIT_PATTERNS if re.search(key_unit, unit)), None)
                text_features = {}
                for j in dict.fromkeys([*selected, *role_lists[0], *role_lists[1]]):
                    text = bodies[j][:1800].lower()
                    words = _words(text)
                    literal = bool(_NUMBER.search(text))
                    kind = cue is not None and bool(cue.search(text))
                    text_features[j] = (words, literal, kind)

                def rank(candidates, values, subject):
                    def strength(j):
                        words, literal, kind = text_features[j]
                        return values[j] + .10 * len(words & subject) / max(1, len(subject)) + .025 * literal + .025 * kind
                    return sorted(candidates, key=strength, reverse=True)

                def combine(ranked):
                    # Preserve the strongest original citations in both arms.
                    return list(dict.fromkeys([*base[:8], *(int(corpus_ids[j]) for j in ranked), *base]))[:16]

                alternatives["dense-quantity"][key] = combine(rank(selected, full, _words(row.question)))
                role = [rank(found, scope[side], phrases_for_role[side]) for side, found in enumerate(role_lists)]
                ordered = dict.fromkeys(j for pair in zip_longest(*role) for j in pair if j is not None)
                alternatives["role-quantity"][key] = combine(ordered)
    return alternatives


def lexical_operands(corpus, rows, current, question_roles):
    vocabulary = CountVectorizer(analyzer=lambda text: list(_words(text)), min_df=2, dtype=np.float32)
    docs = vocabulary.fit_transform(corpus.text)
    frequency = docs.getnnz(axis=0)
    idf = np.log1p((len(corpus) - frequency + .5) / (frequency + .5))
    length = docs.getnnz(axis=1)
    saturation = 1.2 * (.30 + .70 * length / max(1, length.mean()))
    docs.data = docs.data * 2.2 * idf[docs.indices] / (docs.data + np.repeat(saturation, np.diff(docs.indptr)))
    docs = docs.tocsc()
    stamp = pd.to_datetime(corpus.date).to_numpy(dtype="datetime64[D]")
    ids = corpus.index.to_numpy()
    alternatives = {"lexical-quantity": {}}
    for key, row in rows.items():
        cutoff = np.datetime64(row.asked_at)
        allowed = stamp <= cutoff
        terms = vocabulary.transform([row.question, *question_roles(row.question)])
        if terms[0].nnz:
            common = np.asarray(docs[:, terms[0].indices].sum(axis=1)).ravel()
            common /= max(1., common.max())
        else:
            common = np.zeros(len(corpus), dtype=np.float32)
        ordered = []
        for side in terms[1:]:
            axis = np.asarray(docs[:, side.indices].sum(axis=1)).ravel()
            axis /= max(1., axis.max())
            score = .4 * common + .6 * axis
            score[~allowed | (score == 0)] = -np.inf
            ranked = _nearest(score, 16)
            ordered.append(ids[ranked].tolist())
        pairwise = [int(p) for pair in zip_longest(*ordered) for p in pair if p is not None]
        base = current[key]
        alternatives["lexical-quantity"][key] = list(dict.fromkeys([*base[:8], *pairwise, *base]))[:16]
    return alternatives
