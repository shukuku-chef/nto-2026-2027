"""Compare the existing AD ensemble with a shared candidate-class scorer."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.special import softmax, logsumexp
from solve import inputs, save, OUT

CACHE = Path(__file__).resolve().parents[1] / "2(10task)" / "work"


def model(c):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=1500))


def load(name):
    files = [CACHE / "oof" / f"{name}_{s}.npy" for s in ("oof", "test")]
    proba = np.vstack([np.load(f) for f in files])
    assert np.isfinite(proba).all() and np.allclose(proba.sum(axis=1), 1, atol=1e-4)
    return np.log(np.maximum(proba, 1e-6))


def features(frame):
    enc = ["k_userbge", "k_xlmrl", "k_rosberta", "k_bgem3ft", "l_userbge",
           "l_xlmrl", "l_xlmrl_s2", "l_xlmrl_s3"]
    enc_mean = np.mean([load(n) for n in enc], axis=0)
    prompts = ["zs_qwen35_4b" + s for s in ("", "_b", "_c", "_d")] + ["fs_qwen35_4b"]
    zs = [np.load(CACHE / f"{s}.npy") for s in prompts]
    zs_mean = np.mean([np.maximum(v - logsumexp(v, axis=1, keepdims=True), -20) for v in zs], axis=0)
    blocks = [enc_mean] + [load(n) for n in ["k_ya1", "k_tl1", "k_ya2", "k_tl2", "l_q4b1", "k_q4bk"]] + [zs_mean]
    logs = np.hstack(blocks)
    meta = np.column_stack([frame.rating, np.log1p(frame.text.str.len()),
                            np.log1p(frame.text.str.split().str.len()),
                            frame.text.str.count("!"), frame.text.str.count(r"\?")])
    standard = np.column_stack([logs, np.exp(logs), meta])
    scores = np.stack(blocks, axis=-1)
    alternatives = []
    for c in range(6):
        competing = np.delete(scores, c, axis=1).max(axis=1)
        margin = scores[:, c] - competing
        identity = np.tile(np.eye(6)[c], (len(frame), 1))
        alternatives.append(np.column_stack([scores[:, c], margin, np.exp(scores[:, c]),
                                             np.maximum(margin, 0), identity,
                                             identity * margin.mean(axis=1, keepdims=True)]))
    return standard, np.stack(alternatives, axis=1)


def predict(a, b, standard, shared, y):
    baseline = model(.003).fit(standard[a], y[a]).predict_proba(standard[b])
    binary = np.eye(6)[y[a]].ravel()
    head = model(.03).fit(shared[a].reshape(-1, shared.shape[-1]), binary)
    odds = head.decision_function(shared[b].reshape(-1, shared.shape[-1])).reshape(-1, 6)
    return baseline, 0.75 * baseline + 0.25 * softmax(odds, axis=1)


def encoder_detail(a, b, standard, detail, y):
    # Shrink individual encoders toward their family mean.
    base = StandardScaler().fit(standard[a]).transform(standard)
    residuals = StandardScaler().fit(detail[a]).transform(detail)
    full = np.column_stack([base, .25 * residuals])
    return LogisticRegression(C=.003, max_iter=1500).fit(full[a], y[a]).predict_proba(full[b])


def main():
    tr, te, sample = inputs(10)
    y = tr.topic.to_numpy()
    standard, shared = features(pd.concat([tr, te]))
    experts = np.stack([load(n) for n in ("k_userbge", "k_xlmrl", "k_rosberta", "k_bgem3ft",
                       "l_userbge", "l_xlmrl", "l_xlmrl_s2", "l_xlmrl_s3")], axis=1)
    detail = (experts - experts.mean(axis=1, keepdims=True)).reshape(len(standard), -1)
    rows = []
    for seed in (31415, 27182, 16180, 11887, 60493, 81371):
        out = np.empty((3, len(y)), dtype=int)
        for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(tr, y):
            for i, scores in enumerate(predict(a, b, standard, shared, y)):
                out[i, b] = scores.argmax(axis=1)
            out[2, b] = encoder_detail(a, b, standard, detail, y).argmax(axis=1)
        rows.append(dict(seed=seed, baseline=float((out[0]==y).mean()),
                         blend=float((out[1]==y).mean()), detail=float((out[2]==y).mean())))
    keep = all(r["blend"] > r["baseline"] for r in rows)
    scores = predict(np.arange(len(tr)), np.arange(len(tr), len(standard)), standard, shared, y)
    old = pd.read_csv(CACHE / "ablation_search" / "submission_no_q8.csv").set_index("id")
    assert np.array_equal(scores[0].argmax(axis=1), old.loc[te.id].topic)
    use_detail = all(r["detail"] > r["baseline"] for r in rows[3:]) and not keep
    chosen = scores[int(keep)]
    if use_detail:
        chosen = encoder_detail(np.arange(len(tr)), np.arange(len(tr), len(standard)), standard, detail, y)
    save(10, "ad_stack", sample, te, chosen.argmax(axis=1))
    result = {"blend_selected":keep, "detail_selected":use_detail, "cv":rows}
    (OUT / "stack_cv.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
