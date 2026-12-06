"""Test a fixed 10% window-model blend on available held-out folds."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

root = Path(__file__).resolve().parent
train = pd.read_csv(root / "data/train.csv")
raw_order = ["supported", "contradicted", "not_stated"]
decoder_order = sorted(raw_order)
y = pd.Categorical(train.label, categories=raw_order).codes
base = np.load(root / "compact-run/tta-five-final-probs.npz")["train"]
folds = StratifiedGroupKFold(3, shuffle=True, random_state=42)
pooled = []
for fold, (_, held) in enumerate(folds.split(train, y, train.text)):
    path = root / f"modern-windows-fold-{fold}.npz"
    if not path.exists():
        continue
    with np.load(path) as data:
        window = data["valid"][:, [raw_order.index(c) for c in decoder_order]]
    assert window.shape == base[held].shape and np.isfinite(window).all()
    truth = np.array(decoder_order)[np.newaxis, :] == train.label.to_numpy()[held, None]
    blend = .9 * np.log(base[held].clip(1e-9)) + .1 * np.log(window.clip(1e-9))
    rows = np.column_stack([truth.argmax(1), base[held].argmax(1), blend.argmax(1)])
    pooled.append(rows)
    print(f"Fold {fold}, {len(rows)} rows")
for subset in [*pooled, np.concatenate(pooled)]:
    print(len(subset), *(round(100 * f1_score(subset[:, 0], subset[:, i], average="macro"), 4)
                         for i in (1, 2)), "changed", sum(subset[:, 1] != subset[:, 2]))
