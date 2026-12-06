"""Reuse the actual reader partitions across scikit-learn versions."""
import json
from pathlib import Path
import numpy as np

def reader_folds(train, groups, folder):
    held_out = []
    used = set()
    for k in range(4):
        qids = json.loads((Path(folder) / f'four-ids-{k}.json').read_text())
        assert not used.intersection(qids) and len(set(qids)) == len(qids)
        used.update(qids)
        positions = train.index.get_indexer(qids)
        assert np.all(positions >= 0)
        positions.sort()
        fit = np.setdiff1d(np.arange(len(train)), positions)
        assert not set(np.asarray(groups)[fit]).intersection(np.asarray(groups)[positions])
        held_out.append((fit, positions))
    assert used == set(train.index)
    return held_out
