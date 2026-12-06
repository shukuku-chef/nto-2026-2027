"""One full fit and reproducible subsamples of complete training stories."""
import numpy as np

def story_bags(fit, groups, count):
    if count < 1:
        raise ValueError('At least one fit is required')
    yield fit
    group = np.asarray(groups)[fit]
    values = np.unique(group)
    rng = np.random.default_rng(42)
    for _ in range(1, count):
        chosen = rng.choice(values, size=max(1, round(.8 * len(values))), replace=False)
        yield fit[np.isin(group, chosen)]
