"""Split a dataset into cross-validation folds."""

from typing import NamedTuple, Optional, Sequence

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold


class Fold(NamedTuple):
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def _split(labels, groups, n_splits: int, seed: int):
    if groups is None:
        splitter = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    else:
        splitter = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
    return splitter.split(np.zeros(len(labels)), labels, groups)


def make_folds(
    labels: Sequence[int],
    groups: Optional[Sequence[int]] = None,
    num_folds: int = 5,
    seed: int = 42,
) -> list[Fold]:
    """Build stratified train/val/test indices for every fold.

    The held-out part of each fold is the test set. The validation set is taken
    from the remaining samples, so early stopping and checkpoint selection never
    see the test set.

    Args:
        labels: class index of every sample.
        groups: group id of every sample, such as a subject or a video. Samples of
            one group always stay in the same split. None splits by sample.
        num_folds: number of folds, at least 2.
        seed: random seed of the split.
    """
    labels = np.asarray(labels)
    groups = None if groups is None else np.asarray(groups)

    folds = []
    for rest, test in _split(labels, groups, num_folds, seed):
        rest_groups = None if groups is None else groups[rest]
        inner = _split(labels[rest], rest_groups, max(2, num_folds - 1), seed)
        train, val = next(iter(inner))
        folds.append(Fold(train=rest[train], val=rest[val], test=test))
    return folds
