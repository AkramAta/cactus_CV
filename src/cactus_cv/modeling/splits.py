"""Strict child-wise cross-validation splitting (prevents identity leakage)."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold


def make_child_wise_folds(
    groups: np.ndarray | list[str],
    y: np.ndarray | list[int] | list[str],
    n_splits: int = 5,
    shuffle: bool = True,
    random_state: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate train/val index splits where NO child appears on both sides.

    WHY:
      If clips or camera angles of the same child appear in both train and test,
      a model memorizes body proportions or camera framing and scores artificially
      high. ``assert set(train_groups).isdisjoint(set(val_groups))`` guarantees
      zero leakage programmatically.
    """
    g_arr = np.asarray(groups)
    y_arr = np.asarray(y)
    n_unique_groups = len(set(g_arr.tolist()))
    if n_unique_groups < 2:
        raise ValueError(f"Need at least 2 unique children to split; got {n_unique_groups}.")
    effective_splits = min(n_splits, n_unique_groups)

    try:
        splitter = StratifiedGroupKFold(
            n_splits=effective_splits,
            shuffle=shuffle,
            random_state=random_state if shuffle else None,
        )
        folds = list(splitter.split(np.zeros(len(y_arr)), y_arr, g_arr))
    except Exception:
        splitter = GroupKFold(n_splits=effective_splits)
        folds = list(splitter.split(np.zeros(len(y_arr)), y_arr, g_arr))

    for fold_idx, (tr, va) in enumerate(folds):
        tr_children = set(g_arr[tr].tolist())
        va_children = set(g_arr[va].tolist())
        overlap = tr_children & va_children
        assert not overlap, f"DATA LEAKAGE detected in fold {fold_idx}: overlapping children {overlap}"

    return folds
