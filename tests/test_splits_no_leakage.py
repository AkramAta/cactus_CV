"""Tests ensuring child-wise CV splitting never leaks child IDs across folds."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cactus_cv.modeling.splits import make_child_wise_folds


def test_child_wise_folds_zero_overlap() -> None:
    children = [f"C{i:02d}" for i in range(12) for _ in range(5)]
    y = [i % 2 for i in range(12) for _ in range(5)]
    folds = make_child_wise_folds(children, y, n_splits=4, random_state=42)
    assert len(folds) == 4

    g = np.asarray(children)
    seen_val = set()
    for tr, va in folds:
        tr_set = set(g[tr].tolist())
        va_set = set(g[va].tolist())
        assert tr_set.isdisjoint(va_set)
        seen_val |= va_set
    assert seen_val == set(children)


def test_child_wise_folds_requires_two_children() -> None:
    with pytest.raises(ValueError):
        make_child_wise_folds(["C01"] * 10, [0, 1] * 5, n_splits=3)
