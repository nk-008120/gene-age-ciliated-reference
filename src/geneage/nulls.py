"""Null distributions.

Two are used in the paper and they answer different questions.

`matched_random_deletion` asks whether the cilium gene set is special. It
deletes a random set of the same size, matched cell by cell on tau bin and age
block, so the comparison holds constant everything the estimator is sensitive
to except which genes the set contains. This is the null behind every "none of
200 random deletions reaches the cilia value" statement.

`matched_label_null` asks whether a shift is larger than label noise. It
permutes gene-age labels within joint bins of tau and expression, so the
permuted labels keep the marginal relationship between age, breadth and
abundance. It is the null behind the matched cultured shift.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from .estimator import GeneAgeIndex


def _strata_id(index: GeneAgeIndex) -> np.ndarray:
    """One integer per gene combining its tau bin and its age block."""
    return index.bins * 3 + (index.old.astype(int) * 1 + index.young.astype(int) * 2)


def matched_random_deletion(index: GeneAgeIndex, target: np.ndarray,
                            statistic: Callable[[np.ndarray], float],
                            n_draws: int = 200,
                            seed: int = 0) -> np.ndarray:
    """Statistic under random deletions matched to `target` on tau and age.

    `target` is a bool mask over kept genes: the set actually deleted.
    `statistic` takes a bool deletion mask and returns a float, usually a
    closure over the donors being summarised.

    Returns the array of `n_draws` values. Compare the observed statistic
    against it; the paper reports the count at or below the observed value.
    """
    rng = np.random.default_rng(seed)
    sid = _strata_id(index)
    target = np.asarray(target, dtype=bool)
    want = {int(s): int((sid[target] == s).sum()) for s in np.unique(sid[target])}

    out = np.empty(n_draws, dtype=float)
    for i in range(n_draws):
        pick = np.zeros(len(index), dtype=bool)
        for s, k in want.items():
            pool = np.where((sid == s) & ~target)[0]
            if len(pool):
                pick[rng.choice(pool, min(k, len(pool)), replace=False)] = True
        out[i] = statistic(pick)
    return out


def matched_label_null(index: GeneAgeIndex, expression: np.ndarray,
                       statistic: Callable[[np.ndarray, np.ndarray], float],
                       n_draws: int = 200, n_expr_bins: int = 10,
                       seed: int = 0) -> np.ndarray:
    """Statistic under gene-age labels permuted within tau x expression bins.

    `expression` is a per-gene abundance used only to form the bins, usually
    the mean CPM across the samples in play. `statistic` takes permuted
    (old, young) bool masks and returns a float.
    """
    rng = np.random.default_rng(seed)
    e = np.asarray(expression, dtype=float)
    edges = np.quantile(e, np.linspace(0, 1, n_expr_bins + 1)[1:-1])
    ebin = np.clip(np.searchsorted(edges, e), 0, n_expr_bins - 1)
    joint = index.bins * n_expr_bins + ebin

    out = np.empty(n_draws, dtype=float)
    for i in range(n_draws):
        old = np.zeros(len(index), dtype=bool)
        young = np.zeros(len(index), dtype=bool)
        for j in np.unique(joint):
            m = np.where(joint == j)[0]
            labels = np.concatenate([
                np.full(int(index.old[m].sum()), 1),
                np.full(int(index.young[m].sum()), 2),
                np.zeros(len(m) - int(index.old[m].sum()) - int(index.young[m].sum()), dtype=int),
            ])
            rng.shuffle(labels)
            old[m[labels == 1]] = True
            young[m[labels == 2]] = True
        out[i] = statistic(old, young)
    return out
