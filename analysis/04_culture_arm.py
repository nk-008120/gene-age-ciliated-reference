#!/usr/bin/env python3
"""The culture arm. Paper sections 2.7 to 2.9.

Eighteen laboratories, non-cancer human cells stimulated to divide. Unlike a
tumour-against-normal comparison this design holds composition fixed by
construction: the two states are the same cells before and after stimulation.
That is why it is the arm the paper leans on for the proliferation claim.

The unit of analysis is the laboratory, and laboratories are clustered by cell
lineage, because ten of the eighteen are fibroblast work and treating them as
independent would understate the uncertainty. Intervals use CR2 with
Bell-McCaffrey degrees of freedom; the p-value inverts a restricted wild
cluster bootstrap with Webb six-point weights over all 6**G weight vectors.
With six lineages that is 46,656 vectors, enumerated in full, so the p-value
has no simulation error.

Published results reproduced here:

  headline shift over 18 laboratories      +0.2314, positive in 18 of 18
  matched null over 17 laboratories        +0.2181
  tissue-specificity-only null             +0.2316
  retention of the matched over tau-only    0.942
  wild cluster bootstrap p                  0.0172

What this script does NOT cover, and the README says so: the per-laboratory
shift is read from the entry table rather than recomputed from the raw series,
and the gene-set deletion table of section 2.8 needs both arms of each
laboratory, which the derived files here do not carry. Neither is computed in
this deposit.

Usage:  python 04_culture_arm.py [lab_meta.csv] [retention.csv]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from scipy import stats

from common import DATA, RESULTS
from geneage import cr2, wild_cluster_mean_pvalue


def main(meta_path: str, retention_path: str):
    meta = pd.read_csv(meta_path)
    ret = pd.read_csv(retention_path)

    shift = meta["shift"].to_numpy(dtype=float)
    lineage = meta["lineage"].to_numpy()
    n = len(shift)
    print(f"{n} laboratories, {len(set(lineage))} lineages")
    for lin, k in meta["lineage"].value_counts().items():
        print(f"   {lin:<18} {k}")

    print(f"\nheadline shift   {shift.mean():+.4f}  "
          f"positive {int((shift > 0).sum())}/{n}")

    X = np.ones((n, 1))
    beta, vcov, df = cr2(X, shift, lineage)
    se = float(np.sqrt(vcov[0, 0]))
    crit = stats.t.ppf(0.975, df)
    print(f"clustered on lineage: SE {se:.4f}, Bell-McCaffrey df {df:.2f}, "
          f"95% [{beta[0] - crit * se:+.4f}, {beta[0] + crit * se:+.4f}]")

    print(f"\nmatched null over {len(ret)} laboratories")
    print(f"   tissue-specificity-only    {ret['tau_only'].mean():+.4f}")
    print(f"   matched (tau x expression) {ret['matched'].mean():+.4f}")
    print(f"   retention, ratio of means  {ret['matched'].mean() / ret['tau_only'].mean():.4f}")
    print(f"   retention, mean of ratios  {ret['retention'].mean():.4f}")

    # The p the paper reports is for the matched shift, the conservative of
    # the two series, over the 17 laboratories the matched null covers.
    merged = ret.merge(meta[["lab", "lineage"]], on="lab", how="left")
    t_obs, p, n_vec = wild_cluster_mean_pvalue(
        merged["matched"].to_numpy(float), merged["lineage"].to_numpy())
    print(f"\nwild cluster bootstrap on the matched shift, {len(merged)} laboratories")
    print(f"   t {t_obs:.4f}, p {p:.6f}, "
          f"{round(p * (1 + n_vec) - 1):,} of {n_vec:,} weight vectors exceed")
    t2, p2, _ = wild_cluster_mean_pvalue(shift, lineage)
    print(f"   same test on the raw shift, {n} laboratories: "
          f"t {t2:.4f}, p {p2:.6f}")

    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, "culture_arm.csv")
    meta[["lab", "lineage", "series", "line", "cells", "stop", "n", "shift"]].to_csv(path, index=False)
    print(f"\nwrote {path}")
    return meta, ret


if __name__ == "__main__":
    d = os.path.join(DATA, "derived")
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(d, "lab_meta.csv"),
         sys.argv[2] if len(sys.argv) > 2 else os.path.join(d, "retention.csv"))
