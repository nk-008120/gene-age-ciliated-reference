#!/usr/bin/env python3
"""The depth-matched control between the two arms. Paper section 2.4.

The two arms of the lung comparison are not matched on library depth. Across the
eight discovery patients the tumour pseudobulk total runs from 0.65 to 8.43 times
the pooled normal total, and it runs in both directions. Counts per million remove
the scale but not its consequences: the +1 in log2(CPM+1) shrinks a shallow
library's low-expressed genes harder than a deep one's, and young genes are the
low-expressed ones.

This step matches the arms and recomputes. For each patient the deeper arm is
thinned to the other arm's total by a single multinomial draw, both arms are then
renormalised, and the estimator runs unchanged. The matching is done separately
for the with-ciliated and without-ciliated comparisons, because each has its own
normal arm.

Published result, reproduced by this script:

  native paired change     +0.1043
  depth-matched            +0.1041   (50 seeds)
  retained                 99.8 percent
  arm drift                under 0.0015 either way

Writes results/depth_matched.csv, which 05_figures.py draws as figure 4.

Usage:  python 07_depth_matched.py [path/to/sc_pseudobulk.npz] [--seeds 50]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from common import DATA, RESULTS
from geneage import GeneAgeIndex, shift, symbol_age, symbol_tau

PATIENTS = ["06", "18", "19", "20", "28", "30", "31", "34"]
TUMOUR = "tumourEpi"
REFERENCE = ("AT1", "AT2", "Ciliated", "Club")
WITHOUT = tuple(c for c in REFERENCE if c != "Ciliated")


def build(pseudobulk: str):
    z = np.load(pseudobulk, allow_pickle=True)
    PB, genes, keys = z["PB"], z["genes"], z["keys"]
    tau = symbol_tau(os.path.join(DATA, "sources", "hgnc_complete_set.txt"),
                     os.path.join(DATA, "derived", "tau.pkl"))
    age = symbol_age(os.path.join(DATA, "derived", "allX.npz"))
    index = GeneAgeIndex.from_symbols(genes, age, tau)
    rows = {k: PB[index.keep, i] for i, k in enumerate(keys)}
    return index, rows


def reference(rows, patient, types):
    return np.sum([rows[f"{patient}|{c}"] for c in types
                   if f"{patient}|{c}" in rows], axis=0)


def thin(counts, target, rng):
    """One multinomial draw down to `target` total counts. A no-op if already shallower."""
    total = counts.sum()
    if total <= target:
        return counts.astype(float)
    return rng.multinomial(int(target), counts / total).astype(float)


def matched_pair(tumour, normal, rng):
    target = min(tumour.sum(), normal.sum())
    return thin(tumour, target, rng), thin(normal, target, rng)


def main(pseudobulk: str, seeds: int = 50):
    index, rows = build(pseudobulk)
    print(f"{len(index)} genes measured")

    out = []
    for p in PATIENTS:
        tumour = rows[f"{p}|{TUMOUR}"]
        full = reference(rows, p, REFERENCE)
        nocil = reference(rows, p, WITHOUT)
        native = shift(tumour, nocil, index) - shift(tumour, full, index)

        draws = []
        for s in range(seeds):
            rng = np.random.default_rng(s)
            tf, nf = matched_pair(tumour, full, rng)
            tn, nn = matched_pair(tumour, nocil, rng)
            draws.append(shift(tn, nn, index) - shift(tf, nf, index))
        draws = np.asarray(draws)

        out.append({
            "patient": p,
            "tumour_library": int(tumour.sum()),
            "normal_library": int(full.sum()),
            "depth_ratio": round(float(tumour.sum() / full.sum()), 4),
            "native_change": round(float(native), 6),
            "matched_change": round(float(draws.mean()), 6),
            "matched_sd": round(float(draws.std(ddof=1)), 6),
        })

    d = pd.DataFrame(out)
    nat, mat = d.native_change.mean(), d.matched_change.mean()
    print(f"\ndepth ratio spans {d.depth_ratio.min():.2f} to {d.depth_ratio.max():.2f}, "
          f"{int((d.depth_ratio < 1).sum())} of {len(d)} with the deeper normal arm")
    print(f"native paired change  {nat:+.4f}")
    print(f"depth-matched         {mat:+.4f}   ({seeds} seeds)")
    print(f"RETAINED              {100 * mat / nat:.1f} percent")
    print(f"per-patient sd        {d.matched_sd.min():.4f} to {d.matched_sd.max():.4f}")

    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, "depth_matched.csv")
    d.to_csv(path, index=False)
    print(f"\nwrote {path}")

    print("\nWhat this bounds, and what it does not. A multinomial draw preserves "
          "expected counts per million exactly, so it equalises sampling noise "
          "rather than removing a systematic bias. Real shallow libraries are "
          "overdispersed with different dropout structure, which makes this the "
          "favourable case. And it operates on pseudobulk, where per-cell depth and "
          "cell number are confounded; the cell-level control would thin every cell "
          "to a common count before summing, which the deposited pseudobulk does "
          "not support.")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pseudobulk", nargs="?",
                    default=os.path.join(DATA, "derived", "sc_pseudobulk.npz"),
                    help="path to sc_pseudobulk.npz")
    ap.add_argument("--seeds", type=int, default=50,
                    help="number of multinomial draws per patient (default 50)")
    a = ap.parse_args()
    main(a.pseudobulk, a.seeds)
