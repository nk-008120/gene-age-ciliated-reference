#!/usr/bin/env python3
"""The discovery analysis in lung. Paper sections 2.1 and 2.2.

Eight patients from GSE131907. Tumour epithelium is scored against a reference
of the patient's own normal epithelial types, and the question is what happens
when one of those types is taken out of the reference and nothing else
changes.

Published results, all reproduced by this script:

  with ciliated cells in the reference   -0.0581, negative in 8 of 8
  without them                           +0.0431
  paired change                          +0.1012
  deleting 530 cilium genes              change falls to +0.0505
  200 matched-random deletions           +0.1039 (sd 0.0015), 0 of 200 as low
  removing AT1 instead                   -0.0105
  removing AT2 instead                   -0.0322
  removing Club instead                  -0.0144

AT2 is between a fifth and 95 percent of the reference depending on the
patient, and removing it moves the estimate the other way, which is why the
paper says the effect is one cell-type-restricted programme and not
composition as such.

This dataset is keyed by HGNC symbol, so the gene context is built with
`GeneAgeIndex.from_symbols` from the files named in data/README.md. It
reproduces the frozen 16,806-gene context exactly, in the same order.

Usage:  python 01_discovery_lung.py [path/to/sc_pseudobulk.npz]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from scipy import stats

from common import DATA, GO_GMT, RESULTS
from geneage import (GeneAgeIndex, cilia_gene_set, matched_random_deletion,
                     read_gmt, shift, symbol_age, symbol_tau)

PATIENTS = ["06", "18", "19", "20", "28", "30", "31", "34"]
TUMOUR = "tumourEpi"
REFERENCE = ("AT1", "AT2", "Ciliated", "Club")
MOTILE_PATTERN = r"MOTILE_CILIUM|CILIUM_MOVEMENT|AXONEM|CILIARY_BEAT"


def build(pseudobulk: str):
    z = np.load(pseudobulk, allow_pickle=True)
    PB, genes, keys = z["PB"], z["genes"], z["keys"]
    tau = symbol_tau(os.path.join(DATA, "sources", "hgnc_complete_set.txt"),
                     os.path.join(DATA, "derived", "tau.pkl"))
    age = symbol_age(os.path.join(DATA, "derived", "allX.npz"))
    index = GeneAgeIndex.from_symbols(genes, age, tau)
    rows = {k: PB[index.keep, i] for i, k in enumerate(keys)}
    return index, rows


def table(rows, index, types=REFERENCE, drop=None, patients=PATIENTS):
    out = {}
    for p in patients:
        tumour = rows[f"{p}|{TUMOUR}"]
        ref = np.sum([rows[f"{p}|{c}"] for c in types if f"{p}|{c}" in rows], axis=0)
        out[p] = shift(tumour, ref, index, drop)
    return out


def paired_change(rows, index, drop=None, without="Ciliated"):
    a = table(rows, index, REFERENCE, drop)
    b = table(rows, index, tuple(c for c in REFERENCE if c != without), drop)
    return {p: b[p] - a[p] for p in a}, a, b


def main(pseudobulk: str):
    index, rows = build(pseudobulk)
    print(f"{len(index)} genes measured; old block {int(index.old.sum())}, "
          f"young block {int(index.young.sum())}")

    change, a, b = paired_change(rows, index)
    m = float(np.mean(list(change.values())))
    vals = np.array(list(change.values()))
    se = vals.std(ddof=1) / np.sqrt(len(vals))
    t90 = stats.t.ppf(0.95, len(vals) - 1)
    t95 = stats.t.ppf(0.975, len(vals) - 1)
    print(f"\nwith ciliated     {np.mean(list(a.values())):+.4f}  "
          f"negative {sum(v < 0 for v in a.values())}/{len(a)}")
    print(f"without ciliated  {np.mean(list(b.values())):+.4f}  "
          f"negative {sum(v < 0 for v in b.values())}/{len(b)}")
    print(f"PAIRED CHANGE     {m:+.4f}  "
          f"90% [{m - t90 * se:+.4f}, {m + t90 * se:+.4f}]  "
          f"95% [{m - t95 * se:+.4f}, {m + t95 * se:+.4f}]")

    print("\nremoving each other type instead:")
    for c in ("AT1", "AT2", "Club"):
        other, _, _ = paired_change(rows, index, without=c)
        print(f"  without {c:<9} {np.mean(list(other.values())):+.4f}")

    gmt = read_gmt(GO_GMT)
    cil = index.symbol_mask(cilia_gene_set(gmt))
    motile = index.symbol_mask(cilia_gene_set(gmt, MOTILE_PATTERN))
    for name, mask in (("cilium, axoneme, dynein", cil), ("motile cilium only", motile)):
        after, _, _ = paired_change(rows, index, drop=mask)
        v = float(np.mean(list(after.values())))
        print(f"\ndeleting {int(mask.sum())} genes ({name}): change {v:+.4f} "
              f"({100 * (1 - v / m):.0f} percent removed)")

    observed = float(np.mean(list(paired_change(rows, index, drop=cil)[0].values())))
    draws = matched_random_deletion(
        index, cil,
        lambda d: float(np.mean(list(paired_change(rows, index, drop=d)[0].values()))),
        n_draws=200, seed=7)
    print(f"\n200 matched-random deletions of {int(cil.sum())} genes: "
          f"{draws.mean():+.4f} (sd {draws.std():.4f}), "
          f"range {draws.min():+.4f} to {draws.max():+.4f}")
    print(f"at or below the cilia value: {int((draws <= observed).sum())}/200")

    os.makedirs(RESULTS, exist_ok=True)
    out = pd.DataFrame(dict(patient=PATIENTS,
                            with_ciliated=[a[p] for p in PATIENTS],
                            without_ciliated=[b[p] for p in PATIENTS],
                            change=[change[p] for p in PATIENTS]))
    path = os.path.join(RESULTS, "discovery_lung.csv")
    out.to_csv(path, index=False)
    print(f"\nwrote {path}")
    return out


if __name__ == "__main__":
    default = os.path.join(DATA, "derived", "sc_pseudobulk.npz")
    main(sys.argv[1] if len(sys.argv) > 1 else default)
