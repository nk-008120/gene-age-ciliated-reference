#!/usr/bin/env python3
"""Out-of-sample replication in the lung cancer atlas. Paper section 2.3.

Rules were fixed before the atlas was opened and are reproduced here verbatim:

  * exclude every sample from the discovery cohort (Kim_Lee_2020 = GSE131907);
  * keep lung tissue;
  * the normal reference is the atlas authors' own epithelial annotation,
    drawn from tumour-adjacent normal samples;
  * tumour cells are the atlas authors' malignant annotation;
  * a donor qualifies with at least 30 cells in the focal population, at least
    30 in the reference, and at least two reference types reaching 30.

Published result: 13 donors, with ciliated -0.0029, without +0.1571, paired
change +0.1600, positive in 13 of 13.

Input is the pseudobulk built by 00_build_pseudobulk.py, which does the
streaming pass over the 13 GB atlas once.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from scipy import stats

from common import GeneAgeIndex, cilia_gene_set, load_tables, RESULTS

CILIATED = "Ciliated"
MALIGNANT = "tumour"      # as written by 00_build_pseudobulk_luca.py
MIN_TYPES = 2             # reference types reaching the cell minimum

# The 30-cell minimums are applied by the builder, which is the only step that
# sees per-group cell counts. This script applies the structural rules: a
# donor needs a malignant group, a ciliated group and at least MIN_TYPES
# reference types. Running it on a pseudobulk built with different minimums
# reproduces that sweep instead, which is how table S24's rows were made.


def donors_and_shift(PB, keys, index, drop=None):
    from geneage import shift
    by_donor = {}
    for i, k in enumerate(keys):
        donor, _, ctype = k.partition("|")
        by_donor.setdefault(donor, {})[ctype] = PB[i]

    rows = []
    for donor, parts in sorted(by_donor.items()):
        if MALIGNANT not in parts:
            continue
        ref = {c: v for c, v in parts.items() if c != MALIGNANT}
        if len(ref) < MIN_TYPES or CILIATED not in ref:
            continue
        tumour = parts[MALIGNANT]
        with_cil = np.sum(list(ref.values()), axis=0)
        without = np.sum([v for c, v in ref.items() if c != CILIATED], axis=0)
        rows.append(dict(
            donor=donor,
            with_ciliated=shift(tumour, with_cil, index, drop),
            without_ciliated=shift(tumour, without, index, drop),
        ))
    out = pd.DataFrame(rows)
    out["change"] = out.without_ciliated - out.with_ciliated
    return out


def main(pseudobulk="luca_pb.npz"):
    ages, tau, gmt = load_tables()
    z = np.load(pseudobulk, allow_pickle=True)
    PB, keys, genes = z["PB"], z["keys"], z["genes"]
    index = GeneAgeIndex.build(genes, ages, tau)
    print(index.describe())

    res = donors_and_shift(PB, keys, index)
    n = len(res)
    m = res.change.mean()
    se = res.change.std(ddof=1) / np.sqrt(n)
    lo, hi = m - stats.t.ppf(0.975, n - 1) * se, m + stats.t.ppf(0.975, n - 1) * se
    w = stats.wilcoxon(res.change)

    print(f"\ndonors {n}")
    print(f"with ciliated     {res.with_ciliated.mean():+.4f}")
    print(f"without ciliated  {res.without_ciliated.mean():+.4f}")
    print(f"PAIRED CHANGE     {m:+.4f}  positive {int((res.change > 0).sum())}/{n}"
          f"  95% [{lo:+.4f}, {hi:+.4f}]  Wilcoxon p = {w.pvalue:.5f}")

    cil = index.symbol_mask(cilia_gene_set(gmt))
    after = donors_and_shift(PB, keys, index, drop=cil).change.mean()
    print(f"\ncilia genes in measurement: {int(cil.sum())}")
    print(f"change after deleting them: {after:+.4f} "
          f"({100 * (1 - after / m):.0f} percent removed)")

    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, "luca_replication.csv")
    res.to_csv(path, index=False)
    print(f"\nwrote {path}")
    return res


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "luca_pb.npz")
