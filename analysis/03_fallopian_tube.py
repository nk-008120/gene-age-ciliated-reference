#!/usr/bin/env python3
"""The mechanism in a second organ, with no cancer. Paper section 2.5.

Rules frozen before the file was opened:

  * if the dataset has three or more epithelial cell types, the focal
    population is the largest non-ciliated epithelial type and the reference
    is every remaining epithelial type, ciliated included;
  * a donor qualifies with 30 or more focal cells, 30 or more reference cells,
    at least two reference types reaching 30, and at least one ciliated cell.

In this atlas that selects peg cells as focal, ciliated plus secretory as the
reference, and 5 of 17 donors.

Published result: with ciliated -0.1271, without -0.0333, paired change
+0.0938, positive in 5 of 5, 95 percent +0.0747 to +0.1129. Deleting the 544
cilium genes present takes it to +0.0597.

This atlas keeps normalised values in X and raw counts in raw/X, so the
pseudobulk reads raw/X. Usage:

    python 03_fallopian_tube.py /path/to/ft.h5ad
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from scipy import stats

from common import GeneAgeIndex, cilia_gene_set, load_tables, RESULTS
from geneage import (h5ad_pseudobulk, matched_random_deletion, read_obs,
                     read_var_names, shift)

CILIATED = "ciliated epithelial cell"
SECRETORY = "fallopian tube secretory epithelial cell"
FOCAL = "peg cell"
MIN_CELLS = 30
MIN_REF_TYPES = 2


def qualify(obs, min_cells=MIN_CELLS, min_types=MIN_REF_TYPES):
    rows = []
    for donor in sorted(obs.donor_id.unique()):
        counts = obs[obs.donor_id == donor].cell_type.value_counts()
        focal = int(counts.get(FOCAL, 0))
        ref = {c: int(counts.get(c, 0)) for c in (CILIATED, SECRETORY)}
        if (focal >= min_cells and sum(ref.values()) >= min_cells
                and sum(v >= min_cells for v in ref.values()) >= min_types
                and ref[CILIATED] >= 1):
            rows.append(dict(donor=donor, focal=focal, **ref))
    return pd.DataFrame(rows)


def main(h5ad_path: str):
    ages, tau, gmt = load_tables()
    cols = read_obs(h5ad_path, ["donor_id", "cell_type"])
    obs = pd.DataFrame(cols)
    good = qualify(obs)
    print(f"{len(good)} donors qualify\n{good.to_string(index=False)}")

    label = np.asarray([
        f"{d}|{c}" if (d in set(good.donor) and c in (FOCAL, CILIATED, SECRETORY)) else ""
        for d, c in zip(obs.donor_id, obs.cell_type)])
    PB, keys = h5ad_pseudobulk(h5ad_path, label, layer="raw/X")

    index = GeneAgeIndex.build(read_var_names(h5ad_path, raw=True), ages, tau)
    print("\n" + index.describe())

    at = {k: PB[i] for i, k in enumerate(keys)}

    def table(drop=None):
        rows = []
        for d in good.donor:
            focal = at[f"{d}|{FOCAL}"]
            both = at[f"{d}|{CILIATED}"] + at[f"{d}|{SECRETORY}"]
            rows.append(dict(donor=d,
                             with_ciliated=shift(focal, both, index, drop),
                             without_ciliated=shift(focal, at[f"{d}|{SECRETORY}"], index, drop)))
        out = pd.DataFrame(rows)
        out["change"] = out.without_ciliated - out.with_ciliated
        return out

    res = table()
    n, m = len(res), res.change.mean()
    se = res.change.std(ddof=1) / np.sqrt(n)
    lo, hi = m - stats.t.ppf(0.975, n - 1) * se, m + stats.t.ppf(0.975, n - 1) * se
    print(f"\nwith ciliated     {res.with_ciliated.mean():+.4f}")
    print(f"without ciliated  {res.without_ciliated.mean():+.4f}")
    print(f"PAIRED CHANGE     {m:+.4f}  positive {int((res.change > 0).sum())}/{n}"
          f"  95% [{lo:+.4f}, {hi:+.4f}]")

    cil = index.symbol_mask(cilia_gene_set(gmt))
    observed = table(cil).change.mean()
    print(f"\ncilia genes present: {int(cil.sum())}")
    print(f"after deleting them: {observed:+.4f} ({100 * (1 - observed / m):.0f} percent removed)")

    draws = matched_random_deletion(index, cil, lambda d: table(d).change.mean(),
                                    n_draws=200, seed=23)
    print(f"200 matched-random deletions: {draws.mean():+.4f} (sd {draws.std():.4f}), "
          f"range {draws.min():+.4f} to {draws.max():+.4f}; "
          f"at or below the cilia value: {int((draws <= observed).sum())}/200")

    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, "fallopian_tube.csv")
    res.to_csv(path, index=False)
    print(f"\nwrote {path}")
    return res


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
