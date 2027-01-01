#!/usr/bin/env python3
"""Is the removal result an artefact of the gene filter? Paper section 2.3.

The published sweep is `S20_removal_across_filters.csv`. **This script does not
reproduce it, and is not meant to.** Two reasons, both recorded in the README's
gap list:

  1. S20 was computed under the subsampling and depth-thinning design, 40 seeds,
     which is not in this deposit (supplementary S14.3). This script uses the
     deposit's own unsubsampled estimator, the one behind section 2.1.
  2. Two of S20's filters are built on a base it calls "homology complete",
     15,661 genes. That base cannot be rebuilt from the deposited tables. The
     two readings that look right, `source == "Trigos2017"` and an integer
     phylostratigraphic rank, give 15,123 and 15,128. Neither is 15,661, and
     guessing a third would be fitting the filter to the answer.

What this script does instead is answer the question section 2.3 actually asks:
does the removal result survive changing the gene set? It sweeps the expression
filters, which are definable, on the deposit's own design, and reports the same
four quantities S20 reports.

Expression is pooled within each arm across the eight patients, summed counts to
CPM over the genes the index retains, and the filter is then applied as a
deletion mask so the estimator re-normalises rather than masks.

Usage:  python 06_filter_sweep.py [path/to/sc_pseudobulk.npz]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from common import RESULTS
# 01_discovery_lung.py is not an importable module name, so its three helpers
# are loaded by path rather than copied, which keeps one definition of each.
import importlib.util as _ilu

_spec = _ilu.spec_from_file_location(
    "discovery_lung", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   "01_discovery_lung.py"))
_d = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_d)

build, paired_change, table = _d.build, _d.paired_change, _d.table
PATIENTS, TUMOUR, REFERENCE = _d.PATIENTS, _d.TUMOUR, _d.REFERENCE

FILTERS = (
    ("all genes with an age and tau", None, None),
    ("cpm>0.5 either arm", 0.5, "either"),
    ("cpm>1 both arms", 1.0, "both"),
    ("cpm>5 both arms", 5.0, "both"),
)


def arm_cpm(rows, index):
    """Pooled CPM in each arm, over the genes the index retains."""
    tum = np.sum([rows[f"{p}|{TUMOUR}"] for p in PATIENTS], axis=0)
    ref = np.sum([rows[f"{p}|{c}"] for p in PATIENTS for c in REFERENCE
                  if f"{p}|{c}" in rows], axis=0)
    return (1e6 * tum / tum.sum(), 1e6 * ref / ref.sum())


def keep_mask(tum_cpm, ref_cpm, threshold, how):
    if threshold is None:
        return np.ones(len(tum_cpm), dtype=bool)
    if how == "either":
        return (tum_cpm > threshold) | (ref_cpm > threshold)
    return (tum_cpm > threshold) & (ref_cpm > threshold)


def ciliated_share(pseudobulk):
    """Ciliated cells as a percent of the patient's normal cells, as in S11."""
    z = np.load(pseudobulk, allow_pickle=True)
    n = {str(k): int(c) for k, c in zip(z["keys"], z["ncells"])}
    out = {}
    for p in PATIENTS:
        normal = sum(n.get(f"{p}|{c}", 0) for c in REFERENCE)
        out[p] = 100.0 * n.get(f"{p}|Ciliated", 0) / normal if normal else np.nan
    return out


# S20 reports an exact sign-flip p of 2/2**7 on four of its five rows, which
# implies eight patients with one structural zero. Which patient is the zero,
# and on what ground, is not recorded in the deposited tables, and a convention
# invented here would be a guess dressed as a result. This script therefore
# reports the counts the p-value is computed from and leaves the p to the paper.


def main(pseudobulk: str):
    index, rows = build(pseudobulk)
    tum_cpm, ref_cpm = arm_cpm(rows, index)
    share = ciliated_share(pseudobulk)
    pct = np.array([share[p] for p in PATIENTS])

    out = []
    for name, thr, how in FILTERS:
        keep = keep_mask(tum_cpm, ref_cpm, thr, how)
        drop = None if keep.all() else ~keep
        change, a, b = paired_change(rows, index, drop=drop)
        ch = np.array([change[p] for p in PATIENTS])
        wa = np.array([a[p] for p in PATIENTS])
        wo = np.array([b[p] for p in PATIENTS])
        r = float(np.corrcoef(pct, ch)[0, 1])
        out.append(dict(filter=name, genes=int(keep.sum()), n=len(PATIENTS),
                        with_cil=float(wa.mean()), without_cil=float(wo.mean()),
                        change=float(ch.mean()),
                        neg_with=int((wa < 0).sum()), neg_without=int((wo < 0).sum()),
                        pos_change=int((ch > 0).sum()), r=r))
        print(f"{name:32s} {int(keep.sum()):6d} genes  "
              f"with {wa.mean():+.4f}  without {wo.mean():+.4f}  "
              f"change {ch.mean():+.4f}  neg {int((wa < 0).sum())} then "
              f"{int((wo < 0).sum())}  up in {int((ch > 0).sum())}/8  r {r:+.3f}")

    df = pd.DataFrame(out)
    print(f"\nchange ranges {df['change'].min():+.4f} to {df['change'].max():+.4f}; "
          f"dose-response r {df['r'].min():+.2f} to {df['r'].max():+.2f}; "
          f"mean positive in {int((df['change'] > 0).sum())} of {len(df)} filters")
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, "filter_sweep.csv")
    df.to_csv(path, index=False)
    print(f"wrote {path}")
    return df


if __name__ == "__main__":
    from common import DATA
    default = os.path.join(DATA, "derived", "sc_pseudobulk.npz")
    main(sys.argv[1] if len(sys.argv) > 1 else default)
