#!/usr/bin/env python3
"""Build the lung atlas pseudobulk. One streaming pass over a 13 GB file.

Applies the rules frozen before the atlas was opened, in this order:

  1. drop every cell from the discovery cohort, Kim_Lee_2020 (= GSE131907);
  2. keep lung tissue;
  3. malignant cells are the atlas authors' `cell_type_major == "Tumor cells"`,
     written out under the label "tumour";
  4. the reference is the authors' own epithelial annotation, from
     tumour-adjacent normal samples;
  5. a donor is kept with a malignant group of 30 or more cells, at least two
     reference types of 30 or more cells, and at least one ciliated cell.

**The 30-cell threshold does not apply to the ciliated group.** The frozen rule
required 30 cells of each of two reference types; it did not require 30 ciliated
cells (supplementary S24.4). An earlier version of this file applied the
threshold to every group before the donor check, which drops the ciliated group
of a donor who has few ciliated cells and then fails that donor for having no
ciliated group. It would have yielded 7 donors with a mean change of +0.212,
not the published 13 at +0.160: six of the published donors carry 5, 6, 17, 18,
20 and 27 ciliated cells. That was a bug in this script, not in the paper, and
`tests/test_reproduces_paper.py::test_luca_donor_set_follows_the_frozen_rule`
now pins the donor set so it cannot come back silently.

One ambiguity the frozen wording leaves open: whether a large ciliated group may
itself count towards the two reference types reaching 30. It is read here as
yes, because ciliated cells are one of the four reference types. The reading
cannot change which donors qualify unless some donor has ciliated plus only one
other type at 30, and no donor in the published set does.

Writes PB (groups x genes, summed counts), keys ("donor|cell type"), genes
and counts. Takes about 20 minutes and a few hundred megabytes of memory.

Usage:  python 00_build_pseudobulk_luca.py /path/to/luca_core_atlas.h5ad out.npz
        python 00_build_pseudobulk_luca.py /path/to/atlas.h5ad --dry-run

`--dry-run` reads the cell annotation only, prints the qualifying donors and
stops before the 20-minute pseudobulk pass. Use it to check the rule against
the published donor list without rebuilding anything.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np

from geneage import h5ad_pseudobulk, read_obs, read_var_names

DISCOVERY_COHORT = "Kim_Lee_2020"
MIN_CELLS = 30
MIN_REF_TYPES = 2
EPITHELIAL = ("Alveolar cell type 1", "Alveolar cell type 2", "Ciliated", "Club")
CILIATED = "Ciliated"
MALIGNANT_IN_ATLAS = "Tumor cells"


def main(h5ad_path: str, out_path: str = "luca_pb.npz", dry_run: bool = False):
    o = read_obs(h5ad_path, ["dataset", "tissue", "cell_type_major", "origin", "patient"])
    keep = (o["dataset"] != DISCOVERY_COHORT) & (o["tissue"] == "lung")
    is_tumour = keep & (o["cell_type_major"] == MALIGNANT_IN_ATLAS)
    is_ref = keep & np.isin(o["cell_type_major"], EPITHELIAL) & (o["origin"] == "normal_adjacent")

    label = np.full(len(keep), "", dtype=object)
    label[is_tumour] = np.char.add(o["patient"][is_tumour], "|tumour")
    label[is_ref] = np.char.add(np.char.add(o["patient"][is_ref], "|"),
                                o["cell_type_major"][is_ref])

    counts = {}
    for x in label:
        if x:
            counts[x] = counts.get(x, 0) + 1
    # Keep every ciliated group whatever its size; apply the threshold to the
    # rest. See the docstring: the frozen rule did not require 30 ciliated cells.
    label = np.asarray([x if (counts.get(x, 0) >= MIN_CELLS
                              or x.endswith("|" + CILIATED)) else ""
                        for x in label])

    donors = {}
    for k in set(label) - {""}:
        d, _, c = k.partition("|")
        donors.setdefault(d, set()).add(c)
    good = set()
    for d, cs in donors.items():
        if "tumour" not in cs or counts.get(f"{d}|tumour", 0) < MIN_CELLS:
            continue
        if CILIATED not in cs:
            continue
        big_refs = sum(1 for c in cs
                       if c != "tumour" and counts.get(f"{d}|{c}", 0) >= MIN_CELLS)
        if big_refs >= MIN_REF_TYPES:
            good.add(d)
    label = np.asarray([x if x.partition("|")[0] in good else "" for x in label])
    print(f"{len(good)} donors qualify: {sorted(good)}")
    thin = sorted((d, counts.get(f"{d}|{CILIATED}", 0)) for d in good
                  if counts.get(f"{d}|{CILIATED}", 0) < MIN_CELLS)
    if thin:
        print(f"  of these, {len(thin)} have fewer than {MIN_CELLS} ciliated "
              f"cells and are kept by the frozen rule: "
              + ", ".join(f"{d} ({n})" for d, n in thin))
    if dry_run:
        return sorted(good)

    PB, keys = h5ad_pseudobulk(h5ad_path, label, layer="layers/count")
    genes = read_var_names(h5ad_path)
    np.savez_compressed(out_path, PB=PB, keys=np.asarray(keys), genes=genes,
                        counts=np.asarray([counts[k] for k in keys]))
    print(f"wrote {out_path}: {PB.shape[0]} groups x {PB.shape[1]} genes")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    args = sys.argv[1:]
    dry = "--dry-run" in args
    args = [a for a in args if a != "--dry-run"]
    main(args[0], args[1] if len(args) > 1 else "luca_pb.npz", dry_run=dry)
