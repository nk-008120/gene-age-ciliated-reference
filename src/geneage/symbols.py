"""Symbol-keyed age and tissue-specificity tables.

The lung discovery dataset is keyed by HGNC symbol rather than Ensembl id, and
the gene-age source it was built against is symbol-keyed too. These loaders
rebuild exactly the gene context that analysis used, from files listed in
data/README.md, so no frozen pickle is needed.

Where several Ensembl ids map to one symbol the first wins, which is the rule
the original analysis used; changing it changes which genes are measured.
"""
from __future__ import annotations

import csv
import pickle

import numpy as np


def symbol_tau(hgnc_path: str, tau_path: str) -> dict[str, float]:
    """Tissue specificity per HGNC symbol, via the Ensembl-to-symbol map."""
    e2s = {r["ensembl_gene_id"]: r["symbol"]
           for r in csv.DictReader(open(hgnc_path, encoding="utf-8"), delimiter="\t")
           if r["ensembl_gene_id"] and r["symbol"]}
    raw = pickle.load(open(tau_path, "rb"))
    out: dict[str, float] = {}
    for ens, v in raw.items():
        sym = e2s.get(ens)
        val = float(v[0]) if isinstance(v, tuple) else float(v)
        if sym and np.isfinite(val):
            out.setdefault(sym, val)
    return out


def symbol_age(allx_path: str) -> dict[str, float]:
    """Phylostratum per HGNC symbol, from the project's symbol-keyed table."""
    z = np.load(allx_path, allow_pickle=True)
    return {str(s): float(a) for s, a in zip(z["sy"], z["A"])}
