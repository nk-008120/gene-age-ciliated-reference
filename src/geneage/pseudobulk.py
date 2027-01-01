"""Pseudobulk from a single-cell h5ad without loading the matrix.

The atlases used here are 1.6 to 13 GB on disk. Summing counts per
(donor, cell type) group by streaming the CSR blocks keeps peak memory at a
few hundred megabytes, which is what makes the analysis runnable on an
ordinary machine. Counts are summed, never averaged: the estimator takes
summed counts and normalises them itself.
"""
from __future__ import annotations

import numpy as np

try:
    import h5py
except ImportError:  # pragma: no cover
    h5py = None

BLOCK = 20_000


def h5ad_pseudobulk(path: str, labels, layer: str = "layers/count",
                    block: int = BLOCK):
    """Sum counts per group label, streaming the matrix.

    `labels` is one label per cell, in file order; cells whose label is None or
    "" are skipped. `layer` is the HDF5 path to a CSR group holding `data`,
    `indices` and `indptr`: "layers/count" for an atlas that keeps raw counts
    in a layer, "raw/X" for one that keeps them in the raw slot and a
    normalised matrix in X.

    Returns (matrix of shape (n_groups, n_genes), list of group names).
    """
    if h5py is None:
        raise ImportError("h5py is required for pseudobulk; pip install h5py")

    labels = np.asarray([("" if x is None else str(x)) for x in labels])
    names = sorted(set(labels) - {""})
    if not names:
        raise ValueError("every cell was excluded by its label")
    code_of = {k: i for i, k in enumerate(names)}
    code = np.asarray([code_of.get(x, -1) for x in labels], dtype=np.int32)

    with h5py.File(path, "r") as f:
        try:
            grp = f[layer]
        except KeyError as exc:
            raise KeyError(
                f"{layer!r} not in {path}; for an atlas with no count layer "
                f"try layer='raw/X'") from exc
        indptr = grp["indptr"][:]
        n_genes = _n_genes(f, layer)
        out = np.zeros((len(names), n_genes), dtype=float)

        for start in range(0, len(code), block):
            end = min(start + block, len(code))
            if (code[start:end] >= 0).sum() == 0:
                continue
            lo, hi = indptr[start], indptr[end]
            data = grp["data"][lo:hi]
            idx = grp["indices"][lo:hi]
            rp = indptr[start:end + 1] - lo
            for i in range(end - start):
                c = code[start + i]
                if c < 0:
                    continue
                a, b = rp[i], rp[i + 1]
                if b > a:
                    np.add.at(out[c], idx[a:b], data[a:b])
    return out, names


def _n_genes(f, layer: str) -> int:
    for key in ("var/_index", "raw/var/_index"):
        if key in f:
            n = f[key].shape[0]
            if layer.startswith("raw/") and key.startswith("raw/"):
                return n
            if not layer.startswith("raw/") and not key.startswith("raw/"):
                return n
    grp = f[layer]
    if "shape" in grp.attrs:
        return int(grp.attrs["shape"][1])
    return int(grp["indices"][:].max()) + 1


def read_obs(path: str, columns) -> "dict[str, np.ndarray]":
    """Read named obs columns from an h5ad without loading the matrix.

    Handles both plain datasets and the categorical encoding (a group holding
    `categories` and `codes`), so it works on files written by any recent
    anndata. Returns string arrays.
    """
    if h5py is None:
        raise ImportError("h5py is required; pip install h5py")
    out = {}
    with h5py.File(path, "r") as f:
        for c in columns:
            node = f["obs"][c]
            if isinstance(node, h5py.Group):
                cats = _as_str(node["categories"][:])
                codes = node["codes"][:]
                vals = np.where(codes >= 0, cats[np.clip(codes, 0, None)], "")
            else:
                vals = _as_str(node[:])
            out[c] = vals
    return out


def read_var_names(path: str, raw: bool = False) -> np.ndarray:
    """Gene identifiers, from `var/_index` or `raw/var/_index`."""
    if h5py is None:
        raise ImportError("h5py is required; pip install h5py")
    with h5py.File(path, "r") as f:
        key = "raw/var/_index" if raw else "var/_index"
        if key not in f:
            key = "var/_index"
        return _as_str(f[key][:])


def _as_str(a) -> np.ndarray:
    a = np.asarray(a)
    if a.dtype.kind == "S":
        return a.astype(str)
    if a.dtype.kind == "O":
        return np.asarray([x.decode() if isinstance(x, bytes) else str(x) for x in a])
    return a.astype(str)
