"""Gene sets, read from MSigDB GMT files.

The cilia set used in the paper is every MSigDB C5 GO biological-process set
whose name matches CILIU, AXONEM, DYNEIN, CILIARY or FLAGELL, unioned. It is
defined by that rule and not by hand, so it can be rebuilt from the GMT file
alone, and it was fixed before the deletion experiments were run.
"""
from __future__ import annotations

import re

CILIA_PATTERN = r"CILIU|AXONEM|DYNEIN|CILIARY|FLAGELL"


def read_gmt(path: str) -> dict[str, set[str]]:
    """Read a GMT file into {set name: {gene symbols}}."""
    out: dict[str, set[str]] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) > 2:
                out[parts[0]] = set(parts[2:])
    if not out:
        raise ValueError(f"no gene sets read from {path}")
    return out


def cilia_gene_set(gmt: dict[str, set[str]],
                   pattern: str = CILIA_PATTERN) -> set[str]:
    """Union of every GO BP set whose name matches the cilium pattern."""
    hit = {k: v for k, v in gmt.items() if re.search(pattern, k, re.I)}
    if not hit:
        raise ValueError("no GO set name matched the cilium pattern")
    out: set[str] = set()
    for v in hit.values():
        out |= v
    return out
