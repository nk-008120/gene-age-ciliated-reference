"""Shared loading for the analysis scripts.

Paths come from environment variables so the scripts run unchanged wherever
the data sit. See data/README.md for what each one points at.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "src"))

from geneage import GeneAgeIndex, load_gene_ages, load_tau, read_gmt, cilia_gene_set  # noqa: E402

DATA = os.environ.get("GENEAGE_DATA", os.path.join(_HERE, "..", "data"))
RESULTS = os.environ.get("GENEAGE_RESULTS", os.path.join(_HERE, "..", "results"))

GENE_AGES = os.path.join(DATA, "derived", "gene_ages_filled.tsv")
TAU = os.path.join(DATA, "derived", "tau.pkl")
GO_GMT = os.path.join(DATA, "sources", "c5.go.bp.v2025.1.Hs.symbols.gmt")


def load_tables():
    for p in (GENE_AGES, TAU, GO_GMT):
        if not os.path.exists(p):
            raise SystemExit(
                f"missing input: {p}\n"
                f"Set GENEAGE_DATA to the directory holding derived/ and "
                f"sources/, and see data/README.md for how to build them.")
    return load_gene_ages(GENE_AGES), load_tau(TAU), read_gmt(GO_GMT)
