"""Gene-age shift estimation for single-cell tumour-versus-normal comparisons.

Accompanies: Kalani, N. "Removing one normal cell type moves a single-cell
tumour gene-age index by as much as the tumour effect itself, and the module
responsible is the ciliary axoneme."

The public entry points are:

    from geneage import GeneAgeIndex, shift, matched_random_deletion

Every number in the paper is produced by `analysis/` scripts built on these.
"""
from .estimator import GeneAgeIndex, shift, load_gene_ages, load_tau
from .genesets import read_gmt, cilia_gene_set
from .symbols import symbol_age, symbol_tau
from .nulls import matched_random_deletion, matched_label_null
from .cluster import cr2, wild_cluster_interval, wild_cluster_mean_pvalue
from .pseudobulk import h5ad_pseudobulk, read_obs, read_var_names
from .diagnostic import (reference_report, weighted_prediction, ReferenceReport,
                         DEFAULT_FLOOR)

__version__ = "1.0.0"
__all__ = [
    "GeneAgeIndex", "shift", "load_gene_ages", "load_tau",
    "read_gmt", "cilia_gene_set", "symbol_age", "symbol_tau",
    "matched_random_deletion", "matched_label_null",
    "h5ad_pseudobulk", "read_obs", "read_var_names",
    "cr2", "wild_cluster_interval", "wild_cluster_mean_pvalue",
        "reference_report", "weighted_prediction", "ReferenceReport",
    "DEFAULT_FLOOR"]
