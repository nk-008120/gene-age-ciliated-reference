"""The shift estimator.

The quantity reported throughout the paper is a per-pair statistic:

    1. per gene, the log2 fold change between two states (tumour vs normal),
       on counts per million computed over the genes retained for that call;
    2. that change residualised within 20 quantile bins of tissue specificity
       (tau), so a gene is compared only with genes of similar breadth;
    3. the mean residual of old genes (phylostrata 1 to 3) minus the mean
       residual of animal-born genes (phylostrata 6 to 9).

Strata 4 to 5 and 10 to 16 enter the residualisation but not the contrast.

One subtlety, flagged because it is a real inconsistency in the original
analysis rather than a choice. Some gene-age maps give a fractional rank, for
instance 2.439 for a gene whose orthology evidence spans strata. The lung
discovery analysis truncated those to an integer before forming the age
blocks, so a gene at 3.5 counts as old; the later analyses compared the
fractional rank directly, so the same gene would count as neither. Each
constructor defaults to the convention its own dataset used, and
`truncate_rank` makes the choice explicit. It moves the lung old block from
6,606 genes to 6,799 and shifts both levels by about 0.0016, leaving the
paired change the paper reports unaltered at +0.1012, because it applies
identically to both arms.

It carries a second consequence, which is why it also controls the lower
bound. Twenty-five genes carry a rank between 0.723 and 1. Compared as
fractions they fall inside the old block, since the block was written as
"rank at most 3" with no floor; truncated they become 0 and fall outside it.
Both conventions are preserved here because both are in the published
numbers, and moving those 25 genes shifts the lung replication from -0.0029
to -0.0039. A test asserts it.
Dropping a gene set re-normalises and re-bins without it, which is what makes
the deletion experiments in the paper a controlled removal rather than a
reweighting.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass

import numpy as np
import pandas as pd

OLD_STRATA = (1, 3)
YOUNG_STRATA = (6, 9)
N_TAU_BINS = 20


def load_gene_ages(path: str) -> pd.DataFrame:
    """Read the phylostratum table. Columns: ensembl_id, symbol, rank, source."""
    df = pd.read_csv(path, sep="\t")
    missing = {"ensembl_id", "symbol", "rank"} - set(df.columns)
    if missing:
        raise ValueError(f"gene-age table is missing columns: {sorted(missing)}")
    return df


def load_tau(path: str) -> dict[str, float]:
    """Read tissue-specificity values, keyed by unversioned Ensembl gene id."""
    raw = pickle.load(open(path, "rb"))
    return {k.split(".")[0]: v[0] for k, v in raw.items() if np.isfinite(v[0])}


@dataclass
class GeneAgeIndex:
    """Genes, ages, tau bins and age blocks, aligned to one expression matrix.

    Build it once per dataset with `GeneAgeIndex.build`, then pass it to
    `shift` for every pair. Holding it fixed across pairs is what makes the
    per-donor values in the paper comparable.
    """

    genes: np.ndarray          # unversioned Ensembl ids, length n_kept
    keep: np.ndarray           # bool mask into the original gene axis
    rank: np.ndarray           # phylostratum rank per kept gene
    tau: np.ndarray            # tissue specificity per kept gene
    bins: np.ndarray           # tau quantile bin, 0 .. N_TAU_BINS-1
    old: np.ndarray            # bool, strata 1-3
    young: np.ndarray          # bool, strata 6-9
    symbols: np.ndarray        # HGNC symbol per kept gene ("" where unknown)

    @classmethod
    def build(cls, gene_ids, ages: pd.DataFrame, tau: dict,
              n_bins: int = N_TAU_BINS,
              truncate_rank: bool = False) -> "GeneAgeIndex":
        """Align a dataset's gene axis to the age and tau tables.

        `gene_ids` are the dataset's gene identifiers, versioned or not. Genes
        absent from either table are dropped; the paper reports that count for
        every dataset.
        """
        age_by_id = {e.split(".")[0]: float(r)
                     for e, r in zip(ages.ensembl_id, ages["rank"])}
        sym_by_id = {e.split(".")[0]: s
                     for e, s in zip(ages.ensembl_id, ages.symbol)}
        core = np.asarray([str(g).split(".")[0] for g in gene_ids])
        keep = np.asarray([(g in age_by_id) and (g in tau) for g in core])
        if not keep.any():
            raise ValueError(
                "no dataset gene matched both tables; check the identifier "
                "type (this code expects Ensembl gene ids, not symbols)")
        g = core[keep]
        rank = np.asarray([age_by_id[x] for x in g])
        t = np.asarray([tau[x] for x in g])
        edges = np.quantile(t, np.linspace(0, 1, n_bins + 1)[1:-1])
        bins = np.clip(np.searchsorted(edges, t), 0, n_bins - 1)
        block = np.trunc(rank).astype(int) if truncate_rank else rank
        old = block <= OLD_STRATA[1]
        if truncate_rank:
            old &= block >= OLD_STRATA[0]
        return cls(
            genes=g, keep=keep, rank=rank, tau=t, bins=bins,
            old=old,
            young=(block >= YOUNG_STRATA[0]) & (block <= YOUNG_STRATA[1]),
            symbols=np.asarray([sym_by_id.get(x, "") for x in g]),
        )

    @classmethod
    def from_symbols(cls, symbols, rank_by_symbol: dict, tau_by_symbol: dict,
                     n_bins: int = N_TAU_BINS,
                     truncate_rank: bool = True) -> "GeneAgeIndex":
        """Build from HGNC symbols rather than Ensembl ids.

        The lung discovery dataset is keyed by symbol, and its gene-age source
        is a symbol-keyed table, so it cannot go through `build`. Genes absent
        from either mapping are dropped, preserving the input order.
        """
        sym = np.asarray([str(g) for g in symbols])
        keep = np.asarray([(g in rank_by_symbol) and (g in tau_by_symbol)
                           and np.isfinite(rank_by_symbol[g]) for g in sym])
        if not keep.any():
            raise ValueError("no dataset symbol matched both tables")
        g = sym[keep]
        rank = np.asarray([float(rank_by_symbol[x]) for x in g])
        t = np.asarray([float(tau_by_symbol[x]) for x in g])
        edges = np.quantile(t, np.linspace(0, 1, n_bins + 1)[1:-1])
        bins = np.clip(np.searchsorted(edges, t), 0, n_bins - 1)
        block = np.trunc(rank).astype(int) if truncate_rank else rank
        old = block <= OLD_STRATA[1]
        if truncate_rank:
            old &= block >= OLD_STRATA[0]
        return cls(
            genes=g, keep=keep, rank=rank, tau=t, bins=bins,
            old=old,
            young=(block >= YOUNG_STRATA[0]) & (block <= YOUNG_STRATA[1]),
            symbols=g,
        )

    def __len__(self) -> int:
        return len(self.genes)

    def describe(self) -> str:
        return (f"{len(self)} genes with both an age and a tau value; "
                f"old block {int(self.old.sum())}, "
                f"young block {int(self.young.sum())}")

    def symbol_mask(self, symbols) -> np.ndarray:
        """Bool mask over kept genes for a set of HGNC symbols."""
        s = set(symbols)
        return np.asarray([x in s for x in self.symbols])


def shift(tumour, normal, index: GeneAgeIndex,
          drop: np.ndarray | None = None) -> float:
    """The old-minus-young residual shift for one tumour/normal pair.

    `tumour` and `normal` are summed counts over the dataset's full gene axis;
    they are subset to `index.keep` internally. `drop` is a bool mask over the
    *kept* genes marking genes to delete before normalising, binning and
    averaging.

    Returns a single float: positive means old genes are relatively higher in
    the tumour state than young genes are.
    """
    t = np.asarray(tumour, dtype=float)
    n = np.asarray(normal, dtype=float)
    if t.shape != n.shape:
        raise ValueError("tumour and normal vectors differ in length")
    if t.size == index.keep.size:
        t, n = t[index.keep], n[index.keep]
    elif t.size != len(index):
        raise ValueError(
            f"expected {index.keep.size} or {len(index)} genes, got {t.size}")

    live = np.ones(len(index), dtype=bool)
    if drop is not None:
        live &= ~np.asarray(drop, dtype=bool)
    if not live.any():
        raise ValueError("every gene was dropped")

    ts, ns = t[live].sum(), n[live].sum()
    if ts <= 0 or ns <= 0:
        raise ValueError("a state has no counts over the retained genes")

    cpm_t = t / ts * 1e6
    cpm_n = n / ns * 1e6
    change = np.log2(cpm_t + 1) - np.log2(cpm_n + 1)

    resid = change.copy()
    for b in range(index.bins.max() + 1):
        m = (index.bins == b) & live
        if m.any():
            resid[m] = change[m] - change[m].mean()

    old = index.old & live
    young = index.young & live
    if not old.any() or not young.any():
        raise ValueError("an age block is empty after the deletion")
    return float(resid[old].mean() - resid[young].mean())
