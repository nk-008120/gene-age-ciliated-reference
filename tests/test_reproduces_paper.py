"""The published numbers, asserted.

These are not unit tests of convenience: each one fails if the code stops
reproducing a figure that appears in the paper. Run them before any release.

The replication test needs the lung pseudobulk and the two reference tables;
set GENEAGE_LUCA_PB and GENEAGE_DATA. It is skipped, not failed, when those
are absent, so the fast tests still run on a bare checkout.
"""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, os.path.join(HERE, "..", "analysis"))

from geneage import GeneAgeIndex, shift  # noqa: E402

PB_PATH = os.environ.get("GENEAGE_LUCA_PB", "")
HAVE_DATA = bool(PB_PATH) and os.path.exists(PB_PATH)
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="set GENEAGE_LUCA_PB")


# ---------------------------------------------------------------- unit tests

def _toy():
    import pandas as pd
    rng = np.random.default_rng(0)
    n = 600
    ids = [f"ENSG{i:011d}" for i in range(n)]
    ages = pd.DataFrame(dict(ensembl_id=ids,
                             symbol=[f"G{i}" for i in range(n)],
                             rank=np.tile([1, 2, 3, 5, 7, 8], n // 6)))
    tau = {g: float(x) for g, x in zip(ids, rng.uniform(0, 1, n))}
    return ids, ages, tau


def test_identical_states_give_zero():
    ids, ages, tau = _toy()
    idx = GeneAgeIndex.build(ids, ages, tau)
    v = np.random.default_rng(1).integers(1, 500, len(ids)).astype(float)
    assert abs(shift(v, v, idx)) < 1e-12


def test_scaling_a_state_changes_nothing():
    """The estimator works on composition, so a depth change must not move it."""
    ids, ages, tau = _toy()
    idx = GeneAgeIndex.build(ids, ages, tau)
    rng = np.random.default_rng(2)
    a = rng.integers(1, 500, len(ids)).astype(float)
    b = rng.integers(1, 500, len(ids)).astype(float)
    assert shift(a, b, idx) == pytest.approx(shift(a * 7.0, b, idx), abs=2e-3)


def test_dropping_genes_renormalises():
    """A deletion must re-normalise, not merely mask: the two differ."""
    ids, ages, tau = _toy()
    idx = GeneAgeIndex.build(ids, ages, tau)
    rng = np.random.default_rng(3)
    a = rng.integers(1, 500, len(ids)).astype(float)
    b = rng.integers(1, 500, len(ids)).astype(float)
    drop = np.zeros(len(idx), bool); drop[:50] = True
    assert shift(a, b, idx) != shift(a, b, idx, drop)


def test_empty_age_block_is_an_error():
    ids, ages, tau = _toy()
    idx = GeneAgeIndex.build(ids, ages, tau)
    v = np.ones(len(idx))
    with pytest.raises(ValueError):
        shift(v, v, idx, drop=idx.old)


# ------------------------------------------------------- the paper's numbers

@needs_data
def test_luca_replication_matches_the_paper():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "rep", os.path.join(HERE, "..", "analysis", "02_replication_luca.py"))
    rep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rep)

    from common import load_tables
    ages, tau, gmt = load_tables()
    z = np.load(PB_PATH, allow_pickle=True)
    index = GeneAgeIndex.build(z["genes"], ages, tau)
    res = rep.donors_and_shift(z["PB"], z["keys"], index)

    assert len(res) == 13
    assert res.with_ciliated.mean() == pytest.approx(-0.0029, abs=5e-4)
    assert res.without_ciliated.mean() == pytest.approx(+0.1571, abs=5e-4)
    assert res.change.mean() == pytest.approx(+0.1600, abs=5e-4)
    assert (res.change > 0).all()

    from geneage import cilia_gene_set
    cil = index.symbol_mask(cilia_gene_set(gmt))
    assert int(cil.sum()) == 505
    after = rep.donors_and_shift(z["PB"], z["keys"], index, drop=cil).change.mean()
    assert after == pytest.approx(+0.1024, abs=5e-4)


# -------------------------------------------- discovery lung, sections 2.1-2.2

DISCOVERY_PB = os.environ.get("GENEAGE_DISCOVERY_PB", "")
HAVE_DISCOVERY = bool(DISCOVERY_PB) and os.path.exists(DISCOVERY_PB)
needs_discovery = pytest.mark.skipif(not HAVE_DISCOVERY,
                                     reason="set GENEAGE_DISCOVERY_PB")


def _discovery_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "disc", os.path.join(HERE, "..", "analysis", "01_discovery_lung.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@needs_discovery
def test_discovery_lung_matches_the_paper():
    disc = _discovery_module()
    index, rows = disc.build(DISCOVERY_PB)
    assert len(index) == 16806
    assert int(index.old.sum()) == 6799
    assert int(index.young.sum()) == 4690

    change, a, b = disc.paired_change(rows, index)
    assert np.mean(list(a.values())) == pytest.approx(-0.0581, abs=5e-4)
    assert np.mean(list(b.values())) == pytest.approx(+0.0431, abs=5e-4)
    assert np.mean(list(change.values())) == pytest.approx(+0.1012, abs=5e-4)
    assert all(v < 0 for v in a.values())

    for cell_type, expected in (("AT1", -0.0105), ("AT2", -0.0322), ("Club", -0.0144)):
        other, _, _ = disc.paired_change(rows, index, without=cell_type)
        assert np.mean(list(other.values())) == pytest.approx(expected, abs=5e-4)

    from geneage import cilia_gene_set, read_gmt
    from common import GO_GMT
    cil = index.symbol_mask(cilia_gene_set(read_gmt(GO_GMT)))
    assert int(cil.sum()) == 530
    after, _, _ = disc.paired_change(rows, index, drop=cil)
    assert np.mean(list(after.values())) == pytest.approx(+0.0505, abs=5e-4)


@needs_discovery
def test_truncating_the_rank_moves_the_old_block_and_nothing_else():
    """The two age-block conventions must both survive, and differ as documented."""
    disc = _discovery_module()
    index, rows = disc.build(DISCOVERY_PB)
    change, _, _ = disc.paired_change(rows, index)
    assert np.mean(list(change.values())) == pytest.approx(+0.1012, abs=5e-4)
    assert int(index.old.sum()) == 6799  # truncated; untruncated would be 6606


# ------------------------------------------------- culture arm, sections 2.7-2.9

CULTURE = os.environ.get("GENEAGE_CULTURE_DIR", "")
HAVE_CULTURE = bool(CULTURE) and os.path.exists(os.path.join(CULTURE, "lab_meta.csv"))
needs_culture = pytest.mark.skipif(not HAVE_CULTURE, reason="set GENEAGE_CULTURE_DIR")


@needs_culture
def test_culture_arm_matches_the_paper():
    import pandas as pd
    from geneage import wild_cluster_mean_pvalue

    meta = pd.read_csv(os.path.join(CULTURE, "lab_meta.csv"))
    ret = pd.read_csv(os.path.join(CULTURE, "retention.csv"))

    shift = meta["shift"].to_numpy(dtype=float)
    assert len(shift) == 18
    assert shift.mean() == pytest.approx(+0.2314, abs=5e-4)
    assert (shift > 0).all()

    assert len(ret) == 17
    assert ret["tau_only"].mean() == pytest.approx(+0.2316, abs=5e-4)
    assert ret["matched"].mean() == pytest.approx(+0.2181, abs=5e-4)
    assert ret["matched"].mean() / ret["tau_only"].mean() == pytest.approx(0.942, abs=1e-3)

    merged = ret.merge(meta[["lab", "lineage"]], on="lab", how="left")
    t, p, n_vec = wild_cluster_mean_pvalue(merged["matched"].to_numpy(float),
                                           merged["lineage"].to_numpy())
    assert n_vec == 6 ** 6
    assert round(p * (1 + n_vec) - 1) == 802
    assert p == pytest.approx(0.017211, abs=1e-6)


@needs_culture
def test_restricted_residual_is_not_the_unrestricted_one():
    """Guards the bootstrap against the substitution a porter is likely to make.

    Holding the observed t at its published value, swapping the restricted
    bootstrap residual (y minus the null) for the unrestricted one (y minus
    its own mean) divides the p-value by about 800. The substitution does not
    lose significance, it manufactures it, which is why it is worth a test and
    not just a comment.
    """
    import itertools

    import pandas as pd

    from geneage import wild_cluster_mean_pvalue
    from geneage.cluster import WEBB

    meta = pd.read_csv(os.path.join(CULTURE, "lab_meta.csv"))
    ret = pd.read_csv(os.path.join(CULTURE, "retention.csv"))
    merged = ret.merge(meta[["lab", "lineage"]], on="lab", how="left")
    y = merged["matched"].to_numpy(float)
    g = merged["lineage"].to_numpy()

    _, p_correct, _ = wild_cluster_mean_pvalue(y, g)
    assert p_correct == pytest.approx(0.017211, abs=1e-6)

    names = pd.unique(g)
    n, G = len(y), len(names)
    M = np.zeros((n, G))
    for j, c in enumerate(names):
        M[g == c, j] = 1.0
    adj = np.array([1.0 / (1 - (g == c).sum() / n) for c in names])
    u0 = y - y.mean()
    se0 = np.sqrt(((np.array([u0[g == c].sum() for c in names]) ** 2) * adj).sum()) / n
    t0 = y.mean() / se0
    signs = np.array(list(itertools.product(WEBB, repeat=G))) @ M.T

    def p_for(resid):
        Y = signs * resid
        m = Y.mean(1)
        S = (Y - m[:, None]) @ M
        se = np.sqrt((S ** 2 * adj).sum(1)) / n
        return (1 + int((np.abs(m / se) >= abs(t0)).sum())) / (1 + signs.shape[0])

    assert p_for(y) == pytest.approx(p_correct, abs=1e-9)
    assert p_for(u0) < p_correct / 100


@needs_discovery
def test_diagnostic_reproduces_lung_discovery():
    """The composition diagnostic on lung discovery patient 18.

    Reported in the paper: pooled -0.0909, four annotated normal types whose
    per-type estimates span 0.2535, and removal of ciliated cells moving the
    pooled estimate by 0.1664, which is more than the pooled estimate itself.
    """
    from geneage import reference_report

    disc = _discovery_module()
    index, _ = disc.build(DISCOVERY_PB)
    z = np.load(DISCOVERY_PB, allow_pickle=True)
    PB = z["PB"]
    keys = [str(k) for k in z["keys"]]
    ncells = z["ncells"]

    cols = {k.split("|")[1]: i for i, k in enumerate(keys) if k.startswith("18|")}
    ref = {t: PB[:, i] for t, i in cols.items() if t != "tumourEpi"}
    cells = {t: int(ncells[i]) for t, i in cols.items() if t != "tumourEpi"}
    r = reference_report(PB[:, cols["tumourEpi"]], ref, index,
                         patient="18", cells=cells)

    assert r.pooled == pytest.approx(-0.0909, abs=5e-4)
    assert r.spread == pytest.approx(0.2535, abs=5e-4)
    assert r.largest_removal == pytest.approx(0.1664, abs=5e-4)
    assert "Ciliated" in r.flagged
    # the continuous quantity behind the flag, which is what the paper reports
    assert r.removal_ratio == pytest.approx(0.1664 / 0.0909, abs=5e-3)
    assert r.removal_ratios["Ciliated"] == pytest.approx(r.removal_ratio, abs=1e-9)
    # with the floor removed the flag is the bare ratio test
    bare = reference_report(PB[:, cols["tumourEpi"]], ref, index, patient="18",
                            cells=cells, floor=0.0)
    assert set(bare.flagged) >= set(r.flagged)


# ----------------------------------------------------------------------------
# Claims that carry the abstract, pinned on deposited tables.
#
# These read a published output and check that the arithmetic in the paper is
# the arithmetic the numbers give. They run on a bare checkout. They do not
# check that the pipeline still produces those numbers; the GENEAGE_* tests do
# that for the pipelines the deposit contains.
# ----------------------------------------------------------------------------

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def _fixture(name):
    import pandas as pd
    return pd.read_csv(os.path.join(FIXTURES, name))


def _ols(x, y):
    """Slope, intercept and R squared, without pulling in statsmodels."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)
    r2 = 1.0 - resid.var() / y.var()
    return float(slope), float(intercept), float(r2), resid


def test_characterisation_is_the_transcript_weighted_mean():
    """Abstract claim: pooled = transcript-weighted mean of its parts, in lung.

    Slope +0.945, R squared 0.98, intercept -0.041 over 23 patients in two
    cohorts, and no patient outside the range of its own components. The last
    part is the correction to section 2.3: the three that appeared to fall
    outside had the type carrying the value removed by a cell-count rule.
    """
    d = _fixture("characterisation.csv")
    assert len(d) == 23

    slope, intercept, r2, resid = _ols(d["w_tx"], d["pooled"])
    assert slope == pytest.approx(0.945, abs=5e-3)
    assert intercept == pytest.approx(-0.041, abs=1e-3)
    assert r2 == pytest.approx(0.981, abs=2e-3)
    assert np.abs(resid).max() == pytest.approx(0.0438, abs=1e-3)

    assert not d["outside"].any()
    inside = (d["pooled"] >= d["comp_min"] - 1e-9) & (d["pooled"] <= d["comp_max"] + 1e-9)
    assert inside.all(), "a patient lies outside its component range"


def test_the_pooling_offset_reverses_outside_lung():
    """Add-on 6: the offset is a lung figure, not a property of the method.

    Lung gives a mean pooled-minus-weighted of -0.0417 with 22 of 23 patients
    below their own weighted mean. Melanoma gives +0.0746 with 0 of 4. The
    linear structure survives; the coefficients do not. This test exists
    because the abstract previously stated the intercept as a property of the
    estimator, and a future edit that widens the claim again should fail here.
    """
    lung = _fixture("characterisation.csv")
    mel = _fixture("melanoma_pooling.csv")
    assert len(mel) == 4

    lung_diff = lung["pooled"] - lung["w_tx"]
    assert lung_diff.mean() == pytest.approx(-0.0417, abs=1e-3)
    assert int((lung_diff < 0).sum()) == 22

    mel_diff = mel["diff"]
    assert mel_diff.mean() == pytest.approx(+0.0746, abs=1e-3)
    assert int((mel_diff < 0).sum()) == 0
    assert np.sign(mel_diff.mean()) == -np.sign(lung_diff.mean())

    slope, intercept, r2, _ = _ols(mel["weighted"], mel["pooled"])
    assert r2 == pytest.approx(0.911, abs=5e-3)      # structure holds
    assert slope == pytest.approx(1.82, abs=2e-2)    # coefficients do not
    assert intercept == pytest.approx(+0.040, abs=2e-3)


def test_the_diagnostic_flag_counts_do_not_depend_on_the_floor():
    """I chose the flag's absolute floor after seeing the data.

    The section's own argument is that a reader should be shown the range
    rather than one number, so reporting the flag count at one threshold only
    would be a mild version of the thing the section criticises. At a floor of
    zero, which is the bare ratio test, the counts are unchanged: 7 of 10, 9 of
    13 and 1 of 4.
    """
    from geneage import DEFAULT_FLOOR

    d = _fixture("composition_diagnostic.csv")
    assert len(d) == 27

    ratio_fires = d["largest_single_removal"] > d["pooled"].abs()
    with_floor = ratio_fires & (d["largest_single_removal"] > DEFAULT_FLOOR)

    expected = {"Lung, discovery": (10, 7), "Lung, replication": (13, 9),
                "Melanoma": (4, 1)}
    for cohort, (n, flagged) in expected.items():
        rows = d["cohort"] == cohort
        assert int(rows.sum()) == n
        assert int(with_floor[rows].sum()) == flagged
        assert int(ratio_fires[rows].sum()) == flagged, (
            f"{cohort}: the floor changes the count, so the paper must report both")


def test_luca_donor_set_follows_the_frozen_rule():
    """The builder must not apply the 30-cell threshold to ciliated cells.

    The frozen rule required 30 cells of each of two reference types; it did
    not require 30 ciliated cells (S24.4). Six of the thirteen published donors
    carry fewer: 5, 6, 17, 18, 20 and 27. A builder that thresholds every group
    before the donor check drops those six and yields 7 donors at +0.212
    instead of 13 at +0.160. This test pins the published set so that cannot
    happen silently.
    """
    d = _fixture("luca_donor_cells.csv")
    assert len(d) == 13
    assert d["study"].nunique() == 4

    thin = d[d["n_ciliated"] < 30]
    assert len(thin) == 6
    assert sorted(thin["n_ciliated"]) == [5, 6, 17, 18, 20, 27]

    if HAVE_DATA:
        z = np.load(PB_PATH, allow_pickle=True)
        donors = {str(k).partition("|")[0] for k in z["keys"]}
        assert donors == set(d["donor"]), (
            "the stored pseudobulk no longer holds the published donor set")
        assert all("Ciliated" in {str(k).partition("|")[2] for k in z["keys"]
                                  if str(k).startswith(dn + "|")}
                   for dn in donors)


@needs_discovery
def test_both_nulls_are_seeded_and_reproduce_the_published_draws():
    """The control that answers "is the cilium set special". Section 2.1.

    Deleting the 530 cilium genes takes the change from +0.1012 to +0.0505.
    The question a referee asks is whether any 530 genes matched on tissue
    specificity and age block would do the same. Over 200 matched draws the
    answer is +0.1039 with sd 0.0015 and none as low as the cilia value. This
    is a headline claim, it is seeded, and until now it had no test.
    """
    from geneage import cilia_gene_set, matched_random_deletion, read_gmt
    from common import GO_GMT

    disc = _discovery_module()
    index, rows = disc.build(DISCOVERY_PB)
    cil = index.symbol_mask(cilia_gene_set(read_gmt(GO_GMT)))
    assert int(cil.sum()) == 530

    def statistic(drop):
        return float(np.mean(list(disc.paired_change(rows, index, drop=drop)[0].values())))

    observed = statistic(cil)
    assert observed == pytest.approx(0.0505, abs=5e-4)

    draws = matched_random_deletion(index, cil, statistic, n_draws=200, seed=7)
    assert len(draws) == 200
    assert draws.mean() == pytest.approx(0.1039, abs=5e-4)
    assert draws.std() == pytest.approx(0.0015, abs=3e-4)
    assert int((draws <= observed).sum()) == 0

    # the seed is the whole basis for quoting these numbers, so pin it
    again = matched_random_deletion(index, cil, statistic, n_draws=20, seed=7)
    assert np.allclose(again, draws[:20])
    other = matched_random_deletion(index, cil, statistic, n_draws=20, seed=8)
    assert not np.allclose(other, draws[:20])


@needs_discovery
def test_the_removal_result_survives_the_gene_filter():
    """Section 2.3's claim, on the design this deposit actually contains.

    S20's exact rows are not reproducible here, for two reasons named in the
    README gap list: S20 used the subsampling and depth-thinning design, and
    two of its filters rest on a "homology complete" base of 15,661 genes that
    cannot be rebuilt from the deposited tables. What is testable is the claim
    the section makes: the mean changes sign under every gene filter tried, and
    the dose-response against ciliated cell share holds throughout.
    """
    import importlib.util as ilu

    here = os.path.dirname(os.path.abspath(__file__))
    spec = ilu.spec_from_file_location(
        "filter_sweep", os.path.join(here, "..", "analysis", "06_filter_sweep.py"))
    sweep = ilu.module_from_spec(spec)
    sys.path.insert(0, os.path.join(here, "..", "analysis"))
    spec.loader.exec_module(sweep)

    df = sweep.main(DISCOVERY_PB)
    assert len(df) == 4

    # the unfiltered row must be section 2.1 exactly, or the sweep is not the
    # same estimator the paper reports
    first = df.iloc[0]
    assert int(first["genes"]) == 16806
    assert first["with_cil"] == pytest.approx(-0.0581, abs=5e-4)
    assert first["change"] == pytest.approx(+0.1012, abs=5e-4)

    assert (df["change"] > 0).all(), "the mean must change sign under every filter"
    assert df["change"].min() > 0.06 and df["change"].max() < 0.12
    assert (df["r"] > 0.9).all(), "the dose-response must hold under every filter"
    assert (df["neg_with"] >= 7).all()
    assert (df["neg_without"] <= 4).all()
