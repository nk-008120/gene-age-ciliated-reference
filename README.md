# Gene-age shift estimation for single-cell tumour-versus-normal comparisons

Code for: Kalani, N. *Removing one normal cell type moves a single-cell tumour gene-age index by as much as the tumour effect itself, and the module responsible is the ciliary axoneme.*

A gene-age index compares the expression of evolutionarily old genes against younger ones, and it rises in tumours. This repository shows that in single-cell data the comparison is controlled by whether the normal reference contains ciliated cells, and that the genes responsible are the ciliary axoneme. Everything here is a controlled removal: delete a cell type from the reference, or delete a gene set from the measurement, and see what moves.

## What this reproduces, and what it does not

Running the code reproduces these published numbers. Each was checked by
running the script and comparing against the paper to four decimal places.

| Paper section | Script | Published | Status |
|---|---|---|---|
| 2.1 and the removal test | `analysis/01_discovery_lung.py` | 8 patients, with ciliated -0.0581 (8 of 8 negative), without +0.0431, change +0.1012, 90% [+0.0630, +0.1393]; removing AT1, AT2, Club instead gives -0.0105, -0.0322, -0.0144; 530 cilium genes deleted takes the change to +0.0505; 200 matched-random deletions +0.1039 (sd 0.0015), 0 of 200 as low | reproduced |
| 2.3, replication in lung | `analysis/02_replication_luca.py` | 13 donors, change +0.1600, 13 of 13, 95% [+0.1060, +0.2140], Wilcoxon p 0.00024, cilia deletion to +0.1024 | reproduced |
| 2.5, mechanism in fallopian tube | `analysis/03_fallopian_tube.py` | 5 donors, change +0.0938, 5 of 5, 95% [+0.0747, +0.1129], cilia deletion to +0.0597, 0 of 200 matched-random | reproduced |
| 2.7 to 2.9, culture arm | `analysis/04_culture_arm.py` | 18 laboratories, +0.2314, positive in 18 of 18; matched null +0.2181 over 17, tissue-specificity-only +0.2316, retention 0.942; wild cluster bootstrap p 0.017211, 802 of 46,656 weight vectors | reproduced |
| 2.3, gene-filter sweep | `analysis/06_filter_sweep.py` | the sign change and the dose-response under four expression filters | **conclusion only, see below** |
| figures 1 to 3 | `analysis/05_figures.py` | the three panels of each | redrawn |
| estimator behaviour | `tests/` | depth invariance, renormalisation on deletion, both age-block conventions, the restricted-residual guard | 16 tests, all passing |
| abstract claims | `tests/` + `tests/data/` | the characterisation, the melanoma reversal, the diagnostic flag counts, the replication donor rule | pinned on deposited tables |

### What the deposit does not cover

Five things are short of the paper and the deposit should not be described as
covering them. Each was found by reading the code rather than by a test, which
is the argument for the tests that now exist.

**The per-laboratory culture shift is read, not recomputed.** Script 04 starts
from the entry table of 18 laboratories and reproduces everything downstream
of it. Going from the raw GEO series to each laboratory's shift is a separate
pipeline that is not here.

**The gene-set deletion table of section 2.8 is not here.** Taking the culture
shift from +0.2314 to +0.1446 by deleting the cell-cycle and growth sets, and
to +0.1434 with histones added, needs both arms of each laboratory. The
derived files here carry one vector per laboratory, so the deletion
cannot be recomputed as a controlled removal from them.

**The three-organ table of section 2.2 is not here.** Breast +0.2354,
colorectal +0.0343 and lung -0.0919 came from a pipeline that subsamples cells
to the smaller arm and thins depth to the lower median over 40 seeds. There is
no subsampling or depth thinning anywhere in this deposit: the only stochastic
code is the two nulls and the wild bootstrap, all seeded, and the bootstrap
enumerates exhaustively below nine clusters. That pipeline produced the
superseded -0.0919, which the paper already reports as not reproducible.

**S20's five-filter sweep is not reproducible here, and `06_filter_sweep.py`
does not claim to reproduce it.** Two independent reasons. S20 was computed
under the same subsampling and depth-thinning design as section 2.2, which is
absent for the reason just given. And two of its five filters rest on a base it
calls "homology complete", 15,661 genes; that base cannot be rebuilt from the
deposited tables, and the two readings that look right, `source ==
"Trigos2017"` and an integer phylostratigraphic rank, give 15,123 and 15,128.
Guessing a third reading until one gave 15,661 would be fitting the filter to
the answer. What `06_filter_sweep.py` does instead is sweep the expression
filters, which are definable, on this deposit's own estimator. It gives a
change of +0.070 to +0.111 and a dose-response of +0.92 to +0.97 across four
filters, against S20's +0.064 to +0.120 and +0.92 to +0.98. The claim section
2.3 makes survives; the exact rows are S20's and stay S20's.

**The atlas-to-pseudobulk step is not covered end to end.** Every data-gated
test begins at a pseudobulk `.npz`, so a green suite says the analysis is
reproducible from that file, not from the 13 GB atlas. What is now pinned is
the rule `00_build_pseudobulk_luca.py` applies: a test asserts the 13 published
donors and that six of them carry fewer than 30 ciliated cells, which only the
frozen rule admits. Run the builder with `--dry-run` to check the rule against
the atlas without the 20-minute pass.

The figures are redrawn from the same tables with plain matplotlib, so they
are not byte-identical to the PNGs in the manuscript, which used a house
style. The numbers and the panel content are the same.

## Install and run

```bash
git clone https://github.com/nk-008120/gene-age-ciliated-reference
cd gene-age-ciliated-reference
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

export GENEAGE_DATA=/path/to/data      # see data/README.md
make test                              # the full suite, seconds
make discovery                         # sections 2.1 to 2.2
make replication                       # section 2.3
make tube                              # section 2.5
make culture                           # sections 2.7 to 2.9
make figures                           # figures 1 to 3
```

The tests skip rather than fail when a dataset is absent, so `make test` is
meaningful on a bare checkout: 8 of the 16 run there, including the four that
pin the abstract's claims against the tables in `tests/data/`. To run everything, set `GENEAGE_LUCA_PB`,
`GENEAGE_DISCOVERY_PB` and `GENEAGE_CULTURE_DIR` as well; `data/README.md`
says what each points at.

The data are public and are not committed. `data/README.md` lists every accession and how to build the two derived tables.

## How the estimator works

For one tumour-normal pair:

1. per gene, the log2 fold change between the two states, on counts per million computed over the genes retained for that call;
2. that change residualised within 20 quantile bins of tissue specificity, so a gene is compared only against genes of similar breadth;
3. the mean residual of old genes (phylostrata 1 to 3) minus the mean residual of animal-born genes (strata 6 to 9).

Strata 4 to 5 and 10 to 16 enter the residualisation but not the contrast.

```python
from geneage import GeneAgeIndex, shift, cilia_gene_set, read_gmt

index = GeneAgeIndex.build(gene_ids, ages, tau)   # once per dataset
value = shift(tumour_counts, normal_counts, index)

cilia = index.symbol_mask(cilia_gene_set(read_gmt("c5.go.bp.symbols.gmt")))
without_cilia = shift(tumour_counts, normal_counts, index, drop=cilia)
```

The `drop` argument is the whole point. Deleting a gene set re-normalises and re-bins without it rather than masking it afterwards, which is what makes a deletion a controlled removal instead of a reweighting. `tests/test_reproduces_paper.py` asserts that the two differ.

## The two nulls

They answer different questions and the paper uses both.

`matched_random_deletion` asks whether the cilium set is special. It deletes a random set of the same size, matched gene for gene on tissue-specificity bin and age block, so everything the estimator responds to is held constant except which genes are in the set. This is the null behind every statement of the form "none of 200 random deletions reaches the cilia value".

`matched_label_null` asks whether a shift exceeds label noise. It permutes gene-age labels within joint bins of tissue specificity and expression, so permuted labels keep the marginal relationship between age, breadth and abundance.

## Layout

```
src/geneage/      estimator, gene sets, nulls, pseudobulk, symbol tables,
                  cluster-robust inference
analysis/         one script per result, each with its frozen rules in the docstring
tests/            unit tests and assertions of the published numbers
data/             not committed; see data/README.md for accessions
results/          scripts write here
```

Each analysis script's docstring states the rules that were fixed in writing before its data file was opened, and the result the paper reports. The frozen-rules documents themselves, timestamped, are in the paper's supplementary materials.

## Pseudobulk from large atlases

The lung atlas is 13 GB. `h5ad_pseudobulk` sums counts per group by streaming the CSR blocks, which keeps peak memory in the hundreds of megabytes. It takes the HDF5 path to the count matrix, because atlases differ in where they keep raw counts: `layers/count` for the lung atlas, `raw/X` for the fallopian tube atlas, whose `X` holds normalised values. Passing the wrong one gives a normalised matrix and a wrong answer, so the scripts name it explicitly rather than guessing.

Counts are summed and never averaged. The estimator normalises them itself, and it must do so after any deletion.

## Licence

MIT, see `LICENSE`. The data are each under their own terms; `data/README.md` names the source for every file.

## The composition diagnostic

`geneage.reference_report(tumour, reference, index)` returns, for one patient: the pooled
estimate, the estimate against each annotated normal cell type alone, the spread across
those, the pooled estimate recomputed with each type removed in turn, and a flag when a
single removal moves the pooled estimate by more than the pooled estimate's own magnitude
and by more than an absolute floor. `geneage.weighted_prediction` returns the
transcript-weighted mean of the per-type estimates, which predicts the pooled estimate
across the 23 lung patients in this paper.

`report.removal_ratio` is the continuous quantity behind the flag, the largest single
removal over the pooled estimate's magnitude, and `report.removal_ratios` gives it per
cell type. Report those; the flag is a convenience built on top of them.

The floor exists because the ratio alone is unbounded as the pooled estimate approaches
zero. It is exported as `geneage.DEFAULT_FLOOR`, is 0.02, and is a convention I adopted rather than
a result; pass `floor=0.0` for the bare ratio test or choose your own threshold on the
ratio.

`weighted_prediction` predicts the pooled estimate with slope 0.945 and intercept -0.041
**in the two lung cohorts of this paper**. Those coefficients are tissue-specific: in
melanoma the same regression gives slope 1.82 and intercept +0.040. The linear structure
holds in both; do not carry the numbers across tissues.

`tests/test_reproduces_paper.py::test_diagnostic_reproduces_lung_discovery` asserts the
published values for discovery patient 18.

## What this deposit does not cover

Two parts of the culture arm are absent and **cannot be recomputed from what was saved**:
the per-laboratory shift computation from the raw series, and the gene-set deletion table
for that arm. The saved intermediate holds one expression vector per laboratory rather
than the two arms the deletion table requires, so reproducing them means requantifying the
raw series from the original accessions. The accessions are listed in `S12_accessions.csv`
alongside the paper. This is a real gap, not a packaging oversight, and it is the one part
of the paper a reader cannot rerun from here.

## Reproducing the figures

    export GENEAGE_TABLES=$PWD/tables
    python3 analysis/05_figures.py

Four of the five figures come from the committed tables alone. The depth-matched control
needs the single-cell pseudobulk, which is not deposited; build its input first with
`python3 analysis/07_depth_matched.py` and `GENEAGE_DATA` set, then rerun the figures.

The composition diagnostic is not regenerated: the per-type range endpoints it draws are
not recorded in `S33_composition_diagnostic.csv`.