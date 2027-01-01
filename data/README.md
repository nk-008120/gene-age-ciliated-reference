# Data

Nothing in this directory is committed. Every file is public and is either downloaded or built by the steps below. Point `GENEAGE_DATA` at wherever you put them.

```
data/
  sources/     downloaded, unmodified
  derived/     built by the steps below
```

## sources/

| File | What it is | Where from |
|---|---|---|
| `pnas.1617743114.sd01.txt` | Phylostratum assignments for human genes, the main gene-age map | Supplementary dataset 1 of Trigos et al. 2017, PNAS 114:6406. The publisher refuses automated download; fetch it from the article page by hand. SHA-256 `367eb6f4af482a2e545c5ea37e6310867b48137cc0e2716a8a315dc398260bf1`, 250,779 bytes, 17,318 genes in 16 phylostrata |
| `c5.go.bp.v2025.1.Hs.symbols.gmt` | GO biological process gene sets, used to define the cilium set | MSigDB, [gsea-msigdb.org](https://www.gsea-msigdb.org/gsea/msigdb), collection C5, version 2025.1.Hs |
| `GTEx_Analysis_v10_RNASeQCv2.4.2_gene_median_tpm.gct.gz` | Median TPM per tissue, used to compute tissue specificity | [gtexportal.org](https://gtexportal.org/home/downloads/adult-gtex), GTEx v10 |
| `human_phylomap_DL2010.tsv` | Second gene-age map | Domazet-Lošo and Tautz 2010, Nature 468:815, supplementary |
| `phylomap_BMC2013_human.tsv` | Third gene-age map | Neme and Tautz 2013, BMC Genomics 14:117, supplementary |
| `main_HUMAN.csv` | Fourth gene-age map, consensus ages | Liebeskind et al. 2016, Genome Biol Evol 8:1812 |
| `hgnc_complete_set.txt` | Symbol to Ensembl mapping | [genenames.org](https://www.genenames.org/download/archive/) |
| `luca_core_atlas.h5ad` | Lung cancer atlas, core, 892,296 cells | [CELLxGENE](https://cellxgene.cziscience.com), Salcher et al. 2022, Cancer Cell 40:1503 |
| `ft.h5ad` | Fallopian tube atlas, 131,218 cells | CELLxGENE collection `380ade76-e561-49a8-afb2-0f10b39c2c72`, Weigert et al. 2025, Nat Commun 16:372 |

The single-cell datasets used elsewhere in the paper are GSE131907 (lung, the discovery cohort), GSE176078 (breast) and the colorectal atlas; bulk tumour data are from 12 TCGA cohorts. Supplementary table S12 of the paper lists every accession with its download date.

## derived/

Two tables, built once and reused by every script.

**`gene_ages_filled.tsv`** is one row per gene: `ensembl_id`, `symbol`, `rank` (phylostratum), `source`. Built by taking the Trigos map as primary and filling genes it does not cover from the Liebeskind consensus ages. 18,883 genes carry both an age and a tissue-specificity value; 89.6 percent of the labels come from Trigos. The `source` column records which map each row came from, so the sensitivity analysis across maps can be rerun.

**`tau.pkl`** is tissue specificity per gene, as a dict of `{ensembl_id: (tau, flag)}`. Tau is the Yanai et al. 2005 statistic computed over GTEx median TPM per tissue:

```
tau = sum_i (1 - x_i / max(x)) / (n - 1)
```

over the n tissues, with x the median TPM. Tau is 0 for a gene expressed equally everywhere and 1 for a gene expressed in one tissue only.

**`sc_pseudobulk.npz`** is the discovery lung pseudobulk from GSE131907, keyed by HGNC symbol: `PB` (genes by columns), `genes`, `keys` ("patient|cell type", where the malignant label is `tumourEpi`), `ncells`. Script 01 rebuilds its 16,806-gene context from `hgnc_complete_set.txt`, `tau.pkl` and `allX.npz`, and reproduces the frozen gene order exactly.

**`allX.npz`** is phylostratum per HGNC symbol, as `sy` and `A`. This is the symbol-keyed age source the discovery analysis used; `gene_ages_filled.tsv` is the Ensembl-keyed one used everywhere else. They agree on content and differ in keying.

**`lab_meta.csv`** and **`retention.csv`** are the culture arm's per-laboratory tables. `lab_meta.csv` has all 18 laboratories with their shift, lineage, GEO series, cell line, arrest method and entry statistic. `retention.csv` has the 17 that the matched null covers, with the tissue-specificity-only and matched values. The published supplementary table S5 is the two merged for those 17; the eighteenth laboratory, Pereira, appears only in `lab_meta.csv` because it has no matched null. Set `GENEAGE_CULTURE_DIR` to the directory holding both.

**`luca_pb.npz`** is the lung pseudobulk, built from `luca_core_atlas.h5ad` by `analysis/00_build_pseudobulk_luca.py`. One streaming pass, about 20 minutes. Holds `PB` (groups by genes, summed counts), `keys` ("donor|cell type"), `genes` and `counts`.

## A note on the gene-age map

The magnitude of every result in the paper varies about 2.3-fold across the four maps. That variation is the phenomenon the phylostratigraphy dispute is about, and the paper reports it rather than choosing a map. If you rerun this code with a different map in `gene_ages_filled.tsv`, expect the numbers to move and the signs and orderings to hold.

The Trigos file was re-downloaded and checksummed against the project's working copy before the paper was finalised; the two were byte-identical. The hash above is what any rerun should match.
