# Test fixtures

Five small tables, deposited so that the claims they carry can be tested on a
bare checkout with no atlas and no environment variables.

| File | Source | What it pins |
|---|---|---|
| `characterisation.csv` | S32 | The pooled estimate against the transcript-weighted mean of its parts, 23 lung patients |
| `melanoma_pooling.csv` | add-on 6, A6 | The same quantity in melanoma, where the offset reverses sign |
| `composition_diagnostic.csv` | S33 | The diagnostic on 27 patients in three cohorts |
| `luca_donor_cells.csv` | S24 | The 13 replication donors and their ciliated cell counts |

These are published outputs, not inputs. A test that reads one of them checks
that the number in the paper is the number the arithmetic gives, not that the
pipeline that produced it still runs. The pipeline tests are the ones gated on
`GENEAGE_*`.
