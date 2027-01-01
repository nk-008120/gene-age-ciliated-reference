# Reproduce the paper. Set GENEAGE_DATA first; see data/README.md.
PY ?= python3
DATA ?= $(CURDIR)/data
export GENEAGE_DATA = $(DATA)

.PHONY: all test discovery replication tube culture figures pseudobulk clean

all: test discovery replication tube culture figures

test:
	$(PY) -m pytest tests/ -q

discovery:
	$(PY) analysis/01_discovery_lung.py

replication:
	$(PY) analysis/02_replication_luca.py $(DATA)/derived/luca_pb.npz

tube:
	$(PY) analysis/03_fallopian_tube.py $(DATA)/sources/ft.h5ad

culture:
	$(PY) analysis/04_culture_arm.py

figures:
	$(PY) analysis/05_figures.py

pseudobulk:
	$(PY) analysis/00_build_pseudobulk_luca.py $(DATA)/sources/luca_core_atlas.h5ad $(DATA)/derived/luca_pb.npz

clean:
	rm -rf results/*.csv results/*.png .pytest_cache
	find . -name '__pycache__' -type d -exec rm -rf {} +
