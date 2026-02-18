PY ?= .venv/bin/python
PIP ?= .venv/bin/pip
SHELL := /usr/bin/env bash

VENV := .venv
PYTHON := $(VENV)/bin/python
CONFIG ?= configs/smoke.yaml
SPLIT ?= val

.PHONY: setup data train eval report all clean

setup:
	@# venv bootstrap: host may lack ensurepip and system pip may be PEP668-managed
	@if [ -d .venv ] && [ ! -x .venv/bin/python ]; then rm -rf .venv; fi
	@if [ ! -d .venv ]; then python3 -m venv --without-pip .venv; fi
	@if [ ! -x .venv/bin/pip ]; then python3 -c "import pathlib,urllib.request; p=pathlib.Path('.venv/get-pip.py'); p.parent.mkdir(parents=True,exist_ok=True); urllib.request.urlretrieve('https://bootstrap.pypa.io/get-pip.py', p)"; .venv/bin/python .venv/get-pip.py; fi
	bash scripts/setup_venv.sh

data: setup
	$(PYTHON) -m coco_rag.cli data --config $(CONFIG)

train: setup
	$(PYTHON) -m coco_rag.cli train --config $(CONFIG) --all-experiments

eval: setup
	$(PYTHON) -m coco_rag.cli eval --config $(CONFIG) --split $(SPLIT)

report: setup
	$(PYTHON) -m coco_rag.cli report --config $(CONFIG)

all: data train eval report

clean:
	rm -rf __pycache__ .pytest_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
