PYTHON ?= python
CONFIG ?= configs/events/event_001_notebook.example.yaml

.PHONY: install compile test audit check clean plan

install:
	$(PYTHON) -m pip install -e .

compile:
	$(PYTHON) -m compileall -q src tools tests

test:
	$(PYTHON) -m pytest -q

audit:
	$(PYTHON) tools/check_project.py

check: compile test audit

plan:
	$(PYTHON) tools/run_event_pipeline.py $(CONFIG)

clean:
	find . -type d -name '__pycache__' -prune -exec rm -rf {} +
	find . -type f -name '*.pyc' -delete
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
