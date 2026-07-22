PYTHON ?= python3

.PHONY: help install-dev format lint test check

help:
	@echo "install-dev  Install the package and development tools"
	@echo "format       Format Python sources with Ruff"
	@echo "lint         Run Ruff without modifying files"
	@echo "test         Run lightweight repository tests"
	@echo "check        Run compilation, lint, and tests"

install-dev:
	$(PYTHON) -m pip install -e '.[dev]'

format:
	$(PYTHON) -m ruff format src tools tests
	$(PYTHON) -m ruff check --fix src tools tests

lint:
	$(PYTHON) -m ruff check src tools tests

test:
	$(PYTHON) -m pytest

check:
	$(PYTHON) -m compileall -q src tools tests
	$(MAKE) lint
	$(MAKE) test
