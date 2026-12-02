PYTHON ?= python3.11
VENV ?= .venv
BIN := $(VENV)/bin

.PHONY: install install-train test test-all lint format dry-run clean

$(BIN)/python:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip

install: $(BIN)/python
	$(BIN)/pip install -e ".[dev]"

install-train: $(BIN)/python
	$(BIN)/pip install -e ".[dev,train]"

test:
	$(BIN)/pytest -n auto -m "not slow"

test-all:
	$(BIN)/pytest -n auto

lint:
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format:
	$(BIN)/ruff check --fix .
	$(BIN)/ruff format .

# End-to-end run of every entry point, config, job script and output with fake clients
dry-run:
	PYTHON=$(BIN)/python bash scripts/dry_run.sh

clean:
	rm -rf .pytest_cache .ruff_cache build dist src/*.egg-info
