PYTHON ?= python3
VENV := .venv
BIN := $(VENV)/bin

export PYTHONPATH := $(CURDIR)/src

.PHONY: default run check test format clean clean-all install

default: run

# Auto-creates .venv and installs dependencies only when pyproject.toml is newer than .venv/.installed
$(VENV)/.installed: pyproject.toml
	@command -v $(PYTHON) >/dev/null || { echo "Python ($(PYTHON)) not found."; exit 1; }
	@test -d $(VENV) || $(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip -q
	$(BIN)/pip install -e ".[dev]" -q
	@touch $@

install: $(VENV)/.installed

SRC = $(shell find src tests -name '*.py' 2>/dev/null) pyproject.toml

# Lint + Type-check stamp: skips redundant ruff & mypy if sources have not changed
.check-stamp: $(VENV)/.installed $(SRC)
	$(BIN)/ruff check src tests
	$(BIN)/mypy src tests
	@touch $@

# Runs the main entrypoint (pass optional CLI flags via ARGS="...")
run: .check-stamp
	$(BIN)/python src/main.py $(ARGS)

check: .check-stamp

# Runs the test suite via pytest
test: $(VENV)/.installed
	$(BIN)/pytest

# Formats and auto-fixes code via ruff
format: $(VENV)/.installed
	$(BIN)/ruff format src tests
	$(BIN)/ruff check --fix src tests

clean:
	rm -rf .check-stamp .pytest_cache .mypy_cache .ruff_cache build dist
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true

clean-all: clean
	rm -rf $(VENV)
