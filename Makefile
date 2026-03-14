.PHONY: install install-dev test test-fast lint fmt typecheck clean docs backtest

PYTHON := python3
PIP    := pip3

install:
	$(PIP) install -e .

install-dev:
	$(PIP) install -e ".[dev,notebooks]"
	pre-commit install

test:
	pytest tests/ -v --cov=quantcore --cov-report=term-missing

test-fast:
	pytest tests/ -v -x -q --no-header --tb=short

test-bench:
	pytest tests/ -v --benchmark-only

lint:
	ruff check quantcore/ tests/

fmt:
	black quantcore/ tests/
	ruff check --fix quantcore/ tests/

typecheck:
	mypy quantcore/

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "htmlcov"      -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete

backtest:
	$(PYTHON) scripts/run_backtest.py

demo:
	$(PYTHON) scripts/demo.py

.DEFAULT_GOAL := help
help:
	@echo ""
	@echo "  QuantCore — Systematic Quant Trading & Risk Platform"
	@echo ""
	@echo "  make install       Install package"
	@echo "  make install-dev   Install with dev extras"
	@echo "  make test          Run full test suite with coverage"
	@echo "  make test-fast     Run tests (fail-fast, quiet)"
	@echo "  make lint          Run ruff linter"
	@echo "  make fmt           Auto-format with black + ruff"
	@echo "  make typecheck     Run mypy type checker"
	@echo "  make backtest      Run example backtest"
	@echo "  make demo          Run full platform demo"
	@echo "  make clean         Remove build artifacts"
	@echo ""
