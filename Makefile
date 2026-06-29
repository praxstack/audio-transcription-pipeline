.DEFAULT_GOAL := help
PY ?= python3.11

.PHONY: help install test lint fmt check clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

install: ## Create .venv and install the package + dev tools
	./scripts/setup-dev.sh

test: ## Run the test suite
	pytest -q

lint: ## Lint with ruff
	ruff check .

fmt: ## Auto-format with ruff
	ruff format .

check: ## Full gate: lint + format check + tests (mirrors CI)
	ruff check .
	ruff format --check .
	pytest -q

clean: ## Remove build/test artifacts and caches
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
