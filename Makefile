SHELL := /bin/bash
.DEFAULT_GOAL := help
UV ?= uv
PY := $(UV) run python

# Sample sizes for `make evals` (see README: test sample is fixed and seeded).
EVAL_N ?= 60
EVAL_MODE ?= auto

.PHONY: help
help: ## List targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-14s %s\n", $$1, $$2}'

.PHONY: install
install: ## Install Python and UI dependencies
	$(UV) sync
	cd ui && npm ci

.PHONY: up
up: ## Start Postgres (pgvector) and Phoenix in Docker
	docker compose up -d db phoenix
	@echo "waiting for Postgres..."; \
	for i in $$(seq 1 60); do \
	  docker compose exec -T db pg_isready -U cra -d cra >/dev/null 2>&1 && echo "Postgres ready" && exit 0; sleep 1; \
	done; echo "Postgres did not become ready" && exit 1

.PHONY: down
down: ## Stop the Docker services
	docker compose --profile app down

.PHONY: data
data: ## Download CUAD v1 (CC BY 4.0) and build the seeded dev/test splits
	$(PY) -m evals.download_cuad
	$(PY) -m evals.build_split

.PHONY: migrate
migrate: ## Apply database migrations
	$(UV) run alembic upgrade head

.PHONY: dev
dev: migrate ## Run API (:8000), worker and UI (:5173) locally
	bash scripts/dev.sh

.PHONY: stack
stack: ## Run the whole stack (app, worker, db, phoenix) in Docker
	docker compose --profile app up -d --build

.PHONY: fmt
fmt: ## Format and autofix
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

.PHONY: lint
lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

.PHONY: typecheck
typecheck:
	$(UV) run pyright

.PHONY: test
test: ## Run tests (fake model, no tokens)
	$(UV) run pytest

.PHONY: check
check: lint typecheck test ## ruff + pyright + pytest (what CI runs)

.PHONY: evals
evals: ## Run approaches A, B, C on the test sample, then write the README table
	$(PY) -m evals.run_evals --approach A --split test --n $(EVAL_N) --mode $(EVAL_MODE)
	$(PY) -m evals.run_evals --approach B --split test --n $(EVAL_N) --mode $(EVAL_MODE)
	$(PY) -m evals.run_evals --approach C --split test --n $(EVAL_N) --mode $(EVAL_MODE)
	$(PY) -m evals.bootstrap
	$(PY) -m evals.report

.PHONY: evals-fake
evals-fake: ## Same as evals, with the fake model (no tokens, checks the pipeline only)
	$(MAKE) evals EVAL_MODE=fake

.PHONY: evals-dev
evals-dev: ## Run approach B on the 10-contract dev set (for error analysis)
	$(PY) -m evals.run_evals --approach B --split dev --n 10 --mode $(EVAL_MODE)

.PHONY: bootstrap
bootstrap: ## 95% bootstrap intervals over contracts from the existing runs (no model calls)
	$(PY) -m evals.bootstrap

.PHONY: report
report: ## Rewrite the README results table from evals/results/*.json
	$(PY) -m evals.report

.PHONY: loadtest
loadtest: ## 10 concurrent uploads against a running API with the fake model
	bash loadtest/run.sh

.PHONY: ui
ui: ## Build the UI into ui/dist
	cd ui && npm ci && npm run build
