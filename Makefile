# Thin wrappers. Every line below is also a plain command (see README) for native Windows, so no shell
# operators here. `make ci` runs the same steps as the `checks` job in .github/workflows/ci.yml.
PY ?= uv run python
# commits whose tests are checked, for example LOCK_RANGE=v1..HEAD (default: origin/main..HEAD)
LOCK_RANGE ?=

.PHONY: install lint typecheck test test-fast skeleton repro repro-full verify page freeze tune-dev prereg-check test-lock audit verify-smoke ci

install:
	uv sync --extra dev

install-bench:
	uv sync --extra dev --extra bench

lint:
	uv run ruff check .
	uv run ruff format --check tab evalkit bench report ci

typecheck:
	uv run mypy --strict evalkit
	uv run mypy tab

test:
	$(PY) ci/timing_gate.py 180 -- $(PY) -m pytest -q

test-fast:
	$(PY) -m pytest -q -x tests/unit tests/contract

skeleton:
	$(PY) -m bench.cli skeleton

repro:
	$(PY) ci/timing_gate.py 900 -- $(PY) -m bench.cli repro

repro-full:
	$(PY) -m bench.cli repro-full --cpus 8

verify:
	$(PY) -m bench.cli verify --results results/full/results.json

page:
	$(PY) -m report.build --results results/full/results.json

freeze:
	$(PY) -m bench.cli freeze

tune-dev:
	$(PY) -m bench.tune_dev --cpus 8

prereg-check:
	$(PY) ci/dataset_hash.py
	$(PY) ci/prereg_order.py

test-lock:
	$(PY) ci/test_lock.py $(LOCK_RANGE)

audit:
	uv export --locked --no-hashes --extra dev --format requirements-txt -o .cache/requirements-audit.txt
	uvx --python 3.12 pip-audit -r .cache/requirements-audit.txt --progress-spinner off

verify-smoke:
	$(PY) -m bench.cli verify --results results/smoke/results.json

ci: lint typecheck prereg-check test-lock test audit skeleton repro verify-smoke
