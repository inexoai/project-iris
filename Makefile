.DEFAULT_GOAL := help

.PHONY: help test bench bench-assets check

help:
	@printf '%s\n' 'Project Iris developer workflow'
	@printf '%s\n' ''
	@printf '%s\n' 'Targets:'
	@printf '%s\n' '  make test          Run pytest unit, crop, tamper, and scale suite'
	@printf '%s\n' '  make bench         Run benchmark suite without overwriting PNG assets'
	@printf '%s\n' '  make bench-assets  Run benchmark suite and regenerate reference PNG assets'
	@printf '%s\n' '  make check         Run Kit project contract and health checks'

test:
	python3 -m pytest -v

bench:
	python3 benchmarks/run_benchmark.py --no-write-assets

bench-assets:
	python3 benchmarks/run_benchmark.py

check:
	kit check --project
	kit health
	kit config check --json
