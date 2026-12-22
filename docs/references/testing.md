# Testing Reference

## Purpose

- Record the project's durable commands, suites, environments, automation, and evidence expectations
- Follow `rules/testing-and-environment-validation.md` for the mandatory cross-project testing and production-safety contract
- Keep feature-specific testing details in the current feature's `SPEC.md` VALIDATION and OUTCOME sections

## Code-Level Validation

| Layer | Command | PR workflow or check | Required | Notes |
| --- | --- | --- | --- | --- |
| Unit & integrity suite | `make test` (`python3 -m pytest -v`) | Local validation (no Python CI workflow configured yet) | yes | Covers RS-ECC repair/rejection, `16..2,000`-event round-trips, standalone crops, 4-direction clipping, non-destructive epigenetic mutation, 1-bit visual tamper detection, JPEG rejection, `2x`/`4x` mipmaps, and 2-bit LSB mode (`tests/test_iris_codec.py`). |
| Benchmark & capacity check | `make bench` (`python3 benchmarks/run_benchmark.py --no-write-assets`) | Local validation | yes | Verifies `16`, `100`, `500`, `2,000`-event encode/decode/crop against SQLite, JSON/gzip/TSV, PSNR bounds, vector recall, and single-image capacity probe. |
| Project contract check | `kit check --project && kit health && kit config check --json` | Local validation | yes | Verifies Kit v3.0.74 contract coherence, zero drift, and valid `.kit.yaml` schema. |

## High-Level Suites

| Suite | Type | Environment | Command | Automation | Evidence |
| --- | --- | --- | --- | --- | --- |
| Asset regeneration & visual check | Prototype artifact generation | local | `python3 benchmarks/run_benchmark.py` | manual | `docs/references/assets/week-trajectory-surface.png`, `docs/references/assets/week-trajectory-crop.png` |

## Environment Preflights

- Working directory: repository root (`/agent/repos/project-iris` in Cloud Agent VMs, or local linked worktree).
- Supported toolchain: Python `3.11+` (verified on Python `3.12.3`), `numpy>=1.26`, `pillow>=10.0`, `pytest>=8.0`, and `kit v3.0.74` (Go CLI).
- Harmless preflight command: `python3 -c "import PIL, numpy, pytest; print(PIL.__version__, numpy.__version__, pytest.__version__)"`.
- No external databases, containers, cloud accounts, or network services are required for tests or benchmarks (SQLite runs against temporary files via stdlib `sqlite3`).
- Staging and production environments are not applicable (library/prototype stage).

## Credentials And Test Data

- No credentials or secrets are required for local tests or benchmarks.
- All test and benchmark datasets are deterministic synthetic time-ordered interaction streams generated in memory (`make_synthetic_week` / `generate_week_dataset`).
- SQLite benchmark databases are created in temporary files and removed immediately in `finally` blocks.

## Evidence And Retention

- Keep `tmp/` ignored if used for scratch artifacts.
- Record validation outputs and outcomes in the active feature `SPEC.md` (`docs/specs/0001-layered-trajectory-surface/SPEC.md`) and pull request `Evidence` section.

## Automation And Fallbacks

- Repository currently runs Kit-managed workflows (`.github/workflows/auto-assign.yml`, `mint-release.yaml`, `readme-application-card.yml`); Python test execution is currently run locally via `make test` and `make bench`.

## CI Performance

- Local `make test` completes in `~1.0s` (`13` tests including `2,000`-event round-trip).
- Local `make bench` completes in `~5-7s` (including binary-search max-capacity probe up to `10,937` events).

## Known Gaps

- No GitHub Actions workflow runs `pytest` automatically on pull requests yet.
- Live hosted VLM QA accuracy evaluation (testing whether real frontier VLMs locate bursts and choose crop windows from `week-trajectory-surface.png`) is not yet implemented; VLM token costs are currently computed from documented provider tile formulas.
