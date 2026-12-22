# project-iris
🪻 Spatial encoding of information as images; context carried by layout &amp; adjacency

| Application card | Repository evidence |
| --- | --- |
| Purpose & scope | Prototype codec and benchmark for time-boxed, bit-plane layered trajectory surface agent memory (`512x512` lossless RGB PNG). See [SPEC.md](docs/specs/0001-layered-trajectory-surface/SPEC.md) and [image-memory-exploration.md](docs/references/image-memory-exploration.md). |
| Entry points & code map | Codec package: [src/iris/codec.py](src/iris/codec.py), [src/iris/surface.py](src/iris/surface.py), [src/iris/substrate.py](src/iris/substrate.py), [src/iris/rs_ecc.py](src/iris/rs_ecc.py), [src/iris/models.py](src/iris/models.py). Benchmarks: [benchmarks/run_benchmark.py](benchmarks/run_benchmark.py). Tests: [tests/test_iris_codec.py](tests/test_iris_codec.py). Docs: [CONSTITUTION.md](docs/CONSTITUTION.md), [testing.md](docs/references/testing.md). |
| Critical flows & dependencies | Upper `4` bits/ch render non-human-UI temporal trajectory geometry; lower `4` bits/ch pack self-decoding vertical time-strips (zlib + GF(256) RS-ECC + CRC32 + `surface_crc32`). Runtime deps: Python `3.11+`, `Pillow`, `NumPy` ([pyproject.toml](pyproject.toml)); SQLite stdlib for baseline benchmarks. |
| Contracts & invariants | Lossless PNG transport only (lossy JPEG yields `0` false-OK strips); standalone time-window crops decode without external index and flag 4-way clipping; epigenetic mutations alter `0` birth-content bytes (`content_crc32` immutable); `1`-bit upper-plane tamper triggers `TAMPER_SURFACE`. Enforced by [tests/test_iris_codec.py](tests/test_iris_codec.py) and [CONSTITUTION.md](docs/CONSTITUTION.md). |
| Validation | Local `make test` (`16/16` passing in `~1.0s`), `make bench` (`16..2,000` events + `10,937`-event capacity probe), and `make check` (`kit check --project`, `kit health`). No hosted Python CI workflow or live VLM QA eval yet ([testing.md](docs/references/testing.md)). |

<!-- BEGIN KIT-MANAGED README BADGES -->
[![Last commit](https://img.shields.io/github/last-commit/inexoai/project-iris)](https://github.com/inexoai/project-iris/commits) [![Open issues](https://img.shields.io/github/issues/inexoai/project-iris)](https://github.com/inexoai/project-iris/issues) [![Pull requests](https://img.shields.io/github/issues-pr/inexoai/project-iris)](https://github.com/inexoai/project-iris/pulls) [![Release](https://img.shields.io/github/v/release/inexoai/project-iris)](https://github.com/inexoai/project-iris/releases)
<!-- END KIT-MANAGED README BADGES -->

## References

- [Layered Trajectory Surface Spec](docs/specs/0001-layered-trajectory-surface/SPEC.md): course-corrected architecture, bit-plane split, decisions, and validation evidence.
- [Spatial Image-Encoded Agent Memory (Exploration)](docs/references/image-memory-exploration.md): course-corrected thesis, `16..2,000`-event benchmarks (`10,937`-event capacity probe), SQLite/vector comparisons, and superseded Kanban UI track.

## Maintainers

Maintained by the [inexoai](https://github.com/inexoai) team.
