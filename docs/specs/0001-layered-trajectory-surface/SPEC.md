---
kit_metadata_version: 1
artifact: "spec"
workflow_version: 3
phase: "complete"
feature:
  id: "0001"
  slug: "layered-trajectory-surface"
  dir: "0001-layered-trajectory-surface"
---
# SPEC

## PURPOSE

Course-correct Project Iris away from human-readable Kanban dashboards toward a time-boxed, bit-plane layered trajectory surface. The goal is to prove and benchmark an image-native memory format where a single compact lossless PNG packs dense, exact temporal memory underneath a fixed-token visual trajectory surface ("an image is worth 1000 words" riding on top of the information packed into it).

## CONTEXT

- The prior exploration (`docs/references/image-memory-exploration.md`) tested a `2180 x 996` px (`2.17 MP`) human-readable Kanban swimlane chart holding `16` synthetic events (`3,196 B` raw = `1,472 B/MP` = `0.012 bits/px`). Spending `99.95%` of RGB bit capacity on typography, card borders, headers, and `60%` empty grid cells caused `9x` disk bloat vs SQLite and `3.5x` token overhead vs compact TSV.
- Human readability of raw pixels is not the core requirement. Memory carries time-dependent, mostly linear context: tracing interactions across time draws trajectories between ideas on a 2D surface.
- Off-the-shelf VLMs cannot read arbitrary bit noise, while pure visual renderings lose exactness and bloat pixels when forced to draw English prose. Fusing two bit-plane layers inside one compact lossless PNG resolves both constraints.
- Repository is at exploration stage (no prior application source code). Tracking issue: https://github.com/inexoai/project-iris/issues/3.

## REQUIREMENTS

- Encode a time-boxed memory window (default: one week, `168` hours) into a compact lossless RGB PNG (default `512 x 512` px).
- **Surface layer (upper 4 bits per RGB channel):** non-human-UI temporal trajectory geometry where `X` is continuous time and `Y` is semantic/conceptual position. Plot interaction nodes, causal/contextual trajectory lines, state hue (`LIVE`, `SUPERSEDED`, `RETIRED`), convergence heat, and preserve coarse gestalt under `2x`/`4x` downsampling.
- **Substrate layer (lower 4 bits per RGB channel, `12 bits/px` = `1.5 B/px`):** partition horizontally along `X` into deterministic vertical time-strips (default `7` daily strips, configurable e.g. `28` 6-hour strips). Each strip is self-framed with sync sentinels, header metadata, zlib-compressed events and trajectory edges, GF(256) Reed-Solomon ECC parity, `content_crc32`, and `surface_crc32` (hashing the upper 4 bits of that strip). Zero-pad unused strips so PNG DEFLATE compresses quiet windows cleanly.
- **Perceptual transparency:** fusing substrate bits into the lower 4 bits caps per-channel pixel delta at `<= 15/255` (`<6%`) and preserves high PSNR against the clean surface layer.
- **Standalone crop decode & lineage tracing:** cropping any horizontal time window (`t1..t2`) decodes intact strips with zero external index, flags clipped edge strips explicitly, and reconstructs cross-idea trajectory lineage directly from the crop.
- **Non-destructive epigenetic mutation:** updating an event's epigenetic state (`LIVE -> SUPERSEDED -> RETIRED`) preserves its immutable birth-content bytes (`0` content bytes altered, `content_crc32` preserved) while updating state metadata and `surface_crc32`.
- **Integrity & tamper detection:** RS-ECC repairs mild barcode/substrate bit noise, rejects heavy corruption, detects single-bit upper-layer surface tampering via `surface_crc32`, and rejects lossy JPEG recompression with zero false positives.
- **Honest quantitative benchmark:** measure `16`, `100`, `500`, and `2,000` synthetic time-ordered events against SQLite, raw JSON, gzip JSON, compact TSV, VLM vision-token formulas (GPT-4o high, Claude, Gemini), PSNR/max-delta, and a cosine vector-store neighborhood recall baseline.
- **Non-goals:** replacing SQLite for ad-hoc cross-year relational OLTP queries; running live hosted VLM API evaluations in this lane.

## ACCEPTED PLAN

1. Populate `docs/CONSTITUTION.md` with Project Iris invariants, constraints, non-goals, and definitions.
2. Implement the modular Python codec under `src/iris/`:
   - `src/iris/models.py`: `EpigeneticState`, `MemoryEvent`, `TrajectoryEdge`, `SurfaceConfig`, `DecodedStrip`, `DecodeResult`.
   - `src/iris/rs_ecc.py`: pure-Python GF(256) Reed-Solomon ECC encoder/decoder.
   - `src/iris/surface.py`: upper-4-bit temporal trajectory renderer and multi-scale mipmap helper.
   - `src/iris/substrate.py`: lower-4-bit time-strip packer/unpacker with sync markers, zlib, RS-ECC, `content_crc32`, and `surface_crc32`.
   - `src/iris/codec.py`: unified `encode_surface`, `decode_surface`, `decode_time_crop`, `trace_idea_lineage`, and `mutate_epigenetic_state`.
3. Add verification suite in `tests/test_iris_codec.py` covering round-trips (`16..2,000` events), standalone crops, boundary clipping, lineage tracing, non-destructive epigenetic mutation, RS-ECC repair, heavy tamper rejection, 1-bit visual tamper detection, JPEG rejection, and `2x`/`4x` multi-scale surface preservation.
4. Build and run `benchmarks/run_benchmark.py` across `16`, `100`, `500`, and `2,000` events and generate verified PNG assets (`docs/references/assets/week-trajectory-surface.png` and `week-trajectory-crop.png`).
5. Course-correct `docs/references/image-memory-exploration.md` (preserving the prior Kanban track as a superseded historical section), `docs/references/testing.md`, `Makefile`, and the `README.md` application card.

## DECISIONS

- **Bit-plane split (`4` upper / `4` lower bits per RGB channel):** chosen over a separate footer barcode (old Scheme C) or pure noise (old Scheme A). Upper 4 bits provide 4,096 clean perceptual colors for trajectory lines and nodes; lower 4 bits provide `1.5 B/px` (`393,216 B` / `384 KiB` raw per `512 x 512` image, `1,019x` the raw density of the old Kanban prototype's `1,472 B/MP`, and `1,431x` measured effective density at `2,000` events) with per-channel visual delta capped at `<= 15/255`.
- **Vertical time-strips along `X` for substrate framing:** chosen over whole-image global bitstream so that any horizontal time-window crop (`t1..t2`) is independently decodable with zero external manifest, quiet windows zero-pad for PNG DEFLATE efficiency, and epigenetic updates touch only affected strips.
- **Separate immutable birth content vs mutable epigenetic state table per strip:** chosen so mutating an event from `LIVE` to `SUPERSEDED` or `RETIRED` never alters birth-record bytes (`content_crc32` remains bit-identical) while still updating the visual trace and `surface_crc32`.
- **Pure-Python GF(256) RS-ECC + Pillow + NumPy/stdlib:** keeps dependencies minimal and deterministic with no native C extensions beyond standard Pillow/NumPy.
- **Superseded Kanban experiment preserved as historical evidence:** rather than erasing the original `2180 x 996` benchmark in `docs/references/image-memory-exploration.md`, keep it summarized in a clearly marked superseded section to prevent future regressions toward human-UI screenshots.

## DISCOVERIES

- **Zero-padded vertical strips flip disk-size economics vs SQLite:** Packing compressed strip bytes row-major from the top of each strip leaves unused lower pixel rows strictly zero in the lower 4 bits, letting PNG DEFLATE compress quiet space cleanly. Measured PNG disk sizes beat indexed SQLite across every tested scale: `11.7 KB` vs `28.7 KB` (`16` events), `28.5 KB` vs `53.2 KB` (`100` events), `55.0 KB` vs `167.9 KB` (`500` events), and `132.1 KB` vs `569.3 KB` (`2,000` events).
- **Single-image capacity exceeds initial estimate:** Binary-search capacity probing showed a single `512 x 512` weekly PNG (`4` LSB bits/ch) packs `10,937` synthetic events (`3,023,843 B` raw JSON, `98,433` payload words) with `7/7` OK strips before daily strip capacity saturates.
- **Deterministic hash collision in topic palette:** Visual inspection of the initial `500`-event render caught `blake2b("auth") % 8 == blake2b("billing") % 8`, causing two adjacent topic bands to share the same hue. Replaced with collision-free linear probing over sorted unique topics in `src/iris/surface.py`.
- **GF(256) RS-ECC Forney magnitude with `fcr = 0`:** Initial unit tests caught an extraneous `xi` multiplier in Forney error evaluation (valid only for `fcr = 1`). Removing the factor yielded exact `t = 8` byte repair per RS(255, 239) block.

## VALIDATION

- `make test` (`python3 -m pytest -v`): `16 passed` in `~1.0s` (`tests/test_iris_codec.py`), verifying RS-ECC repair/rejection, `16..2,000`-event round-trips, perceptual transparency (`max_delta <= 15`, `PSNR 31.5-39.2 dB` vs raw / `36.4-51.3 dB` vs upper), standalone Tue..Thu crop + lineage `external_refs`, all 4 boundary clipping flags (`CLIPPED_LEFT/RIGHT/TOP/BOTTOM`) including right-edge header truncation without false `CLIPPED_TOP`, non-destructive epigenetic mutation (`0` birth content bytes altered, including boundary-rounded timestamps), mild noise repair, heavy corruption isolation, 1-bit upper-plane tamper detection, JPEG rejection, `2x`/`4x` mipmap correlation (`>0.98`), and `lsb_bits=2` mode + narrow-strip validation.
- `make bench` (`python3 benchmarks/run_benchmark.py --no-write-assets`): verified `16`, `100`, `500`, `2,000` event baselines against SQLite, raw/gzip JSON, TSV, VLM token formulas, PSNR, `4x` mipmap correlation, TF-IDF vector recall, and `10,937`-event capacity probe.
- `make check` (`kit check --project`, `kit health`, `kit config check --json`): verified Kit v3.0.74 contract coherence, zero reconcile drift, and valid `.kit.yaml` schema.
- Direct visual inspection of `docs/references/assets/week-trajectory-surface.png` and `docs/references/assets/week-trajectory-crop.png`.

## OUTCOME

- Built the dependency-light `src/iris/` Python codec (`models.py`, `rs_ecc.py`, `surface.py`, `substrate.py`, `codec.py`), `pyproject.toml`, `tests/test_iris_codec.py`, and `benchmarks/run_benchmark.py`.
- Course-corrected `docs/references/image-memory-exploration.md` (preserving the prior Kanban dashboard experiment as a superseded historical section) and generated verified reference PNGs.
- Remaining known gaps: no hosted GitHub Actions Python test workflow yet; live hosted VLM QA accuracy evaluation over the trajectory surface is deferred to a follow-up lane.
- Delivery note: Cloud Agent VM branch policy requires `cursor/<name>-eec6` (`cursor/layered-trajectory-surface-eec6`) and manages PR creation via `ManagePullRequest`, linked to human-assigned GitHub issue `#3`.

## REPOSITORY MEMORY

- Created: `docs/specs/0001-layered-trajectory-surface/SPEC.md` (durable feature rationale, decisions, discoveries, and validation).
- Updated: `docs/CONSTITUTION.md` (promoted verified principles, lossless/self-decoding/non-destructive/tamper-binding constraints, OLTP non-goals, and core definitions).
- Updated: `docs/references/image-memory-exploration.md` (course-corrected exploration thesis and measured `16..2,000`-event benchmarks, preserving superseded Kanban track).
- Updated: `docs/references/testing.md`, `Makefile`, `README.md` (canonical validation commands and updated 5-row application card).
