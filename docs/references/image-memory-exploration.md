# Project Iris: Spatial Image-Encoded Agent Memory (Course-Corrected Exploration)

## Bottom Line

The initial exploration in this repository tested the wrong artifact: a `2180 x 996` px human-readable Kanban screenshot that spent `99.95%` of its RGB bit capacity on UI chrome, whitespace, and English text cards (`1,472 B/MP`). Its negative conclusion ("images are 9x larger than SQLite and 3.5x costlier in tokens") measured a dashboard screenshot, not an information-packed memory surface.

Replacing human UI cards with a **time-boxed, bit-plane layered trajectory surface** (`512 x 512` px lossless RGB PNG, upper `4` bits/channel for temporal trajectory geometry, lower `4` bits/channel for self-decoding vertical time-strips with zlib + GF(256) RS-ECC + CRC32) flips the core economics:

- **Smaller on disk than SQLite across all tested scales (`16` to `2,000` events):** `11.7 KB` vs `28.7 KB` at `16` events (`2.46x` smaller), `55.0 KB` vs `167.9 KB` at `500` events (`3.06x` smaller), and `132.1 KB` vs `569.3 KB` at `2,000` events (`4.31x` smaller; `4.18x` smaller than raw JSON and `2.03x` the size of raw gzipped JSON while carrying a full RGB trajectory surface, RS-ECC parity, and tamper digests).
- **1,431x higher effective payload density (`2,105,698 B/MP` at `2,000` events vs `1,472 B/MP`):** A single `512 x 512` weekly PNG packs up to **`10,937` synthetic events (`3.02 MB` raw JSON, `98,433` payload words)** before saturating strip capacity.
- **Flat fixed VLM vision-token budget (`255` GPT-4o high / `350` Claude / `258` Gemini):** `2.25x` fewer tokens than compact TSV at `16` events, `73.7x` fewer at `500` events, and `295.6x` fewer at `2,000` events (`541.2x` fewer than JSON). That fixed budget delivers **whole-week trajectory gestalt** (bursts, quiet gaps, converging lines, supersession clusters, fold arcs), paired with `11.5-33.5 ms` deterministic crop decoding for exact record drill-down.
- **Honest limit:** SQLite still wins cleanly on raw query latency (`0.015-0.823 ms`, `~41x` faster than PNG crop decode at `2,000` events) and on ad-hoc cross-year relational OLTP queries (`WHERE user_id = ?`). Project Iris is a portable, high-density, time-boxed multimodal memory unit, not an OLTP database replacement.

---

## 1. Core Thesis & Course Correction

### The Actual Idea
Memory and operational data carry time-dependent, mostly linear context. When you track interactions across time, you can draw lines between ideas: sequential threads, cross-topic causal links, supersessions, and long-range temporal folds. The net result of tracing those interactions over a timebox (for example, one week) is a **single 2D surface image**.

The image does **not** need to look like a human document or contain readable English prose. Operating under the adage **"an image is worth 1000 words"**, those 1000 words of temporal context ride **on top of** the exact information packed directly into the image's pixel substrate:

1. **Surface Layer ("1000 words on top", upper `4` bits per RGB channel):** Non-human-UI temporal geometry (`X` = continuous time across the week, `Y` = conceptual/semantic coordinate). Interactions plot as luminous nodes scaled by salience; directed interactions draw polylines and quadratic Bezier arcs across `(t, y)`; topic hues, epigenetic state dimming (`LIVE`, `SUPERSEDED`, `RETIRED`), and vertical concurrency luminescence expose bursts and lineage at a glance in `~255-350` vision tokens.
2. **Substrate Layer ("packed information underneath", lower `4` bits per RGB channel = `12 bits/px` = `1.5 B/px`):** High-density machine-packed memory partitioned horizontally along `X` into deterministic vertical **time-strips** (default `7` daily strips of `73-74 x 512` px). Each strip is independently self-decoding from any lossless spatial crop with zero external index.

### Prior Work & DNA-Inspired Reading Controls
- **DeepSeek-OCR (`arXiv:2510.18234`), Glyph (`arXiv:2510.17800`), MemOCR (`arXiv:2601.21468`), PixelRAG (`arXiv:2606.28344`), Optical Context Compression (`arXiv:2512.03643`):** Prior work established that optical token compression loses to plain text when rendering sparse typography, and only wins when 2D visual density is high. Project Iris avoids VLM OCR entirely: the visual upper layer carries pure geometric topology (coarse whole-week navigation), while the lossless lower bit-planes carry exact compressed truth.
- **Epigenetic marks (non-destructive state):** Each strip separates immutable birth content (`content_crc32`) from a mutable epigenetic state table (`state_crc32`). Flipping an event from `LIVE` to `SUPERSEDED` or `RETIRED` alters `0` immutable birth-content bytes while updating the visual trajectory layer and `surface_crc32`.
- **Folding:** Long-range causal connections across distant days draw high-arc violet trajectories on the surface layer and replicate edge pointers into both endpoint strips so any cropped endpoint exposes its distant peer via `external_refs`.
- **Multi-scale mipmaps:** Because the surface layer is pure geometry rather than 8pt text, downsampling `2x` or `4x` preserves coarse burst and trajectory structure (`r >= 0.982` correlation at `4x` downsample) for multi-week or monthly overviews.

---

## 2. Layered Surface Format & Verification (`src/iris/`)

| Component | Implementation | Design & Integrity Guarantee |
|---|---|---|
| **Surface Layer** (`src/iris/surface.py`) | Upper `4` bits/channel (`rgb & 0xF0`, 4,096 clean perceptual hues) | Renders burst heat, strip ticks, topic-colored trajectories, amber supersession arcs, violet fold arcs, and salience-scaled nodes. Max perturbation from lower bits is bounded strictly to `<= 15/255` (`<5.9%`). |
| **Strip Framing** (`src/iris/substrate.py`) | `7` vertical daily strips (`x0..x1`, `0..H`). Top-left `16 x 3` px RS-protected header (`48 B` fields + `16 B` parity = `64 B`), top-right `IRTE` sentinel (`4` px), bottom-left `IRBE` sentinel (`4` px). | Zero-external-index crop scanning. Fuzzy `>=3/4` magic probe lets RS-ECC repair even header magic flips. Detects all 4 crop clipping directions (`CLIPPED_LEFT`, `CLIPPED_RIGHT`, `CLIPPED_TOP`, `CLIPPED_BOTTOM`). |
| **Payload Packing** (`src/iris/substrate.py`, `src/iris/rs_ecc.py`) | Row-major body (`rows 3..H-2`): Region 1 = RS-encoded `zlib` birth records + edges; Region 2 = RS-encoded `zlib` epigenetic state table; trailing rows zero-padded. | GF(256) RS(255, 239) repairs up to `8` corrupted bytes per `255`-byte codeword. Zero-padded unused rows let PNG DEFLATE compress sparse weeks cleanly. |
| **Tamper Binding** (`src/iris/substrate.py`) | Four independent digests per strip: `header_crc32`, `content_crc32`, `state_crc32`, and `surface_crc32` (CRC32 over upper `4` bits of the entire strip). | Single-bit visual tampering in the upper trajectory surface triggers `TAMPER_SURFACE` immediately. Lossy JPEG recompression yields `0` false-OK strips. |

---

## 3. Working Prototype Artifacts (`500` Synthetic Events)

All prototype data is explicitly synthetic (`benchmarks/run_benchmark.py`, deterministic multi-topic interaction stream across `5` topics: `auth`, `billing`, `data`, `infra`, `search` over `168` hours).

- Full encoded weekly surface (`512 x 512` px, `54,963 B`, `500` events, `683` trajectory edges): [`assets/week-trajectory-surface.png`](assets/week-trajectory-surface.png)
- Direct horizontal time-window crop (`Tue..Thu`, `24h..96h`, `220 x 512` px, `27,085 B`, `3/3` intact strips decoded standalone in `16.8 ms`): [`assets/week-trajectory-crop.png`](assets/week-trajectory-crop.png)

![Full 512x512 layered trajectory surface PNG (500 synthetic events)](assets/week-trajectory-surface.png)

![Direct Tue..Thu 220x512 cropped trajectory slice PNG (standalone self-decoding)](assets/week-trajectory-crop.png)

Both PNGs were visually inspected directly: all 5 conceptual topic bands render in distinct high-contrast hues (`coral`, `lime`, `amber`, `violet`, `cyan`), daily burst bands and cross-topic causal lines remain crisp, superseded/retired nodes dim cleanly, and the packed lower-4-bit substrate occupies only a faint ~35px top band inside each daily strip (~6% of pixel height at `500` events) while leaving the rest of the canvas zero-padded.

---

## 4. Measured Benchmarks Across Scales (`16` to `2,000` Events)

Reproduced directly via `python3 benchmarks/run_benchmark.py` (`512 x 512` px, `7` daily strips, `4` LSB bits/channel; crop = Tue..Thu `220 x 512` px).

### Storage Size, Density & Latency vs Baselines

| Scale (Events / Edges) | Iris PNG (Full / Crop) | SQLite (Indexed) | Raw JSON | Gzip JSON | Compact TSV | Raw Density (`B/MP`) | Iris Encode / Decode / Crop (`ms`) | SQLite Write / Crop Query (`ms`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`16` / `15`** | `11.7 KB` / `6.3 KB` | `28.7 KB` | `4.0 KB` | `1.0 KB` | `2.3 KB` | `15,377` | `34.8` / `11.7` / `11.8` | `4.0` / `0.015` |
| **`100` / `131`** | `28.5 KB` / `14.2 KB` | `53.2 KB` | `27.3 KB` | `4.1 KB` | `15.0 KB` | `104,065` | `31.1` / `13.0` / `11.5` | `3.8` / `0.051` |
| **`500` / `683`** | `55.0 KB` / `27.1 KB` | `167.9 KB` | `137.6 KB` | `17.6 KB` | `75.2 KB` | `524,963` | `51.5` / `19.8` / `16.8` | `4.9` / `0.228` |
| **`2,000` / `2,755`** | `132.1 KB` / `56.5 KB` | `569.3 KB` | `552.0 KB` | `65.1 KB` | `301.5 KB` | `2,105,698` | `162.3` / `50.4` / `33.5` | `11.0` / `0.823` |

*Decimal KB (`1,000 B`) used throughout; exact byte counts: PNG `11,666`, `28,529`, `54,963`, `132,105 B` vs SQLite `28,672`, `53,248`, `167,936`, `569,344 B`.*

**Maximum single-canvas capacity probe (`512 x 512`, `4` LSB bits/ch):** `10,937` synthetic events (`3,023,843 B` raw JSON, `98,433` payload words) decoded cleanly with `7/7` OK strips before daily strip capacity saturated.

### VLM Vision Token Cost & Perceptual Fidelity

| Scale | VLM Tokens (Full `512x512`: GPT-4o / Claude / Gemini) | Compact TSV Tokens (Full / Crop) | JSON Tokens (Full) | TSV vs GPT-4o Ratio | Max Delta vs Upper (`<=15`) | PSNR vs Upper / Raw (`dB`) | `4x` Mipmap Corr (`128x128`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`16`** | `255` / `350` / `258` | `574` / `256` | `1,008` | `2.25x` | `15` | `51.34` / `39.21` | `0.9891` |
| **`100`** | `255` / `350` / `258` | `3,753` / `1,807` | `6,820` | `14.72x` | `15` | `46.72` / `33.02` | `0.9864` |
| **`500`** | `255` / `350` / `258` | `18,804` / `8,340` | `34,404` | `73.74x` | `15` | `41.80` / `33.25` | `0.9908` |
| **`2,000`** | `255` / `350` / `258` | `75,371` / `32,168` | `137,999` | `295.57x` | `15` | `36.44` / `31.50` | `0.9824` |

*Token formula notes:* GPT-4o high = `85 + 170 * ceil(sw/512) * ceil(sh/512)` after `2048` / `768` shortest-side scaling (`255` tokens for both `512x512` and `220x512`); Claude = `ceil((cw * ch) / 750)` capped at `1568` px long edge (`350` full, `151` crop); Gemini = `258 * ceil(w/768) * ceil(h/768)` (`258` full and crop); text estimated at `ceil(bytes / 4)`.

### Temporal & Trajectory Recall vs TF-IDF Cosine Vector Store (`top-k = 10`)

Evaluated on focal events inside Tue..Thu (`36h..84h`): temporal ground truth = all cross-topic events within `+-4h`; trajectory ground truth = direct graph neighbors (`sequence`, `causal`, `supersedes`, `fold`).

| Scale | Vector Top-10 Temporal Recall | Iris Crop Temporal Recall | Vector Top-10 Trajectory Recall | Iris Crop Trajectory Recall |
|---|---:|---:|---:|---:|
| **`16`** | `0.0%` | `100.0%` | `79.2%` | `45.8%` |
| **`100`** | `1.7%` | `100.0%` | `26.1%` | `98.0%` |
| **`500`** | `0.8%` | `100.0%` | `0.4%` | `100.0%` |
| **`2,000`** | `0.0%` | `100.0%` | `0.0%` | `100.0%` |

*Note on the `16`-event row:* With only `16` events across `7` days, `top-10` retrieves `62.5%` of the entire dataset by brute count, while multi-day sequential edges exit the `3`-day Tue..Thu crop (and are explicitly flagged by `trace_idea_lineage` in `external_refs` so the reader knows which adjacent day to fetch). At realistic weekly densities (`100` to `2,000` events), vector top-k recall collapses to `0.0-1.7%` on temporal neighbors and `0.0-26.1%` on causal trajectories while a single Iris crop holds `98.0-100.0%`.

### Automated Verification Suite (`16 / 16` Passed in `~1.0s`)

Run via `python3 -m pytest -v` (`tests/test_iris_codec.py`):

1. `test_rs_ecc_block_and_stream_repair_and_reject`: exact `t=8` byte repair per RS(255, 239) block, rejection at `10` errors.
2. `test_roundtrip_scales[16, 100, 500, 2000]`: `100%` exact event, payload, state, and edge round-trips across all 4 scales.
3. `test_perceptual_transparency_bounds`: `max_delta <= 15` vs upper plane and `PSNR >= 28 dB` vs raw surface.
4. `test_standalone_time_window_crop_and_lineage`: zero-index Tue..Thu decode plus cross-boundary `external_refs` lineage tracing.
5. `test_offgrid_boundary_clipping_all_four_directions` & `test_right_edge_header_truncation_emits_single_clipped_right`: explicit `CLIPPED_LEFT`, `CLIPPED_RIGHT`, `CLIPPED_TOP`, and `CLIPPED_BOTTOM` flags on arbitrary off-grid crops, including mid-header right-edge truncation without duplicate `CLIPPED_TOP`.
6. `test_non_destructive_epigenetic_mutation` & `test_epigenetic_mutation_preserves_boundary_rounded_timestamp`: `LIVE -> RETIRED` modifies `0` immutable birth-content bytes across all 7 strips (`content_crc32` bit-identical) while updating `surface_crc32` and preserving strip membership on boundary-rounded timestamps.
7. `test_mild_noise_repair_heavy_corrupt_and_surface_tamper`: mild 4-pixel lower-bit noise auto-repaired (`OK_REPAIRED`), 20-pixel corruption isolated to `CORRUPT_PAYLOAD`, and `1`-bit upper-plane tamper immediately flagged `TAMPER_SURFACE`.
8. `test_lossy_jpeg_rejected`: JPEG Q=95 produces `0` false-OK strips.
9. `test_multiscale_downsample_preserves_surface_gestalt`: `2x` and `4x` mipmaps maintain `> 0.98` correlation with clean surface and `0` false-OK substrate decodes.
10. `test_lsb_2bit_mode_roundtrip` & `test_lsb_2bit_rejects_narrow_strip_collision`: configurable `lsb_bits=2` mode caps max delta at `<= 3` with exact round-trip and rejects strip widths below `24` px.

---

## 5. Honest Comparison Against Baselines

### Where Project Iris Genuinely Wins
- **Two-stage multimodal memory ("1000 words on top of packed data"):** A VLM scans a full week's `512 x 512` trajectory surface in `255-350` fixed tokens (even when the week holds `2,000` events / `75,371` TSV tokens), identifies bursts, dead branches, or converging ideas visually, and then crops the exact `(t1..t2)` window for `11-34 ms` deterministic payload decode from the **same file**.
- **Self-contained disk efficiency:** Because unused strip rows stay zero-padded and payloads are zlib-compressed inside the lower 4 bits, the single PNG is **`1.87x` to `4.31x` smaller on disk than an indexed SQLite database** across `16` to `2,000` events, while carrying both the visual map and RS-ECC tamper-bound records.
- **Temporal and causal neighborhood recall vs vector stores:** `100%` temporal neighbor recall and `98-100%` trajectory recall in one geometric crop at `100-2,000` events, where semantic top-k recall drops near `0%`.
- **Native 2D multi-scale operations:** Downsampling `4x` produces a faithful `128 x 128` visual summary (`r >= 0.982`) without re-querying or re-rendering raw text.

### Where SQLite & Vector Stores Still Win (Explicit Non-Goals)
- **Raw query latency:** SQLite executes range queries in `0.015-0.823 ms` (`~41x` faster than PNG crop decode at `2,000` events).
- **Ad-hoc cross-year relational indexing:** Queries like `SELECT * WHERE topic = 'auth' AND ticket = 'IRIS-142'` across `52` weeks belong in SQLite or an index, not scanning `52` PNGs.
- **Semantic search with unknown time window:** Vector stores still win when you need global semantic lookup across months without knowing `(t)`.
- **What `255` vision tokens do NOT do:** A VLM reading the `512 x 512` trajectory surface does **not** OCR `2,000` individual text payloads; it reads visual topology (gestalt) and delegates exact payload extraction to the deterministic strip decoder on cropped windows.
- **PNG DEFLATE tradeoff:** Packed lower-4-bit noise prevents the PNG from matching raw gzip (`132.1 KB` vs `65.1 KB` at `2,000` events, a `2.03x` overhead for the visual surface + RS-ECC + framing).

---

## 6. Superseded Experiment (Kanban UI Track: Historical Evidence)

The initial exploration (PR `#2`) prototyped a human-readable Kanban swimlane dashboard (`2180 x 996` px, `16` synthetic events across `4` bands and `10` half-day slots, with a `12` px RGB footer barcode per card):

- **Artifacts (kept for historical reference only):** [`assets/week-memory-encoded.png`](assets/week-memory-encoded.png) (`146,842 B`), [`assets/week-memory-crop.png`](assets/week-memory-crop.png) (`70,235 B`).
- **Why this track was superseded:**
  - Packing `3,196 B` into `2.171 MP` yielded `1,472 B/MP` (`0.012 bits/px`), wasting `99.95%` of RGB pixel capacity on headers, borders, typography, and `60%` empty grid cells.
  - Disk size was `9.0x` larger than SQLite (`146.8 KB` vs `16.4 KB`) and VLM token cost was `1,445-1,548` tokens (`3.4x-3.7x` worse than compact TSV at `16` events).
  - Fixed half-day cards collapsed under bursty days instead of modeling continuous temporal trajectories.

---

## 7. Open Next Decisions

1. **Semantic `Y`-axis projection:** Map `idea_y` dynamically from text embeddings (1D UMAP / spectral ordering / Hilbert curve) so conceptually related ideas automatically cluster adjacent in `Y` without manual topic coordinates.
2. **Multi-week mipmap pyramid:** Stitch `4` weekly `128 x 128` downsampled surfaces into a `512 x 512` monthly overview PNG whose lower-4-bit substrate stores week-level rollups and cross-week fold pointers.
3. **Live VLM gestalt-to-crop benchmark:** Evaluate real frontier VLMs on two-stage retrieval (read `512 x 512` surface in `~255-350` tokens -> pick crop window `(t1..t2)` -> decode exact strip records) against pure text RAG and SQLite tool-calling on multi-hop temporal questions.

---

## TL;DR

Dropping human Kanban UI chrome for a `512 x 512` bit-plane **layered trajectory surface** (upper `4` bits = temporal trajectory geometry, lower `4` bits = self-decoding RS-ECC vertical time-strips) completely reverses the prior negative findings: the PNG is **`1.87x-4.31x` smaller on disk than SQLite** across `16-2,000` events, packs up to **`10,937` events (`3.02 MB` JSON)** in one `512 x 512` weekly image (`1,431x` denser than the old prototype), holds a flat **`255-350` VLM vision tokens** for whole-week trajectory gestalt (`73.7x-295.6x` cheaper than TSV at `500-2,000` events), achieves **`100%` temporal and `98-100%` trajectory recall** on crops vs `0-1.7%` for vector top-10, and passes **`16/16` integrity, crop, epigenetic, and tamper tests**. SQLite remains superior for sub-millisecond OLTP range queries and cross-year ad-hoc indexing; Iris wins as a portable, time-boxed multimodal memory unit.
