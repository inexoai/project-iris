# Project Iris: Spatial Image-Encoded Agent Memory (Exploration)

## Bottom Line

Encoding agent memory as an image adds **nothing** over SQLite for programmatic storage, indexing, or compression. In our working prototype (`16` made-up events, `2180x996` px PNG), the image is **9.0x larger** on disk than SQLite (`146.8 KB` vs `16.4 KB`), **38.5x larger** than raw JSON (`3.8 KB`), **2,950x slower** to slice-decode (`68.7 ms` vs `0.021 ms`), and **1.5x to 3.7x more expensive** in VLM tokens at low density (`1,445-1,548` vision tokens vs `420` compact TSV / `954` JSON tokens).

The image beats a vector store cleanly on neighborhood context (concurrency, sequence, supersession). Against a relational table, the image only wins under **one narrow condition**: when the primary consumer is a **multimodal VLM (or human + VLM loop)** reading a **high-density** layout (`>=40-60` dense events per canvas, where vision tile cost undercuts serialized text) AND the artifact must travel as a **single self-contained, human-auditable, tamper-evident file** with zero database coupling.

---

## Context & Prior Work

### Original Problem Framing
- **Scope:** Project Iris is a standalone exploration of spatial, image-encoded agent memory, separate from Project Nightingale.
- **Encode/decode pipeline:** Writing maps structured agent events onto deterministic 2D spatial coordinates inside an image. Reading crops a 2D sub-rectangle to retrieve focal events together with their temporal predecessors, successors, concurrent threads, and revision links in a single operation.
- **Pixel-by-pixel vs whole-image memory:** The design space spans pure pixel-track storage (deterministic code-decoded bit/RGB matrices), whole-image visual canvases (rendered typography and swimlanes read by a VLM or human), and a hybrid dual-track format that embeds both inside one lossless PNG.
- **DNA-inspired reading controls:**
  - *Epigenetic marks:* non-destructive state overlays (`LIVE`, `SUPERSEDED`, `RETIRED`) that change reading priority or visibility without mutating original event content.
  - *Folding:* bringing chronologically distant but causally connected memory stretches into spatial adjacency via fold arcs, pointer badges, or composite folded views.
  - *Versioned copying:* preserving historical snapshots across revisions rather than silently overwriting prior memory states.

### Prior Work (arXiv)
- **DeepSeek-OCR (`arXiv:2510.18234`):** optical compression of text documents into visual tokens for long-context multimodal reading.
- **Glyph (`arXiv:2510.17800`):** visual-text compression framing long context windows as rendered images.
- **MemOCR (`arXiv:2601.21468`):** layout-aware visual agent memory where 2D structure carries relational hierarchy.
- **PixelRAG (`arXiv:2606.28344`):** retrieval-augmented generation operating directly over pixel/image representations rather than text-only chunks.
- **Optical Context Compression (`arXiv:2512.03643`):** *"Optical Context Compression Is Just (Bad) Autoencoding"*, showing vision-token compression loses to plain text unless visual information density per tile is high.

---

## 1. Idea Restated, Strengths, and Weaknesses

### Restatement
Project Iris stores agent memory in 2D images where spatial coordinates encode structure. Writing maps events onto a fixed geometric grammar (time left-to-right, work threads as horizontal bands, concurrent work aligned vertically, state transitions and distant "fold" references layered non-destructively). Reading crops a 2D rectangle to retrieve focal events plus their temporal neighbors, concurrent threads, and revision history in one operation.

### Where It Is Strongest
- **Neighborhood retrieval vs vector stores:** A single geometric crop returns what happened before, after, and concurrently across threads. Vector top-k retrieval returns isolated semantic points with no native adjacency.
- **Single-pass visual pattern recognition for VLMs and humans:** Swimlanes, vertical alignment, strikethroughs, and color-coded live/superseded/retired badges expose bursts, quiet gaps, and lineage at a glance. Consistent with prior work (DeepSeek-OCR `arXiv:2510.18234`, Glyph `arXiv:2510.17800`, MemOCR `arXiv:2601.21468`), images only earn their keep when 2D layout carries relational meaning.
- **Non-destructive epigenetic state layering:** Status flags (`LIVE`, `SUPERSEDED`, `RETIRED`) can be flipped in visual overlays and header bits while leaving original content pixels bit-for-bit untouched.
- **Self-contained portability:** One PNG can carry both human-readable layout and cryptographically verified structured data without a database server or sidecar manifest.

### Where It Is Weakest
- **The isomorphic table trap:** Any deterministic placement rule is information-theoretically identical to columns in SQLite (`slot`, `band`, `state`, `supersedes_id`, `fold_ref`). For code-only agents, PNG encode/decode is pure overhead.
- **Sparse-week waste and bursty-week collapse:** A fixed time grid wastes pixels on quiet days (`60%` empty cells in our prototype) and runs out of space during 10x incident spikes, forcing overflow paging or tiny illegible cards.
- **Token breakeven is density-dependent:** As shown by `arXiv:2512.03643` ("Optical Context Compression Is Just (Bad) Autoencoding"), images lose on token efficiency unless text density per tile is high. Sparse timelines cost *more* vision tokens than compact text.
- **VLM decode drift and lossy fragility:** Purely visual memories rely on VLM OCR, which hallucinates IDs/alignments and drifts across model versions. Pixel-encoded tracks require strictly lossless storage (PNG/WebP lossless); JPEG chroma subsampling destroys exact reads immediately.
- **Cross-week folding breaks pure 2D cropping:** Linking distant stretches across weeks requires either explicit pointer badges (making the agent do a second fetch) or an external index (drifting back toward a database).

---

## 2. Three Concrete Encoding Schemes

| Dimension | Scheme A: Pure Pixel Matrix (QR-Style) | Scheme B: Pure Visual Canvas (MemOCR-Style) | Scheme C: Iris Dual-Track (Prototyped) |
|---|---|---|---|
| **What goes into pixels** | Zlib-compressed JSON/CBOR + Reed-Solomon ECC + CRC32 packed into 2D RGB/bit tiles. No readable text. | Anti-aliased typography, swimlane cards, status pills, strikethroughs, arrows, vertical sync tints, fold arcs. No bit track. | **Upper ~91% of card:** legible visual swimlane card (Scheme B). **Bottom 12 px strip of each card:** exact `2x2` RGB pixel-barcode with RS-ECC, CRC32, and visual-region hash. |
| **Placement rule** | Fixed grid: `X = time slot`, `Y = thread band`. Tile header carries `(slot, band, epi_state)`. Overlays sit in sub-rows. | `X = time` (fixed or warped), `Y = coupled thread bands`. Revisions sit right with supersession arc; epigenetic state via badge/strikethrough. | Deterministic `X = half-day slot`, `Y = thread band`. Routing track above cards holds fold arcs (top lane) and supersession arrows (lower lane). Card barcode sits strictly inside each card's own bounding box so **any crop is self-decoding**. |
| **Extra context from crop vs Vector store** | High (returns temporal & cross-band neighbors in one rectangle). | High (returns temporal, concurrent, and visual hierarchy in one pass). | High (returns both visual hierarchy for VLM and exact structured neighborhood graph via decoder). |
| **Extra context from crop vs SQLite table** | **Zero.** Strictly worse than `SELECT ... WHERE slot BETWEEN ? AND ?` on size, speed, and ergonomics. Unreadable to humans and VLMs. | **Visual-only.** Gives VLMs and humans burst density, visual hierarchy, and layout scanability in one image, at the cost of zero exactness. | **Narrow real win.** Same visual scanability as Scheme B, plus zero-drift exact decode and tamper binding inside the same PNG. Still adds **nothing** over SQLite for code-only queries. |

---

## 3. Matching Decoders and Verification Checks

| Scheme | Decoder | Verification & Drift Controls | Failure Modes Caught |
|---|---|---|---|
| **Scheme A (Pixel Matrix)** | Exact deterministic code decoder (sync fiducials -> sample modules -> RS ECC -> CRC32 -> decompress). No VLM. | Per-tile CRC32 + GF(256) RS parity + full-canvas SHA-256 manifest. Exact bit-for-bit round-trip; `0%` drift. | Bit flips, truncation, missing tiles, lossy re-encoding. |
| **Scheme B (Visual Canvas)** | VLM structured extraction prompt over cropped PNG. | **No cryptographic guarantee from pixels alone.** Must print short ID/hash tags (`#E09 [1a07]`), enforce schema invariants (monotonic timestamps, valid bands, card counts), and run regression benchmarks across model upgrades to bound OCR/alignment drift. | Only coarse structural drift; silent 1-character OCR hallucinations (e.g. `4h` -> `24h`) can slip through without an external ledger. |
| **Scheme C (Dual-Track)** | **Dual:** (1) VLM reads visual layer for fast spatial synthesis; (2) deterministic code decoder scans cropped PNG for sync sentinels, RS-decodes headers + payloads, and reconstructs local graph. | **Four-layer verification:** (1) Start + end RGB sentinels flag `CLIPPED_LEFT/RIGHT/TOP/BOTTOM` cards at crop borders; (2) GF(256) RS ECC (`8B` header parity, `16B` content parity) repairs up to `8` corrupted content bytes; (3) separate `header_crc32` and `content_crc32` isolate epigenetic updates from immutable birth records; (4) `visual_crc32` hashes the rendered visual card pixels above the barcode, binding what the VLM/human sees to the exact payload. | Mild noise (auto-repaired + logged), heavy barcode corruption, **1-pixel visual text tampering**, partial crop clipping, and lossy JPEG recompression. |

---

## 4. Working Prototype (Scheme C: Iris Dual-Track)

**All data in this prototype is explicitly made-up** (Week 14: Autonomous Auth & Billing Migration, `16` synthetic events across `4` thread bands and `10` half-day slots `Mon AM` through `Fri PM`). Prototype scripts (`rs_ecc.py`, `iris_codec.py`, `sample_week.py`, `run_prototype.py`) were run locally outside the repository to produce and verify the rendered artifacts and benchmark numbers below.

### Rendered Artifacts

- Full encoded week PNG (made-up prototype data, `2180x996` px): [`assets/week-memory-encoded.png`](assets/week-memory-encoded.png)
- Direct pixel crop (`Tue PM` to `Thu PM`, Slots `3..7`, Bands `0..3`, made-up prototype data, `990x860` px): [`assets/week-memory-crop.png`](assets/week-memory-crop.png)

![Full encoded week memory PNG (made-up prototype data)](assets/week-memory-encoded.png)

![Cropped mid-week memory slice PNG (Tue PM to Thu PM, made-up prototype data)](assets/week-memory-crop.png)

Both PNGs were visually inspected directly: all typography, badges, strikethroughs, supersession arrows, fold arcs, vertical concurrency tints, and `2x2` RGB barcode strips render cleanly with zero clipping or overlap.

### Measured Prototype Numbers vs Baselines

| Metric | Full Encoded PNG | Crop PNG (`Tue PM..Thu PM`) | Raw JSON (Full / Crop) | Compact TSV (Full / Crop) | SQLite Baseline |
|---|---|---|---|---|---|
| **Dimensions** | `2180 x 996` px (`2.171 MP`) | `990 x 860` px (`0.851 MP`) | N/A | N/A | N/A |
| **Disk / Wire Size** | `146,842 B` (`143.4 KB`) | `70,235 B` (`68.6 KB`) | `3,813 B` / `2,373 B` | `1,679 B` / `1,067 B` | `16,384 B` (indexed) |
| **Payload Density** | `3,196 B` raw (`1,472 B/MP` overall; `6.0 bits/px` barcode cap, `1.0 bit/px` used) | `10` intact cards (`~1,998 B` raw) | `100%` payload | `100%` payload | `16` rows + B-tree index |
| **Encode / Decode Time** | `233.1 ms` encode / `122.8 ms` decode | `68.7 ms` crop decode | `<0.1 ms` | `<0.1 ms` | `0.0209 ms` range query (`10` rows) |
| **Est. Token Cost** | `1,445` (GPT-4o high) / `1,498` (Claude) / `1,548` (Gemini) | `765` (GPT-4o high) / `1,136` (Claude) / `1,032` (Gemini) | `~954` / `~594` (`4 chars/tok`) | `~420` / `~267` (`4 chars/tok`) | Query returns `~267` TSV or `~594` JSON tokens |
| **Exact Round-Trip Accuracy** | `16 / 16` (`100%`) | `10 / 10` (`100%`) | `100%` | `100%` | `100%` |

*Token formula notes:* GPT-4o high = `85 + 170 * ceil(sw/512) * ceil(sh/512)` after `2048` / `768` shortest-side scaling; Claude = `ceil((cw * ch) / 750)` capped at `1568` px long edge; Gemini = `258 * ceil(w/768) * ceil(h/768)`.

**Key quantitative takeaway:** At `16` short events (`~200 B` each), the full PNG costs **3.4x to 3.7x more tokens** than compact TSV (`1,445-1,548` vs `420`). Even the tight mid-week crop (`10` events) costs **2.9x to 4.3x more tokens** than compact TSV (`765-1,136` vs `267`). Vision tokens only break even against compact text once a single canvas packs roughly `55-70+` events (or longer prose descriptions totaling `>=6,000` characters) inside the same pixel footprint.

### Exact Decoded Crop Output (`week-memory-crop.png`)

Decoding the raw cropped PNG directly (no external state, no global header) returned `10/10` intact cards, `0` clipped, `0` corrupt, all `OK`:

| ID | Slot | Thread | State | Supersedes | Superseded By | Title (Made-Up) | Content CRC32 | Visual CRC32 |
|---|---|---|---|---|---|---|---|---|
| `E05` | Tue PM | `auth` | `SUPERSEDED` | - | `E09` | Set refresh token TTL 24h | `4fd6b7a8` | `d5af09a4` |
| `E06` | Tue PM | `billing` | `LIVE` | - | - | Enforce /charge idempotency | `53d75dce` | `fb7f0685` |
| `E08` | Wed AM | `data` | `SUPERSEDED` | - | `E11` | Hourly batch ledger ETL | `8d423092` | `9b81fa15` |
| `E09` | Wed PM | `auth` | `LIVE` | `E05` | - | Shorten refresh TTL to 4h | `1a07353d` | `3ce78106` |
| `E07` | Wed PM | `billing` | `LIVE` | `E03` | - | Async webhook SQS queue | `f1ed4e85` | `b868b178` |
| `E10` | Wed PM | `infra` | `LIVE` | - | - | Canary deploy ring-1 (5%) | `f13470b4` | `f7ec3d89` |
| `E11` | Thu AM | `data` | `LIVE` | `E08` | - | 5m micro-batch ledger ETL | `f2db2ee6` | `cba3cb47` |
| `E13` | Thu PM | `billing` | `LIVE` | - | - | Enable v2 invoice rounding | `86ce68cf` | `118ecbef` |
| `E14` | Thu PM | `data` | `LIVE` | - | - | Verify ledger parity 99.99% | `81d174e9` | `e6d1e57e` |
| `E15` | Thu PM | `infra` | `LIVE` | - | - | Promote canary to 50% | `0d017c49` | `491cf31a` |

Reconstructed local neighborhood from the crop alone:
- **Concurrent vertical columns:** Slot 3 (`Tue PM`: `E05, E06`), Slot 5 (`Wed PM`: `E09, E07, E10`), Slot 7 (`Thu PM`: `E13, E14, E15`).
- **In-crop supersession pairs:** `E05 -> E09` (`auth`), `E08 -> E11` (`data`).
- **Boundary provenance:** `E07` flags `supersedes_prior: E03` (outside crop), telling the agent which earlier slice holds the replaced decision.

### Automated Verification Test Suite (`8 / 8` Passed)

1. **`T1_full_roundtrip` (PASS):** `16/16` cards decoded bit-for-bit from disk PNG, `0` clipped, `0` corrupt (`122.8 ms`).
2. **`T2_crop_roundtrip_and_neighborhood` (PASS):** `10/10` cards decoded directly from cropped PNG (`68.7 ms`), concurrent columns `(3, 5, 7)` and external ref `E07 -> E03` recovered.
3. **`T3_offgrid_boundary_clipping` (PASS):** Arbitrary mid-card slice decoded `3` intact interior cards and explicitly flagged `7` border cards across all 4 directions (`CLIPPED_LEFT`, `CLIPPED_RIGHT`, `CLIPPED_TOP`, `CLIPPED_BOTTOM`).
4. **`T4_epigenetic_mutation_content_immutable` (PASS):** Mutating `E06` from `LIVE` to `RETIRED` (`epi_rev 0 -> 1`) touched `0 / 1,566` immutable content bytes, preserved `content_crc32 = 53d75dce` identically, and updated + verified `visual_crc32`.
5. **`T5_mild_barcode_noise_rs_repair` (PASS):** Flipping `6` bytes (`2` full RGB cells) in `E09`'s barcode was auto-repaired by GF(256) RS ECC (`status = OK_REPAIRED`, exact payload + CRC32 recovered).
6. **`T6_heavy_barcode_tamper_detected` (PASS):** Flipping `18` bytes (`6` RGB cells, exceeding `t=8` RS limit) rejected `E09` as `CORRUPT_PAYLOAD` while cleanly decoding the other `15` cards.
7. **`T7_single_pixel_visual_tamper_detected` (PASS):** Flipping `1` LSB of `1` pixel in `E09`'s visual text area (barcode untouched) immediately triggered `TAMPER_VISUAL` (`expected 3ce78106 != actual c248fb2a`).
8. **`T8_lossy_jpeg_rejected` (PASS):** Re-saving as JPEG Q=95 yielded `0` false-OK cards, proving lossless transport is required and lossy corruption is never silently accepted.

---

## 5. Plain Comparison Against Baselines

### Baseline 1: Vector Store
- **Where the image wins:** Vector stores collapse context to isolated points ranked by cosine similarity. They miss simultaneous cross-thread events, chronological precedence, and supersession chains unless you bolt on metadata filters and graph hops. A spatial week image captures all of those natively in one crop.
- **Where the vector store wins:** Semantic search across months or millions of events when you do *not* know the time window or thread. A 2D timeline crop requires knowing `(t, band)` or scanning multiple images.

### Baseline 2: Plain Relational / SQLite Table (`events(id, slot, band, ts, thread, state, supersedes_id, fold_ref, ...)`)
- **Where the image adds nothing:**
  - **Storage efficiency:** SQLite is `9x` smaller (and compresses to `<2 KB` gzipped).
  - **Query speed & flexibility:** SQLite runs the exact same neighborhood query in `0.021 ms` (`~3,000x` faster), supports arbitrary SQL filters, multi-week joins, full-text search, and handles `1,000` events in one hour with zero layout overflow.
  - **Code-only agents:** If an agent always calls a decoder to get JSON back before reasoning, storing the data in PNG pixels is strictly worse engineering than SQLite.
  - **Append & mutation:** Inserting into SQLite is `O(log n)` in place; appending to a dense 2D canvas requires re-layout or fixed-grid waste.
- **The narrow condition where the image genuinely wins:**
  1. **Primary reader is a VLM (or human + VLM shared workspace)** that benefits from 2D visual attention over swimlanes, density clusters, and visual hierarchy without writing rendering code at read time;
  2. **Density is high enough** (`>=50-70` events or dense structured logs per tile) that vision tokens beat equivalent serialized text;
  3. **Artifact portability & auditability matter:** one self-contained PNG carries both the visual map and its cryptographically bound exact truth (dual-track) across chat, tickets, email, or stateless tool boundaries without a live DB.
  *(Note: even then, generating the PNG on demand as a **view/projection** over SQLite often beats using the PNG as the **primary write store**.)*

---

## 6. Open Questions (For Your Decision)

1. **Primary store vs rendered view:** Is the image meant to be the **source of truth** on disk (with all the pain of append, overflow, and fixed-canvas updates), or a **materialized visual projection** rendered on demand from SQLite/event logs for VLM consumption?
2. **Who is the real reader?** Will a VLM read the pixels visually (making typography, density, and token breakeven the core problem), or will a deterministic decoder extract structured records (in which case SQLite already wins)?
3. **Density and burst policy:** When a busy day has `40` events in one thread and a quiet day has `0`, should the canvas warp time non-linearly, zoom into hierarchical pyramid tiles (day -> week -> month), or spill into overflow strips (breaking strict vertical time alignment)?
4. **Epigenetic vs append-only history:** Should epigenetic transitions (`LIVE -> SUPERSEDED -> RETIRED`) mutate pixels in place inside the week PNG (as prototyped), or emit immutable overlay masks / versioned PNGs (Git/DNA-copy style) so every prior snapshot remains intact?
5. **Cross-week folding mechanics:** Should distant folds be lightweight pointer badges (`FOLD: W12#E04`) requiring a second fetch, or composite "folded" virtual canvases stitched on the fly that place two distant time slices physically adjacent for the VLM?
6. **VLM token breakeven benchmark:** Before building further, should the next experiment test actual VLM accuracy and token cost on dense canvases (`50`, `100`, `200` events) against compact TSV/JSON to verify whether a real VLM actually answers multi-thread timeline questions better or cheaper from the image?

---

## TL;DR

Project Iris cleanly beats vector stores on temporal and cross-thread neighborhood context, but loses badly to SQLite on disk size (`9x`), latency (`~3,000x`), burst handling, and low-density token cost (`~3x` more tokens than compact TSV at `16` events). A working Dual-Track prototype proved `100%` exact crop round-trips, non-destructive epigenetic mutation (`0` content bytes altered), RS-ECC noise repair, and `1`-pixel visual tamper detection (`8/8` tests passing). The image only genuinely beats SQLite in one narrow regime: high-density, VLM-first visual reading where a single portable, human-auditable artifact matters; otherwise, treating the image as a rendered **view** over SQLite is far stronger than making PNG pixels the primary datastore.
