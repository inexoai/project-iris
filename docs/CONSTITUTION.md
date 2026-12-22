# CONSTITUTION

## PRINCIPLES

- **Information density over human legibility:** An Iris memory image does not need to look like a human dashboard or contain readable English prose. Pixels exist to encode temporal trajectory geometry and machine-packed context.
- **Time-dependent context is geometric:** Memory interactions unfold over time; tracing interactions across time draws lines and structure between ideas on a 2D surface.
- **Layered single-artifact utility ("1000 words on top of packed data"):** A single lossless image carries both a fixed-token visual trajectory surface for holistic pattern reading and an exact, cryptographically bound machine-packed substrate underneath.
- **Honest baseline comparisons:** Every performance, disk-size, latency, and token-cost claim must be measured against SQLite, compressed JSON/TSV, and vector-store baselines, reporting tradeoffs and limits plainly.

## CONSTRAINTS

- **Lossless transport only:** Bit-plane substrates require strictly lossless formats (for example, PNG or lossless WebP). Decoders must reject lossy recompression (such as JPEG) with zero false-OK records.
- **Self-decoding spatial crops:** Time-window crops must decode intact regions without an external manifest or database index, and must explicitly flag boundary-clipped regions rather than silently dropping or hallucinating data.
- **Non-destructive epigenetic state:** State transitions (`LIVE`, `SUPERSEDED`, `RETIRED`) must not mutate immutable birth-content bytes; birth content integrity must remain independently verifiable via `content_crc32`.
- **Visual-to-substrate tamper binding:** Every packed region must bind its visual upper bit-planes to its substrate via a digest (`surface_crc32`) so single-pixel visual tampering is detected deterministically.

### Kit-Managed Baseline Rules

<!-- BEGIN KIT-MANAGED BASELINE RULES -->
- Kit's universal agent rules live in the Kit-managed block of `AGENTS.md` (rendered identically into `CLAUDE.md` and `.github/copilot-instructions.md`), and contextual rules live in `docs/references/rules/`. This Constitution records project-specific invariants and does not restate them.
<!-- END KIT-MANAGED BASELINE RULES -->

## CHANGE CLASSIFICATION

<!-- all work falls into one of two tracks — classify before acting -->

### Repository-Memory Work

<!-- use when: consequential product rationale, architecture, cross-component behavior, or historical decisions must survive -->
<!-- workflow: native plan → create/adopt SPEC.md before code → implement → validate → curate repository memory -->
<!-- legacy staged documents: BRAINSTORM.md, legacy SPEC.md, PLAN.md, TASKS.md only when explicitly chosen -->

### Ad Hoc (Lightweight)

<!-- use when: bug fixes, security reviews, refactors, dependency updates, config changes, small refinements -->
<!-- workflow: understand → implement → verify -->
<!-- docs: update practical canonical docs when behavior changes -->
<!-- do not create feature SPEC.md solely for ceremony; report a justified not-required memory decision -->

### Ad Hoc with Existing Specs

<!-- if change touches code with existing spec docs: update them when rationale, behavior, requirements, or approach changes -->
<!-- leave them unchanged when code and tests communicate the complete durable truth -->

## NON-GOALS

- Replacing SQLite or relational databases for ad-hoc cross-year OLTP queries, joins, or arbitrary field indexing.
- Rendering human-first Kanban boards, UI dashboards, or prose cards designed for OCR.
- Supporting lossy image transport (JPEG, lossy WebP, social-media re-encoding) for exact substrate recovery.

## DEFINITIONS

- **Surface Layer:** The upper bit-planes (default: top `4` bits per RGB channel) encoding a non-human-UI temporal trajectory map (`X = time`, `Y = conceptual coordinate`) with interaction nodes, trajectory lines, bursts, and state hues readable in a fixed VLM vision-token budget.
- **Substrate Layer:** The lower bit-planes (default: bottom `4` bits per RGB channel, `12 bits/px`) packing compressed structured events, trajectory edges, epigenetic states, RS-ECC parity, and CRC digests directly inside the pixel array.
- **Time-Strip:** A deterministic vertical slice along the `X` (time) axis carrying a self-framed, independently decodable substrate container and a `surface_crc32` digest of its corresponding upper bit-planes.
- **Trajectory:** A directed polyline or arc drawn across `(t, y)` linking sequential or causally connected interactions between ideas over time.
- **Epigenetic State:** Non-destructive lifecycle metadata (`LIVE`, `SUPERSEDED`, `RETIRED`) layered over immutable event birth records.
