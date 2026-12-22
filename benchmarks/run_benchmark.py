"""Reproducible benchmark suite for Project Iris layered trajectory surfaces."""

from __future__ import annotations

import argparse
import gzip
import io
import json
import math
import os
import random
import re
import sqlite3
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from iris import (  # noqa: E402
    EpigeneticState,
    MemoryEvent,
    SurfaceConfig,
    TrajectoryEdge,
    decode_surface,
    decode_time_crop,
    downsample_surface,
    encode_surface,
)
from iris.surface import quantize_surface_upper  # noqa: E402


def generate_week_dataset(
    num_events: int,
    seed: int = 2026,
    duration_h: float = 168.0,
) -> tuple[list[MemoryEvent], list[TrajectoryEdge]]:
    """Generate deterministic time-ordered multi-topic agent interactions and links."""
    rng = random.Random(seed + num_events)
    topics = [
        ("auth", 0.12, ["jwt", "ed25519", "session", "oauth", "ttl", "key-rotation"]),
        ("billing", 0.30, ["stripe", "webhook", "invoice", "idempotency", "tax", "ledger"]),
        ("data", 0.48, ["etl", "parquet", "parity", "backfill", "schema", "micro-batch"]),
        ("infra", 0.66, ["canary", "k8s", "rds", "failover", "autoscaler", "ring-deploy"]),
        ("search", 0.84, ["bm25", "rerank", "index", "shard", "latency", "recall"]),
    ]
    actions = [
        "adopted",
        "benchmarked",
        "migrated",
        "verified",
        "rolled-out",
        "patched",
        "audited",
        "tuned",
        "reverted",
        "promoted",
    ]
    events: list[MemoryEvent] = []
    edges: list[TrajectoryEdge] = []
    last_by_topic: dict[str, str] = {}

    # realistic bursty timestamps (2 daily clusters + uniform background)
    timestamps: list[float] = []
    for _ in range(num_events):
        day = rng.randrange(7)
        if rng.random() < 0.72:
            hour_in_day = rng.gauss(11.0 if rng.random() < 0.5 else 15.5, 2.2)
            hour_in_day = max(0.2, min(23.8, hour_in_day))
        else:
            hour_in_day = rng.uniform(0.2, 23.8)
        timestamps.append(day * 24.0 + hour_in_day)
    timestamps.sort()

    for i, ts in enumerate(timestamps):
        topic, base_y, vocab = topics[i % len(topics)]
        # slow drift along conceptual Y axis across the week to produce organic trajectories
        drift = 0.04 * math.sin(ts / 24.0 * 1.1 + i % 5)
        idea_y = max(0.05, min(0.95, base_y + drift + rng.uniform(-0.045, 0.045)))
        eid = f"E{i:04d}"
        state = EpigeneticState.LIVE
        if i % 13 == 4:
            state = EpigeneticState.SUPERSEDED
        elif i % 23 == 9:
            state = EpigeneticState.RETIRED

        kw1, kw2 = rng.sample(vocab, 2)
        act = actions[i % len(actions)]
        payload = (
            f"{act} {topic}/{kw1} with {kw2} guard; "
            f"p99={14 + (i * 11) % 190}ms err={round((i % 7) * 0.03, 2)}% "
            f"node=cluster-{i % 4} ticket=IRIS-{100 + i % 89}"
        )
        ev = MemoryEvent(
            event_id=eid,
            timestamp_h=ts,
            idea_y=idea_y,
            topic=topic,
            payload=payload,
            salience=round(rng.uniform(0.4, 1.0), 3),
            state=state,
        )
        events.append(ev)

        prev = last_by_topic.get(topic)
        if prev is not None:
            kind = "supersedes" if (i % 13 == 5) else "sequence"
            edges.append(TrajectoryEdge(source_id=prev, target_id=eid, kind=kind, weight=0.9))
        last_by_topic[topic] = eid

        if i >= 4 and i % 3 == 0:
            src_idx = i - rng.randint(1, min(4, i))
            edges.append(
                TrajectoryEdge(
                    source_id=events[src_idx].event_id,
                    target_id=eid,
                    kind="causal",
                    weight=0.75,
                )
            )

        if i >= 20 and i % 21 == 0:
            src_idx = max(0, i - rng.randint(14, min(40, i)))
            edges.append(
                TrajectoryEdge(
                    source_id=events[src_idx].event_id,
                    target_id=eid,
                    kind="fold",
                    weight=0.65,
                )
            )

    return events, edges


def estimate_vlm_tokens(width: int, height: int) -> dict[str, int]:
    """Same documented provider formulas used in docs/references/image-memory-exploration.md."""
    # GPT-4o high detail: scale into 2048 box, then shortest side <= 768
    sw, sh = float(width), float(height)
    if max(sw, sh) > 2048:
        scale = 2048.0 / max(sw, sh)
        sw, sh = sw * scale, sh * scale
    if min(sw, sh) > 768:
        scale = 768.0 / min(sw, sh)
        sw, sh = sw * scale, sh * scale
    gpt4o = 85 + 170 * math.ceil(sw / 512.0) * math.ceil(sh / 512.0)

    # Claude: cap long edge at 1568, ceil((w * h) / 750)
    cw, ch = float(width), float(height)
    if max(cw, ch) > 1568:
        scale = 1568.0 / max(cw, ch)
        cw, ch = cw * scale, ch * scale
    claude = math.ceil((cw * ch) / 750.0)

    # Gemini: 258 tokens per 768x768 tile
    gemini = 258 * math.ceil(width / 768.0) * math.ceil(height / 768.0)
    return {"gpt4o_high": gpt4o, "claude": claude, "gemini": gemini}


def serialize_json(
    events: list[MemoryEvent],
    edges: list[TrajectoryEdge],
) -> bytes:
    payload = {
        "events": [
            {
                "id": e.event_id,
                "ts_h": round(e.timestamp_h, 4),
                "idea_y": round(e.idea_y, 4),
                "topic": e.topic,
                "state": e.state.value,
                "salience": e.salience,
                "payload": e.payload,
            }
            for e in events
        ],
        "edges": [
            {"src": g.source_id, "dst": g.target_id, "kind": g.kind, "w": g.weight}
            for g in edges
        ],
    }
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


def serialize_tsv(
    events: list[MemoryEvent],
    edges: list[TrajectoryEdge],
) -> bytes:
    lines = ["id\tts\ty\ttopic\tstate\tpayload"]
    for e in events:
        lines.append(
            f"{e.event_id}\t{e.timestamp_h:.2f}\t{e.idea_y:.3f}\t"
            f"{e.topic}\t{e.state.value}\t{e.payload}"
        )
    lines.append("src\tdst\tkind")
    for g in edges:
        lines.append(f"{g.source_id}\t{g.target_id}\t{g.kind}")
    return "\n".join(lines).encode("utf-8")


def benchmark_sqlite(
    events: list[MemoryEvent],
    edges: list[TrajectoryEdge],
    t_start_h: float,
    t_end_h: float,
) -> dict[str, float | int]:
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
        db_path = tf.name
    try:
        t0 = time.perf_counter()
        conn = sqlite3.connect(db_path)
        conn.execute(
            """
            CREATE TABLE events (
                id TEXT PRIMARY KEY,
                ts_h REAL,
                idea_y REAL,
                topic TEXT,
                state TEXT,
                salience REAL,
                payload TEXT
            )
            """
        )
        conn.execute("CREATE INDEX idx_events_ts ON events(ts_h)")
        conn.execute(
            """
            CREATE TABLE edges (
                src TEXT,
                dst TEXT,
                kind TEXT,
                weight REAL
            )
            """
        )
        conn.execute("CREATE INDEX idx_edges_src ON edges(src)")
        conn.execute("CREATE INDEX idx_edges_dst ON edges(dst)")
        conn.executemany(
            "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (e.event_id, e.timestamp_h, e.idea_y, e.topic, e.state.value, e.salience, e.payload)
                for e in events
            ],
        )
        conn.executemany(
            "INSERT INTO edges VALUES (?, ?, ?, ?)",
            [(g.source_id, g.target_id, g.kind, g.weight) for g in edges],
        )
        conn.commit()
        write_ms = (time.perf_counter() - t0) * 1000.0

        # warm + measure range query for Tue..Thu window
        reps = 50
        t1 = time.perf_counter()
        crop_rows = 0
        for _ in range(reps):
            rows = conn.execute(
                "SELECT id, ts_h, idea_y, topic, state, payload FROM events WHERE ts_h >= ? AND ts_h < ?",
                (t_start_h, t_end_h),
            ).fetchall()
            crop_rows = len(rows)
        query_ms = ((time.perf_counter() - t1) * 1000.0) / reps
        conn.close()
        size_b = os.path.getsize(db_path)
        return {
            "disk_bytes": size_b,
            "write_ms": round(write_ms, 3),
            "crop_query_ms": round(query_ms, 4),
            "crop_rows": crop_rows,
        }
    finally:
        if os.path.exists(db_path):
            os.remove(db_path)


def benchmark_vector_recall(
    events: list[MemoryEvent],
    edges: list[TrajectoryEdge],
    cfg: SurfaceConfig,
    top_k: int = 10,
) -> dict[str, float]:
    """Compare TF-IDF cosine top-k vs Iris Tue..Thu crop on temporal + trajectory recall."""
    token_re = re.compile(r"[a-z0-9]+")
    docs = [token_re.findall(f"{e.topic} {e.payload}".lower()) for e in events]
    df: Counter[str] = Counter()
    for toks in docs:
        for t in set(toks):
            df[t] += 1
    n_docs = len(events)
    vocab = {tok: idx for idx, tok in enumerate(df)}
    mat = np.zeros((n_docs, len(vocab)), dtype=np.float32)
    for row_i, toks in enumerate(docs):
        counts = Counter(toks)
        for t, c in counts.items():
            idf = math.log((1 + n_docs) / (1 + df[t])) + 1.0
            mat[row_i, vocab[t]] = c * idf
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    mat = mat / norms

    id_to_idx = {e.event_id: i for i, e in enumerate(events)}
    edge_neighbors: dict[str, set[str]] = {e.event_id: set() for e in events}
    for g in edges:
        if g.source_id in edge_neighbors and g.target_id in edge_neighbors:
            edge_neighbors[g.source_id].add(g.target_id)
            edge_neighbors[g.target_id].add(g.source_id)

    # evaluate on focal events inside Tue..Thu (days 1..3 -> 24h..96h)
    crop_ids = {
        e.event_id for e in events if cfg.strip_for_time(e.timestamp_h) in (1, 2, 3)
    }
    focal = [e for e in events if 36.0 <= e.timestamp_h <= 84.0]
    if not focal:
        focal = [e for e in events if e.event_id in crop_ids]

    vec_temp_recalls: list[float] = []
    vec_traj_recalls: list[float] = []
    iris_temp_recalls: list[float] = []
    iris_traj_recalls: list[float] = []

    for ev in focal:
        idx = id_to_idx[ev.event_id]
        sims = mat @ mat[idx]
        sims[idx] = -1.0
        top_indices = np.argsort(sims)[-top_k:]
        vec_ids = {events[i].event_id for i in top_indices}

        # ground-truth temporal neighbors within +-4 hours across all topics
        temp_gt = {
            o.event_id
            for o in events
            if o.event_id != ev.event_id and abs(o.timestamp_h - ev.timestamp_h) <= 4.0
        }
        traj_gt = edge_neighbors[ev.event_id]

        if temp_gt:
            vec_temp_recalls.append(len(vec_ids & temp_gt) / len(temp_gt))
            iris_temp_recalls.append(len(crop_ids & temp_gt) / len(temp_gt))
        if traj_gt:
            vec_traj_recalls.append(len(vec_ids & traj_gt) / len(traj_gt))
            iris_traj_recalls.append(len(crop_ids & traj_gt) / len(traj_gt))

    def avg(xs: list[float]) -> float:
        return round(100.0 * sum(xs) / len(xs), 1) if xs else 0.0

    return {
        "vector_top10_temporal_recall_pct": avg(vec_temp_recalls),
        "iris_crop_temporal_recall_pct": avg(iris_temp_recalls),
        "vector_top10_trajectory_recall_pct": avg(vec_traj_recalls),
        "iris_crop_trajectory_recall_pct": avg(iris_traj_recalls),
    }


def probe_max_capacity(cfg: SurfaceConfig) -> dict[str, int | float]:
    """Binary-search maximum synthetic events fitting into one 512x512 weekly surface."""
    lo, hi = 2000, 12000
    best = 2000
    best_json_b = 0
    best_words = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        evs, eds = generate_week_dataset(mid, seed=999)
        try:
            png = encode_surface(evs, eds, cfg)
            assert isinstance(png, bytes)
            res = decode_surface(png)
            if len(res.ok_strips) == cfg.num_strips and len(res.events) == mid:
                best = mid
                jb = serialize_json(evs, eds)
                best_json_b = len(jb)
                best_words = sum(len(e.payload.split()) for e in evs)
                lo = mid + 250
            else:
                hi = mid - 250
        except ValueError:
            hi = mid - 250
    return {
        "max_events_512x512": best,
        "max_raw_json_bytes": best_json_b,
        "max_payload_words": best_words,
    }


def run_all(write_assets: bool = True) -> dict[str, object]:
    cfg = SurfaceConfig(width=512, height=512, duration_h=168.0, num_strips=7, lsb_bits=4)
    scales = [16, 100, 500, 2000]
    rows: list[dict[str, object]] = []
    vlm_full = estimate_vlm_tokens(cfg.width, cfg.height)
    crop_x0, _ = cfg.strip_bounds(1)
    _, crop_x1 = cfg.strip_bounds(3)
    crop_w = crop_x1 - crop_x0
    vlm_crop = estimate_vlm_tokens(crop_w, cfg.height)

    for n in scales:
        events, edges = generate_week_dataset(n)
        t0 = time.perf_counter()
        png_bytes, raw_surface, fused = encode_surface(
            events, edges, cfg, return_raw_surface=True
        )
        encode_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        decoded = decode_surface(png_bytes)
        decode_ms = (time.perf_counter() - t1) * 1000.0
        assert len(decoded.ok_strips) == cfg.num_strips
        assert len(decoded.events) == n

        t2 = time.perf_counter()
        crop_png, crop_decoded = decode_time_crop(png_bytes, 24.0, 96.0, cfg, align_to_strips=True)
        crop_decode_ms = (time.perf_counter() - t2) * 1000.0
        assert len(crop_decoded.ok_strips) == 3

        upper = quantize_surface_upper(raw_surface, cfg)
        max_delta_upper = int(np.abs(fused.astype(np.int16) - upper.astype(np.int16)).max())
        mse_raw = float(np.mean((fused.astype(np.float64) - raw_surface.astype(np.float64)) ** 2))
        psnr_raw = 99.0 if mse_raw == 0 else 10.0 * math.log10((255.0 ** 2) / mse_raw)
        mse_up = float(np.mean((fused.astype(np.float64) - upper.astype(np.float64)) ** 2))
        psnr_upper = 99.0 if mse_up == 0 else 10.0 * math.log10((255.0 ** 2) / mse_up)

        fused_img = Image.fromarray(fused, mode="RGB")
        clean_img = Image.fromarray(raw_surface, mode="RGB")
        f4 = np.asarray(downsample_surface(fused_img, 4), dtype=np.float64)
        c4 = np.asarray(downsample_surface(clean_img, 4), dtype=np.float64)
        corr_4x = float(np.corrcoef(f4.ravel(), c4.ravel())[0, 1])

        raw_json = serialize_json(events, edges)
        gzip_json = gzip.compress(raw_json, compresslevel=6)
        raw_tsv = serialize_tsv(events, edges)
        crop_events = crop_decoded.events
        crop_edges = crop_decoded.edges
        crop_json = serialize_json(crop_events, crop_edges)
        crop_tsv = serialize_tsv(crop_events, crop_edges)

        sq = benchmark_sqlite(events, edges, 24.0, 96.0)
        vec = benchmark_vector_recall(events, edges, cfg, top_k=10)

        mp = (cfg.width * cfg.height) / 1_000_000.0
        json_tokens = math.ceil(len(raw_json) / 4.0)
        tsv_tokens = math.ceil(len(raw_tsv) / 4.0)
        crop_tsv_tokens = math.ceil(len(crop_tsv) / 4.0)

        rows.append(
            {
                "events": n,
                "edges": len(edges),
                "png_bytes": len(png_bytes),
                "crop_png_bytes": len(crop_png),
                "raw_json_bytes": len(raw_json),
                "gzip_json_bytes": len(gzip_json),
                "raw_tsv_bytes": len(raw_tsv),
                "sqlite_bytes": sq["disk_bytes"],
                "raw_json_density_b_per_mp": round(len(raw_json) / mp),
                "encode_ms": round(encode_ms, 2),
                "decode_ms": round(decode_ms, 2),
                "crop_decode_ms": round(crop_decode_ms, 2),
                "sqlite_write_ms": sq["write_ms"],
                "sqlite_crop_query_ms": sq["crop_query_ms"],
                "json_tokens_est": json_tokens,
                "tsv_tokens_est": tsv_tokens,
                "crop_tsv_tokens_est": crop_tsv_tokens,
                "vlm_tokens_full": vlm_full,
                "vlm_tokens_crop": vlm_crop,
                "tsv_vs_gpt4o_token_ratio": round(tsv_tokens / vlm_full["gpt4o_high"], 2),
                "json_vs_gpt4o_token_ratio": round(json_tokens / vlm_full["gpt4o_high"], 2),
                "max_delta_vs_upper": max_delta_upper,
                "psnr_vs_raw_db": round(psnr_raw, 2),
                "psnr_vs_upper_db": round(psnr_upper, 2),
                "mipmap_4x_corr": round(corr_4x, 4),
                "vector_recall": vec,
            }
        )

        if write_assets and n == 500:
            assets_dir = REPO_ROOT / "docs" / "references" / "assets"
            assets_dir.mkdir(parents=True, exist_ok=True)
            (assets_dir / "week-trajectory-surface.png").write_bytes(png_bytes)
            (assets_dir / "week-trajectory-crop.png").write_bytes(crop_png)

    capacity = probe_max_capacity(cfg)
    return {
        "config": {
            "width": cfg.width,
            "height": cfg.height,
            "num_strips": cfg.num_strips,
            "lsb_bits": cfg.lsb_bits,
            "crop_dimensions": f"{crop_w}x{cfg.height}",
        },
        "capacity_probe": capacity,
        "scales": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Project Iris benchmarks.")
    parser.add_argument(
        "--no-write-assets",
        action="store_true",
        help="Do not overwrite docs/references/assets PNG files.",
    )
    args = parser.parse_args()
    report = run_all(write_assets=not args.no_write_assets)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
