"""Automated verification suite for Iris layered trajectory surface codec."""

from __future__ import annotations

import io
import math
import random

import numpy as np
import pytest
from PIL import Image

from iris import (
    EpigeneticState,
    MemoryEvent,
    StripStatus,
    SurfaceConfig,
    TrajectoryEdge,
    decode_surface,
    decode_time_crop,
    downsample_surface,
    encode_surface,
    mutate_epigenetic_state,
    trace_idea_lineage,
)
from iris.rs_ecc import rs_decode_block, rs_decode_stream, rs_encode_block, rs_encode_stream
from iris.surface import quantize_surface_upper


def make_synthetic_week(
    num_events: int,
    seed: int = 42,
    duration_h: float = 168.0,
) -> tuple[list[MemoryEvent], list[TrajectoryEdge]]:
    """Generate deterministic time-ordered multi-topic events with causal trajectories."""
    rng = random.Random(seed)
    topics = [
        ("auth", 0.12),
        ("billing", 0.30),
        ("data", 0.48),
        ("infra", 0.66),
        ("search", 0.84),
    ]
    verbs = [
        "prototype",
        "bench",
        "migrate",
        "verify",
        "rollout",
        "patch",
        "audit",
        "tune",
    ]
    events: list[MemoryEvent] = []
    edges: list[TrajectoryEdge] = []
    last_by_topic: dict[str, str] = {}

    timestamps = sorted(rng.uniform(0.5, duration_h - 0.5) for _ in range(num_events))
    for i, ts in enumerate(timestamps):
        topic, base_y = topics[i % len(topics)]
        jitter = rng.uniform(-0.06, 0.06)
        idea_y = max(0.04, min(0.96, base_y + jitter))
        eid = f"E{i:04d}"
        state = EpigeneticState.LIVE
        if i % 11 == 3:
            state = EpigeneticState.SUPERSEDED
        elif i % 19 == 7:
            state = EpigeneticState.RETIRED
        payload = (
            f"{verbs[i % len(verbs)]} {topic} shard-{i % 7} "
            f"lat={12 + (i * 7) % 85}ms rev=v{1 + i % 5} token-budget-check"
        )
        ev = MemoryEvent(
            event_id=eid,
            timestamp_h=ts,
            idea_y=idea_y,
            topic=topic,
            payload=payload,
            salience=round(rng.uniform(0.35, 1.0), 3),
            state=state,
        )
        events.append(ev)

        prev = last_by_topic.get(topic)
        if prev is not None:
            kind = "supersedes" if (i % 11 == 4) else "sequence"
            edges.append(TrajectoryEdge(source_id=prev, target_id=eid, kind=kind, weight=0.9))
        last_by_topic[topic] = eid

        # occasional cross-idea causal link to trace trajectories across topics
        if i >= 3 and i % 4 == 0:
            src_id = events[i - rng.randint(1, min(3, i))].event_id
            edges.append(TrajectoryEdge(source_id=src_id, target_id=eid, kind="causal", weight=0.75))

        # occasional long-range fold link across distant days
        if i >= 12 and i % 15 == 0:
            src_id = events[max(0, i - 12)].event_id
            edges.append(TrajectoryEdge(source_id=src_id, target_id=eid, kind="fold", weight=0.65))

    return events, edges


def test_rs_ecc_block_and_stream_repair_and_reject() -> None:
    data = bytes((i * 37 + 13) % 256 for i in range(600))
    encoded = rs_encode_stream(data, nsym=16)
    decoded, repaired = rs_decode_stream(encoded, len(data), nsym=16)
    assert decoded == data
    assert repaired == 0

    # corrupt 8 bytes in the first codeword (exact RS(255,239) t=8 limit)
    noisy = bytearray(encoded)
    for pos in (3, 19, 44, 88, 120, 177, 210, 250):
        noisy[pos] ^= 0xA5
    decoded2, repaired2 = rs_decode_stream(bytes(noisy), len(data), nsym=16)
    assert decoded2 == data
    assert repaired2 == 8

    # corrupt 10 bytes in one block -> must reject
    blk = bytearray(rs_encode_block(b"hello-iris-world" * 4, nsym=16))
    for pos in range(0, 20, 2):
        blk[pos] ^= 0x5A
    with pytest.raises(ValueError):
        rs_decode_block(bytes(blk), nsym=16)


@pytest.mark.parametrize("num_events", [16, 100, 500, 2000])
def test_roundtrip_scales(num_events: int) -> None:
    cfg = SurfaceConfig(width=512, height=512, duration_h=168.0, num_strips=7, lsb_bits=4)
    events, edges = make_synthetic_week(num_events, seed=100 + num_events)
    png_bytes = encode_surface(events, edges, cfg)
    assert isinstance(png_bytes, bytes)

    result = decode_surface(png_bytes)
    assert len(result.ok_strips) == 7
    assert len(result.clipped_strips) == 0
    assert len(result.corrupt_strips) == 0
    assert len(result.events) == num_events
    assert [e.event_id for e in result.events] == [e.event_id for e in events]
    assert [e.payload for e in result.events] == [e.payload for e in events]
    assert [e.state for e in result.events] == [e.state for e in events]
    expected_edges = {(ed.source_id, ed.target_id, ed.kind) for ed in edges}
    decoded_edges = {(ed.source_id, ed.target_id, ed.kind) for ed in result.edges}
    assert decoded_edges == expected_edges


def test_perceptual_transparency_bounds() -> None:
    cfg = SurfaceConfig(width=512, height=512, num_strips=7, lsb_bits=4)
    events, edges = make_synthetic_week(500, seed=77)
    _, raw_surface, fused = encode_surface(events, edges, cfg, return_raw_surface=True)
    upper = quantize_surface_upper(raw_surface, cfg)

    delta_vs_upper = np.abs(fused.astype(np.int16) - upper.astype(np.int16))
    assert int(delta_vs_upper.max()) <= 15

    mse = float(np.mean((fused.astype(np.float64) - raw_surface.astype(np.float64)) ** 2))
    psnr = 99.0 if mse == 0 else 10.0 * math.log10((255.0 ** 2) / mse)
    assert psnr >= 28.0


def test_standalone_time_window_crop_and_lineage() -> None:
    cfg = SurfaceConfig(width=512, height=512, duration_h=168.0, num_strips=7, lsb_bits=4)
    events, edges = make_synthetic_week(100, seed=19)
    png_bytes = encode_surface(events, edges, cfg)
    assert isinstance(png_bytes, bytes)

    # crop days 1..3 (Tue..Thu: 24h..96h -> 3 intact strips)
    _, crop_res = decode_time_crop(png_bytes, 24.0, 96.0, cfg, align_to_strips=True)
    assert len(crop_res.ok_strips) == 3
    assert [s.strip_idx for s in crop_res.ok_strips] == [1, 2, 3]
    assert len(crop_res.clipped_strips) == 0
    assert len(crop_res.corrupt_strips) == 0

    expected_ids = {
        ev.event_id for ev in events if cfg.strip_for_time(ev.timestamp_h) in (1, 2, 3)
    }
    assert {ev.event_id for ev in crop_res.events} == expected_ids

    seed_id = crop_res.events[0].event_id
    lineage = trace_idea_lineage(crop_res, seed_id)
    assert len(lineage["events"]) >= 2
    assert len(lineage["edges"]) >= 1
    # multi-day trajectories cross crop boundaries, exposing external_refs cleanly
    assert len(lineage["external_refs"]) >= 1


def test_offgrid_boundary_clipping_all_four_directions() -> None:
    cfg = SurfaceConfig(width=512, height=512, duration_h=168.0, num_strips=7, lsb_bits=4)
    events, edges = make_synthetic_week(60, seed=5)
    png_bytes = encode_surface(events, edges, cfg)
    assert isinstance(png_bytes, bytes)
    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")

    # 1. Horizontal mid-strip crop (slices strip 0 on left and strip 4 on right)
    x_left = cfg.strip_bounds(0)[0] + 30
    x_right = cfg.strip_bounds(4)[0] + 35
    h_crop_buf = io.BytesIO()
    img.crop((x_left, 0, x_right, img.height)).save(h_crop_buf, format="PNG")
    h_res = decode_surface(h_crop_buf.getvalue())
    assert [s.strip_idx for s in h_res.ok_strips] == [1, 2, 3]
    clip_flags = {f for s in h_res.clipped_strips for f in s.clip_flags}
    assert "CLIPPED_LEFT" in clip_flags
    assert "CLIPPED_RIGHT" in clip_flags

    # 2. Vertical crop missing top rows -> CLIPPED_TOP
    top_buf = io.BytesIO()
    img.crop((0, 40, img.width, img.height)).save(top_buf, format="PNG")
    top_res = decode_surface(top_buf.getvalue())
    assert len(top_res.ok_strips) == 0
    assert any("CLIPPED_TOP" in s.clip_flags for s in top_res.clipped_strips)

    # 3. Vertical crop missing bottom rows -> CLIPPED_BOTTOM
    bot_buf = io.BytesIO()
    img.crop((0, 0, img.width, img.height - 40)).save(bot_buf, format="PNG")
    bot_res = decode_surface(bot_buf.getvalue())
    assert len(bot_res.ok_strips) == 0
    assert any("CLIPPED_BOTTOM" in s.clip_flags for s in bot_res.clipped_strips)


def test_non_destructive_epigenetic_mutation() -> None:
    cfg = SurfaceConfig(width=512, height=512, num_strips=7, lsb_bits=4)
    events, edges = make_synthetic_week(80, seed=11)
    png_bytes = encode_surface(events, edges, cfg)
    assert isinstance(png_bytes, bytes)

    before = decode_surface(png_bytes)
    target = next(e for e in before.events if e.state is EpigeneticState.LIVE)
    mutated_png = mutate_epigenetic_state(
        png_bytes, target.event_id, EpigeneticState.RETIRED, cfg
    )
    after = decode_surface(mutated_png)

    assert len(after.ok_strips) == 7
    assert len(after.corrupt_strips) == 0

    # verify ZERO immutable birth content bytes altered across all 7 strips
    before_by_idx = {s.strip_idx: s for s in before.ok_strips}
    after_by_idx = {s.strip_idx: s for s in after.ok_strips}
    for idx in range(7):
        assert after_by_idx[idx].raw_content_rs == before_by_idx[idx].raw_content_rs
        assert after_by_idx[idx].content_crc32 == before_by_idx[idx].content_crc32

    updated = next(e for e in after.events if e.event_id == target.event_id)
    assert updated.state is EpigeneticState.RETIRED
    assert updated.epi_rev == target.epi_rev + 1


def test_mild_noise_repair_heavy_corrupt_and_surface_tamper() -> None:
    cfg = SurfaceConfig(width=512, height=512, num_strips=7, lsb_bits=4)
    events, edges = make_synthetic_week(120, seed=23)
    png_bytes = encode_surface(events, edges, cfg)
    assert isinstance(png_bytes, bytes)
    base_rgb = np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGB"), dtype=np.uint8)

    # 1. Mild substrate noise: flip lower 4 bits of 4 pixels (<= 6 bytes) in strip 3 body
    noisy = base_rgb.copy()
    x0, _ = cfg.strip_bounds(3)
    noisy[4, x0 : x0 + 4, :] ^= 0x0F
    buf = io.BytesIO()
    Image.fromarray(noisy, mode="RGB").save(buf, format="PNG")
    res_noisy = decode_surface(buf.getvalue())
    s3 = next(s for s in res_noisy.strips if s.strip_idx == 3)
    assert s3.status is StripStatus.OK_REPAIRED
    assert s3.repaired_bytes > 0
    assert len(res_noisy.events) == 120

    # 2. Heavy substrate corruption: flip lower 4 bits of 20 pixels in strip 3 first codeword
    heavy = base_rgb.copy()
    heavy[4, x0 : x0 + 20, :] ^= 0x0F
    buf2 = io.BytesIO()
    Image.fromarray(heavy, mode="RGB").save(buf2, format="PNG")
    res_heavy = decode_surface(buf2.getvalue())
    s3_heavy = next(s for s in res_heavy.strips if s.strip_idx == 3)
    assert s3_heavy.status is StripStatus.CORRUPT_PAYLOAD
    assert len(res_heavy.ok_strips) == 6

    # 3. Single-bit visual tamper in upper 4 bits of ONE pixel in strip 2
    tampered = base_rgb.copy()
    sx0, _ = cfg.strip_bounds(2)
    tampered[200, sx0 + 10, 0] ^= 0x10
    buf3 = io.BytesIO()
    Image.fromarray(tampered, mode="RGB").save(buf3, format="PNG")
    res_tamper = decode_surface(buf3.getvalue())
    s2_tamper = next(s for s in res_tamper.strips if s.strip_idx == 2)
    assert s2_tamper.status is StripStatus.TAMPER_SURFACE
    assert s2_tamper.surface_crc32 != s2_tamper.actual_surface_crc32
    assert len(res_tamper.ok_strips) == 6


def test_lossy_jpeg_rejected() -> None:
    cfg = SurfaceConfig(width=512, height=512, num_strips=7, lsb_bits=4)
    events, edges = make_synthetic_week(100, seed=31)
    png_bytes = encode_surface(events, edges, cfg)
    assert isinstance(png_bytes, bytes)

    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    jpg_buf = io.BytesIO()
    img.save(jpg_buf, format="JPEG", quality=95)
    res = decode_surface(jpg_buf.getvalue())
    assert len(res.ok_strips) == 0


def test_multiscale_downsample_preserves_surface_gestalt() -> None:
    cfg = SurfaceConfig(width=512, height=512, num_strips=7, lsb_bits=4)
    events, edges = make_synthetic_week(300, seed=41)
    png_bytes, raw_surface, _ = encode_surface(events, edges, cfg, return_raw_surface=True)
    fused_img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    clean_img = Image.fromarray(raw_surface, mode="RGB")

    for factor in (2, 4):
        fused_small = np.asarray(downsample_surface(fused_img, factor), dtype=np.float64)
        clean_small = np.asarray(downsample_surface(clean_img, factor), dtype=np.float64)
        corr = float(np.corrcoef(fused_small.ravel(), clean_small.ravel())[0, 1])
        assert corr > 0.98

        # downsampled image must not produce false-OK lossless substrate decodes
        buf = io.BytesIO()
        downsample_surface(fused_img, factor).save(buf, format="PNG")
        assert len(decode_surface(buf.getvalue()).ok_strips) == 0


def test_lsb_2bit_mode_roundtrip() -> None:
    cfg = SurfaceConfig(width=512, height=512, num_strips=7, lsb_bits=2)
    events, edges = make_synthetic_week(100, seed=9)
    png_bytes, raw_surface, fused = encode_surface(events, edges, cfg, return_raw_surface=True)
    upper = quantize_surface_upper(raw_surface, cfg)
    assert int(np.abs(fused.astype(np.int16) - upper.astype(np.int16)).max()) <= 3
    res = decode_surface(png_bytes)
    assert len(res.ok_strips) == 7
    assert len(res.events) == 100


def test_lsb_2bit_rejects_narrow_strip_collision() -> None:
    with pytest.raises(ValueError, match="at least 24 pixels wide"):
        SurfaceConfig(width=64, height=64, num_strips=3, lsb_bits=2)


def test_epigenetic_mutation_preserves_boundary_rounded_timestamp() -> None:
    cfg = SurfaceConfig(width=512, height=512, duration_h=168.0, num_strips=7, lsb_bits=4)
    ev = MemoryEvent(
        event_id="E_EDGE",
        timestamp_h=23.99999,
        idea_y=0.5,
        topic="auth",
        payload="boundary timestamp rounding check",
        state=EpigeneticState.LIVE,
    )
    png = encode_surface([ev], [], cfg)
    assert isinstance(png, bytes)
    mutated = mutate_epigenetic_state(png, "E_EDGE", EpigeneticState.RETIRED, cfg)
    decoded = decode_surface(mutated)
    assert len(decoded.ok_strips) == 7
    got = next(e for e in decoded.events if e.event_id == "E_EDGE")
    assert got.state is EpigeneticState.RETIRED
    assert got.epi_rev == 1


def test_right_edge_header_truncation_emits_single_clipped_right() -> None:
    cfg = SurfaceConfig(width=512, height=512, duration_h=168.0, num_strips=7, lsb_bits=4)
    events, edges = make_synthetic_week(40, seed=13)
    png = encode_surface(events, edges, cfg)
    assert isinstance(png, bytes)
    img = Image.open(io.BytesIO(png)).convert("RGB")

    # slice 8px into strip 4's 16px header box (top is intact, only right edge is clipped)
    x_cut = cfg.strip_bounds(4)[0] + 8
    buf = io.BytesIO()
    img.crop((0, 0, x_cut, img.height)).save(buf, format="PNG")
    res = decode_surface(buf.getvalue())
    assert [s.strip_idx for s in res.ok_strips] == [0, 1, 2, 3]
    assert len(res.clipped_strips) == 1
    assert res.clipped_strips[0].strip_idx == 4
    assert res.clipped_strips[0].clip_flags == ("CLIPPED_RIGHT",)
