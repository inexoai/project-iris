"""Unified encode, decode, spatial crop, lineage tracing, and epigenetic mutation API."""

from __future__ import annotations

import io
from collections import deque
from typing import Sequence

import numpy as np
from PIL import Image

from iris.models import (
    DecodeResult,
    EpigeneticState,
    MemoryEvent,
    StripStatus,
    SurfaceConfig,
    TrajectoryEdge,
)
from iris.substrate import decode_strips_from_array, encode_strip_lower
from iris.surface import quantize_surface_upper, render_surface_raw


def _partition_by_strip(
    events: Sequence[MemoryEvent],
    edges: Sequence[TrajectoryEdge],
    config: SurfaceConfig,
) -> tuple[list[list[MemoryEvent]], list[list[TrajectoryEdge]]]:
    strip_events: list[list[MemoryEvent]] = [[] for _ in range(config.num_strips)]
    event_strip: dict[str, int] = {}
    for ev in events:
        idx = config.strip_for_time(ev.timestamp_h)
        strip_events[idx].append(ev)
        event_strip[ev.event_id] = idx

    for evs in strip_events:
        evs.sort(key=lambda e: (e.timestamp_h, e.event_id))

    # attach each edge to both endpoint strips so any crop containing an endpoint sees its links
    strip_edges: list[list[TrajectoryEdge]] = [[] for _ in range(config.num_strips)]
    for ed in edges:
        src_s = event_strip.get(ed.source_id)
        tgt_s = event_strip.get(ed.target_id)
        targets = {s for s in (src_s, tgt_s) if s is not None}
        for s in sorted(targets):
            strip_edges[s].append(ed)

    return strip_events, strip_edges


def encode_surface(
    events: Sequence[MemoryEvent],
    edges: Sequence[TrajectoryEdge],
    config: SurfaceConfig | None = None,
    return_raw_surface: bool = False,
) -> bytes | tuple[bytes, np.ndarray, np.ndarray]:
    """Encode events and trajectory edges into a lossless fused PNG."""
    cfg = config or SurfaceConfig()
    raw_surface = render_surface_raw(events, edges, cfg)
    surface_upper = quantize_surface_upper(raw_surface, cfg)
    strip_events, strip_edges = _partition_by_strip(events, edges, cfg)

    fused = np.empty_like(surface_upper)
    for idx in range(cfg.num_strips):
        x0, x1 = cfg.strip_bounds(idx)
        upper_slice = surface_upper[:, x0:x1, :]
        lower_slice = encode_strip_lower(
            strip_idx=idx,
            config=cfg,
            surface_upper_strip=upper_slice,
            events=strip_events[idx],
            edges=strip_edges[idx],
            epi_rev=0,
        )
        fused[:, x0:x1, :] = np.bitwise_or(upper_slice, lower_slice)

    buf = io.BytesIO()
    Image.fromarray(fused, mode="RGB").save(buf, format="PNG", optimize=False)
    png_bytes = buf.getvalue()
    if return_raw_surface:
        return png_bytes, raw_surface, fused
    return png_bytes


def decode_surface(png_bytes: bytes, lsb_bits: int | None = None) -> DecodeResult:
    """Decode a full PNG or arbitrary spatial crop with zero external state."""
    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    rgb = np.asarray(img, dtype=np.uint8)
    strips = decode_strips_from_array(rgb, lsb_bits=lsb_bits)
    return DecodeResult(width=img.width, height=img.height, strips=strips)


def crop_time_window(
    png_bytes: bytes,
    t_start_h: float,
    t_end_h: float,
    config: SurfaceConfig,
    align_to_strips: bool = True,
) -> bytes:
    """Slice a lossless PNG horizontally for [t_start_h, t_end_h)."""
    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    if align_to_strips:
        s0 = config.strip_for_time(t_start_h)
        s1 = config.strip_for_time(max(t_start_h, t_end_h - 1e-9))
        x0, _ = config.strip_bounds(s0)
        _, x1 = config.strip_bounds(s1)
    else:
        x0 = max(0, int(round(t_start_h / config.duration_h * config.width)))
        x1 = min(config.width, int(round(t_end_h / config.duration_h * config.width)))
    cropped = img.crop((x0, 0, x1, img.height))
    buf = io.BytesIO()
    cropped.save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def decode_time_crop(
    png_bytes: bytes,
    t_start_h: float,
    t_end_h: float,
    config: SurfaceConfig,
    align_to_strips: bool = True,
) -> tuple[bytes, DecodeResult]:
    """Crop a time window from a PNG and decode the cropped PNG directly."""
    crop_bytes = crop_time_window(
        png_bytes,
        t_start_h=t_start_h,
        t_end_h=t_end_h,
        config=config,
        align_to_strips=align_to_strips,
    )
    return crop_bytes, decode_surface(crop_bytes, lsb_bits=config.lsb_bits)


def trace_idea_lineage(
    result: DecodeResult,
    seed_event_id: str,
) -> dict[str, object]:
    """Trace connected temporal/causal trajectory lines from a decoded result."""
    event_by_id = {ev.event_id: ev for ev in result.events}
    adj_fwd: dict[str, list[TrajectoryEdge]] = {}
    adj_rev: dict[str, list[TrajectoryEdge]] = {}
    for edge in result.edges:
        adj_fwd.setdefault(edge.source_id, []).append(edge)
        adj_rev.setdefault(edge.target_id, []).append(edge)

    visited: set[str] = {seed_event_id}
    queue: deque[str] = deque([seed_event_id])
    lineage_edges: list[TrajectoryEdge] = []
    seen_edges: set[tuple[str, str, str]] = set()
    external_refs: set[str] = set()

    while queue:
        curr = queue.popleft()
        for edge in adj_fwd.get(curr, []) + adj_rev.get(curr, []):
            key = (edge.source_id, edge.target_id, edge.kind)
            if key not in seen_edges:
                seen_edges.add(key)
                lineage_edges.append(edge)
            for nxt in (edge.source_id, edge.target_id):
                if nxt not in event_by_id:
                    external_refs.add(nxt)
                elif nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)

    lineage_events = sorted(
        (event_by_id[eid] for eid in visited if eid in event_by_id),
        key=lambda e: (e.timestamp_h, e.event_id),
    )
    return {
        "seed": seed_event_id,
        "events": lineage_events,
        "edges": lineage_edges,
        "external_refs": sorted(external_refs),
    }


def mutate_epigenetic_state(
    png_bytes: bytes,
    event_id: str,
    new_state: EpigeneticState,
    config: SurfaceConfig,
) -> bytes:
    """Flip one event's epigenetic state without altering any immutable birth bytes."""
    decoded = decode_surface(png_bytes, lsb_bits=config.lsb_bits)
    if len(decoded.ok_strips) != config.num_strips:
        raise ValueError("cannot mutate incomplete or corrupted surface PNG")

    orig_by_idx = {
        s.strip_idx: s
        for s in decoded.strips
        if s.status in (StripStatus.OK, StripStatus.OK_REPAIRED)
    }

    # preserve original strip membership so boundary-rounded timestamps never migrate strips
    found = False
    strip_events: list[list[MemoryEvent]] = []
    strip_edges: list[list[TrajectoryEdge]] = []
    updated_events: list[MemoryEvent] = []
    for idx in range(config.num_strips):
        orig = orig_by_idx[idx]
        evs_for_strip: list[MemoryEvent] = []
        for ev in orig.events:
            if ev.event_id == event_id:
                found = True
                ev = MemoryEvent(
                    event_id=ev.event_id,
                    timestamp_h=ev.timestamp_h,
                    idea_y=ev.idea_y,
                    topic=ev.topic,
                    payload=ev.payload,
                    salience=ev.salience,
                    state=new_state,
                    epi_rev=ev.epi_rev + 1,
                )
            evs_for_strip.append(ev)
            updated_events.append(ev)
        strip_events.append(evs_for_strip)
        strip_edges.append(list(orig.edges))

    if not found:
        raise KeyError(f"event_id not found: {event_id}")

    all_edges = decoded.edges
    raw_surface = render_surface_raw(updated_events, all_edges, config)
    surface_upper = quantize_surface_upper(raw_surface, config)

    fused = np.empty_like(surface_upper)
    for idx in range(config.num_strips):
        x0, x1 = config.strip_bounds(idx)
        upper_slice = surface_upper[:, x0:x1, :]
        orig = orig_by_idx[idx]
        changed = any(ev.event_id == event_id for ev in strip_events[idx])
        next_rev = orig.epi_rev + 1 if changed else orig.epi_rev
        lower_slice = encode_strip_lower(
            strip_idx=idx,
            config=config,
            surface_upper_strip=upper_slice,
            events=strip_events[idx],
            edges=strip_edges[idx],
            epi_rev=next_rev,
            preserved_content_rs=orig.raw_content_rs,
            preserved_content_len=orig.content_len,
            preserved_content_crc32=orig.content_crc32,
        )
        fused[:, x0:x1, :] = np.bitwise_or(upper_slice, lower_slice)

    buf = io.BytesIO()
    Image.fromarray(fused, mode="RGB").save(buf, format="PNG", optimize=False)
    return buf.getvalue()
