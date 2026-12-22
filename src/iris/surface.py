"""Upper-bit-plane temporal trajectory surface renderer (no human UI chrome)."""

from __future__ import annotations

import hashlib
import math
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw

from iris.models import EpigeneticState, MemoryEvent, SurfaceConfig, TrajectoryEdge

_BG_RGB = (16, 16, 32)
_TICK_RGB = (32, 32, 64)

_TOPIC_PALETTE: tuple[tuple[int, int, int], ...] = (
    (0, 224, 240),   # cyan
    (32, 224, 128),  # emerald
    (240, 176, 32),  # amber
    (224, 80, 224),  # magenta
    (80, 160, 240),  # sky
    (240, 96, 96),   # coral
    (160, 224, 48),  # lime
    (160, 112, 240), # violet
)

_SUPERSEDED_RGB = (176, 128, 48)
_RETIRED_RGB = (96, 96, 112)
_FOLD_EDGE_RGB = (192, 96, 240)
_SUPERSEDE_EDGE_RGB = (240, 160, 48)


def topic_color_map(events: Sequence[MemoryEvent]) -> dict[str, tuple[int, int, int]]:
    """Assign collision-free upper-4-bit hues to distinct topics in deterministic order."""
    unique_topics = sorted({ev.topic for ev in events})
    mapping: dict[str, tuple[int, int, int]] = {}
    used: set[int] = set()
    n_pal = len(_TOPIC_PALETTE)
    for topic in unique_topics:
        digest = hashlib.blake2b(topic.encode("utf-8"), digest_size=2).digest()
        idx = int.from_bytes(digest, "little") % n_pal
        if len(used) < n_pal:
            while idx in used:
                idx = (idx + 1) % n_pal
            used.add(idx)
        mapping[topic] = _TOPIC_PALETTE[idx]
    return mapping


def event_coords(event: MemoryEvent, config: SurfaceConfig) -> tuple[int, int]:
    """Map (timestamp_h, idea_y) into canvas pixel coordinates inside safe margins."""
    pad_y = max(8, config.height // 32)
    usable_h = max(1, config.height - 2 * pad_y)
    t_norm = max(0.0, min(1.0, event.timestamp_h / config.duration_h))
    y_norm = max(0.0, min(1.0, event.idea_y))
    px = min(config.width - 1, max(0, int(round(t_norm * (config.width - 1)))))
    py = min(config.height - pad_y, max(pad_y, int(round(pad_y + y_norm * usable_h))))
    return px, py


def _quad_bezier_points(
    p0: tuple[int, int],
    p1: tuple[int, int],
    p2: tuple[int, int],
    steps: int,
) -> list[tuple[int, int]]:
    pts: list[tuple[int, int]] = []
    for i in range(steps + 1):
        t = i / steps
        inv = 1.0 - t
        x = inv * inv * p0[0] + 2.0 * inv * t * p1[0] + t * t * p2[0]
        y = inv * inv * p0[1] + 2.0 * inv * t * p1[1] + t * t * p2[1]
        pts.append((int(round(x)), int(round(y))))
    return pts


def _blend_rgb(
    base: tuple[int, int, int],
    fg: tuple[int, int, int],
    alpha: float,
) -> tuple[int, int, int]:
    a = max(0.0, min(1.0, alpha))
    return (
        int(round(base[0] * (1.0 - a) + fg[0] * a)),
        int(round(base[1] * (1.0 - a) + fg[1] * a)),
        int(round(base[2] * (1.0 - a) + fg[2] * a)),
    )


def render_surface_raw(
    events: Sequence[MemoryEvent],
    edges: Sequence[TrajectoryEdge],
    config: SurfaceConfig,
) -> np.ndarray:
    """Render the full 8-bit perceptual temporal trajectory surface."""
    arr = np.zeros((config.height, config.width, 3), dtype=np.uint8)
    arr[:, :, 0] = _BG_RGB[0]
    arr[:, :, 1] = _BG_RGB[1]
    arr[:, :, 2] = _BG_RGB[2]

    # subtle vertical concurrency/burst heat along time bins
    if events:
        bins = max(16, config.width // 8)
        counts = np.zeros(bins, dtype=np.float32)
        for ev in events:
            b = min(bins - 1, max(0, int(ev.timestamp_h / config.duration_h * bins)))
            counts[b] += 1.0
        peak = float(counts.max()) if counts.max() > 0 else 1.0
        bin_w = config.width / bins
        for b in range(bins):
            if counts[b] <= 0:
                continue
            intensity = counts[b] / peak
            x0 = int(round(b * bin_w))
            x1 = min(config.width, int(round((b + 1) * bin_w)))
            boost_b = int(round(36 * intensity))
            boost_g = int(round(14 * intensity))
            arr[:, x0:x1, 1] = np.clip(arr[:, x0:x1, 1].astype(np.int16) + boost_g, 0, 255).astype(np.uint8)
            arr[:, x0:x1, 2] = np.clip(arr[:, x0:x1, 2].astype(np.int16) + boost_b, 0, 255).astype(np.uint8)

    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)

    # subtle vertical strip boundary ticks (no text labels)
    for idx in range(1, config.num_strips):
        x0, _ = config.strip_bounds(idx)
        draw.line([(x0, 0), (x0, config.height - 1)], fill=_TICK_RGB, width=1)

    coord_map: dict[str, tuple[int, int]] = {}
    event_map: dict[str, MemoryEvent] = {}
    colors_by_topic = topic_color_map(events)
    for ev in events:
        coord_map[ev.event_id] = event_coords(ev, config)
        event_map[ev.event_id] = ev

    n_events = len(events)
    edge_alpha = 0.78 if n_events <= 200 else (0.55 if n_events <= 800 else 0.42)
    edge_width = 2 if n_events <= 120 else 1

    # draw trajectory lines connecting interactions across time
    for edge in edges:
        p0 = coord_map.get(edge.source_id)
        p2 = coord_map.get(edge.target_id)
        if p0 is None or p2 is None:
            continue
        src_ev = event_map[edge.source_id]
        tgt_ev = event_map[edge.target_id]
        if edge.kind == "fold":
            base_color = _FOLD_EDGE_RGB
            arch = -min(64, max(18, abs(p2[0] - p0[0]) // 4))
        elif edge.kind == "supersedes":
            base_color = _SUPERSEDE_EDGE_RGB
            arch = -min(36, max(10, abs(p2[0] - p0[0]) // 6))
        else:
            base_color = colors_by_topic[src_ev.topic]
            dy = p2[1] - p0[1]
            arch = int(round(-0.18 * (p2[0] - p0[0]))) if abs(dy) < 12 else 0

        if src_ev.state is EpigeneticState.RETIRED or tgt_ev.state is EpigeneticState.RETIRED:
            color = _blend_rgb(_BG_RGB, _RETIRED_RGB, edge_alpha * 0.7)
        elif src_ev.state is EpigeneticState.SUPERSEDED and edge.kind != "supersedes":
            color = _blend_rgb(_BG_RGB, _SUPERSEDED_RGB, edge_alpha * 0.8)
        else:
            color = _blend_rgb(_BG_RGB, base_color, edge_alpha * min(1.0, 0.5 + 0.5 * edge.weight))

        mid_x = (p0[0] + p2[0]) // 2
        mid_y = max(6, min(config.height - 7, (p0[1] + p2[1]) // 2 + arch))
        dist = math.hypot(p2[0] - p0[0], p2[1] - p0[1])
        steps = max(6, min(28, int(dist // 10) + 4))
        pts = _quad_bezier_points(p0, (mid_x, mid_y), p2, steps)
        draw.line(pts, fill=color, width=edge_width)

    # draw interaction nodes scaled by density and salience
    if n_events <= 50:
        base_r = 4
    elif n_events <= 250:
        base_r = 3
    elif n_events <= 1000:
        base_r = 2
    else:
        base_r = 1

    for ev in events:
        px, py = coord_map[ev.event_id]
        r = max(1, int(round(base_r * (0.75 + 0.5 * ev.salience))))
        if ev.state is EpigeneticState.LIVE:
            fill = colors_by_topic[ev.topic]
            core = (240, 240, 240)
        elif ev.state is EpigeneticState.SUPERSEDED:
            fill = _SUPERSEDED_RGB
            core = (144, 112, 48)
        else:
            fill = _RETIRED_RGB
            core = (64, 64, 80)

        draw.ellipse((px - r, py - r, px + r, py + r), fill=fill)
        if r >= 2:
            cr = max(1, r // 2)
            draw.ellipse((px - cr, py - cr, px + cr, py + cr), fill=core)

    return np.asarray(img, dtype=np.uint8)


def quantize_surface_upper(surface_rgb: np.ndarray, config: SurfaceConfig) -> np.ndarray:
    """Quantize rendered surface strictly onto the upper (8 - lsb_bits) bit-planes."""
    mask = np.uint8(config.upper_mask)
    return np.bitwise_and(surface_rgb, mask)


def downsample_surface(img: Image.Image, factor: int = 2) -> Image.Image:
    """Generate a multi-scale mipmap overview of the trajectory surface."""
    if factor < 2:
        raise ValueError("downsample factor must be >= 2")
    new_w = max(1, img.width // factor)
    new_h = max(1, img.height // factor)
    return img.resize((new_w, new_h), Image.Resampling.LANCZOS)
