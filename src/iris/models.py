"""Core data models for Iris layered trajectory surfaces."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class EpigeneticState(str, Enum):
    """Non-destructive lifecycle state layered over immutable event birth data."""

    LIVE = "LIVE"
    SUPERSEDED = "SUPERSEDED"
    RETIRED = "RETIRED"

    def to_code(self) -> int:
        if self is EpigeneticState.LIVE:
            return 0
        if self is EpigeneticState.SUPERSEDED:
            return 1
        return 2

    @classmethod
    def from_code(cls, code: int) -> EpigeneticState:
        if code == 0:
            return cls.LIVE
        if code == 1:
            return cls.SUPERSEDED
        if code == 2:
            return cls.RETIRED
        raise ValueError(f"unknown epigenetic state code: {code}")


class StripStatus(str, Enum):
    """Verification outcome for a decoded vertical time-strip."""

    OK = "OK"
    OK_REPAIRED = "OK_REPAIRED"
    TAMPER_SURFACE = "TAMPER_SURFACE"
    CORRUPT_HEADER = "CORRUPT_HEADER"
    CORRUPT_PAYLOAD = "CORRUPT_PAYLOAD"
    CLIPPED = "CLIPPED"


@dataclass(frozen=True)
class MemoryEvent:
    """Single time-stamped interaction positioned on the conceptual Y axis."""

    event_id: str
    timestamp_h: float
    idea_y: float
    topic: str
    payload: str
    salience: float = 0.7
    state: EpigeneticState = EpigeneticState.LIVE
    epi_rev: int = 0

    def birth_record(self) -> list[object]:
        """Return compact immutable birth fields (excludes mutable state)."""
        return [
            self.event_id,
            round(self.timestamp_h, 4),
            round(self.idea_y, 4),
            self.topic,
            self.payload,
            round(self.salience, 3),
        ]

    @classmethod
    def from_birth_and_state(
        cls,
        birth: list[object],
        state: EpigeneticState,
        epi_rev: int,
    ) -> MemoryEvent:
        return cls(
            event_id=str(birth[0]),
            timestamp_h=float(birth[1]),
            idea_y=float(birth[2]),
            topic=str(birth[3]),
            payload=str(birth[4]),
            salience=float(birth[5]),
            state=state,
            epi_rev=epi_rev,
        )


@dataclass(frozen=True)
class TrajectoryEdge:
    """Directed temporal or causal line connecting two interactions."""

    source_id: str
    target_id: str
    kind: str = "causal"
    weight: float = 1.0

    def to_compact(self) -> list[object]:
        return [self.source_id, self.target_id, self.kind, round(self.weight, 3)]

    @classmethod
    def from_compact(cls, raw: list[object]) -> TrajectoryEdge:
        return cls(
            source_id=str(raw[0]),
            target_id=str(raw[1]),
            kind=str(raw[2]),
            weight=float(raw[3]),
        )


@dataclass(frozen=True)
class SurfaceConfig:
    """Geometry and bit-plane split for a time-boxed Iris surface image."""

    width: int = 512
    height: int = 512
    duration_h: float = 168.0
    num_strips: int = 7
    lsb_bits: int = 4

    def __post_init__(self) -> None:
        if self.width < 64 or self.height < 64:
            raise ValueError("surface dimensions must be at least 64x64")
        if self.num_strips < 1:
            raise ValueError("num_strips must be >= 1")
        if self.lsb_bits not in (2, 4):
            raise ValueError("lsb_bits must be 2 or 4")
        min_strip_w = 20 if self.lsb_bits == 4 else 24
        if min(self.strip_bounds(i)[1] - self.strip_bounds(i)[0] for i in range(self.num_strips)) < min_strip_w:
            raise ValueError(
                f"each time-strip must be at least {min_strip_w} pixels wide for lsb_bits={self.lsb_bits}"
            )
        if self.duration_h <= 0:
            raise ValueError("duration_h must be > 0")

    def strip_bounds(self, strip_idx: int) -> tuple[int, int]:
        """Return half-open pixel column range [x0, x1) for a strip."""
        x0 = round(strip_idx * self.width / self.num_strips)
        x1 = round((strip_idx + 1) * self.width / self.num_strips)
        return x0, x1

    def strip_time_range(self, strip_idx: int) -> tuple[float, float]:
        """Return time window [t0, t1) in hours for a strip."""
        t0 = strip_idx * self.duration_h / self.num_strips
        t1 = (strip_idx + 1) * self.duration_h / self.num_strips
        return t0, t1

    def strip_for_time(self, timestamp_h: float) -> int:
        """Map an event timestamp in [0, duration_h] to its vertical strip."""
        clamped = max(0.0, min(timestamp_h, self.duration_h - 1e-9))
        idx = int(clamped / self.duration_h * self.num_strips)
        return min(self.num_strips - 1, max(0, idx))

    @property
    def lower_mask(self) -> int:
        return (1 << self.lsb_bits) - 1

    @property
    def upper_mask(self) -> int:
        return 0xFF ^ self.lower_mask


@dataclass
class DecodedStrip:
    """Decoded payload and verification state for a single vertical strip."""

    strip_idx: int
    status: StripStatus
    x_offset: int
    strip_w: int = 0
    strip_h: int = 0
    t_start_h: float = 0.0
    t_end_h: float = 0.0
    epi_rev: int = 0
    content_len: int = 0
    content_crc32: int = 0
    state_crc32: int = 0
    surface_crc32: int = 0
    actual_surface_crc32: int = 0
    repaired_bytes: int = 0
    clip_flags: tuple[str, ...] = ()
    events: list[MemoryEvent] = field(default_factory=list)
    edges: list[TrajectoryEdge] = field(default_factory=list)
    raw_content_rs: bytes = b""
    detail: str = ""


@dataclass
class DecodeResult:
    """Aggregate result of decoding a full surface PNG or spatial crop."""

    width: int
    height: int
    strips: list[DecodedStrip] = field(default_factory=list)

    @property
    def ok_strips(self) -> list[DecodedStrip]:
        return [
            s
            for s in self.strips
            if s.status in (StripStatus.OK, StripStatus.OK_REPAIRED)
        ]

    @property
    def events(self) -> list[MemoryEvent]:
        out: list[MemoryEvent] = []
        for s in self.ok_strips:
            out.extend(s.events)
        out.sort(key=lambda e: (e.timestamp_h, e.event_id))
        return out

    @property
    def edges(self) -> list[TrajectoryEdge]:
        seen: set[tuple[str, str, str]] = set()
        out: list[TrajectoryEdge] = []
        for s in self.ok_strips:
            for edge in s.edges:
                key = (edge.source_id, edge.target_id, edge.kind)
                if key not in seen:
                    seen.add(key)
                    out.append(edge)
        return out

    @property
    def clipped_strips(self) -> list[DecodedStrip]:
        return [s for s in self.strips if s.status is StripStatus.CLIPPED]

    @property
    def corrupt_strips(self) -> list[DecodedStrip]:
        return [
            s
            for s in self.strips
            if s.status
            in (
                StripStatus.CORRUPT_HEADER,
                StripStatus.CORRUPT_PAYLOAD,
                StripStatus.TAMPER_SURFACE,
            )
        ]
