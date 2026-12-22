"""Project Iris: time-boxed, bit-plane layered trajectory surface memory codec."""

from iris.codec import (
    decode_surface,
    decode_time_crop,
    encode_surface,
    mutate_epigenetic_state,
    trace_idea_lineage,
)
from iris.models import (
    DecodeResult,
    DecodedStrip,
    EpigeneticState,
    MemoryEvent,
    StripStatus,
    SurfaceConfig,
    TrajectoryEdge,
)
from iris.surface import downsample_surface

__all__ = [
    "DecodeResult",
    "DecodedStrip",
    "EpigeneticState",
    "MemoryEvent",
    "StripStatus",
    "SurfaceConfig",
    "TrajectoryEdge",
    "decode_surface",
    "decode_time_crop",
    "downsample_surface",
    "encode_surface",
    "mutate_epigenetic_state",
    "trace_idea_lineage",
]
