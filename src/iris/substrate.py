"""Lower-bit-plane vertical time-strip substrate packer and self-decoding scanner."""

from __future__ import annotations

import json
import struct
import zlib
from typing import Sequence

import numpy as np

from iris.models import (
    DecodedStrip,
    EpigeneticState,
    MemoryEvent,
    StripStatus,
    SurfaceConfig,
    TrajectoryEdge,
)
from iris.rs_ecc import (
    rs_decode_block,
    rs_decode_stream,
    rs_encode_block,
    rs_encode_stream,
    rs_encoded_length,
)

HEADER_MAGIC = b"IR01"
TOP_END_MAGIC = b"IRTE"
BOT_START_MAGIC = b"IRBE"

_HEADER_FMT = "<4sHHHHffBBHIIIIII"
_HEADER_DATA_LEN = struct.calcsize(_HEADER_FMT)  # 48 bytes
_HEADER_NSYM = 16
_HEADER_CW_LEN = _HEADER_DATA_LEN + _HEADER_NSYM  # 64 bytes
_PAYLOAD_NSYM = 16
_HEADER_BOX_W = 16


def _header_rows(lsb_bits: int) -> int:
    return 3 if lsb_bits == 4 else 6


def _sentinel_px(lsb_bits: int) -> int:
    return 4 if lsb_bits == 4 else 8


def _bytes_per_pixel_num_den(lsb_bits: int) -> tuple[int, int]:
    return (3, 2) if lsb_bits == 4 else (3, 4)


def strip_body_capacity_bytes(strip_w: int, strip_h: int, lsb_bits: int) -> int:
    """Maximum raw substrate bytes available inside one strip body."""
    body_rows = strip_h - _header_rows(lsb_bits) - 1
    if body_rows <= 0:
        return 0
    num, den = _bytes_per_pixel_num_den(lsb_bits)
    return (strip_w * body_rows * num) // den


def pack_bytes_to_lower(data: bytes, num_pixels: int, lsb_bits: int) -> np.ndarray:
    """Pack bytes into an array of shape (num_pixels, 3) holding lower lsb_bits."""
    num, den = _bytes_per_pixel_num_den(lsb_bits)
    cap = (num_pixels * num) // den
    if len(data) > cap:
        raise ValueError(f"payload {len(data)} B exceeds pixel region capacity {cap} B")
    padded = np.zeros(cap, dtype=np.uint8)
    if data:
        padded[: len(data)] = np.frombuffer(data, dtype=np.uint8)

    if lsb_bits == 4:
        chunks = np.empty(cap * 2, dtype=np.uint8)
        chunks[0::2] = (padded >> 4) & 0x0F
        chunks[1::2] = padded & 0x0F
    else:
        chunks = np.empty(cap * 4, dtype=np.uint8)
        chunks[0::4] = (padded >> 6) & 0x03
        chunks[1::4] = (padded >> 4) & 0x03
        chunks[2::4] = (padded >> 2) & 0x03
        chunks[3::4] = padded & 0x03

    out = np.zeros(num_pixels * 3, dtype=np.uint8)
    out[: len(chunks)] = chunks
    return out.reshape((num_pixels, 3))


def unpack_bytes_from_lower(pixels: np.ndarray, byte_len: int, lsb_bits: int) -> bytes:
    """Unpack byte_len bytes from lower lsb_bits of an RGB pixel array."""
    mask = np.uint8((1 << lsb_bits) - 1)
    flat = np.bitwise_and(pixels.reshape(-1), mask)
    if lsb_bits == 4:
        need = byte_len * 2
        if len(flat) < need:
            raise ValueError("pixel region too small for requested byte_len")
        pairs = flat[:need].reshape(-1, 2)
        out = ((pairs[:, 0] << 4) | pairs[:, 1]).astype(np.uint8)
        return out.tobytes()
    need = byte_len * 4
    if len(flat) < need:
        raise ValueError("pixel region too small for requested byte_len")
    quads = flat[:need].reshape(-1, 4)
    out = (
        (quads[:, 0] << 6) | (quads[:, 1] << 4) | (quads[:, 2] << 2) | quads[:, 3]
    ).astype(np.uint8)
    return out.tobytes()


def compute_surface_crc32(surface_upper_strip: np.ndarray) -> int:
    """Compute CRC32 over the upper-bit-plane RGB bytes of one vertical strip."""
    return zlib.crc32(np.ascontiguousarray(surface_upper_strip).tobytes()) & 0xFFFFFFFF


def _serialize_birth_content(
    events: Sequence[MemoryEvent],
    edges: Sequence[TrajectoryEdge],
) -> bytes:
    obj = {
        "e": [ev.birth_record() for ev in events],
        "g": [ed.to_compact() for ed in edges],
    }
    raw = json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return zlib.compress(raw, level=6)


def _serialize_state_table(events: Sequence[MemoryEvent]) -> bytes:
    obj = [[ev.event_id, ev.state.to_code(), ev.epi_rev] for ev in events]
    raw = json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return zlib.compress(raw, level=6)


def _build_header_codeword(
    strip_idx: int,
    num_strips: int,
    strip_w: int,
    strip_h: int,
    t_start_h: float,
    t_end_h: float,
    lsb_bits: int,
    epi_rev: int,
    content_len: int,
    state_len: int,
    content_crc32: int,
    state_crc32: int,
    surface_crc32: int,
) -> bytes:
    body_without_crc = struct.pack(
        "<4sHHHHffBBHIIIII",
        HEADER_MAGIC,
        strip_idx,
        num_strips,
        strip_w,
        strip_h,
        t_start_h,
        t_end_h,
        lsb_bits,
        0,
        epi_rev,
        content_len,
        state_len,
        content_crc32,
        state_crc32,
        surface_crc32,
    )
    header_crc = zlib.crc32(body_without_crc) & 0xFFFFFFFF
    header_bytes = body_without_crc + struct.pack("<I", header_crc)
    return rs_encode_block(header_bytes, nsym=_HEADER_NSYM)


def encode_strip_lower(
    strip_idx: int,
    config: SurfaceConfig,
    surface_upper_strip: np.ndarray,
    events: Sequence[MemoryEvent],
    edges: Sequence[TrajectoryEdge],
    epi_rev: int = 0,
    preserved_content_rs: bytes | None = None,
    preserved_content_len: int | None = None,
    preserved_content_crc32: int | None = None,
) -> np.ndarray:
    """Build lower-bit-plane array (strip_h, strip_w, 3) for one vertical strip."""
    x0, x1 = config.strip_bounds(strip_idx)
    strip_w = x1 - x0
    strip_h = config.height
    t_start_h, t_end_h = config.strip_time_range(strip_idx)
    lsb = config.lsb_bits
    hdr_rows = _header_rows(lsb)
    sent_px = _sentinel_px(lsb)

    if preserved_content_rs is not None:
        if preserved_content_len is None or preserved_content_crc32 is None:
            raise ValueError("preserved_content_len and preserved_content_crc32 required")
        content_rs = preserved_content_rs
        content_len = preserved_content_len
        content_crc = preserved_content_crc32
    else:
        content_zlib = _serialize_birth_content(events, edges)
        content_len = len(content_zlib)
        content_crc = zlib.crc32(content_zlib) & 0xFFFFFFFF
        content_rs = rs_encode_stream(content_zlib, nsym=_PAYLOAD_NSYM)

    state_zlib = _serialize_state_table(events)
    state_len = len(state_zlib)
    state_crc = zlib.crc32(state_zlib) & 0xFFFFFFFF
    state_rs = rs_encode_stream(state_zlib, nsym=_PAYLOAD_NSYM)

    body_bytes = content_rs + state_rs
    body_cap = strip_body_capacity_bytes(strip_w, strip_h, lsb)
    if len(body_bytes) > body_cap:
        raise ValueError(
            f"strip {strip_idx} payload {len(body_bytes)} B exceeds capacity {body_cap} B"
        )

    surface_crc = compute_surface_crc32(surface_upper_strip)
    header_cw = _build_header_codeword(
        strip_idx=strip_idx,
        num_strips=config.num_strips,
        strip_w=strip_w,
        strip_h=strip_h,
        t_start_h=t_start_h,
        t_end_h=t_end_h,
        lsb_bits=lsb,
        epi_rev=epi_rev,
        content_len=content_len,
        state_len=state_len,
        content_crc32=content_crc,
        state_crc32=state_crc,
        surface_crc32=surface_crc,
    )

    lower = np.zeros((strip_h, strip_w, 3), dtype=np.uint8)

    # top-left fixed 16 x hdr_rows header block
    hdr_pixels = pack_bytes_to_lower(header_cw, _HEADER_BOX_W * hdr_rows, lsb)
    lower[0:hdr_rows, 0:_HEADER_BOX_W, :] = hdr_pixels.reshape((hdr_rows, _HEADER_BOX_W, 3))

    # top-right sentinel for CLIPPED_LEFT detection
    top_end_bytes = TOP_END_MAGIC + struct.pack("<H", strip_idx)
    lower[0, strip_w - sent_px : strip_w, :] = pack_bytes_to_lower(top_end_bytes, sent_px, lsb)

    # bottom-left sentinel for CLIPPED_TOP detection
    bot_bytes = BOT_START_MAGIC + struct.pack("<H", strip_idx)
    lower[strip_h - 1, 0:sent_px, :] = pack_bytes_to_lower(bot_bytes, sent_px, lsb)

    # row-major body region (unused trailing rows stay zero for PNG DEFLATE efficiency)
    body_rows = strip_h - hdr_rows - 1
    body_pixels = pack_bytes_to_lower(body_bytes, body_rows * strip_w, lsb)
    lower[hdr_rows : strip_h - 1, :, :] = body_pixels.reshape((body_rows, strip_w, 3))
    return lower


def _magic_similarity(a: bytes, b: bytes) -> int:
    return sum(1 for x, y in zip(a, b) if x == y)


def _scan_row_sentinel(
    row_pixels: np.ndarray,
    magic: bytes,
    lsb_bits: int,
) -> list[tuple[int, int]]:
    """Find (x_pos, strip_idx) for exact 6-byte corner sentinels in one row."""
    sent_px = _sentinel_px(lsb_bits)
    w = row_pixels.shape[0]
    found: list[tuple[int, int]] = []
    for x in range(0, w - sent_px + 1):
        raw = unpack_bytes_from_lower(row_pixels[x : x + sent_px], 6, lsb_bits)
        if raw[:4] == magic:
            strip_idx = struct.unpack("<H", raw[4:6])[0]
            found.append((x, strip_idx))
    return found


def decode_strips_from_array(
    rgb: np.ndarray,
    lsb_bits: int | None = None,
) -> list[DecodedStrip]:
    """Scan an RGB image or arbitrary crop and decode all intact/clipped strips."""
    if lsb_bits is not None:
        return _decode_with_lsb(rgb, lsb_bits)
    strips = _decode_with_lsb(rgb, 4)
    if strips:
        return strips
    return _decode_with_lsb(rgb, 2)


def _decode_with_lsb(rgb: np.ndarray, lsb_bits: int) -> list[DecodedStrip]:
    h, w, _ = rgb.shape
    hdr_rows = _header_rows(lsb_bits)
    sent_px = _sentinel_px(lsb_bits)
    upper_mask = np.uint8(0xFF ^ ((1 << lsb_bits) - 1))
    results: list[DecodedStrip] = []
    seen_strip_indices: set[int] = set()
    truncated_right_by_x: dict[int, DecodedStrip] = {}

    # 1. Scan top rows for strip headers (fuzzy magic >= 3/4 so RS repairs magic flips)
    if h >= hdr_rows:
        probe_px = 3 if lsb_bits == 4 else 6
        x = 0
        while x <= w - probe_px:
            probe = unpack_bytes_from_lower(rgb[0, x : x + probe_px], 4, lsb_bits)
            sim = _magic_similarity(probe, HEADER_MAGIC)
            if sim < 3:
                x += 1
                continue

            # header starts near right edge and is truncated horizontally
            if x + _HEADER_BOX_W > w:
                if sim == 4:
                    entry = DecodedStrip(
                        strip_idx=-1,
                        status=StripStatus.CLIPPED,
                        x_offset=x,
                        clip_flags=("CLIPPED_RIGHT",),
                        detail="header truncated at right crop boundary",
                    )
                    results.append(entry)
                    truncated_right_by_x[x] = entry
                    x += probe_px
                    continue
                x += 1
                continue

            hdr_patch = rgb[0:hdr_rows, x : x + _HEADER_BOX_W, :]
            hdr_cw = unpack_bytes_from_lower(hdr_patch, _HEADER_CW_LEN, lsb_bits)
            try:
                hdr_raw, hdr_repaired = rs_decode_block(hdr_cw, nsym=_HEADER_NSYM)
            except ValueError as exc:
                if sim == 4:
                    results.append(
                        DecodedStrip(
                            strip_idx=-1,
                            status=StripStatus.CORRUPT_HEADER,
                            x_offset=x,
                            detail=f"RS header decode failed: {exc}",
                        )
                    )
                    x += _HEADER_BOX_W
                    continue
                x += 1
                continue

            fields = struct.unpack(_HEADER_FMT, hdr_raw)
            magic = fields[0]
            expected_hcrc = fields[15]
            actual_hcrc = zlib.crc32(hdr_raw[:-4]) & 0xFFFFFFFF
            if magic != HEADER_MAGIC or actual_hcrc != expected_hcrc:
                if sim == 4:
                    results.append(
                        DecodedStrip(
                            strip_idx=-1,
                            status=StripStatus.CORRUPT_HEADER,
                            x_offset=x,
                            detail="header CRC mismatch",
                        )
                    )
                    x += _HEADER_BOX_W
                    continue
                x += 1
                continue

            (
                _,
                strip_idx,
                _num_strips,
                strip_w,
                strip_h,
                t_start_h,
                t_end_h,
                hdr_lsb,
                _flags,
                epi_rev,
                content_len,
                state_len,
                content_crc,
                state_crc,
                surface_crc,
                _,
            ) = fields

            if hdr_lsb != lsb_bits or strip_w < _HEADER_BOX_W or strip_h < hdr_rows + 2:
                x += 1
                continue

            seen_strip_indices.add(strip_idx)

            # check right and bottom boundary clipping
            clip_flags: list[str] = []
            if x + strip_w > w:
                clip_flags.append("CLIPPED_RIGHT")
            if strip_h > h:
                clip_flags.append("CLIPPED_BOTTOM")
            if clip_flags:
                results.append(
                    DecodedStrip(
                        strip_idx=strip_idx,
                        status=StripStatus.CLIPPED,
                        x_offset=x,
                        strip_w=strip_w,
                        strip_h=strip_h,
                        t_start_h=t_start_h,
                        t_end_h=t_end_h,
                        epi_rev=epi_rev,
                        clip_flags=tuple(clip_flags),
                        detail="strip extends past crop boundary",
                    )
                )
                x += min(strip_w, w - x)
                continue

            # decode body payload regions
            body_patch = rgb[hdr_rows : strip_h - 1, x : x + strip_w, :]
            content_rs_len = rs_encoded_length(content_len, nsym=_PAYLOAD_NSYM)
            state_rs_len = rs_encoded_length(state_len, nsym=_PAYLOAD_NSYM)
            total_rs_len = content_rs_len + state_rs_len
            body_cap = strip_body_capacity_bytes(strip_w, strip_h, lsb_bits)
            if total_rs_len > body_cap:
                results.append(
                    DecodedStrip(
                        strip_idx=strip_idx,
                        status=StripStatus.CORRUPT_PAYLOAD,
                        x_offset=x,
                        strip_w=strip_w,
                        strip_h=strip_h,
                        detail="declared payload length exceeds strip capacity",
                    )
                )
                x += strip_w
                continue

            body_raw = unpack_bytes_from_lower(body_patch, total_rs_len, lsb_bits)
            content_rs = body_raw[:content_rs_len]
            state_rs = body_raw[content_rs_len:total_rs_len]

            try:
                content_zlib, rep_c = rs_decode_stream(content_rs, content_len, nsym=_PAYLOAD_NSYM)
                state_zlib, rep_s = rs_decode_stream(state_rs, state_len, nsym=_PAYLOAD_NSYM)
            except ValueError as exc:
                results.append(
                    DecodedStrip(
                        strip_idx=strip_idx,
                        status=StripStatus.CORRUPT_PAYLOAD,
                        x_offset=x,
                        strip_w=strip_w,
                        strip_h=strip_h,
                        t_start_h=t_start_h,
                        t_end_h=t_end_h,
                        epi_rev=epi_rev,
                        detail=f"RS payload decode failed: {exc}",
                    )
                )
                x += strip_w
                continue

            if (zlib.crc32(content_zlib) & 0xFFFFFFFF) != content_crc or (
                zlib.crc32(state_zlib) & 0xFFFFFFFF
            ) != state_crc:
                results.append(
                    DecodedStrip(
                        strip_idx=strip_idx,
                        status=StripStatus.CORRUPT_PAYLOAD,
                        x_offset=x,
                        strip_w=strip_w,
                        strip_h=strip_h,
                        t_start_h=t_start_h,
                        t_end_h=t_end_h,
                        epi_rev=epi_rev,
                        detail="payload CRC32 mismatch",
                    )
                )
                x += strip_w
                continue

            # verify upper-bit-plane visual surface digest
            surface_upper = np.bitwise_and(rgb[0:strip_h, x : x + strip_w, :], upper_mask)
            actual_surface_crc = compute_surface_crc32(surface_upper)

            try:
                birth_obj = json.loads(zlib.decompress(content_zlib).decode("utf-8"))
                state_list = json.loads(zlib.decompress(state_zlib).decode("utf-8"))
            except Exception as exc:
                results.append(
                    DecodedStrip(
                        strip_idx=strip_idx,
                        status=StripStatus.CORRUPT_PAYLOAD,
                        x_offset=x,
                        strip_w=strip_w,
                        strip_h=strip_h,
                        detail=f"zlib/JSON unpack failed: {exc}",
                    )
                )
                x += strip_w
                continue

            state_lookup: dict[str, tuple[EpigeneticState, int]] = {
                str(item[0]): (EpigeneticState.from_code(int(item[1])), int(item[2]))
                for item in state_list
            }
            events = [
                MemoryEvent.from_birth_and_state(
                    birth,
                    *state_lookup.get(str(birth[0]), (EpigeneticState.LIVE, 0)),
                )
                for birth in birth_obj.get("e", [])
            ]
            edges = [TrajectoryEdge.from_compact(ed) for ed in birth_obj.get("g", [])]
            total_repaired = hdr_repaired + rep_c + rep_s

            if actual_surface_crc != surface_crc:
                status = StripStatus.TAMPER_SURFACE
                detail = (
                    f"surface_crc32 mismatch: expected {surface_crc:08x}, "
                    f"actual {actual_surface_crc:08x}"
                )
            elif total_repaired > 0:
                status = StripStatus.OK_REPAIRED
                detail = f"repaired {total_repaired} corrupted byte(s) via RS-ECC"
            else:
                status = StripStatus.OK
                detail = ""

            results.append(
                DecodedStrip(
                    strip_idx=strip_idx,
                    status=status,
                    x_offset=x,
                    strip_w=strip_w,
                    strip_h=strip_h,
                    t_start_h=t_start_h,
                    t_end_h=t_end_h,
                    epi_rev=epi_rev,
                    content_len=content_len,
                    content_crc32=content_crc,
                    state_crc32=state_crc,
                    surface_crc32=surface_crc,
                    actual_surface_crc32=actual_surface_crc,
                    repaired_bytes=total_repaired,
                    events=events,
                    edges=edges,
                    raw_content_rs=content_rs,
                    detail=detail,
                )
            )
            x += strip_w

    # 2. Detect CLIPPED_LEFT via top-right corner sentinels whose headers were cropped out
    if h >= 1 and w >= sent_px:
        for sx, sidx in _scan_row_sentinel(rgb[0], TOP_END_MAGIC, lsb_bits):
            if sidx not in seen_strip_indices:
                seen_strip_indices.add(sidx)
                results.append(
                    DecodedStrip(
                        strip_idx=sidx,
                        status=StripStatus.CLIPPED,
                        x_offset=0,
                        clip_flags=("CLIPPED_LEFT",),
                        detail=f"top-right sentinel at x={sx} without left header",
                    )
                )

    # 3. Detect CLIPPED_TOP via bottom-left corner sentinels when top rows were cropped out
    if h >= 2 and w >= sent_px:
        for sx, sidx in _scan_row_sentinel(rgb[h - 1], BOT_START_MAGIC, lsb_bits):
            if sx in truncated_right_by_x:
                truncated_right_by_x[sx].strip_idx = sidx
                seen_strip_indices.add(sidx)
                continue
            if sidx not in seen_strip_indices:
                seen_strip_indices.add(sidx)
                results.append(
                    DecodedStrip(
                        strip_idx=sidx,
                        status=StripStatus.CLIPPED,
                        x_offset=sx,
                        clip_flags=("CLIPPED_TOP",),
                        detail=f"bottom sentinel at x={sx} without top header",
                    )
                )

    results.sort(key=lambda s: (s.x_offset, s.strip_idx))
    return results
