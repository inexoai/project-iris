"""Pure-Python GF(256) Reed-Solomon ECC for strip header and payload resilience."""

from __future__ import annotations

_PRIM = 0x11D
_GF_EXP = [0] * 512
_GF_LOG = [0] * 256


def _init_tables() -> None:
    x = 1
    for i in range(255):
        _GF_EXP[i] = x
        _GF_LOG[x] = i
        x <<= 1
        if x & 0x100:
            x ^= _PRIM
    for i in range(255, 512):
        _GF_EXP[i] = _GF_EXP[i - 255]


_init_tables()

_MUL_TABLE: list[bytes] = [
    bytes(0 if (a == 0 or b == 0) else _GF_EXP[_GF_LOG[a] + _GF_LOG[b]] for b in range(256))
    for a in range(256)
]


def _gf_mul(x: int, y: int) -> int:
    return _MUL_TABLE[x][y]


def _gf_div(x: int, y: int) -> int:
    if y == 0:
        raise ZeroDivisionError("GF(256) division by zero")
    if x == 0:
        return 0
    return _GF_EXP[(_GF_LOG[x] - _GF_LOG[y]) % 255]


def _gf_pow(x: int, power: int) -> int:
    return _GF_EXP[(_GF_LOG[x] * power) % 255]


def _gf_poly_mul(p: list[int], q: list[int]) -> list[int]:
    out = [0] * (len(p) + len(q) - 1)
    for j, qj in enumerate(q):
        if qj == 0:
            continue
        mul_row = _MUL_TABLE[qj]
        for i, pi in enumerate(p):
            out[i + j] ^= mul_row[pi]
    return out


def _gf_poly_eval(poly: list[int], x: int) -> int:
    y = poly[0]
    mul_row = _MUL_TABLE[x]
    for coeff in poly[1:]:
        y = mul_row[y] ^ coeff
    return y


_GEN_CACHE: dict[int, list[int]] = {}


def _generator_poly(nsym: int) -> list[int]:
    gen = _GEN_CACHE.get(nsym)
    if gen is None:
        g = [1]
        for i in range(nsym):
            g = _gf_poly_mul(g, [1, _gf_pow(2, i)])
        _GEN_CACHE[nsym] = g
        gen = g
    return gen


def rs_encode_block(data: bytes, nsym: int = 16) -> bytes:
    """Encode a single block of length <= 255 - nsym with nsym RS parity bytes."""
    if len(data) + nsym > 255:
        raise ValueError("block exceeds GF(256) RS codeword length 255")
    gen = _generator_poly(nsym)
    buf = bytearray(data) + bytearray(nsym)
    data_len = len(data)
    for i in range(data_len):
        coef = buf[i]
        if coef != 0:
            mul_row = _MUL_TABLE[coef]
            for j in range(1, nsym + 1):
                buf[i + j] ^= mul_row[gen[j]]
    return bytes(data) + bytes(buf[data_len:])


def _calc_syndromes(msg: bytearray, nsym: int) -> list[int]:
    return [0] + [_gf_poly_eval(list(msg), _gf_pow(2, i)) for i in range(nsym)]


def _find_error_locator(synd: list[int], nsym: int) -> list[int]:
    err_loc = [1]
    old_loc = [1]
    for i in range(nsym):
        delta = synd[i + 1]
        for j in range(1, len(err_loc)):
            delta ^= _gf_mul(err_loc[-(j + 1)], synd[i + 1 - j])
        old_loc.append(0)
        if delta != 0:
            if len(old_loc) > len(err_loc):
                new_loc = [_gf_mul(c, delta) for c in old_loc]
                inv = _gf_div(1, delta)
                old_loc = [_gf_mul(c, inv) for c in err_loc]
                err_loc = new_loc
            scale = delta
            pad = len(err_loc) - len(old_loc)
            if pad < 0:
                err_loc = [0] * (-pad) + err_loc
                pad = 0
            for k, c in enumerate(old_loc):
                err_loc[pad + k] ^= _gf_mul(c, scale)
    while len(err_loc) > 1 and err_loc[0] == 0:
        err_loc.pop(0)
    if len(err_loc) - 1 > nsym // 2:
        raise ValueError("too many errors to correct")
    return err_loc


def _find_errors(err_loc: list[int], n: int) -> list[int]:
    errs = len(err_loc) - 1
    rev_loc = list(reversed(err_loc))
    err_pos: list[int] = []
    for i in range(n):
        if _gf_poly_eval(rev_loc, _gf_pow(2, i)) == 0:
            err_pos.append(n - 1 - i)
    if len(err_pos) != errs:
        raise ValueError("could not locate all RS errors")
    return err_pos


def _correct_errata(msg: bytearray, synd: list[int], err_pos: list[int]) -> bytearray:
    n = len(msg)
    coef_pos = [n - 1 - p for p in err_pos]
    err_loc = [1]
    for cp in coef_pos:
        err_loc = _gf_poly_mul(err_loc, [_gf_pow(2, cp), 1])
    # error evaluator omega(x) = synd(x) * err_loc(x) mod x^(len(err_pos)+1)
    synd_rev = list(reversed(synd[1:]))
    prod = _gf_poly_mul(synd_rev, err_loc)
    err_eval = prod[len(prod) - (len(err_loc) - 1) :]
    x_vals = [_gf_pow(2, cp) for cp in coef_pos]
    out = bytearray(msg)
    for i, pos in enumerate(err_pos):
        xi = x_vals[i]
        xi_inv = _gf_div(1, xi)
        denom = 1
        for j, xj in enumerate(x_vals):
            if j != i:
                denom = _gf_mul(denom, 1 ^ _gf_mul(xi_inv, xj))
        if denom == 0:
            raise ValueError("degenerate RS error denominator")
        y = _gf_poly_eval(err_eval, xi_inv)
        out[pos] ^= _gf_div(y, denom)
    return out


def rs_decode_block(codeword: bytes, nsym: int = 16) -> tuple[bytes, int]:
    """Decode one RS codeword, returning (data_bytes, num_repaired_bytes)."""
    if len(codeword) <= nsym or len(codeword) > 255:
        raise ValueError("invalid RS codeword length")
    msg = bytearray(codeword)
    synd = _calc_syndromes(msg, nsym)
    if max(synd) == 0:
        return bytes(msg[:-nsym]), 0
    err_loc = _find_error_locator(synd, nsym)
    err_pos = _find_errors(err_loc, len(msg))
    repaired = _correct_errata(msg, synd, err_pos)
    if max(_calc_syndromes(repaired, nsym)) != 0:
        raise ValueError("RS post-repair syndrome check failed")
    return bytes(repaired[:-nsym]), len(err_pos)


def rs_encode_stream(data: bytes, nsym: int = 16) -> bytes:
    """Chunk an arbitrary byte stream into GF(256) RS codewords."""
    if not data:
        return b""
    max_data = 255 - nsym
    parts: list[bytes] = []
    for off in range(0, len(data), max_data):
        parts.append(rs_encode_block(data[off : off + max_data], nsym=nsym))
    return b"".join(parts)


def rs_encoded_length(data_len: int, nsym: int = 16) -> int:
    """Return exact encoded byte length of rs_encode_stream for data_len."""
    if data_len == 0:
        return 0
    max_data = 255 - nsym
    full_blocks, rem = divmod(data_len, max_data)
    return full_blocks * 255 + (rem + nsym if rem else 0)


def rs_decode_stream(encoded: bytes, orig_len: int, nsym: int = 16) -> tuple[bytes, int]:
    """Decode a chunked RS stream back to orig_len bytes."""
    if orig_len == 0:
        return b"", 0
    expected = rs_encoded_length(orig_len, nsym=nsym)
    if len(encoded) < expected:
        raise ValueError(f"truncated RS stream: got {len(encoded)}, need {expected}")
    max_data = 255 - nsym
    out = bytearray()
    total_repaired = 0
    pos = 0
    remaining = orig_len
    while remaining > 0:
        chunk_data = min(remaining, max_data)
        cw_len = chunk_data + nsym
        decoded, repaired = rs_decode_block(encoded[pos : pos + cw_len], nsym=nsym)
        out.extend(decoded)
        total_repaired += repaired
        pos += cw_len
        remaining -= chunk_data
    return bytes(out), total_repaired
