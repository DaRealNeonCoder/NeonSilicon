"""Bit-accurate golden model of neon_mxdot (docs/SPEC.md sections 2, 3 and 6).

Every value in the datapath is an integer times a power of two, so the model computes
each exact result with Python integers and rounds it once (`round_rne`). No floats are
used in the arithmetic, so the model does not depend on the host's float behaviour.

The RTL is compared to this model with exact equality. This model is compared to the
engine's float64 reference (`gemv_q_ref` in shaders/ML/tests/llm_formats.py) with the
rounding bound of SPEC section 2.4 (tests/test_model.py).
"""
from __future__ import annotations

import struct
import zlib

MAG2 = (0, 1, 2, 3, 4, 6, 8, 12)  # doubled e2m1 magnitudes, index = code bits 2:0
QNAN = 0x7FC00000                 # what a row in the overflow state reads as

OP_NOP = 0x00
OP_CLEAR = 0x01
OP_BLOCK = 0x02
OP_READ = 0x03
OP_STATUS = 0x04
OP_ID = 0x05
OP_BIST = 0x10                    # M5 built-in self-test
ID_BYTES = b"MXD1"
KNOWN_OPS = (OP_NOP, OP_CLEAR, OP_BLOCK, OP_READ, OP_STATUS, OP_ID, OP_BIST)

BIST_LFSR_SEED = 0xACE1
BIST_BLOCKS = 4
BIST_EXPECTED_CRC = {
    1: 0x73006D22,
    2: 0xA2D085CC,
    3: 0x2945BEA1,
    4: 0xC9DA5A58,
    5: 0xB139A846,
    6: 0x037C138D,
    7: 0x160B8874,
}


def bist_lfsr_step8(state: int) -> int:
    """Advance the 16-bit maximal-length Galois LFSR (poly 0xB400) by 8 bits."""
    for _ in range(8):
        bit = state & 1
        state >>= 1
        if bit:
            state ^= 0xB400
    return state


def bist_stream(rows: int, n_blocks: int = BIST_BLOCKS) -> bytes:
    """Deterministic self-test byte stream driven by mxdot_bist (CLEAR + n_blocks BLOCK + READ)."""
    st = BIST_LFSR_SEED
    out = bytearray([OP_CLEAR])
    for _ in range(n_blocks):
        out.append(OP_BLOCK)
        for i in range(4):
            st = bist_lfsr_step8(st)
            b = st & 0xFF
            if i == 3:
                b = (b & 0x80) | 0x30 | (b & 0x0F)
            out.append(b)
        for _ in range(32):
            st = bist_lfsr_step8(st)
            out.append(st & 0xFF)
        for _ in range(rows):
            st = bist_lfsr_step8(st)
            out.append(0x80 | (st & 0x1F))
            for _ in range(16):
                st = bist_lfsr_step8(st)
                out.append(st & 0xFF)
    out.append(OP_READ)
    return bytes(out)


def block_frame_len(rows: int) -> int:
    """Bytes in a BLOCK frame including the opcode: 1 + 4 (dx) + 32 (xq) + rows * (1 + 16)."""
    return 37 + 17 * rows


# ----------------------------------------------------------------------------- integer datapath

def e2m1_value(code: int) -> int:
    """Doubled e2m1 value of a 4-bit code: sign bit 3, magnitude MAG2[bits 2:0]."""
    m = MAG2[code & 7]
    return -m if code & 8 else m


def s8(b: int) -> int:
    """uint8 -> int8."""
    return b - 256 if b >= 128 else b


def block_dot(codes: bytes, xq: list[int]) -> int:
    """sum_k v(code_k) * xq[k] for one block. codes: 16 bytes split-nibble order, xq: 32 int8."""
    assert len(codes) == 16 and len(xq) == 32
    s = 0
    for j in range(16):
        b = codes[j]
        s += e2m1_value(b & 0xF) * xq[j] + e2m1_value(b >> 4) * xq[j + 16]
    return s


# ----------------------------------------------------------------------------- fp32 helpers

def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def bits_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", b & 0xFFFFFFFF))[0]


def unpack_normal(bits: int) -> tuple[int, int, int]:
    """Normal fp32 -> (sign, significand with hidden bit, exponent of its LSB): value = (-1)^s * m * 2^e."""
    s = bits >> 31
    be = (bits >> 23) & 0xFF
    assert 1 <= be <= 254, hex(bits)
    return s, (bits & 0x7FFFFF) | 0x800000, be - 150


def round_rne(neg: bool, mag: int, exp2: int) -> int | None:
    """fp32 bits of (-1)^neg * mag * 2^exp2 (mag > 0), rounded as SPEC section 2.3 says.

    Round to 24 significant bits, nearest, ties to even, with an unbounded exponent; then a
    biased exponent >= 255 is overflow (returns None) and <= 0 flushes to +0.
    """
    assert mag > 0
    shift = mag.bit_length() - 24
    if shift > 0:
        q = mag >> shift
        rem = mag & ((1 << shift) - 1)
        half = 1 << (shift - 1)
        if rem > half or (rem == half and (q & 1)):
            q += 1
            if q == 1 << 24:
                q >>= 1
                shift += 1
    else:
        q = mag << -shift
    biased = exp2 + shift + 150  # value = q * 2^(exp2 + shift), q in [2^23, 2^24)
    if biased >= 255:
        return None
    if biased <= 0:
        return 0
    return (int(neg) << 31) | (biased << 23) | (q & 0x7FFFFF)


def fma_step(acc: int, ovf: bool, dx: int, e: int, dot: int) -> tuple[int, bool]:
    """One block of one row: acc = round(acc + 2^(e-128) * dx * dot). Returns (acc bits, overflow flag).

    acc is +0 or a normal fp32 (the accumulator invariant); dx is any fp32 bit pattern;
    e is the e8m0 byte; dot is the exact block dot (|dot| <= 49152).
    """
    if ovf:
        return acc, True
    if dot == 0:
        return acc, False
    ex = (dx >> 23) & 0xFF
    if ex == 0:
        return acc, False          # dx zero or subnormal: flushed
    if ex == 255:
        return acc, True           # dx Inf / NaN
    es = ex + e - 128              # biased exponent of the scale 2^(e-128) * dx
    if es <= 0:
        return acc, False          # scale below the normal range: flushed
    if es >= 255:
        return acc, True           # scale above the fp32 range
    mx = (dx & 0x7FFFFF) | 0x800000
    t_neg = (dx >> 31) ^ (1 if dot < 0 else 0)
    t_mag = abs(dot) * mx
    t_exp = es - 150
    if acc == 0:
        s_val, s_exp = (-t_mag if t_neg else t_mag), t_exp
    else:
        a_s, a_m, a_e = unpack_normal(acc)
        e0 = min(a_e, t_exp)
        a_val = (-a_m if a_s else a_m) << (a_e - e0)
        t_val = (-t_mag if t_neg else t_mag) << (t_exp - e0)
        s_val, s_exp = a_val + t_val, e0
    if s_val == 0:
        return 0, False
    r = round_rne(s_val < 0, abs(s_val), s_exp)
    if r is None:
        return acc, True
    return r, False


def fma_classify(acc: int, dx: int, e: int, dot: int) -> dict:
    """Which FMA path a job takes, for functional coverage (SPEC section 7). Mirrors fma_step."""
    if dot == 0:
        return {"path": "dot_zero"}
    ex = (dx >> 23) & 0xFF
    if ex == 0:
        return {"path": "dx_flush"}
    if ex == 255:
        return {"path": "dx_special"}
    es = ex + e - 128
    if es <= 0:
        return {"path": "scale_flush"}
    if es >= 255:
        return {"path": "scale_ovf"}
    mx = (dx & 0x7FFFFF) | 0x800000
    t_neg = (dx >> 31) ^ (1 if dot < 0 else 0)
    t_mag = abs(dot) * mx
    t_exp = es - 150
    t_top = t_exp + t_mag.bit_length() - 1
    if acc == 0:
        op, gap, s_val, s_exp = "acc_zero", None, (-t_mag if t_neg else t_mag), t_exp
    else:
        a_s, a_m, a_e = unpack_normal(acc)
        gap = abs((a_e + 23) - t_top)
        op = "sub" if a_s != t_neg else "add"
        e0 = min(a_e, t_exp)
        s_val = ((-a_m if a_s else a_m) << (a_e - e0)) + ((-t_mag if t_neg else t_mag) << (t_exp - e0))
        s_exp = e0
    if s_val == 0:
        return {"path": "cancel_zero", "gap": gap}
    mag = abs(s_val)
    shift = mag.bit_length() - 24
    if shift <= 0:
        rnd = "exact"
    else:
        q = mag >> shift
        rem = mag & ((1 << shift) - 1)
        half = 1 << (shift - 1)
        if rem == 0:
            rnd = "exact"
        elif rem < half:
            rnd = "down"
        elif rem > half:
            rnd = "up"
        else:
            rnd = "tie_odd" if q & 1 else "tie_even"
    r = round_rne(s_val < 0, mag, s_exp)
    if r is None:
        res = "ovf"
    elif r == 0:
        res = "flush"
    else:
        res = "normal"
    if gap is None:
        gbin = "none"
    elif gap <= 1:
        gbin = str(gap)
    elif gap <= 23:
        gbin = "2-23"
    elif gap <= 41:
        gbin = "24-41"
    else:
        gbin = "42+"
    lost = 0
    if op == "sub":
        top = max(unpack_normal(acc)[2] + 23, t_top)
        lost = top - (s_exp + mag.bit_length() - 1)
    return {"path": op, "gap": gbin, "round": rnd, "result": res, "lost": lost}


# ----------------------------------------------------------------------------- protocol

class Chip:
    """The whole chip at the byte level: feed command bytes, get response bytes (SPEC section 3.1)."""

    def __init__(self, rows: int = 4):
        assert 1 <= rows <= 7, "STATUS packs the row flags below the error bit"
        self.rows = rows
        self.reset()

    def reset(self) -> None:
        self.acc = [0] * self.rows
        self.ovf = [False] * self.rows
        self.err = False
        self.bist_pass = False
        self._pending = bytearray()

    def y_bits(self) -> list[int]:
        return [QNAN if o else a for a, o in zip(self.acc, self.ovf)]

    def run_bist(self) -> bool:
        """Execute the BIST stream on this chip's state and verify the IEEE 802.3 CRC-32."""
        saved = self._pending
        self._pending = bytearray()
        resp = self.feed(bist_stream(self.rows))
        self._pending = saved
        crc = zlib.crc32(resp) & 0xFFFFFFFF
        self.bist_pass = (crc == BIST_EXPECTED_CRC[self.rows])
        return self.bist_pass

    def feed(self, data: bytes) -> bytes:
        """Consume bytes; frames may span calls. Returns the bytes the chip sends in response."""
        self._pending += data
        out = bytearray()
        while self._pending:
            op = self._pending[0]
            if op == OP_BLOCK:
                n = block_frame_len(self.rows)
                if len(self._pending) < n:
                    break
                self._block(bytes(self._pending[1:n]))
                del self._pending[:n]
                continue
            del self._pending[:1]
            if op == OP_NOP:
                pass
            elif op == OP_CLEAR:
                self.acc = [0] * self.rows
                self.ovf = [False] * self.rows
            elif op == OP_READ:
                for b in self.y_bits():
                    out += struct.pack("<I", b)
            elif op == OP_STATUS:
                flags = sum(1 << r for r in range(self.rows) if self.ovf[r])
                out.append((0x80 if self.err else 0) | flags)
                self.err = False
            elif op == OP_ID:
                out += ID_BYTES + bytes([self.rows])
            elif op == OP_BIST:
                out.append(0x01 if self.run_bist() else 0x00)
            else:
                self.err = True
        return bytes(out)

    def _block(self, p: bytes) -> None:
        dx = struct.unpack("<I", p[0:4])[0]
        xq = [s8(b) for b in p[4:36]]
        for r in range(self.rows):
            o = 36 + 17 * r
            e = p[o]
            dot = block_dot(p[o + 1:o + 17], xq)
            self.acc[r], self.ovf[r] = fma_step(self.acc[r], self.ovf[r], dx, e, dot)


# ----------------------------------------------------------------------------- frame builders

def frame_block(dx_bits: int, xq: list[int], rows: list[tuple[int, bytes]]) -> bytes:
    """BLOCK frame. rows: (E, 16 code bytes) per row, in row order."""
    f = bytearray([OP_BLOCK]) + struct.pack("<I", dx_bits) + bytes(v & 0xFF for v in xq)
    for e, codes in rows:
        assert len(codes) == 16
        f.append(e)
        f += codes
    return bytes(f)


def gemv_stream(codes, meta, xq, dx_bits, rows: int) -> tuple[bytes, int]:
    """Byte stream computing y = W x for a whole matrix, R rows at a time.

    codes: uint8 [N][K/2] (split-nibble, row layout), meta: uint8 [N][K/32],
    xq: int8 [K], dx_bits: uint32 [K/32]. Rows past N are padded with zero codes.
    Returns (stream, number of row groups); each group answers with 4 * rows bytes.
    """
    n = len(codes)
    nb = len(dx_bits)
    groups = (n + rows - 1) // rows
    out = bytearray()
    for g in range(groups):
        out.append(OP_CLEAR)
        for b in range(nb):
            rr = []
            for r in range(rows):
                i = g * rows + r
                if i < n:
                    rr.append((int(meta[i][b]), bytes(int(v) for v in codes[i][b * 16:(b + 1) * 16])))
                else:
                    rr.append((0, bytes(16)))
            out += frame_block(int(dx_bits[b]), [int(v) for v in xq[b * 32:(b + 1) * 32]], rr)
        out.append(OP_READ)
    return bytes(out), groups


def decode_reads(resp: bytes, n: int) -> list[int]:
    """fp32 bit patterns of the first n outputs of a gemv_stream response."""
    vals = list(struct.unpack(f"<{len(resp) // 4}I", resp))
    return vals[:n]
