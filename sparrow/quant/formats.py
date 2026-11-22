"""Bit layouts and encode/decode for the formats Chapter 29 compares.

These helpers are pedagogical: they unpack a bit pattern into sign, exponent and
mantissa, and they pack a Python float into a short format. They are not a
replacement for a hardware kernel or for a library such as `ml_dtypes`.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import struct
from typing import Iterable


@dataclass(frozen=True)
class Format:
    name: str
    sign_bits: int
    exp_bits: int
    man_bits: int
    # Exponent bias, or None for an all-integer format.
    bias: int | None
    # Whether all-ones exponent is reserved for inf/NaN (IEEE-like).
    ieee_specials: bool = True

    @property
    def bits(self) -> int:
        return self.sign_bits + self.exp_bits + self.man_bits

    @property
    def bytes(self) -> int:
        return (self.bits + 7) // 8


# Bias is 2^(e-1) - 1 for the usual IEEE layouts.
FORMATS = {
    "fp32": Format("fp32", 1, 8, 23, 127, True),
    "fp16": Format("fp16", 1, 5, 10, 15, True),
    "bf16": Format("bf16", 1, 8, 7, 127, True),
    "e5m2": Format("e5m2", 1, 5, 2, 15, True),          # IEEE-like FP8
    "e4m3": Format("e4m3", 1, 4, 3, 7, False),           # OCP E4M3: no inf, extra NaN
    "e2m1": Format("e2m1", 1, 2, 1, 1, False),           # a common 4-bit float sketch
    "int8": Format("int8", 1, 0, 7, None, False),        # two's complement; man_bits holds the magnitude
}


def bits_of(value: int, width: int) -> str:
    return format(value & ((1 << width) - 1), f"0{width}b")


def unpack_ieee(pattern: int, fmt: Format) -> tuple[int, int, int]:
    man_mask = (1 << fmt.man_bits) - 1
    exp_mask = (1 << fmt.exp_bits) - 1
    man = pattern & man_mask
    exp = (pattern >> fmt.man_bits) & exp_mask
    sign = (pattern >> (fmt.man_bits + fmt.exp_bits)) & ((1 << fmt.sign_bits) - 1)
    return sign, exp, man


def decode(pattern: int, name: str) -> float:
    fmt = FORMATS[name]
    if fmt.bias is None:
        # two's complement integer, returned as a float so callers can share a type
        width = fmt.bits
        mask = (1 << width) - 1
        v = pattern & mask
        if v & (1 << (width - 1)):
            v -= 1 << width
        return float(v)
    sign, exp, man = unpack_ieee(pattern, fmt)
    sign_s = -1.0 if sign else 1.0
    exp_all = (1 << fmt.exp_bits) - 1
    if fmt.ieee_specials and exp == exp_all:
        return math.copysign(math.nan, sign_s) if man else math.copysign(math.inf, sign_s)
    # E4M3: all-ones exponent with mantissa 0b111 is NaN; otherwise it is a normal.
    if name == "e4m3" and exp == exp_all and man == (1 << fmt.man_bits) - 1:
        return math.copysign(math.nan, sign_s)
    if exp == 0:
        # subnormal (or zero)
        if man == 0:
            return math.copysign(0.0, sign_s)
        return sign_s * (man / (1 << fmt.man_bits)) * 2 ** (1 - fmt.bias)
    frac = 1.0 + man / (1 << fmt.man_bits)
    return sign_s * frac * 2 ** (exp - fmt.bias)


def encode(value: float, name: str) -> int:
    """Round `value` to the named format and return the bit pattern as an int."""
    fmt = FORMATS[name]
    if fmt.bias is None:
        width = fmt.bits
        lo, hi = -(1 << (width - 1)), (1 << (width - 1)) - 1
        if not math.isfinite(value):
            return 0
        v = int(round(value))
        v = max(lo, min(hi, v))
        return v & ((1 << width) - 1)
    if math.isnan(value):
        # a quiet NaN payload of 1 in the top mantissa bit, if there is one
        exp_all = (1 << fmt.exp_bits) - 1
        man = 1 << (fmt.man_bits - 1) if fmt.man_bits else 0
        if name == "e4m3":
            man = (1 << fmt.man_bits) - 1
        return (exp_all << fmt.man_bits) | man
    sign = 1 if math.copysign(1.0, value) < 0 else 0
    if math.isinf(value) or (fmt.ieee_specials and abs(value) > _max_finite(fmt)):
        if fmt.ieee_specials:
            return (sign << (fmt.exp_bits + fmt.man_bits)) | (((1 << fmt.exp_bits) - 1) << fmt.man_bits)
        value = math.copysign(_max_finite(fmt), value)
    mag = abs(value)
    if mag == 0.0:
        return sign << (fmt.exp_bits + fmt.man_bits)
    # normal exponent
    exp_unbiased = int(math.floor(math.log2(mag)))
    exp = exp_unbiased + fmt.bias
    if exp <= 0:
        # subnormal
        man = int(round(mag / 2 ** (1 - fmt.bias) * (1 << fmt.man_bits)))
        if man >= (1 << fmt.man_bits):
            # rounded up to the smallest normal
            return (sign << (fmt.exp_bits + fmt.man_bits)) | (1 << fmt.man_bits)
        return (sign << (fmt.exp_bits + fmt.man_bits)) | man
    exp_all = (1 << fmt.exp_bits) - 1
    max_exp = exp_all if not fmt.ieee_specials else exp_all - 1
    if exp > max_exp:
        if fmt.ieee_specials:
            return (sign << (fmt.exp_bits + fmt.man_bits)) | (exp_all << fmt.man_bits)
        exp = max_exp
    frac = mag / 2 ** (exp - fmt.bias) - 1.0
    man = int(round(frac * (1 << fmt.man_bits)))
    if man == (1 << fmt.man_bits):
        exp += 1
        man = 0
        if exp > max_exp:
            if fmt.ieee_specials:
                return (sign << (fmt.exp_bits + fmt.man_bits)) | (exp_all << fmt.man_bits)
            exp = max_exp
            man = (1 << fmt.man_bits) - 1
    return (sign << (fmt.exp_bits + fmt.man_bits)) | (exp << fmt.man_bits) | man


def _max_finite(fmt: Format) -> float:
    exp_all = (1 << fmt.exp_bits) - 1
    max_exp = exp_all if not fmt.ieee_specials else exp_all - 1
    # E4M3's largest finite uses exponent 0b1111 and mantissa 0b110.
    if fmt.name == "e4m3":
        return 1.75 * 2 ** (15 - fmt.bias)   # exponent 15, mantissa 0b110 -> 448
    man = (1 << fmt.man_bits) - 1
    return (1.0 + man / (1 << fmt.man_bits)) * 2 ** (max_exp - fmt.bias)


def representable(name: str) -> list[float]:
    """Every finite value the format can represent, including both zeros."""
    fmt = FORMATS[name]
    width = fmt.bits
    out = []
    for pattern in range(1 << width):
        v = decode(pattern, name)
        if math.isfinite(v):
            out.append(v)
    return out


def pack_fp32(value: float) -> int:
    return struct.unpack(">I", struct.pack(">f", value))[0]


def unpack_fp32(pattern: int) -> float:
    return struct.unpack(">f", struct.pack(">I", pattern & 0xFFFFFFFF))[0]
