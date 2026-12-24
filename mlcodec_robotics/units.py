"""Finds the constant in readings that were float32 numbers, changed to another unit and stored as float64.

A motor reports 32-bit revolutions a minute; the software multiplies by 2 pi / 60 in double precision and stores radians a second. The
product fills all 64 bits, and half of them look like noise. With the constant known, the 32-bit number and one multiplication give
every bit back.

The constant is not looked up in a list. A float32 number is an integer below 2^24 times a power of two, so the ratio of two readings
is a ratio of two such integers, and a double is exact enough for a continued fraction to find them.

Copyright (c) 2026 Sofia Budman.
"""

import math
from fractions import Fraction

import numpy as np

LIMIT = 1 << 24
PARTNERS = 24


def _odd(n):
    return n // (n & -n)


def _integer(a, b):
    """the odd part of the integer behind a, up to a factor that a and b have in common; None when no pair of integers fits"""
    r = Fraction(a) / Fraction(b)
    q = r.limit_denominator(2 * LIMIT)  # one bit more: the product may have crossed a power of two
    if abs(q - r) * (1 << 51) > r:
        return None
    return _odd(q.numerator) if max(_odd(q.numerator), _odd(q.denominator)) < LIMIT else None


def _mantissa(x):
    return np.frexp(x)[0] * 2


def find(x):
    """c such that every value of the float64 array x is a float32 number times c, or None"""
    if not np.isfinite(x).all():
        return None
    y = np.unique(_mantissa(np.abs(x[x != 0])))  # powers of two change nothing: 1 <= y < 2
    if len(y) < 64:
        return None
    s = y[np.linspace(0, len(y) - 1, PARTNERS).astype(int)].tolist()
    n = 1
    for b in s[1:]:
        k = _integer(s[0], b)
        if k is None:
            return None
        n = math.lcm(n, k)
        if n >= LIMIT:
            return None
    for k in (1, 3, 5, 7, 9, 11, 13, 15):  # a factor that all the integers share is not seen in the ratios
        c = float(_mantissa(s[0] / n / k))
        for _ in range(3):  # every value narrows c down
            f = (y / c).astype(np.float32).astype(np.float64)
            c = float((np.max((y - np.spacing(y) / 2) / f) + np.min((y + np.spacing(y) / 2) / f)) / 2)
        for d in (c, math.nextafter(c, 0), math.nextafter(c, 9)):
            if np.array_equal((y / d).astype(np.float32).astype(np.float64) * d, y):
                return d
    return None
