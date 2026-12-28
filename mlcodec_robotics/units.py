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
    with np.errstate(invalid="ignore"):  # a signalling missing value
        return np.frexp(x)[0] * 2


def _values(x):
    """what tells something about the constant. Powers of two change nothing: 1 <= y < 2. A missing value fits every constant."""
    return np.unique(_mantissa(np.abs(x[np.isfinite(x) & (x != 0)])))


def find(x):
    """c such that every value of the float64 array x is a float32 number times c, or None"""
    y = _values(x)
    if len(y) < 64:
        return None
    s = y[np.linspace(0, len(y) - 1, PARTNERS).astype(int)].tolist()
    c = _factor(s, y)
    if c is not None:
        for d in (c, _lifted(x, c)):
            if _matches(x, d).all():
                return d
    return None


def _lifted(x, c):
    """c times the power of two with which the smallest reading is not too small for a float32 number of full precision

    c is known up to a power of two. Where 32-bit numbers ran down to the end of their range, as a filter does that comes to rest, the
    wrong power pushes them out of it.
    """
    low = np.min(np.abs(x[np.isfinite(x) & (x != 0)]))
    return math.ldexp(c, min(0, math.frexp(low / c)[1] - 1 + 126))


def _matches(x, c):
    """which values of x come back bit for bit from a float32 number times c"""
    with np.errstate(all="ignore"):
        return ((x / c).astype(np.float32).astype(np.float64) * c).view(np.uint64) == x.view(np.uint64)


def exceptions(x):
    """rows of the few readings that keep `find` from a constant which all the others share, or None

    Gaps filled with a number, one value changed by hand, a missing value with a mark of its own. Small samples are tried until one holds
    no exception; a constant that is overlooked costs size, never a value, because the caller keeps these rows as they are.
    """
    if len(x) < 256:
        return None
    rng = np.random.default_rng(0)
    some = x if len(x) <= 4096 else x[rng.choice(len(x), 4096, replace=False)]
    y = _values(some)
    if len(y) < 64:
        return None
    for _ in range(48):  # with one exception in ten, one sample in twelve has none
        s = np.sort(rng.choice(y, PARTNERS, replace=False))
        c = _factor(s.tolist(), s)
        if c is None:
            continue
        near = c + np.arange(-4, 5) * np.spacing(c)  # so few values leave the last bits of c open
        c = float(near[np.argmax([np.count_nonzero(_matches(some, d)) for d in near])])
        fit = x[_matches(_mantissa(x), c)]
        if 2 * len(fit) < len(x):
            continue
        bad = min((np.flatnonzero(~_matches(x, d)) for d in (c, _lifted(fit, c))), key=len)
        if 0 < len(bad) <= len(x) // 10:
            return bad
    return None


def _factor(s, y):
    """c such that all of y are float32 numbers times c, found from the ratios of a few of them, s; or None"""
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
