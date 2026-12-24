"""Rotation and whole bits: the size is as promised, the error falls with every bit, any row stands alone"""

import pytest

torch = pytest.importorskip("torch")
from mlcodec_robotics.rotate import Rotated, fit


def numbers(rows=60, places=7, C=48, inner=5):
    r = torch.Generator().manual_seed(0)
    hidden = torch.randn(rows, places, inner, generator=r) * torch.logspace(0, -1, places)[:, None]
    return hidden @ torch.randn(inner, C, generator=r) + 0.01 * torch.randn(rows, places, C, generator=r)


@pytest.mark.parametrize("rows", [60, 6])  # more and fewer known places than numbers
def test_error_falls_with_every_bit(rows):
    x = numbers()[:rows]
    seen = torch.ones(rows, 7, dtype=torch.bool)
    last = 1.0
    for bits in (0.25, 0.5, 1, 2):
        c = Rotated(fit(x, seen, bits))
        b = c.pack(x)
        assert b.dtype == torch.uint8 and b.shape == (rows, c.bytes)
        assert c.bytes <= bits * 7 * 48 / 8 + 36  # every plane of bits is filled up to a whole byte
        y = c.unpack(b)
        e = ((y - x).square().sum() / x.square().sum()).sqrt().item()
        assert e < last, (bits, e)
        last = e
        assert torch.allclose(c.unpack(b[3:4]), y[3:4], atol=1e-5)
    assert last < 0.05


def test_places_that_never_change_or_are_not_there():
    x = numbers()
    x[:, 2] = 0
    seen = torch.ones(60, 7, dtype=torch.bool)
    seen[:, 5] = False
    c = Rotated(fit(x * seen[..., None], seen, 1))
    y = c.unpack(c.pack(x))
    assert not y[:, 2].any() and not y[:, 5].any()
    z = Rotated(fit(torch.zeros(9, 3, 4), torch.ones(9, 3, dtype=torch.bool), 1))
    assert not z.unpack(z.pack(torch.zeros(2, 3, 4))).any()
