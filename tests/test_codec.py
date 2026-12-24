import numpy as np
import pytest
from mlcodec_robotics._mlcodec import rules
from mlcodec_robotics.codec import Model, train


def arm(T=4000, eps=8, seed=0):
    """joint angles in encoder ticks, an action that leads the state by 5 rows, noise, a constant, a copy, odd values"""
    r = np.random.default_rng(seed)
    t = np.arange(T)
    step = 2 * np.pi / 4096
    q = np.cumsum(np.convolve(r.normal(size=T + 50), np.ones(51) / 51, "valid")[:T]) * 0.05
    act = (np.rint(q / step) * step).astype(np.float32)
    sta = (np.rint(np.roll(q, 5) / step + r.normal(size=T) * 0.4) * step).astype(np.float32)
    noise = r.normal(size=T).astype(np.float32)
    odd = noise.copy()
    odd[::97] = np.nan
    odd[5::301] = np.inf
    odd[7::307] = -np.inf
    odd[11::400] = -0.0
    big = r.integers(-(2**62), 2**62, T)
    wide = r.normal(size=T) * 10.0 ** r.integers(-300, 300, T)
    X = [
        act,
        sta,
        noise,
        np.full(T, 1.5, np.float32),
        sta.copy(),
        odd,
        t.astype(np.int64),
        big,
        wide,
        noise.astype(np.float64),
        np.repeat(r.normal(size=T // 40 + 1), 40)[:T],
    ]
    e = np.r_[0, np.sort(r.choice(np.arange(1, T), eps - 1, replace=False)), T]
    return X, e


def same(a, b):
    return all(x.dtype == y.dtype and x.tobytes() == y.tobytes() for x, y in zip(a, b))


@pytest.mark.parametrize("seed", range(3))
def test_blocks_decode_alone(seed):
    X, e = arm(seed=seed)
    m = Model.frombytes(train(X, e).tobytes())
    for i in np.random.default_rng(seed).permutation(len(e) - 1):
        xs = [x[e[i] : e[i + 1]] for x in X]
        b = m.encode(xs)
        assert same(m.decode(b, len(xs[0])), xs)
        assert same(m.decode(b, len(xs[0]), last=2), xs[:3])


def test_reloaded_model_writes_the_same_bytes():
    X, e = arm()
    m = train(X, e)
    k = Model.frombytes(m.tobytes())
    xs = [x[e[0] : e[1]] for x in X]
    assert m.encode(xs) == k.encode(xs) and m.tobytes() == k.tobytes()


def test_unseen_rows_still_round_trip():
    X, e = arm()
    m = train(X, e)
    Y, _ = arm(seed=9)
    Y[0] = Y[0] * np.float32(1.7) + np.float32(3.3)
    assert m.fits(Y) and same(m.decode(m.encode(Y), len(Y[0])), Y)
    Y[3] = Y[3] + 1
    assert not m.fits(Y)
    with pytest.raises(ValueError):
        m.encode(Y)


def test_short_blocks_and_strides():
    X, e = arm()
    m = train(X, e)
    for n in (1, 2, 3, 5):
        xs = [x[:n] for x in X]
        assert same(m.decode(m.encode(xs), n), xs)
    M = np.stack([X[0], X[1]], 1)
    m = train([M[:, 0], M[:, 1]], e)
    assert same(m.decode(m.encode([M[:, 0], M[:, 1]]), len(M)), [M[:, 0].copy(), M[:, 1].copy()])


def test_damage_is_reported_or_changes_values_but_never_crashes():
    X, e = arm()
    m = train(X, e)
    xs = [x[e[0] : e[1]] for x in X]
    b = m.encode(xs)
    r = np.random.default_rng(1)
    for _ in range(300):
        d = bytearray(b)
        d[r.integers(len(d))] ^= 1 << int(r.integers(8))
        d = d[: r.integers(1, len(d) + 1)] if r.random() < 0.3 else d
        try:
            m.decode(bytes(d), len(xs[0]))
        except ValueError:
            pass


def test_lead_of_the_action_is_used():
    X, e = arm()
    two = X[:2]
    size = lambda m: sum(len(m.encode([x[a:b] for x in two])) for a, b in zip(e[:-1], e[1:]))
    assert size(train(two, e)) < size(train(two, e, cross=False))


@pytest.mark.parametrize(
    "ref,step",
    [
        (-100, 200 / 2720),
        (-100, 200 / 2375),
        (0, 100 / 1294),
        (-3.1, 2 * np.pi / 4096),
        (0.25, 1e-3),
        (0, float(np.float32(np.pi)) / 2048),
        (-4 * np.pi / 7, float(np.float32(0.0174533))),
    ],
)
def test_a_calibration_is_recovered_exactly(ref, step):
    from mlcodec_robotics.codec import _find_grid, _grid

    r = np.random.default_rng(3)
    n = np.clip(np.cumsum(r.integers(-6, 7, 9000)) + 1200, 0, 2700)
    x = (ref + n * step).astype(np.float32)
    g = _find_grid(x, np.unique(rules._ordi(x)))
    assert g is not None
    full = rules._ordi((ref + np.arange(n.min(), n.max() + 1) * step).astype(np.float32))
    v = rules._unordi(full, x.dtype).astype(float)
    k = np.rint((v - g[0]) / g[1])
    assert (_grid(g, k, x.dtype) == full).all()  # also the values that did not occur


def test_single_row_episodes():
    X = [np.random.default_rng(0).normal(size=200).astype(np.float32), np.arange(200, dtype=np.int64)]
    m = train(X, np.arange(201))
    assert same(m.decode(m.encode([x[7:8] for x in X]), 1), [x[7:8] for x in X])


def test_damaged_model_raises():
    X, e = arm(T=1500)
    b = train(X, e).tobytes()
    r = np.random.default_rng(2)
    for _ in range(60):
        d = bytearray(b)
        d[r.integers(len(d))] ^= 1 << int(r.integers(8))
        try:
            Model.frombytes(bytes(d))
        except (ValueError, OverflowError, IndexError, MemoryError, TypeError, StopIteration):
            pass


def test_frequencies_always_sum_to_4096():
    """a context that only ever saw the escape once gave 4095 and an invalid model"""
    from mlcodec_robotics.codec import ESC, _freq

    rng = np.random.default_rng(5)
    cases = [np.zeros(256), np.eye(256)[ESC] * 1000, np.eye(256)[3] * 1e6, np.eye(256)[3]]
    cases += [
        rng.integers(0, 1 + 10 ** int(rng.integers(1, 6)), 256) * (rng.random(256) < rng.random()) for _ in range(300)
    ]
    for n in cases:
        f = _freq(np.asarray(n, float))
        assert f.sum() == 4096 and f.max() < 4096 and f[ESC] >= 1 and (f[np.asarray(n) > 0] >= 1).all()


def test_simulated_controller_is_recomputed():
    """positions of a controller computed in double, stored as float32: only the start should cost bytes"""
    rng = np.random.default_rng(3)
    X = [[], []]
    e = [0]
    for _ in range(40):
        T = int(rng.integers(60, 160))
        a = np.clip(np.cumsum(rng.integers(-12, 13, T)) + 250, 0, 511).astype(float)
        p = a[0] + rng.normal() * 9
        v = 0.0
        s = []
        for t in range(T):
            s.append(p)
            for _ in range(10):
                v += (100 * (a[t] - p) - 20 * v) * 0.01
                p += v * 0.01
        X[0].append(a.astype(np.float32))
        X[1].append(np.array(s, np.float32))
        e.append(e[-1] + T)
    X = [np.concatenate(x) for x in X]
    m = train(X, np.array(e))
    assert m.ch[1].carry == 1
    m = Model.frombytes(m.tobytes())
    size = 0
    for a, b in zip(e[:-1], e[1:]):
        z = m.encode([x[a:b] for x in X])
        size += len(z)
        assert all(y.tobytes() == x[a:b].tobytes() for x, y in zip(X, m.decode(z, b - a)))
    alone = train(X[:1], np.array(e))
    act = sum(len(alone.encode([X[0][a:b]])) for a, b in zip(e[:-1], e[1:]))
    assert size - act < 40 * 16  # under 16 bytes of positions per episode of about 110 rows


@pytest.mark.parametrize(
    "dtype,step",
    [(np.float64, 1.0652644360316953e-06), (np.float64, 6e-9), (np.float32, float(np.float32(np.pi)) / 2048)],
)
def test_large_grid_needs_no_table(dtype, step):
    """IMU counts span tens of millions of steps; strays, nan and -0.0 must survive too"""
    r = np.random.default_rng(1)
    top = 2**22 if dtype == np.float32 else 8e7
    n = np.rint(np.clip(np.cumsum(r.normal(size=6000) * top / 300), -top, top))
    if dtype == np.float32:
        n = np.rint(n / 2**10)
    x = (n * step).astype(dtype)
    e = np.arange(0, 6001, 1000)
    m = train([x], e)
    assert m.ch[0].grid is not None or dtype == np.float32
    x[5] = np.nan
    x[1100] = -0.0
    x[1101] = np.inf
    x[4000] = 3e30
    x[4001] = np.nextafter(x[4001], dtype(9))
    m = Model.frombytes(m.tobytes())
    for a, b in zip(e[:-1], e[1:]):
        assert same(m.decode(m.encode([x[a:b]]), b - a), [x[a:b]])


def test_integers_over_the_whole_range():
    """differences beyond 64 bits gave token numbers above 255 while training"""
    r = np.random.default_rng(2)
    x = r.integers(-(2**63), 2**63 - 1, 900)
    x[::7] = -(2**63)
    x[1::7] = 2**63 - 1
    y = r.normal(size=900) * 10.0 ** r.integers(-300, 300, 900)
    e = np.arange(0, 901, 100)
    m = Model.frombytes(train([x, y], e).tobytes())
    for a, b in zip(e[:-1], e[1:]):
        assert same(m.decode(m.encode([x[a:b], y[a:b]]), b - a), [x[a:b], y[a:b]])


def test_float32_numbers_stored_as_float64():
    r = np.random.default_rng(5)
    T = 6000
    e = np.arange(0, T + 1, 500)
    a = np.rint(np.cumsum(r.normal(size=T)) * 9)
    X = [
        (a * 0.0003).astype("f4").astype("f8"),
        np.cumsum(r.normal(size=T)).astype("f4").astype("f8"),
        np.cumsum(r.normal(size=T)),
        np.full(T, 0.5),
    ]
    X[1][7] = np.nan
    X[1][9] = -0.0
    X[1][11] = np.inf
    m = Model.frombytes(train(X, e).tobytes())
    assert [c.wide for c in m.ch] == [1, 1, 0, 1]
    size = 0
    for p, q in zip(e[:-1], e[1:]):
        b = m.encode([x[p:q] for x in X])
        size += len(b)
        assert all(y.dtype == np.float64 and y.tobytes() == x[p:q].tobytes() for x, y in zip(X, m.decode(b, q - p)))
        assert m.decode(b, q - p, last=1)[1].tobytes() == X[1][p:q].tobytes()
    f = [X[0].astype("f4"), X[1].astype("f4"), X[2], X[3]]
    n = train(f, e)
    assert size <= 1.01 * sum(len(n.encode([x[p:q] for x in f])) for p, q in zip(e[:-1], e[1:]))
    y = [x[:500].copy() for x in X]
    assert m.fits(y)
    y[0][3] = 0.1
    assert not m.fits(y)
    with pytest.raises(ValueError):
        m.encode(y)


@pytest.mark.parametrize("dt", ["f4", "f8"])
@pytest.mark.parametrize("bad", [np.nan, -0.0, np.inf, -np.inf])
def test_zero_column_with_one_odd_value(bad, dt):
    x = np.zeros(40, dt)
    x[7] = bad
    e = np.array([0, 20, 40])
    m = Model.frombytes(train([x], e).tobytes())
    assert all(m.decode(m.encode([x[p:q]]), q - p)[0].tobytes() == x[p:q].tobytes() for p, q in zip(e[:-1], e[1:]))


def test_far_stray_in_a_table():
    r = np.random.default_rng(1)
    u = np.sort(r.normal(size=700)).astype("f4")
    x = u[np.clip(np.cumsum(r.integers(-3, 4, 9000)) + 350, 0, 699)]
    x[100] = 1e30
    m = train([x], np.array([0, 9000]))
    assert m.decode(m.encode([x]), 9000)[0].tobytes() == x.tobytes()


def test_no_such_channel():
    m = train([np.arange(50.0)], np.array([0, 50]))
    for k in (-1, 1):
        with pytest.raises(ValueError):
            m.decode(m.encode([np.arange(50.0)]), 50, last=k)


def test_processor_mode_that_drops_denormals():
    """torch.set_flush_denormal(True) must change neither what is written nor what is read"""
    torch = pytest.importorskip("torch")
    t = np.arange(2000) % 500
    e = np.arange(0, 2001, 500)
    X = [
        np.exp(-t * 0.25).astype("f4"),
        np.exp(-t * 1.6),
        np.exp(-t * 0.25).astype("f4").astype("f8"),
        np.cumsum(np.random.default_rng(0).normal(size=2000)) * 1e-41,
    ]
    X[3] = X[3].astype("f4")
    m = train(X, e)
    B = [m.encode([x[p:q] for x in X]) for p, q in zip(e[:-1], e[1:])]
    raw = m.tobytes()
    if not torch.set_flush_denormal(True):
        pytest.skip("this processor has no such mode")
    try:
        k = Model.frombytes(raw)
        D = [k.decode(b, 500) for b in B]
        C = [k.encode([x[p:q] for x in X]) for p, q in zip(e[:-1], e[1:])]
        n = train(X, e)
        F = [n.encode([x[p:q] for x in X]) for p, q in zip(e[:-1], e[1:])]
        nraw = n.tobytes()
    finally:
        torch.set_flush_denormal(False)
    n = Model.frombytes(nraw)
    assert C == B
    for i, (p, q) in enumerate(zip(e[:-1], e[1:])):
        for x, y, z in zip(X, D[i], n.decode(F[i], 500)):
            assert x[p:q].tobytes() == y.tobytes() == z.tobytes()
