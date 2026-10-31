"""Two 1-D numerical solvers, written out so every step can be explained (no SciPy dependency)."""
import math


def minimise_bounded(f, lo: float, hi: float, xtol: float) -> float:
    """Golden-section search for the minimum of f on [lo, hi]."""
    g = (math.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    while b - a > xtol:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    return (a + b) / 2


def bisect_root(f, lo: float, hi: float, xtol: float) -> float | None:
    """A root of f on [lo, hi] by bisection, or None when f has the same sign at both ends."""
    f_lo, f_hi = f(lo), f(hi)
    if not (math.isfinite(f_lo) and math.isfinite(f_hi)) or f_lo * f_hi > 0:
        return None
    while hi - lo > xtol:
        mid = (lo + hi) / 2
        f_mid = f(mid)
        if f_lo * f_mid <= 0:
            hi = mid
        else:
            lo, f_lo = mid, f_mid
    return (lo + hi) / 2
