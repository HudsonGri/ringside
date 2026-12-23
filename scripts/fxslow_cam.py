"""Camera of the slow-motion shot in the frame of LEAD_ROOT: drifts 15 cm towards the wheel over the 96 pictures, with a little shake. Used by the flight (what passes the lens) and by the scene."""
import numpy as np

P0, T0, LENS = np.array([1.36, -3.22, .27]), np.array([.86, -1.15, .32]), 35.0
DRIFT = .15


def _w(n, seed, amp, per):
    r = np.random.default_rng(seed)
    return amp * sum(np.sin(2 * np.pi * n / (per * k) + r.uniform(0, 6.28)) * w for k, w in ((1, .5), (.61, .3), (.37, .2)))


def pos(n, shake=True):
    """n = picture, 1 to 96 (may be a fraction, may lie outside)"""
    u = np.clip((np.asarray(n, float) - 1) / 95, 0, 1)
    d = (T0 - P0) / np.linalg.norm(T0 - P0)
    p = P0 + np.multiply.outer(DRIFT * (.35 * u + .65 * u * u * (3 - 2 * u)), d)
    if shake:
        p = p + np.stack([_w(n, 1, .0040, 17), _w(n, 2, .0020, 21), _w(n, 3, .0050, 13)], -1)
    return p


def aim(n):
    return T0 + np.stack([_w(n, 4, .009, 19), 0 * np.asarray(n, float), _w(n, 5, .011, 14)], -1)


def roll(n):
    return np.radians(_w(n, 6, .35, 23))
