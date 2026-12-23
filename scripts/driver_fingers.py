"""Fingers, knuckles and pull creases of the gloves. The hand scan gives one closed form with soft valleys; here the valleys are cut into real grooves, each finger becomes a tube of its own,
the knuckles stand out and the cloth is pulled into creases. Works on the glove in the wheel frame (right hand; the left one is mirrored before and after), vertex order and UVs stay.
Everything is laid out on the unrolled fist: th = degrees round the rim (0 towards the driver, -90 outside, -180 behind the rim), y = millimetres up the rim, both from the point where the hand holds the rim."""
import numpy as np
from scipy.interpolate import PchipInterpolator

D2R = np.pi / 180
# grooves between the fingers: index|middle, middle|ring, ring|little finger: (th, y), then depth over th
GROOVES = [
    ([(-48, 36.5), (-62, 33.8), (-75, 32.8), (-90, 33), (-110, 33.5), (-130, 33), (-150, 31), (-160, 29), (-170, 26), (-180, 23), (-200, 18), (-222, 11)], [(-50, 0), (-64, 1.8), (-78, 3.8), (-92, 6.0), (-200, 6.0), (-228, 0)]),
    ([(-74, 5), (-90, 8), (-100, 8.5), (-110, 8), (-130, 7.5), (-150, 6), (-165, 3), (-180, -1), (-200, -6), (-222, -9.5)], [(-72, 0), (-88, 1.8), (-102, 4.0), (-114, 6.2), (-205, 6.2), (-232, 0)]),
    ([(-88, -23), (-105, -20.3), (-118, -19.5), (-130, -19), (-145, -18), (-160, -19.5), (-170, -23), (-190, -27), (-212, -28.5)], [(-86, 0), (-103, 1.8), (-117, 4.0), (-130, 6.0), (-200, 6.0), (-226, 0)])]
KNUCKLES = [(-58, 43, 2.4, 7.0), (-87, 22, 3.0, 7.5), (-103, -6, 2.8, 7.2), (-117, -33, 2.4, 7.0)]                # th, y, height mm, radius mm
JOINTS = [(-155, 48, 1.8, 6.5), (-153, 19, 3.0, 6.5), (-157, -6.5, 2.2, 6.2), (-150, -34, .8, 6.0)]                  # second joints: a stepped row
# pull creases: from the knuckles towards the thumb: points, depth, width mm
CREASES = [([(-49, 34), (-36, 34.5), (-20, 32), (-6, 27)], 1.2, 1.8), ([(-76, 10), (-62, 12), (-48, 11.5), (-33, 8)], 1.4, 1.9), ([(-90, -11), (-76, -5), (-60, -1), (-47, -1)], 1.4, 1.8)]
# broader pulls: over the outer edge of the hand from the wrist to the little finger, and one slanting across the printed panel
PULLS = [([(-30, -34), (-54, -36), (-78, -33), (-97, -26)], 1.15, 3.0), ([(-36, -46), (-62, -50), (-86, -48), (-104, -41)], 1.35, 3.2), ([(-50, -59), (-72, -63), (-92, -61), (-108, -56)], 1.0, 3.2),
         ([(-35, 27), (-27, 14), (-19, 1), (-13, -12)], 1.2, 3.2)]
# the thumb: folds where it leaves the hand (above and below), joints, creases across it; th runs on past 75 round the hub side
THUMB_FOLDS = [([(-16, 31), (-2, 33.4), (12, 34), (24, 33), (38, 32)], [(-16, 0), (-2, 2.6), (8, 3.8), (26, 3.8), (38, 1.0)]), ([(4, 17), (14, 11), (26, 7.5), (38, 7), (50, 8)], [(4, 0), (16, 2.0), (28, 2.8), (42, 2.4), (50, .5)])]
THUMB_JOINTS = [(16, 23.5, 2.2, 7.5), (65, 22, 2.8, 6.5), (43, 20, -1.3, 7.0)]
THUMB_ACROSS = [(31, 14, 31, .8), (56.5, 11, 32, 1.1), (63.5, 11, 32, 1.2), (71, 11, 32, 1.0)]
# across the fingers, where the cloth gathers behind the second joint: th, y from, y to, depth
ACROSS = [(-112, 36, 56, .8), (-131, 36, 56, 1.0), (-127, 11, 30, .9), (-139, 11, 30, 1.0), (-134, -15, 5, .9), (-144, -15, 5, .8), (-139, -42, -23, .7)]


def ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def path(pts):
    """distance (signed, + = up) and place 0..1 along a drawn line, for points U (n,2) in mm"""
    P = np.array(pts, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P * [.8, 1], axis=0), axis=1))]
    f = PchipInterpolator(s / s[-1], P)(np.linspace(0, 1, 60))
    f = np.c_[f[:, 0] * D2R * 46, f[:, 1]]

    def of(U):
        a, b = f[:-1], f[1:]
        e = b - a
        L2 = (e ** 2).sum(1)
        d2, sg, t = np.full(len(U), 1e9), np.ones(len(U)), np.zeros(len(U))
        for k in range(len(a)):
            w = U - a[k]
            c = np.clip((w @ e[k]) / L2[k], 0, 1)
            r = w - c[:, None] * e[k]
            q = (r ** 2).sum(1)
            m = q < d2
            d2[m], t[m] = q[m], (k + c[m]) / len(a)
            sg[m] = np.sign(e[k, 0] * w[m, 1] - e[k, 1] * w[m, 0]) * np.sign(e[k, 0] + 1e-12)
        return np.sqrt(d2) * sg, t
    return of


def relief(v, F, fore, p, out, up, w, axis, seed=4, gain=1.0):
    """-> displaced copy of v. w, axis = wrist joint and direction from there to the fingers"""
    N = np.zeros_like(v)
    fn = np.cross(v[F[:, 1]] - v[F[:, 0]], v[F[:, 2]] - v[F[:, 0]])
    for k in range(3):
        for a in range(3):
            N[:, a] += np.bincount(F[:, k], fn[:, a], len(v))
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-15
    if ((v[F].mean(1) - v.mean(0)) * fn).sum() < 0:
        N = -N
    q = v - p
    x, y, z = q @ out, q @ up * 1000, q[:, 2]
    r = np.hypot(x, z)
    th = np.degrees(np.arctan2(-x, z))
    th = np.where(th > 75, th - 360, th)
    er = (q - np.outer(q @ up, up)) / np.maximum(r, 1e-6)[:, None]
    et = np.cross(up, er)                                       # direction of growing th
    et *= np.sign((et * (-out * np.cos(th * D2R)[:, None] - np.array([0, 0, 1.0]) * np.sin(th * D2R)[:, None])).sum(1))[:, None]
    U = np.c_[th * D2R * 46, y]
    side = ss(.02, .40, (N * er).sum(1)) * ss(.55, .15, fore) * ss(.020, .026, r)      # the outside of the hand only, not what lies on the rim
    h, tt, ty = np.zeros(len(v)), np.zeros(len(v)), np.zeros(len(v))
    rg = np.random.default_rng(seed)
    cut = np.zeros(len(v))
    for pts, dep in GROOVES:
        P = np.array(pts[::-1], float)
        f = PchipInterpolator(P[:, 0], P[:, 1], extrapolate=True)
        D = np.interp(th, [a for a, _ in dep[::-1]], [b for _, b in dep[::-1]], left=0, right=0)
        sl = f(np.clip(th, P[0, 0], P[-1, 0]), 1) / np.maximum(r * 1000 * D2R, 5)
        d = (y - f(np.clip(th, P[0, 0], P[-1, 0]))) / np.sqrt(1 + sl ** 2)
        a = np.clip(1 - np.sqrt(d ** 2 + .35 ** 2) / 12.0, 0, 1)
        g = D * (1 - np.sqrt(1 - a * a)) + .22 * D * np.exp(-(d / 1.3) ** 2)
        h -= g
        h += .16 * D * np.exp(-((np.abs(d) - 9) / 3.6) ** 2)    # the tubes swell a little beside the groove
        ty -= .20 * D * (d / 3.2) * np.exp(.5 - .5 * (d / 3.2) ** 2)      # cloth drawn into it
        cut = np.maximum(cut, D / 5 * np.exp(-(d / 2.6) ** 2))
    for a, b, amp, s in KNUCKLES + JOINTS:
        d2 = ((th - a) * D2R * 46) ** 2 + (y - b) ** 2
        h += amp * np.exp(-(d2 / s ** 2))
    calm = 1 - .75 * np.max([np.exp(-(((th - a) * D2R * 46) ** 2 + (y - b) ** 2) / 6.5 ** 2) for a, b, _, _ in KNUCKLES], axis=0)      # pulled tight over the knuckles
    for pts, amp, wd in CREASES:
        d, t = path(pts)(U)
        d = d + .7 * np.sin(9 * t + rg.uniform(0, 6)) + .4 * np.sin(23 * t + rg.uniform(0, 6))
        k = np.sin(np.pi * np.clip(t, .02, .98)) ** .5 * (np.abs(d) < 12)
        h += amp * k * calm * (-np.exp(-(d / wd) ** 2) + .38 * np.exp(-((d - 2.4 * wd) / (1.6 * wd)) ** 2) + .16 * np.exp(-((d + 2.6 * wd) / (1.8 * wd)) ** 2))
        ty -= .60 * amp * k * (d / wd) * np.exp(.5 - .5 * (d / wd) ** 2)
        tt += .45 * amp * k * np.exp(-(d / (2.2 * wd)) ** 2) * np.sin(12 * t + rg.uniform(0, 6))
    for pts, amp, wd in PULLS:
        d, t = path(pts)(U)
        d = d + 1.3 * np.sin(6 * t + rg.uniform(0, 6))
        k = np.sin(np.pi * np.clip(t, .02, .98)) ** .7 * (np.abs(d) < 16)
        h += amp * k * calm * (-.75 * np.exp(-(d / wd) ** 2) + .65 * np.exp(-((d - 1.9 * wd) / (1.15 * wd)) ** 2) + .25 * np.exp(-((d + 2.2 * wd) / (1.3 * wd)) ** 2))
        ty -= .5 * amp * k * (d / wd) * np.exp(.5 - .5 * (d / wd) ** 2)
    for a, y0, y1, amp in ACROSS:
        m = ss(y0, y0 + 4, y) * ss(y1, y1 - 4, y)
        d = (th - a) * D2R * 42 + 1.6 * np.sin((y - y0) / (y1 - y0) * np.pi) + .5 * np.sin(y * .9 + rg.uniform(0, 6))
        h += amp * m * (-np.exp(-(d / 1.25) ** 2) + .5 * np.exp(-((np.abs(d) - 2.8) / 1.5) ** 2))
    tw = np.where(th < -235, th + 360, th)
    for pts, dep in THUMB_FOLDS:
        P = np.array(pts, float)
        f = PchipInterpolator(P[:, 0], P[:, 1])
        D = np.interp(tw, [a for a, _ in dep], [b for _, b in dep], left=0, right=0)
        d = y - f(np.clip(tw, P[0, 0], P[-1, 0]))
        a = np.clip(1 - np.sqrt(d ** 2 + .35 ** 2) / 8.0, 0, 1)
        h -= D * (1 - np.sqrt(1 - a * a)) + .25 * D * np.exp(-(d / 1.3) ** 2)
        cut = np.maximum(cut, D / 5 * np.exp(-(d / 2.4) ** 2))
    for a, b, amp, s in THUMB_JOINTS:
        h += amp * np.exp(-(((tw - a) * D2R * 38) ** 2 + (y - b) ** 2) / s ** 2)
    for a, y0, y1, amp in THUMB_ACROSS:
        m = ss(y0, y0 + 5, y) * ss(y1, y1 - 5, y) * (np.abs(tw - a) < 25)
        d = (tw - a) * D2R * 38 + 1.3 * np.sin((y - y0) / (y1 - y0) * np.pi) + .5 * np.sin(y * .8 + rg.uniform(0, 6))
        h += amp * m * (-np.exp(-(d / 1.2) ** 2) + .55 * np.exp(-((np.abs(d) - 2.9) / 1.6) ** 2))
    # where the cuff begins: cloth pushed together along the arm
    t = (v - w) @ axis * 1000
    ph = np.arctan2((v - w) @ np.cross(axis, up), (v - w) @ up)
    for t0, amp, wd in ((8.5, 1.1, 1.7), (15.5, .8, 1.8)):
        d = t - t0 - 2.0 * np.sin(2 * ph + rg.uniform(0, 6)) - 1.0 * np.sin(5 * ph + rg.uniform(0, 6))
        k = .35 + .65 * (.5 + .5 * np.sin(1.5 * ph + rg.uniform(0, 6)))
        h += amp * k * (-np.exp(-(d / wd) ** 2) + .6 * np.exp(-((np.abs(d) - 2.2 * wd) / (1.3 * wd)) ** 2))
    # woven cloth is never glass-smooth
    for _ in range(9):
        a, l = rg.uniform(0, np.pi), rg.uniform(8, 17)
        s = np.sin((U @ [np.cos(a), np.sin(a)]) * 2 * np.pi / l + rg.uniform(0, 6))
        h += .045 * s * calm
    for _ in range(12):                                         # sewn panels never lie ruler-straight on a hand: the print wanders by up to about a millimetre
        a, l = rg.uniform(0, np.pi), rg.uniform(17, 34)
        s = .46 * np.sin((U @ [np.cos(a), np.sin(a)]) * 2 * np.pi / l + rg.uniform(0, 6))
        if _ % 2:
            ty += s
        else:
            tt += s
    e = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]         # one breath of smoothing, so that the lips of the grooves are not ragged
    k = np.maximum(np.bincount(e.ravel(), minlength=len(v)), 1)
    for _ in range(2):
        h = .5 * h + .5 * (np.bincount(e[:, 0], h[e[:, 1]], len(v)) + np.bincount(e[:, 1], h[e[:, 0]], len(v))) / k
    T = et * (tt * side * gain)[:, None] + up * (ty * side * gain)[:, None]
    T -= N * (T * N).sum(1, keepdims=True)
    X = v + (N * (h * side * gain)[:, None] + T) / 1000
    face = lambda x: np.cross(x[F[:, 1]] - x[F[:, 0]], x[F[:, 2]] - x[F[:, 0]])
    for _ in range(12):                                         # no face of the lips turns over
        fold = (face(X) * fn).sum(1) < .12 * (fn ** 2).sum(1) ** .5 * np.linalg.norm(face(X), axis=1)
        if not fold.any():
            break
        m = np.zeros(len(v), bool)
        m[F[fold]] = True
        m[F[m[F].any(1)]] = True
        A = np.stack([np.bincount(e[:, 0], X[e[:, 1], a], len(v)) + np.bincount(e[:, 1], X[e[:, 0], a], len(v)) for a in range(3)], 1) / k[:, None]
        X[m] = .4 * X[m] + .6 * A[m]
    return X, cut * side
