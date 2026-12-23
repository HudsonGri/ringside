"""Directed wrinkles of a worn sleeve, tied to the cloth: long soft tension folds from the shoulder to the elbow and across the biceps, short compression rolls near the armpit.
They ride on the simulated surface (material coordinates), so they move, shear and shake with it."""
import os

import numpy as np
import driver_pattern as PT

# (s0, p0, s1, p1, bow deg, amplitude m, width m, sharp side +1/-1): straight pulls that start where the cloth is held and die out on the open side
LA, LT = PT.LA, PT.LT
# a race suit is two to three quilted layers, about 3 mm thick: a few broad, low waves with soft edges, always at the same place of the sleeve
HM = LT - (float(np.load("driver/wrist_path.npz")["hem"]) if os.path.exists("driver/wrist_path.npz") else .0863)      # hem of the gauntlet on the sleeve
RIGHT = [(HM - .034, 158, HM - .062, 18, -7, .0036, .0150, -1),      # one wave of the forearm behind the gauntlet, runs out on the outside
         (LA + .040, 118, LA + .092, -10, 6, .0034, .0160, 1),       # from the crook across the forearm
         (.058, 98, .188, -14, 6, .0068, .0175, 1),                  # three broad, shallow pulls out of the armpit
         (.052, 62, .138, -46, -5, .0058, .0165, -1),
         (.086, 126, .214, 52, 5, .0052, .0165, 1),
         (.160, 112, .176, -8, 7, .0046, .0190, -1)]                 # and one across the biceps
LEFT = [(HM - .046, 40, LA + .046, 160, 5, .0044, .0160, 1), (LA + .030, 60, .180, 120, -4, .0040, .0150, -1)]
FOLDS = {2: RIGHT, 3: LEFT}


def crest(d, w, side):
    """layered cloth: a broad ridge with a soft edge, a little steeper on one side, and a shallow hollow before it lies flat again"""
    u = np.abs(np.where(d * side > 0, d / (.80 * w), d / (1.10 * w)))
    return 1 / np.cosh(u * 1.05) ** 2 - .20 * np.exp(-((u - 2.1) / .75) ** 2)


# what moves when the wheel turns: the creases beside the elbow open and close by 2 to 3 mm, one after the other (S0, phi0, S1, phi1, bow, amplitude m, width m, delay in frames)
LIFE = {2: [(LA - .026, 98, LA - .060, 14, 5, .0029, .0125, 0), (LA - .046, 92, LA - .092, 22, 5, -.0021, .0140, 1), (LA + .034, 116, LA + .072, 6, 5, .0027, .0135, 2), (.150, 108, .176, 0, 6, .0017, .0190, 4)],
        3: [(LA - .026, 98, LA - .060, 14, 5, .0026, .0125, 1), (LA + .036, 116, LA + .076, 6, 5, .0025, .0140, 3)]}


def turning(steer):
    """-1..1: the corrections of the driver at the wheel, nothing faster than about 1.5 Hz, without the long corners"""
    from scipy.ndimage import gaussian_filter1d
    s = np.asarray(steer, float)
    a = gaussian_filter1d(s, 2.6, mode="nearest")
    d = a - gaussian_filter1d(s, 32, mode="nearest")
    return np.tanh(.8 * d / (np.sqrt(gaussian_filter1d(d ** 2, 60, mode="nearest")) + .8))


def crook(S):
    """the right sleeve is gathered in the bend of the elbow and folds there by itself: directed pulls fade out before it"""
    s = lambda a, b: np.clip((S - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((S - a) / (b - a), 0, 1))
    return 1 - .80 * s(.236, .256) * (1 - s(.290, .312))


def taper(t):
    """strongest just after the start"""
    return np.clip(t / .27, 0, 1) ** 2 * (3 - 2 * np.clip(t / .27, 0, 1)) * np.clip(1 - t, 0, 1) ** .75 * 1.28


def field(S, P, side, seed):
    """height in metres for sleeve points (s, phi in degrees)"""
    r = np.random.default_rng(seed)
    h = np.zeros(len(S))
    rad = np.interp(S, [0, .1, PT.LA, PT.LT], [.078, .068, .056, .044])
    for s0, p0, s1, p1, bow, amp, w, sh in FOLDS[side]:
        j = r.normal(size=4)
        s0, s1, p0, p1 = s0 + .004 * j[0], s1 + .004 * j[1], p0 + 3 * j[2], p1 + 3 * j[3]
        a = np.array([s0, p0 * PT.D2R * .064])
        b = np.array([s1, p1 * PT.D2R * .058])
        u = b - a
        L = np.linalg.norm(u)
        u = u / L
        x, y = S - a[0], P * PT.D2R * rad - a[1] - (p0 * PT.D2R * 0)
        t = (x * u[0] + y * u[1]) / L
        d = -x * u[1] + y * u[0] - bow * PT.D2R * .06 * np.sin(np.pi * np.clip(t, 0, 1)) - .0016 * np.sin(2 * np.pi * (2.3 * t + r.random()))
        tp = np.clip(t, 0, 1)
        k = taper(t) * ((t > 0) & (t < 1)) * (1 + .22 * np.sin(2 * np.pi * (1.7 * t + r.random())))
        h += amp * k * crest(d, w * (.8 + .4 * tp), sh)
    return .0085 * np.tanh(h * 1.2 / .0085) * (crook(S) if side == 2 else 1)      # where pulls cross they do not pile up


def heights(g):
    X, S, P, R = g["X"], g["S"], np.degrees(g["PH"]), g["reg"]
    h = np.zeros(len(X))
    for reg, sd in ((2, 5), (3, 9)):
        m = R == reg
        h[m] = field(S[m], PT.wrap(P[m]), reg, sd)
    for reg in (4, 5):
        m = R == reg
        for s0, p0, s1, p1, amp, w in LEG:
            h[m] += Living.shape((s0, p0, s1, p1, 4.0, amp * 1.3, w, 1, .3, .6, reg), S[m], PT.wrap(P[m]))
    return h


# seated: creases across the groin; pulls that radiate from the bent knee up the thigh and down the shin
LEG = ((.020, 150, .055, 25, .0060, .0150), (.440, 40, .245, 20, .0052, .0150), (.430, 78, .240, 84, .0046, .0140), (.446, 0, .300, -46, .0040, .0140), (.474, 80, .620, 84, .0036, .0140))


class Living:
    """the same folds, alive: each one deepens, relaxes and wanders with steering, load and a slow irregular life of its own"""

    def __init__(s, g, TR, seed=4):
        from scipy.ndimage import gaussian_filter1d
        S, P, R = g["S"], np.degrees(g["PH"]), g["reg"]
        T = len(TR["steer"])
        s.n, s.f = len(S), []
        for reg, sd in ((2, 5), (3, 9)):
            m = np.where(R == reg)[0]
            r = np.random.default_rng(sd)
            for s0, p0, s1, p1, bow, amp, w, sh in FOLDS[reg]:
                j = r.normal(size=4)
                q = (s0 + .004 * j[0], p0 + 3 * j[2], s1 + .004 * j[1], p1 + 3 * j[3], bow, amp * 1.2, w, sh, r.random(), r.random(), reg)
                s.add(q, S, PT.wrap(P), m)
        for reg in (4, 5):
            m = np.where(R == reg)[0]
            for s0, p0, s1, p1, amp, w in LEG:
                s.add((s0, p0, s1, p1, 4.0, amp * 1.3, w, 1, .3, .6, reg), S, PT.wrap(P), m)
        k, r = len(s.f), np.random.default_rng(seed)
        st = gaussian_filter1d(np.asarray(TR["steer"], float), 7.0, mode="nearest")
        c = r.uniform(-1, 1, k)
        s.gain = np.clip(1 + .22 * c * (st / 22)[:, None], .7, 1.3)      # they only deepen or relax with the slow bend of the arm
        s.ds = s.dp = np.zeros((T, k))                          # and never wander
        f, s.life = turning(TR["steer"]), []
        for reg, sg in ((2, 1), (3, -1)):
            m = np.where(R == reg)[0]
            for s0, p0, s1, p1, bow, amp, w, lag in LIFE[reg]:
                h = s.shape((s0, p0, s1, p1, bow, 1.0, w, 1, .2, .7, 3), S[m], PT.wrap(P[m]))
                j = np.abs(h) > .01
                s.life.append((m[j], h[j] * amp, sg * np.interp(np.arange(T) - lag, np.arange(T), f)))

    @staticmethod
    def shape(q, S, P, ds=0.0, dp=0.0):
        s0, p0, s1, p1, bow, amp, w, sh, r0, r1, reg = q
        s0, s1, p0, p1 = s0 + ds, s1 + ds, p0 + dp, p1 + dp
        ra = .085 if reg > 3 else np.interp(S, [0, .1, PT.LA, PT.LT], [.078, .068, .056, .044])
        a, b = (np.array([s0, p0 * PT.D2R * .085]), np.array([s1, p1 * PT.D2R * .085])) if reg > 3 else (np.array([s0, p0 * PT.D2R * .064]), np.array([s1, p1 * PT.D2R * .058]))
        L = np.linalg.norm(b - a)
        u = (b - a) / L
        x, y = S - a[0], P * PT.D2R * ra - a[1]
        t = (x * u[0] + y * u[1]) / L
        tp = np.clip(t, 0, 1)
        d = -x * u[1] + y * u[0] - bow * PT.D2R * .06 * np.sin(np.pi * tp) - .0016 * np.sin(2 * np.pi * (2.3 * t + r0))
        return amp * taper(t) * ((t > 0) & (t < 1)) * (1 + .22 * np.sin(2 * np.pi * (1.7 * t + r1))) * crest(d, w * (.8 + .4 * tp), sh) * (crook(S) if reg == 2 else 1)

    def add(s, q, S, P, m):
        near = np.zeros(len(m), bool)
        for ds in (-.02, -.01, 0, .01, .02):
            for dp in (-12, 0, 12):
                near |= np.abs(s.shape(q, S[m], P[m], ds, dp)) > 2e-5
        i = m[near]
        s.f.append((q, i, S[i], P[i]))

    def __call__(s, t):
        h = np.zeros(s.n)
        for k, (q, i, S, P) in enumerate(s.f):
            h[i] += s.gain[t, k] * s.shape(q, S, P, s.ds[t, k], s.dp[t, k])
        h = .0085 * np.tanh(h / .0085)                         # where pulls cross they do not pile up
        for i, q, f in s.life:
            h[i] += q * f[t]
        return h


def normals(X, F, L=None, it=0):
    N = np.zeros_like(X)
    fn = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
    for k in range(3):
        for a in range(3):
            N[:, a] += np.bincount(F[:, k], fn[:, a], len(X))
    for _ in range(it):
        N = .4 * N + .6 * (L @ N)
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-15)


def apply(X, g, TR=None, gain=1.0):
    """X (T,n,3); folds deepen a little when the arm is loaded and relax when it is not"""
    from driver_bake import lap
    F = g["F"]
    h = heights(g)
    L = lap(F, X.shape[1])
    # drop the folds where the cloth is already bunched (elbow crease, under the gauntlet)
    out = X
    for t in range(len(X)):
        N = normals(X[t].astype(np.float64), F, L, 4)
        k = gain
        if TR is not None:
            k *= 1 + .10 * np.clip(TR["ay"][t], -1.5, 1.5) + .03 * np.sin(t * .9) * TR["rough"][t]
        out[t] = X[t] + (N * (h * k)[:, None]).astype(np.float32)
    print("folds: max mm", round(float(np.abs(h).max() * 1000), 1), "verts raised over 1 mm", int((h > .001).sum()), flush=True)
    return out
