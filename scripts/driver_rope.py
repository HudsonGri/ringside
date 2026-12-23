"""small position-based rope for the intercom leads: ends driven, seat / yoke as colliders, inertial forces of the car"""
import numpy as np


class OneSided:
    """signed height over the outer face of an open sheet (strap, suit): a cable that touches it stays on the outside"""
    def __init__(s, V, F, lift=0.0, r=.045):
        from driver_contact import Mesh
        s.F, s.m, s.lift, s.r = F, Mesh(V, F, False), lift, r
        s.normals(V)

    def normals(s, V):
        F = s.F
        n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        s.n = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)

    def move(s, V):
        s.m.move(V)
        s.normals(V)

    def __call__(s, p):
        d, q, f = s.m.dist(p, s.r)
        k, a = f >= 0, np.abs(d)
        h = ((p - q) * s.n[np.maximum(f, 0)]).sum(1)
        return np.where(k & (np.abs(h) > .6 * a), h - s.lift, np.where(k, a, s.r))


class Rope:
    def __init__(s, P, length=None, r=.006, clamp=(2, 2), sdf=(), stiff=.35, ray=None, stiff2=0.0, h=None, pins=()):
        s.x = np.asarray(P, float).copy()
        n = len(s.x)
        L = np.linalg.norm(np.diff(s.x, axis=0), axis=1).sum() if length is None else length
        s.h = np.full(n - 1, L / (n - 1)) if h is None else np.asarray(h, float)
        s.k2 = stiff2
        s.v = np.zeros_like(s.x)
        s.r, s.c, s.sdf, s.k = r, clamp, sdf, stiff
        s.ray = ray                                            # callable(origins, unit directions) -> distance: stops nodes from tunnelling through thin shells
        s.free = np.ones(n, bool)
        s.free[: clamp[0]] = False
        s.free[n - clamp[1]:] = False
        for i in pins:                                         # held by a clip
            s.free[i] = False

    def frame(s, A, B, acc, sub=16, dt=.04, it=14, damp=3.2):
        """A, B: (clamp,3) target positions of the driven ends at the end of the frame; acc: total specific force (gravity + inertia)"""
        a0, b0 = s.x[: s.c[0]].copy(), s.x[len(s.x) - s.c[1]:].copy()
        h = dt / sub
        w = s.free.astype(float)
        for q in range(sub):
            t = (q + 1) / sub
            p = s.x + (s.v * np.exp(-damp * h) * h + np.asarray(acc) * h * h) * w[:, None]
            p[: s.c[0]] = a0 * (1 - t) + np.asarray(A) * t
            p[len(p) - s.c[1]:] = b0 * (1 - t) + np.asarray(B) * t
            for _ in range(it):
                for o in (0, 1):
                    i = np.arange(o, len(p) - 1, 2)
                    d = p[i + 1] - p[i]
                    l = np.linalg.norm(d, axis=1)
                    ws = w[i] + w[i + 1]
                    g = np.where(ws > 0, (l - s.h[i]) / (l * np.maximum(ws, 1e-9) + 1e-12), 0)[:, None] * d
                    p[i] += g * w[i, None]
                    p[i + 1] -= g * w[i + 1, None]
                m = (p[:-2] + p[2:]) / 2 - p[1:-1]              # bending: pull towards the chord
                m = m * min(s.k * .25, .33)                     # the neighbours take the reaction, so a clamped end also holds its direction
                p[1:-1] += m * w[1:-1, None]
                p[:-2] -= .5 * m * w[:-2, None]
                p[2:] -= .5 * m * w[2:, None]
                if s.k2:
                    m = ((p[:-4] + p[4:]) / 2 - p[2:-2]) * s.k2
                    p[2:-2] += m * w[2:-2, None]
                    p[:-4] -= .5 * m * w[:-4, None]
                    p[4:] -= .5 * m * w[4:, None]
            for f in s.sdf:
                d = f(p)
                k = (d < s.r) & s.free
                if k.any():
                    e = 1e-3
                    gr = np.stack([(f(p[k] + np.eye(3)[i] * e) - f(p[k] - np.eye(3)[i] * e)) for i in range(3)], 1)
                    gr /= np.linalg.norm(gr, axis=1, keepdims=True) + 1e-12
                    p[k] += gr * np.clip(s.r - d[k], 0, .004)[:, None]
            if s.ray is not None:
                D = p - s.x
                L = np.linalg.norm(D, axis=1)
                k = s.free & (L > 1e-6)
                if k.any():
                    t = s.ray(s.x[k], D[k] / L[k, None])
                    b = t < L[k] + s.r * .6
                    i = np.where(k)[0][b]
                    p[i] = s.x[i] + D[i] / L[i, None] * np.maximum(t[b] - s.r * .6, 0)[:, None]
                # segments must not straddle the shell either: a node whose neighbour is across a wall steps back
                e = p[1:] - p[:-1]
                l = np.linalg.norm(e, axis=1)
                t = s.ray(p[:-1], e / (l[:, None] + 1e-12))
                x = np.where(t < l)[0]
                for i in x:
                    for q in (i, i + 1):
                        if s.free[q]:
                            p[q] = s.x[q]
            s.v = np.clip((p - s.x) / h, -4, 4)
            s.x = p
        return s.x.copy()
