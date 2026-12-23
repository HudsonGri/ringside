"""Firm folds for the stiff sleeves: one fixed shape that stands still on the arm, laid onto a finished cache. The movement of the old version is kept exactly: X_new = X_old + M(t) D, with M the motion of the
bones under every point (driver_ride) and D one displacement for the whole film, worked out on the mean shape of the sleeve.
Three-layer Nomex: few folds, 6 to 12 mm deep, round crest, one steep and one gentle flank, tight valley; flat panels between them, a blunt elbow with two facets.
python driver_shape.py v16 v18 [gloves=v17]"""
import os
import shutil
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import driver_pattern as PT
from driver_head import sst
from driver_pattern import LA, LT

ROOT = Path("out/driver_cache")
HM = LT - .100
# a fold = points of its crest (S in m along the sleeve, PH in deg round it: 0 outside, 90 top; height mm, width mm), side = which flank is the steep one
RIGHT = [
    (+1, [(.268, 112, 6, 8.5), (.246, 60, 10, 9), (.226, 24, 9, 10.5), (.212, -6, 5.5, 12), (.204, -30, 0, 12)]),      # three run together in the crook, over the upper arm
    (+1, [(.256, 120, 5, 8.5), (.212, 66, 9, 9.5), (.184, 32, 8, 11.5), (.158, 6, 5, 13), (.140, -14, 0, 14)]),
    (+1, [(.240, 126, 4, 9), (.172, 74, 6, 11), (.138, 52, 5, 13), (.108, 36, 0, 14)]),
    (-1, [(.290, 118, 6, 8), (.312, 84, 9, 9), (.318, 50, 7.5, 10), (.308, 16, 4, 11), (.300, -8, 0, 11)]),            # one round the forearm, one that leaves the crook along it
    (-1, [(.312, 126, 5, 8.5), (.338, 98, 8, 10), (.366, 68, 7.5, 11), (.391, 40, 6, 12), (.408, 12, 2.5, 12), (.414, -8, 0, 12)]),
    (-1, [(.4150, 14, 0, 6.5), (.4140, 44, 6, 7), (.4125, 80, 9, 7.5), (.4095, 118, 8, 8), (.412, 160, 4, 8), (.416, 205, 0, 8)]),            # slack above the gauntlet: a ring and a second one that leaves it on the outside
    (-1, [(.4030, 44, 0, 7.5), (.3965, 66, 7, 8), (.3890, 94, 9.5, 9), (.3820, 124, 7, 9), (.377, 158, 0, 9)]),
    (-1, [(.036, 52, 3, 11), (.085, 37, 9, 11.5), (.140, 15, 10.5, 12), (.194, -9, 8, 12), (.240, -26, 0, 12)]),    # pull from the shoulder cap to the elbow, and a weaker one below it
    (-1, [(.060, -20, 0, 12), (.105, -32, 4.5, 12), (.160, -44, 5, 13), (.210, -54, 0, 13)]),
]
LEFT = [(sd, [(s, p, a * .74, w * .88) for s, p, a, w in q]) for sd, q in RIGHT[:7]]
FOLDS = {2: RIGHT, 3: LEFT}
# flat panels: PH at S = .05, .15, .25 (upper arm) or .30, .36, .42 (forearm), how much is taken off (mm)
PANELS = {2: [("upper", (84, 58, 34), 6.0), ("upper", (4, -22, -48), 6.0), ("upper", (180, 180, 180), 8.0), ("fore", (66, 66, 66), 3.0), ("fore", (180, 185, 190), 6.0)],
          3: [("upper", (180, 180, 180), 5.0), ("fore", (110, 110, 110), 2.5), ("fore", (180, 180, 180), 3.0)]}
# two spots of the crook where a valley touches the layer beside it: drawn smooth (piece, S, PH, reach in S, reach in PH, steps)
CALM = [(2, .209, 46, .013, 17, 16), (2, .330, 76, .012, 19, 22), (2, .352, 74, .012, 18, 6), (2, .250, 28, .016, 22, 28)]
# how much of the folds is used (v19: the cloth has to look rigid): share of the height per sleeve; the crook of the elbow and the slack above the gauntlet keep all of it,
# the fold that hangs over below the elbow seam of the right sleeve gets less, it threw a black shadow like a loose bag
SHARE, HANG = {2: .75, 3: .80}, .55
_G = {}


def share(S, P, r):
    crook = sst(LA - .088, LA - .055, S) * sst(LA + .090, LA + .058, S) * sst(18, 42, P) * sst(205, 180, P)
    slack = sst(.372, .387, S)
    g = SHARE[r] + (1 - SHARE[r]) * np.maximum(crook, slack)
    if r == 2:
        o = np.exp(-((S - .208) / .046) ** 4 - ((P + 14) / 30) ** 4) * (1 - crook)
        g = g * (1 - o) + HANG * o
    return g


def arc(S, P):
    return P * PT.D2R * np.interp(S, [0, .1, LA, LT], [.078, .068, .056, .044])


def fold(S, P, side, pts):
    from scipy.interpolate import PchipInterpolator
    from scipy.spatial import cKDTree
    q = np.array(pts, float)
    c = .5 * (q[:, 1].min() + q[:, 1].max())
    P = c + PT.wrap(P - c)
    u = np.r_[0, np.cumsum(np.hypot(np.diff(q[:, 0]), np.diff(arc(q[:, 0], q[:, 1]))))]
    v = np.linspace(0, u[-1], 500)
    f = PchipInterpolator(u, q)(v)
    C = np.c_[f[:, 0], arc(f[:, 0], f[:, 1])]
    T = np.gradient(C, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    X = np.c_[S, arc(S, P)]
    _, i = cKDTree(C).query(X)
    e = X - C[i]
    d = side * (T[i, 0] * e[:, 1] - T[i, 1] * e[:, 0])
    along = np.abs((T[i] * e).sum(1))                           # beyond the ends of the crest
    amp, w = np.maximum(f[i, 2], 0) * 1e-3, f[i, 3] * 1e-3
    ws, wg, k = .90 * w, 1.75 * w, .36
    x = np.where(d > 0, d / ws, -d / wg)
    tent = np.clip((np.sqrt(k * k + 1) - np.sqrt(k * k + x * x)) / (np.sqrt(k * k + 1) - k), 0, None)
    deep = .56 * np.exp(-((d - 1.12 * ws) / (.36 * ws)) ** 2) + .14 * np.exp(-((-d - 1.12 * wg) / (.40 * wg)) ** 2)
    g = amp * np.exp(-(along / .006) ** 2)
    return g * tent, g * deep


def heights(S, P, reg):
    h = np.zeros(len(S))
    for r, L in FOLDS.items():
        m = np.where(reg == r)[0]
        a, b = zip(*[fold(S[m], P[m], *q) for q in L])
        up, dn = np.sum(np.array(a) ** 4, 0) ** .25, np.sum(np.array(b) ** 3, 0) ** (1 / 3)
        h[m] = (up - dn * np.exp(-up / .003)) * share(S[m], P[m], r)
    return h


def old_waves(g):
    """the broad soft waves of driver_folds that are already in the cloth: the new folds take their place"""
    import driver_folds as FO
    z = np.load("driver/track.npz")
    o = FO.Living(g, {k: z[k] for k in ("steer", "ay")})
    o.gain, o.life = np.ones_like(o.gain), []
    return o(0)


def normals(X, F, L, it):
    n = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
    N = np.zeros_like(X)
    for k in range(3):
        for a in range(3):
            N[:, a] += np.bincount(F[:, k], n[:, a], len(X))
    for _ in range(it):
        N = .4 * N + .6 * (L @ N)
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-15)


def room(A, g, F, L, frames=(0, 135, 195, 293, 340, 372, 399, 424)):
    """how much air there is above (first column) and beneath the cloth (second) before another layer of the bent sleeve begins, the least of several postures"""
    from driver_contact import Mesh
    m = np.where((g["reg"] == 2) | (g["reg"] == 3))[0]
    best = np.full((len(g["S"]), 2), .05)
    for t in frames:
        X = np.asarray(A[t]).astype(float)
        N = normals(X, F, L, 8)
        M = Mesh(X, F, False)
        for k, sg in enumerate((1, -1)):
            c = M.cross(X[m] + sg * N[m] * .0008, X[m] + sg * N[m] * .048)
            best[m, k] = np.minimum(best[m, k], np.where(c >= 0, c + .0008, .05))
    e = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]
    for _ in range(3):                                          # the tightest spot counts for its neighbours too
        q = best.copy()
        for k in (0, 1):
            np.minimum.at(q[:, k], e[:, 0], best[e[:, 1], k])
            np.minimum.at(q[:, k], e[:, 1], best[e[:, 0], k])
        best = q
    for _ in range(5):
        best = .5 * best + .5 * (L @ best)
    return best


def soft(e, t=.0011):
    return t * np.logaddexp(0, e / t)


def panels(X, S, P, reg, J):
    """planes cut a little off the round tube: cloth between two folds lies flat"""
    Y = X.copy()
    for r, L in PANELS.items():
        s = "R" if r == 2 else "L"
        m = np.where(reg == r)[0]
        for part, ph, c in L:
            a, b, gs = (J["sho" + s], J["elb" + s], np.arange(.03, .271, .01)) if part == "upper" else (J["elb" + s], J["wri" + s], np.arange(.285, .431, .01))
            ax = (b - a) / np.linalg.norm(b - a)
            v = Y[m] - a
            v = v - (v @ ax)[:, None] * ax
            want = np.interp(gs, (.05, .15, .25) if part == "upper" else (.30, .36, .42), ph)
            N = []
            for g, w in zip(gs, want):
                k = np.exp(-((S[m] - g) / .008) ** 2 - (PT.wrap(P[m] - w) / 10) ** 2)
                q = (v * k[:, None]).sum(0)
                N.append(q / np.linalg.norm(q))
            N = np.array(N)
            sup = np.array([np.percentile((v @ n)[np.abs(S[m] - g) < .012], 98.5) for g, n in zip(gs, N)])
            from scipy.ndimage import gaussian_filter1d
            N, sup = gaussian_filter1d(N, 1.5, axis=0), gaussian_filter1d(sup, 2.0)
            n = np.stack([np.interp(S[m], gs, N[:, i]) for i in range(3)], 1)
            n /= np.linalg.norm(n, axis=1, keepdims=True)
            on = sst(gs[0], gs[0] + .03, S[m]) * sst(gs[-1] + .004, gs[-1] - .022, S[m])
            Y[m] -= n * (soft((v * n).sum(1) - np.interp(S[m], gs, sup) + c * 1e-3) * on)[:, None]
    return Y


def elbow(X, S, P, reg, J, F, L):
    """blunt: the hard crease stops before the tip, the tip becomes two facets"""
    Y = X.copy()
    for r, s in ((2, "R"), (3, "L")):
        q = np.abs(PT.wrap(P + 16))
        w = ((reg == r) * sst(LA - .060, LA - .028, S) * sst(LA + .050, LA + .018, S) * sst(76, 40, q))[:, None]
        for _ in range(44):
            Y = Y + .6 * w * (L @ Y - Y)
        Y = Y + normals(Y, F, L, 6) * .0034 * w
        c = J["elb" + s]
        for s0, p0, cut in ((LA + .002, -26, 6.0), (LA - .034, 4, 3.2), (LA + .034, -44, 3.0)):
            k = (reg == r) * np.exp(-((S - s0) / .008) ** 2 - (PT.wrap(P - p0) / 9) ** 2)
            n = (Y * k[:, None]).sum(0) / k.sum() - c
            n /= np.linalg.norm(n)
            on = (reg == r) * sst(LA - .080, LA - .050, S) * sst(LA + .080, LA + .050, S)
            e = (Y - c) @ n
            Y = Y - n * (soft(e - e[on > .9].max() + cut * 1e-3, .0009) * on)[:, None]
    return Y


def refine(F, UV, sel, n):
    """split the chosen triangles in four and close the seam to the others; new points sit on the edges a-b"""
    e = np.sort(np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1), 2).astype(np.int64)
    key = e[..., 0] * n + e[..., 1]
    mk = np.unique(key[sel])
    i = np.minimum(np.searchsorted(mk, key), len(mk) - 1)
    hit = mk[i] == key
    mid, c = np.where(hit, n + i, -1), hit.sum(1)
    um = (UV + UV[:, [1, 2, 0]]) / 2
    f, u, src = [F[c == 0]], [UV[c == 0]], [np.where(c == 0)[0]]

    def add(rows, corners, uvs):
        f.append(np.stack(corners, 1)), u.append(np.stack(uvs, 1)), src.append(rows)

    r = np.where(c == 3)[0]
    v, m, a, b = F[r], mid[r], UV[r], um[r]
    for p, q in (((v[:, 0], m[:, 0], m[:, 2]), (a[:, 0], b[:, 0], b[:, 2])), ((m[:, 0], v[:, 1], m[:, 1]), (b[:, 0], a[:, 1], b[:, 1])),
                 ((m[:, 2], m[:, 1], v[:, 2]), (b[:, 2], b[:, 1], a[:, 2])), ((m[:, 0], m[:, 1], m[:, 2]), (b[:, 0], b[:, 1], b[:, 2]))):
        add(r, p, q)
    for k in range(3):
        o = [k, (k + 1) % 3, (k + 2) % 3]
        r = np.where((c == 1) & hit[:, k])[0]
        v, m, a, b = F[r][:, o], mid[r, k], UV[r][:, o], um[r, k]
        add(r, (v[:, 0], m, v[:, 2]), (a[:, 0], b, a[:, 2]))
        add(r, (m, v[:, 1], v[:, 2]), (b, a[:, 1], a[:, 2]))
        r = np.where((c == 2) & ~hit[:, (k + 2) % 3])[0]        # the edge from the third to the first corner stays whole
        v, m, a, b = F[r][:, o], mid[r][:, o], UV[r][:, o], um[r][:, o]
        add(r, (m[:, 0], v[:, 1], m[:, 1]), (b[:, 0], a[:, 1], b[:, 1]))
        add(r, (v[:, 0], m[:, 0], m[:, 1]), (a[:, 0], b[:, 0], b[:, 1]))
        add(r, (v[:, 0], m[:, 1], v[:, 2]), (a[:, 0], b[:, 1], a[:, 2]))
    return np.concatenate(f), np.concatenate(u), np.concatenate(src), mk // n, mk % n


def between(X, a, b, N):
    """points half way along the edges, lifted onto the curved surface"""
    d = X[b] - X[a]
    return (X[a] + X[b]) / 2 - ((d * N[a]).sum(1)[:, None] * N[a] - (d * N[b]).sum(1)[:, None] * N[b]) / 8


def fine(g):
    """the parts of both sleeves that the lens sees at half the mesh size"""
    from driver_finish import lap, visible_faces
    S, P, reg, F = g["S"], (np.degrees(g["PH"]) + 180) % 360 - 180, g["reg"], g["F"]
    n = len(S)
    vis = np.zeros(len(F), bool)
    vis[visible_faces(g)] = True
    on = (reg == 2) & (S > .030) & (S < HM + .004) & (P > -74) & (P < 136) | (reg == 3) & (S > .295) & (S < HM + .004) & (np.abs(PT.wrap(P - 120)) < 95)
    f, uv, src, a, b = refine(F, np.load("driver/garment_uv.npz")["UV"].reshape(-1, 3, 2), on[F].all(1) & vis, n)
    pm = PT.wrap(P[a] + .5 * PT.wrap(P[b] - P[a]))
    q = dict(F=f, UV=uv, vis=vis[src], a=a, b=b, S=np.r_[S, (S[a] + S[b]) / 2], P=np.r_[P, pm], reg=np.r_[reg, reg[a]], n=n)
    q["L"] = lap(f, n + len(a))
    return q


def mend(Z, F, L, on, rounds=6):
    """where a deep valley folded triangles over, the cloth is drawn smooth again"""
    f = np.where(on[F].all(1))[0]
    E = F[f]
    for k in range(rounds):
        n = np.cross(Z[E[:, 1]] - Z[E[:, 0]], Z[E[:, 2]] - Z[E[:, 0]])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-15
        N = normals(Z, F, L, 5)
        bad = (n * N[E].mean(1)).sum(1) < .35
        if not bad.any():
            break
        w = np.zeros(len(Z))
        w[np.unique(E[bad])] = 1
        for _ in range(4):
            w = np.maximum(w, np.minimum(1, 2.2 * (L @ w)))
        for _ in range(3):
            w = .5 * w + .5 * (L @ w)
        w = (w * on)[:, None]
        for _ in range(10):
            Z = Z + .6 * w * (L @ Z - Z)
    print("mended: rounds", k, "folded triangles left", int(bad.sum()), flush=True)
    return Z


def shape(X, g, J, L, Q, extra=None, air=None):
    """displacement of every point of the refined mesh Q against the plain mean shape X (new points: against the middle of their edge)"""
    S, P, reg, F = g["S"], (np.degrees(g["PH"]) + 180) % 360 - 180, g["reg"], g["F"]
    a, b = Q["a"], Q["b"]
    mix = lambda q: np.concatenate([q, (q[a] + q[b]) / 2])
    Y = elbow(panels(X, S, P, reg, J), S, P, reg, J, F, L)
    N0, N1 = normals(X, F, L, 1), normals(Y, F, L, 1)
    X0 = np.concatenate([X, between(X, a, b, N0)])              # old surface on the refined mesh
    Y0 = np.concatenate([Y, between(Y, a, b, N1)])
    S, P, reg, F, Lf = Q["S"], Q["P"], Q["reg"], Q["F"], Q["L"]
    arm = (reg == 2) | (reg == 3)
    h = heights(S, P, reg) - mix(old_waves(g)) * arm
    for _ in range(5):
        h = .5 * h + .5 * (Lf @ h)
    N = mix(normals(Y, g["F"], L, 14))
    for _ in range(4):
        N = .4 * N + .6 * (Lf @ N)
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    D = (Y0 + N * h[:, None] - X0) * (arm * sst(.022, .046, S) * sst(HM - .0015, HM - .0065, S))[:, None]
    for _ in range(2):
        D = .5 * D + .5 * (Lf @ D)
    if air is not None:                                         # layers that lie on each other in the crook do not pass through each other
        N = mix(normals(X, g["F"], L, 8))
        N /= np.linalg.norm(N, axis=1, keepdims=True)
        d, w = (D * N).sum(1), mix(air)
        lim = np.maximum(.36 * np.where(d > 0, w[:, 0], w[:, 1]) - .0010, 1e-5)
        for _ in range(6):
            lim = .5 * lim + .5 * (Lf @ lim)
        D = D - N * (d - d * lim / (np.abs(d) ** 4 + lim ** 4) ** .25)[:, None]
    D = mend(X0 + D, F, Lf, arm & (S > .046) & (S < HM - .0065)) - X0
    for r, s0, p0, ds, dp, its in CALM:
        w = ((reg == r) * np.exp(-((S - s0) / ds) ** 2 - (PT.wrap(P - p0) / dp) ** 2))[:, None]
        Z = X0 + D
        for _ in range(its):
            Z = Z + .6 * w * (Lf @ Z - Z)
        D = Z - X0
    if extra is not None:
        D = D + mix(extra)
    return D + X0 - mix(X)


def setup(old):
    import driver_ride as DR
    from driver_finish import lap
    g, z = np.load("driver/garment.npz"), np.load("driver/track.npz")
    g = {k: g[k] for k in g.files}
    L = lap(g["F"], len(g["S"]))
    p = Path("driver/cloth_C.npy")
    if not p.exists():
        np.save(p, DR.cloth_weights(g, L))
    T, ref = z["T"].astype(float), int(np.argmin(np.abs(z["steer"])))
    R = DR.Ride(T, None, None, T[ref], C=np.load(p))
    A = np.memmap(ROOT / old / "DRV_Suit.pc2", "<f4", "r", 32, (len(T), len(g["S"]), 3))
    q = Path("driver/mean_%s.npy" % old)
    if not q.exists():
        np.save(q, np.mean([R.inv(t, np.asarray(A[t]).astype(float)) for t in range(0, len(T), 12)], 0))
    a = np.load("driver/arm_path.npz")
    J = {k + s: a[k + "_" + s][ref].astype(float) for k in ("sho", "elb", "wri") for s in "RL"}
    q2 = Path("driver/room3_%s.npy" % old)
    if not q2.exists():
        np.save(q2, room(A, g, g["F"], L))
    J["air"] = np.load(q2)
    return g, z, L, R, A, np.load(q), J


def place(t, A, R, D, Q, C, m):
    """the cloth of frame t: old position (new points: middle of their edge) + the fixed shape carried by the bones"""
    x = np.asarray(A[t]).astype(float)
    y = np.concatenate([x, (x[Q["a"]] + x[Q["b"]]) / 2])
    y[m] += np.einsum("nij,nj->ni", np.einsum("nb,bij->nij", C[m], R.D[t][..., :3]), D[m])
    return y


def part(a):
    lo, hi, dst = a
    B = np.memmap(dst, "<f4", "r+", 32, _G["to"])
    for t in range(lo, hi):
        B[t] = place(t, *(_G[k] for k in ("A", "R", "D", "Q", "C", "m")))


def main():
    old, new = sys.argv[1:3]
    K = dict(q.split("=", 1) for q in sys.argv[3:])
    g, z, L, R, A, X, J = setup(old)
    Q = fine(g)
    D = shape(X, g, J, L, Q, np.load("driver/shape_extra.npy") if os.path.exists("driver/shape_extra.npy") else None, J["air"])
    np.savez("driver/suit_fine.npz", **{k: Q[k] for k in ("F", "UV", "vis", "a", "b")})
    dst = ROOT / new
    dst.mkdir(exist_ok=True)
    for f in (ROOT / old).glob("*.pc2"):
        o = dst / f.name
        if o.exists():
            o.unlink()
        if f.name.startswith("DRV_Glove") and "gloves" in K:
            shutil.copy2(ROOT / K["gloves"] / f.name, o)
        elif f.name == "DRV_Suit.pc2":
            head = bytearray(f.read_bytes()[:32])
            head[16:20] = np.int32(len(D)).tobytes()
            with open(o, "wb") as w:
                w.write(head)
                w.truncate(32 + len(A) * len(D) * 12)
        else:
            os.link(f, o)
    m = np.where(np.linalg.norm(D, axis=1) > 1e-6)[0]
    _G.update(R=R, A=A, D=D, m=m, Q=Q, C=np.concatenate([R.C, (R.C[Q["a"]] + R.C[Q["b"]]) / 2]), to=(len(A), len(D), 3))
    c = np.linspace(0, len(A), 49).astype(int)
    with get_context("fork").Pool(12) as p:
        p.map(part, [(a, b, dst / "DRV_Suit.pc2") for a, b in zip(c[:-1], c[1:])], chunksize=1)
    print("suit: points", len(D), "visible faces", int(Q["vis"].sum()), "| shape laid on", len(m), "largest mm", round(float(np.linalg.norm(D, axis=1).max() * 1000), 1), "|", len(list(dst.glob("*.pc2"))), "caches in", dst)


if __name__ == "__main__":
    main()
