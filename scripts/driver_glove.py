"""Racing glove rig + grip solver (numpy/scipy). Glove frame: right hand, fingers +Z, back +Y, thumb +X. Returns metres."""
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix, diags
from driver_rig import rot, align

O = np.array([-0.4, -9.35, -16.0])                          # wrist centre in source cm
# finger chains: knuckle (MCP), PIP, DIP, tip in source cm; measured from slices (see finger_axes)
FG = ("index", "middle", "ring", "pinky")


def load(npz):
    d = np.load(npz)
    V = (d["V"] - O) * 0.01
    # the source gauntlet is a flat glove's: round it onto a forearm (smooth oval, same girth), cinched at the wrist, snug over the suit cuff
    z = V[:, 2].copy()
    hx, hy = np.interp(z, *_half(V, 0)), np.interp(z, *_half(V, 1))
    z = np.where(z < -0.018, -0.018 + (z + 0.018) * 1.75, z)  # auto-racing gloves cover the forearm: gauntlet about 11 cm
    V[:, 2] = z
    kz = (-0.119, -0.070, -0.018, 0.004)
    tx, ty = np.interp(z, kz, (0.0403, 0.0385, 0.0345, 0.0385)), np.interp(z, kz, (0.0385, 0.0362, 0.0300, 0.0240))      # 64 mm across the wrist, 75 mm at the hem: no trumpet
    a = np.arctan2(V[:, 1] / hy, V[:, 0] / hx)
    t = sstep(0.018, -0.014, z)
    k = sstep(-0.012, -0.100, z)                              # shallow lengthwise buckles growing towards the hem
    r = 1 + k * (0.026 * np.sin(3 * a + 0.6) + 0.020 * np.sin(5 * a + 2.1 + 25 * z) + 0.010 * np.sin(9 * a + 1.0 - 40 * z))
    V[:, 0] = V[:, 0] * (1 - t) + tx * r * np.cos(a) * t
    V[:, 1] = V[:, 1] * (1 - t) + (ty * r * np.sin(a) + 0.0050 * sstep(-0.005, -0.07, z)) * t
    return V, d["F"], d["UV"]


def _half(V, ax):
    zs = np.linspace(V[:, 2].min(), 0.004, 24)
    h = []
    for q in zs:
        m = np.abs(V[:, 2] - q) < 0.004
        h.append(np.abs(V[m, ax]).max() if m.any() else np.nan)
    h = np.array(h)
    ok = np.isfinite(h)
    return zs[ok], h[ok]


def finger_axes(V):
    """centre line of each finger above the webs, from x-clusters of z slices"""
    out = {k: [] for k in FG}
    for z in np.arange(-0.028, 0.050, 0.004) + 0.16:
        m = abs(V[:, 2] - z) < 0.003
        x = np.sort(V[m, 0])
        if len(x) < 8:
            continue
        cut = np.where(np.diff(x) > 0.0025)[0]
        lo = np.r_[x[0], x[cut + 1]]
        hi = np.r_[x[cut], x[-1]]
        for a, b in zip(lo, hi):
            if b - a < 0.010 or b - a > 0.030:
                continue
            c = (a + b) / 2
            q = m & (V[:, 0] >= a - 1e-6) & (V[:, 0] <= b + 1e-6)
            y = (V[q, 1].min() + V[q, 1].max()) / 2
            if c > 0.040:
                continue                                    # thumb
            k = "index" if c > 0.018 else "middle" if c > -0.012 else "ring" if c > -0.046 else "pinky"
            out[k].append((c, y, z))
    return {k: np.array(v) for k, v in out.items()}


def skeleton(V):
    ax = finger_axes(V)
    tip = {}
    J = {}
    drop = dict(index=0.024, middle=0.024, ring=0.024, pinky=0.032)
    frac = dict(index=(.47, .76), middle=(.46, .75), ring=(.46, .75), pinky=(.47, .75))
    web = -0.034 + 0.16
    for k in FG:
        p = ax[k]
        A = np.c_[p[:, 2], np.ones(len(p))]
        cx = np.linalg.lstsq(A, p[:, 0], rcond=None)[0]
        cy = np.linalg.lstsq(A, p[:, 1], rcond=None)[0]
        f = lambda z: np.array([cx[0] * z + cx[1], cy[0] * z + cy[1], z])
        near = np.hypot(V[:, 0] - (cx[0] * V[:, 2] + cx[1]), V[:, 1] - (cy[0] * V[:, 2] + cy[1])) < 0.011
        zt = V[near, 2].max() - 0.004
        zb = web - drop[k]
        L = zt - zb
        J[k] = np.array([f(zb), f(zb + L * frac[k][0]), f(zb + L * frac[k][1]), f(zt)])
    J["thumb"] = (np.array([[2.2, -9.6, -13.2], [4.35, -9.45, -8.4], [5.45, -9.0, -5.2], [6.25, -8.9, -2.3]]) - O) * 0.01
    return J


BON = ["fore", "palm"] + [f"{k}{i}" for k in ("thumb",) + FG for i in range(3)]


def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def weights(V, J):
    n = len(V)
    W = np.zeros((n, len(BON)))
    ix = {b: i for i, b in enumerate(BON)}
    # which digit owns a vertex: distance to digit polylines, only above the webs / thumb cleft
    D = []
    for k in ("thumb",) + FG:
        P = J[k]
        d = np.full(n, 1e9)
        for a, b in zip(P[:-1], P[1:]):
            t = np.clip(((V - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
            d = np.minimum(d, np.linalg.norm(V - a - t[:, None] * (b - a), axis=1))
        D.append(d)
    D = np.array(D).T
    own = D.argmin(1)
    web = -0.034 + 0.16
    dig = np.zeros((n, 5))
    srt = np.sort(D, 1)
    for j, k in enumerate(("thumb",) + FG):
        P = J[k]
        u = P[1] - P[0]
        L = np.linalg.norm(u)
        u = u / L
        s = (V - P[0]) @ u
        if k == "thumb":
            g = sstep(-0.004, 0.030, s) * sstep(0.034, 0.018, D[:, 0]) * sstep(-0.004, 0.012, D[:, 1:].min(1) - D[:, 0] + 0.004)
            hard = (V[:, 0] > 0.044) & (s > 0.035)
            g = np.where(hard, 1.0, g)
        else:
            g = sstep(-0.012, 0.012, s) * sstep(-0.006, 0.006, np.min(np.delete(D, j, 1), 1) - D[:, j] + 0.002)
            g = np.where((V[:, 2] > web + 0.003) & (own == j), 1.0, np.where(V[:, 2] > web + 0.003, 0.0, g))
        dig[:, j] = g
    tot = dig.sum(1)
    over = tot > 1
    dig[over] /= tot[over, None]
    W[:, ix["palm"]] = 1 - dig.sum(1)
    for j, k in enumerate(("thumb",) + FG):
        P = J[k]
        seg = [np.linalg.norm(P[i + 1] - P[i]) for i in range(3)]
        # arc-length coordinate along the straight rest digit
        u = (P[3] - P[0]) / np.linalg.norm(P[3] - P[0])
        s = (V - P[0]) @ u
        h = 0.0075
        a = sstep(seg[0] - h, seg[0] + h, s)
        b = sstep(seg[0] + seg[1] - h, seg[0] + seg[1] + h, s)
        W[:, ix[k + "0"]] = dig[:, j] * (1 - a)
        W[:, ix[k + "1"]] = dig[:, j] * a * (1 - b)
        W[:, ix[k + "2"]] = dig[:, j] * b
    f = sstep(0.012, -0.022, V[:, 2])
    W *= (1 - f)[:, None]
    W[:, 0] += f
    return W / W.sum(1, keepdims=True)


def fk(J, ang, wrist=np.eye(3)):
    """ang: dict digit -> (flex0, spread, flex1, flex2) rad; thumb -> (rx, ry, rz, flex1, flex2). Returns bone transforms in palm frame."""
    T = {"palm": np.c_[np.eye(3), np.zeros(3)], "fore": np.c_[wrist, np.zeros(3)]}
    for k in FG:
        P = J[k]
        d = (P[3] - P[0]) / np.linalg.norm(P[3] - P[0])
        ax = np.cross([0, 1, 0], d)
        ax /= np.linalg.norm(ax)
        f0, sp, f1, f2 = ang[k]
        up = np.cross(d, ax)
        R0 = rot(ax, f0) @ rot(up, sp)
        p = P[0]
        T[k + "0"] = np.c_[R0, p - R0 @ P[0]]
        p1 = R0 @ (P[1] - P[0]) + p
        R1 = R0 @ rot(ax, f1)
        T[k + "1"] = np.c_[R1, p1 - R1 @ P[1]]
        p2 = R1 @ (P[2] - P[1]) + p1
        R2 = R1 @ rot(ax, f2)
        T[k + "2"] = np.c_[R2, p2 - R2 @ P[2]]
    P = J["thumb"]
    rx, ry, rz, f1, f2 = ang["thumb"]
    d = (P[1] - P[0]) / np.linalg.norm(P[1] - P[0])
    R0 = rot([0, 0, 1], rz) @ rot([0, 1, 0], ry) @ rot([1, 0, 0], rx)
    T["thumb0"] = np.c_[R0, P[0] - R0 @ P[0]]
    ax = np.cross(d, [0.0, 1.0, 0.0])
    ax /= np.linalg.norm(ax)                                 # thumb flexes across the palm
    ax = rot(d, -0.9) @ ax
    p1 = R0 @ (P[1] - P[0]) + P[0]
    R1 = R0 @ rot(ax, -f1)
    T["thumb1"] = np.c_[R1, p1 - R1 @ P[1]]
    p2 = R1 @ (P[2] - P[1]) + p1
    R2 = R1 @ rot(ax, -f2)
    T["thumb2"] = np.c_[R2, p2 - R2 @ P[2]]
    return np.array([T[b] for b in BON])


def lap(F, n):
    i = np.r_[F[:, 0], F[:, 1], F[:, 2]]
    j = np.r_[F[:, 1], F[:, 2], F[:, 0]]
    A = coo_matrix((np.ones(len(i) * 2), (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
    A.data[:] = 1
    return diags(1 / np.asarray(A.sum(1)).ravel()) @ A


def vnormals(V, F):
    N = np.zeros_like(V)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-15)


class DeltaMush:
    """smooth skinning that keeps volume at bent joints"""

    def __init__(self, V, F, it=14):
        self.F, self.it = F, it
        self.L = lap(F, len(V))
        S = self.smooth(V)
        self.e = self.fr(S)
        self.d = np.einsum("nij,nj->ni", np.transpose(self.e, (0, 2, 1)), V - S)

    def smooth(self, V):
        S = V.copy()
        for _ in range(self.it):
            S = S + 0.6 * (self.L @ S - S)
        return S

    def fr(self, S):
        N = vnormals(S, self.F)
        nb = self.L @ S - S
        t = np.zeros_like(S)
        nx = np.asarray(self.L.indptr)
        first = self.L.indices[nx[:-1]]
        t = S[first] - S
        t -= N * (t * N).sum(1, keepdims=True)
        t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-15
        return np.stack([t, np.cross(N, t), N], axis=2)

    def __call__(self, P):
        S = self.smooth(P)
        return S + np.einsum("nij,nj->ni", self.fr(S), self.d)


def skin(V, W, T):
    out = np.zeros_like(V)
    for b in range(len(T)):
        w = W[:, b]
        m = w > 1e-5
        out[m] += w[m, None] * (V[m] @ T[b, :, :3].T + T[b, :, 3])
    return out


_GRIP = {}


def load_grip(npz="driver/grip.npz"):
    if npz not in _GRIP:
        d = np.load(npz)
        _GRIP[npz] = {k: d[k] for k in d.files}
    return _GRIP[npz]


def lock_weight(g, s, steer):
    """0 = neutral grip, 1 = right hand rolled on the rim at full right lock"""
    if s != "R" or "RK_R" not in g:
        return 0.0
    return float(sstep(9.0, -float(g["RK_steer"]), -steer))


def hand_at(g, s, steer):
    """hand orientation and wrist point in the wheel frame for this steering angle"""
    w = lock_weight(g, s, steer)
    R, o = g[s + "_R"], g[s + "_o"]
    if w <= 0:
        return R, o
    from scipy.spatial.transform import Rotation as Ro
    d = Ro.from_matrix(R.T @ g["RK_R"]).as_rotvec()
    R2 = R @ Ro.from_rotvec(d * w).as_matrix()
    k = np.array([-0.006, -0.0315, 0.0911])                   # the palm's contact patch is the pivot
    p = (R @ k + o) * (1 - w) + (g["RK_R"] @ k + g["RK_o"]) * w
    return R2, p - R2 @ k


class Hands:
    """gloves rigid with the wheel, cuffs bent to follow the forearms"""

    def __init__(self, npz="driver/grip.npz"):
        g = load_grip(npz)
        self.g = g
        self.F, self.FL, self.UV = g["F"], g["FL"], g["UV"]
        V = g["rest"]
        self.V, self.W = V, g["W"]
        self.J = {k[2:]: g[k] for k in g if k.startswith("J_")}
        self.dm = DeltaMush(V, self.F, 10)
        self.base = {}
        for s in ("R", "L", "RK"):
            if s + "_x" not in g:
                continue
            x = g[s + "_x"]
            a = x[6:]
            ang = {k: tuple(a[4 * i:4 * i + 4]) for i, k in enumerate(FG)}
            ang["thumb"] = tuple(a[16:21])
            self.base[s] = ang
            P0 = self.dm(skin(V, self.W, fk(self.J, ang)))
            # correction the grip solver applied after skinning (contact projection), in the glove frame
            R, o = g[s + "_R"], g[s + "_o"]
            loc = (g[s + "_V"] - o) @ R
            if s == "L":
                loc = loc * np.array([-1.0, 1, 1])
            self.base[s + "c"] = loc - P0

    def __call__(self, steer, elbow, fingers=None):
        """steer deg; elbow: dict side->3D elbow (car frame); fingers: dict side -> {digit: (angles, weight)} -> dict side -> verts (car frame)"""
        g = self.g
        c, M = g["c"], g["M"]
        Rs = rot(M[:, 2], np.radians(steer))
        out = {}
        for s in "RL":
            Rh, oh = hand_at(g, s, steer)
            lw = lock_weight(g, s, steer)
            R = Rs @ M @ Rh
            o = Rs @ (M @ oh) + c
            d = o - elbow[s]
            d = R.T @ (d / np.linalg.norm(d))                  # forearm axis in the glove frame
            if s == "L":
                d = d * np.array([-1.0, 1, 1])
            Rw = align(np.array([0, 0, 1.0]), d)
            ang, off, corr = self.base[s], np.zeros(len(self.V)), self.base[s + "c"]
            if lw > 0:
                ang = {k: tuple(np.asarray(ang[k]) * (1 - lw) + np.asarray(self.base["RK"][k]) * lw) for k in ang}
                corr = corr * (1 - lw) + self.base["RKc"] * lw
            rest_ang = ang
            if fingers and fingers.get(s):
                ang = dict(ang)
                for k, (a_, w_) in fingers[s].items():
                    ang[k] = tuple(np.asarray(rest_ang[k]) * (1 - w_) + np.asarray(a_) * w_)
                    off = np.maximum(off, w_ * self.W[:, [BON.index(k + str(i)) for i in range(3)]].sum(1))
            P = self.dm(skin(self.V, self.W, fk(self.J, ang, Rw))) + corr * (self.W[:, :1] < .5) * (1 - np.clip(off, 0, 1))[:, None]
            if s == "L":
                P = P * np.array([-1.0, 1, 1])
            out[s] = P @ R.T + o
        return out


class Hem:
    """turned hem of the gauntlet: extra rings along the open edge give the cloth visible thickness (topology fixed, positions per frame)"""

    def __init__(self, F, UV):
        E = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]
        U = np.r_[UV[:, [0, 1]], UV[:, [1, 2]], UV[:, [2, 0]]]
        key = np.sort(E, 1)
        o = np.lexsort((key[:, 1], key[:, 0]))
        k = key[o]
        same = np.r_[False, (k[1:] == k[:-1]).all(1)] | np.r_[(k[1:] == k[:-1]).all(1), False]
        b = o[~same]
        nxt = {int(E[i, 0]): (int(E[i, 1]), U[i]) for i in b}
        # longest loop
        best, seen = [], set()
        for s in nxt:
            if s in seen:
                continue
            L, v = [], s
            while v in nxt and v not in seen:
                seen.add(v)
                L.append(v)
                v = nxt[v][0]
            if len(L) > len(best):
                best = L
        self.loop = np.array(best)
        self.n = len(best)
        self.u = np.array([nxt[v][1] for v in best])           # (n,2,2) uv of the edge v -> next
        self.off = ((.0004, -.0012), (-.0004, -.0024), (-.0016, -.0022), (-.0022, .0060), (-.0020, .0200))   # (along normal, towards the hand)
        n, F2, U2 = self.n, [], []
        for r in range(len(self.off)):
            for j in range(n):
                q = (j + 1) % n
                a0, a1 = (-1 - j, -1 - q) if r == 0 else ((r - 1) * n + j, (r - 1) * n + q)
                b0, b1 = r * n + j, r * n + q
                F2 += [(a1, a0, b0), (a1, b0, b1)]
                u0, u1 = self.u[j]
                U2 += [(u1, u0, u0), (u1, u0, u1)]
        self.F2, self.U2 = np.array(F2), np.array(U2)

    def topology(self, F, UV, nv):
        f = self.F2
        f = np.where(f < 0, self.loop[np.clip(-1 - f, 0, self.n - 1)], f + nv)
        return np.r_[F, f], np.r_[UV, self.U2]

    def __call__(self, P, F):
        N = vnormals(P, F)[self.loop]
        X = P[self.loop]
        c = X.mean(0)
        a = P.mean(0) - c
        a /= np.linalg.norm(a)
        return np.concatenate([P] + [X + N * h + a * d for h, d in self.off])
