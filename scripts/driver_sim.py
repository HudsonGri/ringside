"""Dress and drape the suit, then (bake mode) run it through the telemetry. Needs driver/garment.npz, driver/grip.npz.
python driver_sim.py drape out.npz [key=val ...]"""
import sys, time
import numpy as np
import driver_cloth as C
import driver_pose as P
import driver_glove as G
from driver_rig import J, J0, B, BN, SC, LA0, LT0, rot, xf, skin, slim, long_arms, lengthen, narrow
from scipy.spatial.transform import Rotation as Ro, Slerp

RJ = P.RJ
ARG = dict(a.split("=") for a in sys.argv[3:] if "=" in a)
A = lambda k, d: type(d)(float(ARG[k])) if k in ARG else d


def load_body():
    d = np.load("driver_src/male.npz")
    W = np.load("driver_src/weights.npz")["W"].astype(float)
    V = long_arms(slim(d["V"] * SC, W), W)
    F = d["F"]
    # the suit cuff runs inside the glove gauntlet; the hand itself is tucked inside the glove
    for s in "LR":
        e, w = RJ[f"elb.{s}"], RJ[f"wri.{s}"]
        u = (w - e) / np.linalg.norm(w - e)
        L = np.linalg.norm(w - e)
        own = W[:, [BN.index(f"loarm.{s}"), BN.index(f"hand.{s}")]].sum(1)
        t = (V - e) @ u
        c = e + np.clip(t, 0, L)[:, None] * u
        r = V - c
        g = np.clip((t - (L - 0.10)) / 0.06, 0, 1)
        g = g * g * (3 - 2 * g)
        rr = np.linalg.norm(r, axis=1) + 1e-9
        lim = np.interp(L - t, [0, .018, .070, .125, .150], [.0262, .0262, .0295, .0325, .0400])      # arm, suit cuff and glove gauntlet one inside the other
        lim = np.where(L - t > .150, 9.0, lim)
        k = np.where(rr > lim * .9, (lim * .9 + (rr - lim * .9) * .25) / rr, 1.0)
        hnd = np.clip((t - L) / 0.02, 0, 1)
        k = np.minimum(k, 1.0) * (1 - hnd) + 0.5 * hnd
        m = own > 0.5
        V[m] = (c + r * k[:, None])[m]
    return V, F, W


def garment():
    """the suit pattern (driver/garment.npz) laid out on the longer arms; topology, pattern coordinates and uv stay as they are"""
    d = np.load("driver/garment.npz")
    g = {k: d[k] for k in d.files}
    X = g["X"].copy()
    for s, r in (("R", 2), ("L", 3)):
        m = g["reg"] == r
        X[m] = lengthen(X[m], g["S"][m], *(g[f"Q_{k}_{s}"] for k in ("sho", "elb", "wri")))
    g["X"] = narrow(X, ((g["reg"] == 2) | (g["reg"] == 3)).astype(float))
    T = g["dressT"].copy()                                    # arms turn about the drawn-in shoulder joints
    for s in "RL":
        for b in ("uparm", "loarm", "hand"):
            i = BN.index(f"{b}.{s}")
            T[i] = xf(T[i, :, :3], RJ[f"sho.{s}"], RJ[f"sho.{s}"])
    g["dressT"] = T
    return g


def girth(g, r):
    """circumference of a sleeve in the flat pattern along the arm: (S, cm)"""
    X, F, S = g["X"], g["F"][(g["reg"][g["F"]] == r).all(1)], g["S"]
    qs, out = np.arange(.03, LT0 - .015, .01), []
    for q in qs:                                              # length of the level line S = q
        a = S[F] - q
        L = 0.0
        P = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            c = a[:, i] * a[:, j] < 0
            t = np.where(c, a[:, i] / np.where(c, a[:, i] - a[:, j], 1), np.nan)[:, None]
            P.append(X[F[:, i]] * (1 - t) + X[F[:, j]] * t)
        P = np.array(P)
        ok = np.isfinite(P[..., 0]).sum(0) == 2
        for k in np.where(ok)[0]:
            p = P[:, k][np.isfinite(P[:, k, 0])]
            L += np.linalg.norm(p[0] - p[1])
        out.append(L * 100)
    return qs, np.array(out)


GIRTH = ((.03, 44.5), (.08, 42.5), (.15, 40.0), (.22, 36.0), (LA0, 33.5), (LA0 + .05, 31.0), (LA0 + .10, 28.5), (LT0 - .110, 26.0), (LT0 - .080, 23.8), (LT0 - .040, 21.0), (LT0, 17.0))      # cm, from photos of worn suits; the last 85 mm run inside the glove cuff


def local(T):
    """global bone transforms -> pelvis transform + local rotations"""
    Rg = T[:, :, :3]
    out = {}
    for i, n in enumerate(BN):
        p = B[n][2]
        out[n] = Rg[i] if p is None else Rg[BN.index(p)].T @ Rg[i]
    return out


def compose(root_p, L):
    T = {}
    pos = {}
    for n in BN:
        h, t, p = B[n]
        if p is None:
            R = L[n]
            x = root_p
        else:
            R = T[p][0] @ L[n]
            x = T[p][0] @ (RJ[h] - RJ[B[p][0]]) + pos[p]
        T[n] = (R,)
        pos[n] = x
    return np.array([np.c_[T[n][0], pos[n] - T[n][0] @ RJ[B[n][0]]] for n in BN])


def blend(T0, T1, t):
    L0, L1 = local(T0), local(T1)
    i = BN.index("pelvis")
    p0 = T0[i, :, :3] @ RJ["pelvis"] + T0[i, :, 3]
    p1 = T1[i, :, :3] @ RJ["pelvis"] + T1[i, :, 3]
    L = {n: Slerp([0, 1], Ro.from_matrix(np.stack([L0[n], L1[n]])))([t]).as_matrix()[0] for n in BN}
    return compose(p0 * (1 - t) + p1 * t, L)


def smooth(t):
    return t * t * t * (t * (6 * t - 15) + 10)


def fabric(g, edge_seams=True):
    """per-triangle stretch, stiffness multipliers from the pattern coordinates"""
    X, F, tr, S, PH = g["X"], g["F"], g["treg"], g["S"], g["PH"]
    n = len(F)
    wide = {}
    for r in (2, 3):
        q_, c_ = girth(g, r)
        wide[r] = (q_, np.interp(q_, *np.array(GIRTH).T) / c_)
        print("sleeve", r, "pattern girth cm at 5/15/25/35/45 cm", np.interp([.05, .15, .25, .35, .45], q_, c_).round(1), "-> width factor", np.interp([.05, .15, .25, .35, .45], *wide[r]).round(3))
    su, sv, bm, km = np.ones(n), np.ones(n), np.ones(n), np.ones(n)
    s = S[F].mean(1)
    La, Lt = LA0, LT0
    arm = (tr == 2) | (tr == 3)
    su[arm] = 1 + (A("sleeve", 1.0) - 1) * np.clip((s[arm] - 0.02) / 0.10, 0, 1)
    leg = (tr == 4) | (tr == 5)
    su[leg & (s > 0.25)] = 1.09
    c = X[F].mean(1)
    z = c[:, 2] / SC
    # action back, long rise and seat: the suit is cut for sitting and reaching, not for standing
    back = np.clip((-c[:, 1] + 0.01) / 0.06, 0, 1)
    up = (tr < 2)
    sv[up] = 1.03 + back[up] * (A("back", 1.20) - 1.03) * np.clip((z[up] - 1.05) / 0.12, 0, 1)
    su[up] = 1.02 + back[up] * (A("rise", 1.14) - 1.02)
    sv[leg] = 1.07
    seat = leg & (z > 0.62)
    su[seat] = 1.04 + back[seat] * (A("seat", 1.20) - 1.04)
    sv[seat] = 1.09
    for r in (2, 3):
        m_ = tr == r
        sv[m_] = np.interp(s[m_], *wide[r]) * A("girth", 1.0)
    cuff = arm & (s > Lt - 0.060)
    su[cuff] = 1.0
    bm[cuff] = 3
    tor = (tr < 2) | leg
    waist = tor & (z > 1.0) & (z < 1.045)
    sv[waist] = 0.86
    bm[waist] = 6
    col = (tr < 2) & (z > 1.425)
    bm[col] = 14
    sv[col] = 0.97
    import driver_pattern as PT                               # sewn lines: several layers, stiffer and drawn up by the thread
    ds_ = PT.seam_distance(g)
    seam = ds_[F].mean(1) < 0.0042
    bm[seam] = np.maximum(bm[seam], A("seamk", 5.0))
    pull = 1 - A("pull", 0.030)
    su[seam & ~cuff] *= pull
    sv[seam & ~cuff] *= pull
    for r_ in (2, 3):                                         # stretch insert at the elbow: smocked, soft, springs back
        m_ = tr == r_
        q_ = PT.sleeve(s[m_], np.degrees(PH[F[m_, 0]]), PT.radius(r_, s[m_]))
        k_ = (q_["elbow"] > .006) & (q_["strip"] < 0)
        i_ = np.where(m_)[0][k_]
        bm[i_] *= .6
        su[i_] *= 1.03
    return su, sv, bm, km


def thickness(g):
    """distance the cloth keeps from hard parts: more where the shoulder cap is sewn on top of it"""
    import os
    t = np.full(len(g["X"]), A("thick", 0.0022))
    if os.path.exists("driver/cap_mask.npy"):
        t += .0042 * np.load("driver/cap_mask.npy")
    return t


def make_cloth(g, X0=None):
    su, sv, bm, km = fabric(g)
    X = g["X"]
    rest = None
    if A("crumple", 0.0006) > 0:
        Xc = crumple(g, A("crumple", 0.0006))
        rest = lambda H_, X_: dihedral(Xc, H_) * A("rest", 0.35)      # laid-out cloth, not a moulded tube: it hangs
    return C.Cloth(X if X0 is None else X0, g["F"], X_rest=X, dirs=g["D"], stretch_u=su, stretch_v=sv, bmul=bm, kmul=km, restang=rest, rho=A("rho", 0.90), bend=A("bend", 2.0e-4), ku=A("ku", 900.), kv=A("kv", 750.),
                   ks=A("ks", 600.), comp=A("comp", 1.0), thick=thickness(g), self_r=A("selfr", 0.0044))


def dihedral(X, H):
    """signed angle at hinge (opposite a, opposite b, edge c-d), the solver's convention"""
    x1, x2, x3, x4 = (X[H[:, i]] for i in range(4))
    e = x4 - x3
    e = e / np.linalg.norm(e, axis=1, keepdims=True)
    a = np.cross(x1 - x3, x1 - x4)
    b = np.cross(x2 - x4, x2 - x3)
    a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-15
    b /= np.linalg.norm(b, axis=1, keepdims=True) + 1e-15
    return np.arctan2((np.cross(a, b) * e).sum(1), (a * b).sum(1))


class Anchor:
    """cuffs, ankles and collar follow the skin (elastic knit): barycentric attachment to the body in the dress pose"""

    def __init__(self, g, BV0, F, W):
        from scipy.spatial import cKDTree
        X, S, reg = g["X"], g["S"], g["reg"]
        La, Lt = LA0, LT0
        z = X[:, 2] / SC
        arm = (reg == 2) | (reg == 3)
        k = np.zeros(len(X))
        k = np.where(arm & (S > Lt - 0.034), A("pin", 0.30), k)
        k = np.where((reg > 3) & (z < 0.135), 0.3, k)
        k = np.where((reg < 2) & (z > 1.424), 0.16, k)
        self.i = np.where(k > 0)[0]
        self.k = k[self.i]
        c = BV0[F].mean(1)
        ok = np.ones(len(F), bool)
        _, t = cKDTree(c).query(X[self.i])
        a, b, d = BV0[F[t, 0]], BV0[F[t, 1]], BV0[F[t, 2]]
        self.t = t
        self.F = F
        self.loc = self.enc(a, b, d, X[self.i])
        self.side = {s: (arm & (reg == r))[self.i] for s, r in (("R", 2), ("L", 3))}

    @staticmethod
    def frame(a, b, c):
        e1 = b - a
        e1 = e1 / np.linalg.norm(e1, axis=1, keepdims=True)
        n = np.cross(b - a, c - a)
        n = n / np.linalg.norm(n, axis=1, keepdims=True)
        return np.stack([e1, np.cross(n, e1), n], 2), (a + b + c) / 3

    def enc(self, a, b, c, x):
        R, o = self.frame(a, b, c)
        return np.einsum("nji,nj->ni", R, x - o)

    def __call__(self, BV, cuff=None):
        T = self.F[self.t]
        R, o = self.frame(BV[T[:, 0]].astype(float), BV[T[:, 1]].astype(float), BV[T[:, 2]].astype(float))
        P_ = o + np.einsum("nij,nj->ni", R, self.loc)
        if cuff is not None:                                  # (elbows, wrists, push up the arm in m, turn in rad)
            el, wr, push, turn = cuff
            for s, m in self.side.items():
                u = wr[s] - el[s]
                u = u / np.linalg.norm(u)
                q = P_[m] - wr[s]
                P_[m] = wr[s] + q @ rot(u, turn * (1 if s == "R" else -1)).T - u * push
        return P_


def strain(cl, X):
    F = cl.F
    D = cl.Di.numpy().astype(float)
    a, b, c = X[F[:, 0]], X[F[:, 1]], X[F[:, 2]]
    fu = (b - a) * D[:, 0, 0:1] + (c - a) * D[:, 1, 0:1]
    fv = (b - a) * D[:, 0, 1:2] + (c - a) * D[:, 1, 1:2]
    return np.linalg.norm(fu, axis=1), np.linalg.norm(fv, axis=1)


def target_pose(st=None, steer=0.0):
    wr, wR = wrists(steer)
    return P.pose(wr, wR, st=st, P=posture(steer))


def wrists(steer):
    import driver_hand as HD
    return HD.wrists(steer)


def with_path(S):
    """wrists and arm posture of every single frame (driver/wrist_path.npz, driver_arms.py) join the performance"""
    import driver_hand as HD
    p = HD.path()
    if p is not None:
        a = np.load("driver/arms.npz")
        for s in "RL":
            S["wri_" + s], S["H_" + s] = p["wri_" + s].copy(), p["H_" + s].copy()
        for k in ("swivel", "clav_up", "clav_fw"):
            S["arm_" + k] = a["frame_" + k].astype(float)
    return S


def wrists_at(S, i):
    import driver_hand as HD
    if "wri_R" not in S:
        return wrists(S["steer"][i])
    return {s: S["wri_" + s][i] for s in "RL"}, {s: HD.upright(S["H_" + s][i]) for s in "RL"}


def posture_at(S, i):
    q = posture(S["steer"][i])
    if "arm_swivel" in S:
        for k in ("swivel", "clav_up", "clav_fw"):
            q[k] = tuple(float(v) for v in S["arm_" + k][i])
    return q


_ARMS = None


def posture(steer, base=None):
    """elbow swivel and collar bones for this steering angle (driver_arms.py)"""
    global _ARMS
    import os
    q = dict(P.BASE if base is None else base)
    if _ARMS is None and os.path.exists("driver/arms.npz"):
        from scipy.interpolate import make_interp_spline
        d = np.load("driver/arms.npz")
        _ARMS = {k: make_interp_spline(d["steer"], d[k], 3) for k in ("swivel", "clav_up", "clav_fw")}
    if _ARMS:
        for k, f in _ARMS.items():
            q[k] = tuple(float(v) for v in f(np.clip(steer, -34, 26)))
    return q


def arms(reach, st=None, **base):
    """a wear-in pose: wrists moved by reach (dx outward, dy, dz) from their place on the wheel"""
    wr, wR = wrists(0.0)
    wr = {s: wr[s] + np.array([sg * reach[0], reach[1], reach[2]]) for s, sg in (("R", 1), ("L", -1))}
    q = posture(0.0)
    q.update(base)
    return P.pose(wr, wR, st=st, P=q)


def body_track(V, W, T0, keys, n):
    """keys: list of (frame, T, Q) ; returns posed body verts per frame"""
    BV = []
    for i in range(n):
        j = max(k for k in range(len(keys)) if keys[k][0] <= i)
        if j == len(keys) - 1:
            T, qa, qb, t = keys[-1][1], keys[-1][2], keys[-1][2], 1.0
        else:
            (a, Ta, qa), (b, Tb, qb) = keys[j], keys[j + 1]
            t = smooth((i - a) / (b - a))
            T = blend(Ta, Tb, t)
        X = skin(V, W, T)
        q = {}
        for s in "LR":
            q[f"twist.{s}"] = (0 if qa is None else qa[f"twist.{s}"]) * (1 - t) + (0 if qb is None else qb[f"twist.{s}"]) * t
            M_ = T[BN.index(f"loarm.{s}")]
            q[f"elb.{s}"] = M_[:, :3] @ RJ[f"elb.{s}"] + M_[:, 3]
            q[f"wri.{s}"] = M_[:, :3] @ RJ[f"wri.{s}"] + M_[:, 3]
        BV.append(P.twist_forearms(V, X, W, q))
    return np.array(BV, np.float32)


def gear():
    """seat shell, HANS, straps as animated colliders; returns dict name -> (V, F, normals or None)"""
    import driver_belts as BL
    b = np.load("driver/belts.npz")
    out = {"hans": (b["HV"], b["HF"])}
    for k in b.files:
        if k.startswith("grid_") and not k.startswith("grid_sub"):   # crotch straps are hidden: not simulated
            g_ = b[k]
            n = BL.grid_normals(g_)
            v, f = BL.tri(g_)
            out[k[5:]] = (v, f, n.reshape(-1, 3))
    import os
    if os.path.exists("driver/seat.npz"):
        s = np.load("driver/seat.npz")
        out["seat"] = (s["V"], s["F"])
    return out, b["press"]


def cuff_sheet(E, W, n=48, m=9):
    """inner face of the glove cuff over the sleeve: from 18 to 85 mm behind the wrist, hem radius 38 mm outside; one-sided sheet, normals outwards"""
    a = (E - W) / np.linalg.norm(E - W)
    e1 = np.cross(a, [0, 0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    import driver_hand as HD
    rad, hem = HD.cuff()
    t = np.linspace(.030 if HD.path() is None else HD.path()["cuff_t"][0], hem, m)
    r = rad(t) - .0006
    ph = np.linspace(0, 2 * np.pi, n, endpoint=False)
    V = (W + a * t[:, None])[:, None] + r[:, None, None] * (np.cos(ph)[None, :, None] * e1 + np.sin(ph)[None, :, None] * e2)
    i = np.arange((m - 1) * n)
    q, p = i // n, i % n
    A, B, C_, D_ = q * n + p, q * n + (p + 1) % n, (q + 1) * n + (p + 1) % n, (q + 1) * n + p
    F = np.r_[np.c_[A, B, C_], np.c_[A, C_, D_]]
    V = V.reshape(-1, 3)
    nn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    if (nn * (V[F].mean(1) - W - a * ((V[F].mean(1) - W) @ a)[:, None])).sum() < 0:
        F = F[:, ::-1]
    return V, F


def crumple(g, amp, seed=5):
    """rest angles of a worn suit: dihedral angles of the pattern surface after a random dent field"""
    X, F = g["X"], g["F"]
    r = np.random.default_rng(seed)
    N_ = G.vnormals(X, F)
    h = np.zeros(len(X))
    for lam, a in ((0.110, 1.0), (0.062, .60), (0.034, .22)):
        for _ in range(14):
            k = r.normal(size=3)
            k *= 2 * np.pi / lam / np.linalg.norm(k)
            q = r.normal(size=3) * 9
            w = X @ k + 1.3 * np.sin(X @ q + r.uniform(0, 6)) + r.uniform(0, 6)
            h += a * (1 - 2 * np.abs(np.sin(w / 2)) ** .8) / 14 ** .5      # ridged: creases, not hills
    return X + N_ * (h * amp)[:, None]


def headroom(S, need=.0168):
    """The helmet keeps 15 mm from roof lining and cage, 11 mm from the seat and 3 mm from the head restraint. Where the performance would bring it nearer, the head gives way by a small
    shift (mostly down and inwards, as a tall driver ducks); only where no shift is enough does it also turn and nod a little less. Solved from the rest pose outwards, so that nothing is
    jumped over, and smooth in time by construction."""
    import driver_act as AC
    import driver_fit as FT
    from driver_contact import Mesh
    from scipy.ndimage import gaussian_filter1d, minimum_filter1d
    d, st_, K_ = np.load("driver/collide.npz"), np.load("driver/seat.npz"), FT.kit()
    thin = lambda q, a: q[np.unique(np.floor(q / a).astype(int), axis=0, return_index=True)[1]]
    Hall = np.concatenate([K_["helmet_shell"]["V"]] + [K_[q]["V"] for q in K_ if str(q).startswith("ped_rear_2020")])
    c_ = (Hall.min(0) + Hall.max(0)) / 2
    Hall = Hall[((Hall - c_) @ np.array([0, 0, 1.0]) > -.09) | (np.linalg.norm((Hall - c_)[:, :2], axis=1) > .08)]
    H = thin(Hall, .008)
    low = K_["helmet_shell"]["V"]
    low = thin(low[low[:, 2] < low[:, 2].min() + .06], .007)
    print("head room test points", len(H), len(low), "of", len(Hall), flush=True)
    lims = dict(cage=need, roof=need, seat=.0125, restraint=.0070)
    Ms = dict(cage=Mesh(d["cage_V"], d["cage_F"], False), roof=Mesh(d["headliner_V"], d["headliner_F"], False), seat=Mesh(st_["V"], st_["F"], False), restraint=Mesh(*FT.hans_mesh(), False))
    n, ic = len(S["t"]), BN.index("chest")
    P0, W0 = [posture_at(S, i) for i in range(n)], [wrists_at(S, i) for i in range(n)]
    turn, move = ("head_yaw", "head_roll", "head_pitch"), ("head_dx", "head_dy", "head_dz")
    S["head_dx"] = .026 * np.tanh(S["head_dx"] / .026)
    S["head_pitch"] = np.where(S["head_pitch"] > 0, 15 * np.tanh(S["head_pitch"] / 15), S["head_pitch"])
    full = {q: np.array(S[q], float) for q in turn + move}
    Y0, (Tb, _) = FT.hans_xf(), target_pose()

    def real(k):
        """helmet and restraint from the complete pose"""
        A, Y = np.empty((n, 3, 4)), np.empty((n, 3, 4))
        for i in range(n):
            st, P_ = AC.pose_args(S, i, P0[i])
            for q in turn + move:
                st[q] = float(S[q][i] * k)
            T, _ = P.pose(*W0[i], st=st, P=P_)
            A[i] = FT.helmet_xf(T)
            R_ = T[ic, :, :3] @ Tb[ic, :, :3].T
            Y[i, :, :3], Y[i, :, 3] = R_ @ Y0[:, :3], R_ @ (Y0[:, 3] - Tb[ic, :, 3]) + T[ic, :, 3]
        return A, Y
    (A0, Y), (A1, _) = real(0.0), real(1.0)
    # the helmet is c0 + shift + R(turn, tilt, nod) u: two complete poses give c0 and u, everything between is then cheap
    chin = P0[0].get("chin", 9.0)
    RH = lambda y, r, p: np.array([P.Rz(a) @ P.Ry(b) @ P.Rx(-c) @ P.Rx(-chin) for a, b, c in zip(y, r, p)])
    R0, R1, d1 = RH(*np.zeros((3, n))), RH(*[full[q] for q in turn]), np.stack([full[q] for q in move], 1)
    u = np.linalg.lstsq((R1 - R0).reshape(-1, 3), (A1[:, :, 3] - A0[:, :, 3] - d1).reshape(-1), rcond=None)[0]
    c0, KR = A0[:, :, 3] - np.einsum("nij,j->ni", R0, u), np.einsum("nji,njk->nik", R0, A0[:, :, :3])

    def heads(k, s):
        R_ = RH(*[full[q] * k * s for q in turn])
        return np.concatenate([R_ @ KR, (c0 + k * d1 + np.einsum("nij,j->ni", R_, u))[:, :, None]], 2)

    def gaps(A, C):
        r, push, g = np.arange(n), np.zeros((n, 3)), {}
        for nm, m in Ms.items():
            pts = low if nm == "restraint" else H
            X = np.einsum("nij,mj->nmi", A[:, :, :3], pts) + (A[:, :, 3] + C)[:, None]
            if nm == "restraint":
                X = np.einsum("nji,nmj->nmi", Y[:, :, :3], X - Y[:, None, :, 3])
            dd, q, _ = m.dist(X.reshape(-1, 3), .03)
            dd, q = np.abs(dd).reshape(n, -1), q.reshape(n, -1, 3)
            j = dd.argmin(1)
            dm = dd[r, j]
            v = (X[r, j] - q[r, j]) / (dm[:, None] + 1e-9)
            if nm == "restraint":
                v = np.einsum("nij,nj->ni", Y[:, :, :3], v)
            push += np.where((dm < lims[nm])[:, None], v * (lims[nm] - dm)[:, None], 0)
            g[nm] = np.minimum(dm, .03)
        return g, push

    def settle(k, s, C, it, sg):
        A = heads(k, s)
        for _ in range(it):
            C = gaussian_filter1d(C * .992 + 1.5 * gaps(A, C)[1], sg, axis=0, mode="nearest")
        return C, gaps(A, C)[0]
    s = np.ones(n)
    C = np.zeros((n, 3))
    for k in np.linspace(0, 1, 11):
        C, g = settle(k, s, C, 3, .8)
    for tries in range(16):
        C, g = settle(1.0, s, C, 30, 1.2)
        miss = np.max([lims[k] - g[k] for k in g], 0)
        if miss.max() < .0015:
            break
        s = s * (1 - np.clip(miss / .02, 0, .2) * (miss > .0010))
        s = gaussian_filter1d(minimum_filter1d(s, 5), 2.0, mode="nearest")
    yaw0 = full["head_yaw"].copy()
    for a, q in enumerate(move):
        S[q] = full[q] + C[:, a]
    for q in turn:
        S[q] = full[q] * s
    S["yaw_cut"] = yaw0 - S["head_yaw"]                        # the eyes take over what the head no longer turns
    H = thin(Hall, .003)
    g, _ = gaps(real(1.0)[0], np.zeros((n, 3)))
    v = np.linalg.norm(np.diff(np.stack([S[q] for q in move], 1), axis=0), axis=1) * 1000
    print("HEADROOM " + __import__("json").dumps(dict(rounds=tries + 1, min_mm={k: [round(float(q.min()) * 1000, 1), int(q.argmin()) + 1] for k, q in g.items()}, shift_lo=(C.min(0) * 1000).round(1).tolist(), shift_hi=(C.max(0) * 1000).round(1).tolist(),
          turn_kept=round(float(s.min()), 2), turn_cut_frames=int((s < .97).sum()), fastest_mm_per_frame=round(float(v.max()), 2), fastest_frame=int(v.argmax()) + 1,
          ranges={q: [round(float(S[q].min() * (1000 if q in move else 1)), 1), round(float(S[q].max() * (1000 if q in move else 1)), 1)] for q in turn + move})), flush=True)
    return g


def quiet(S, sigma=7.0):
    """the performance without everything quick: a stiff suit is shaped by the slow posture only; shake and jolts carry it along as a whole (driver_ride.py)"""
    from scipy.ndimage import gaussian_filter1d
    n, out = len(S["t"]), {}
    for k, q in S.items():
        q_ = np.asarray(q) if k != "fingers" else None
        if q_ is None or q_.dtype.kind != "f" or len(q_) != n or k == "t":
            out[k] = q
        elif k in ("shake", "rough", "kx", "kz"):
            out[k] = np.zeros_like(q_)
        else:
            out[k] = gaussian_filter1d(q_.astype(float), sigma, axis=0, mode="nearest")
    return out


def track(S, V, W, head=True):
    """body, hands and gear for every frame of the performance (before the cloth)"""
    import driver_act as AC
    import driver_fit as FT
    ic = BN.index("chest")
    b = np.load("driver/belts.npz")
    base = {k[5:]: b[k] for k in b.files if k.startswith("grid_")}
    if head:
        headroom(S)
    Y0 = FT.hans_xf()
    Tb, _ = target_pose()                                     # the still pose all gear was fitted to
    R = dict(T=[], Q=[], body=[], hans=[], helmet=[], D=[], belts={k: [] for k in base})
    for i in range(len(S["t"])):
        wr, wR = wrists_at(S, i)
        if "shake" in S:                                       # the wheel trembles, the hands with it
            wr = {k: q + S["shake"][i] for k, q in wr.items()}
        st, P_ = AC.pose_args(S, i, posture_at(S, i))
        T, Q = P.pose(wr, wR, st=st, P=P_)
        X = P.twist_forearms(V, skin(V, W, T), W, Q)
        D = np.c_[T[ic, :, :3] @ Tb[ic, :, :3].T, np.zeros(3)]  # how the rib cage moved against the still
        D[:, 3] = T[ic, :, 3] - D[:, :3] @ Tb[ic, :, 3]
        mv = lambda q: q @ D[:, :3].T + D[:, 3]
        R["T"].append(T), R["Q"].append(Q), R["body"].append(X), R["D"].append(D)
        R["hans"].append(np.c_[D[:, :3] @ Y0[:, :3], mv(Y0[:, 3])])
        R["helmet"].append(FT.helmet_xf(T))
        for k, q in base.items():                             # straps: fixed at the seat, carried by chest / pelvis at the buckle
            n = len(q)
            u = np.linspace(0, 1, n)[:, None, None]
            if k.startswith("sho"):
                w = np.clip(u / .30, 0, 1) ** 2 * (3 - 2 * np.clip(u / .30, 0, 1))
            else:
                w = 1 - np.clip(u / .85, 0, 1)
            R["belts"][k].append(q * (1 - w) + mv(q.reshape(-1, 3)).reshape(q.shape) * w)
        R.setdefault("buckle", []).append(mv(b["buckle"]))
    for k in ("T", "body", "hans", "helmet", "D", "buckle"):
        R[k] = np.array(R[k], np.float64 if k in ("T", "hans", "helmet", "D", "buckle") else np.float32)
    R["belts"] = {k: np.array(v, np.float32) for k, v in R["belts"].items()}
    return R


def drape(out, S=None):
    if S is not None:
        S = with_path(S)
    g = garment()
    V, F, W = load_body()
    T0 = g["dressT"]
    T1, Q = target_pose()
    TR = None
    if S is not None:
        FULL, S_full = track(S, V, W), S                       # the performance as it is seen; below, TR and S are its slow part, the only thing the cloth is simulated with
        S = quiet(S)
        TR = track(S, V, W, head=False)
        T1, Q = TR["T"][0], TR["Q"][0]
        print("tracked", len(TR["T"]), "frames", flush=True)
    M = int(A("nsettle", 100))
    # wear the suit in: reach, flex, reach, flex; sit back into the seat; buckle up with the arms raised; then take the wheel
    seq = [(0, T0, None),
           (45, *arms((0.02, 0.16, 0.02), clav_fw=34.)),
           (70, *arms((-0.05, -0.17, 0.02), clav_fw=8., swivel=(50., 46.))),
           (92, *arms((0.03, 0.14, 0.05), dict(lean_x=4, lean_y=-6), clav_fw=36.)),
           (114, *arms((-0.02, -0.14, -0.03), dict(lean_x=-3), clav_fw=10., swivel=(40., 36.))),
           (134, *arms((0.03, -0.01, -0.03), clav_up=0.)),
           (180, *arms((0.03, -0.01, -0.03), clav_up=0.)),
           (196, *arms((0.01, 0.03, 0.01), dict(lean_x=1, lean_y=1), clav_up=3.)),
           (212, T1, Q)]
    N = seq[-1][0]
    GEAR = A("gear", 1.0) > 0
    tS, tH, tB = (48, 86), (138, 156), (146, 170)              # seat, HANS, belts arrive
    BV = body_track(V, W, T0, seq, N + 2)
    colls, belts = [], []
    if GEAR:
        gr, press = gear()
        ramp = lambda i, a, b: smooth(np.clip((i - a) / (b - a), 0, 1))
        if "seat" in gr:
            import driver_fit as FT
            armw = W[:, [BN.index(b) for b in BN if b.split(".")[0] in ("uparm", "loarm", "hand")]].sum(1)
            ps = FT.press_seat(BV[-1].astype(float) + press, *gr["seat"])
            lp = np.linalg.norm(ps, axis=1, keepdims=True) + 1e-9
            fore = W[:, [BN.index(b) for b in BN if b.split(".")[0] in ("loarm", "hand")]].sum(1)
            ps = ps * np.where(armw[:, None] > .3, np.minimum(1, .014 / lp), 1) * (fore < .3)[:, None]      # the shoulder flattens against the wing, up to 14 mm
            print("flesh press max mm: yoke", round(float(np.linalg.norm(press, axis=1).max() * 1000), 1), "seat", round(float(np.linalg.norm(ps, axis=1).max() * 1000), 1))
        else:
            ps = 0 * press
        for i in range(tS[0], len(BV)):
            BV[i] += (press * ramp(i, *tH) + ps * ramp(i, *tS)).astype(np.float32)
        press = press + ps
        hv, hf = gr["hans"]
        zr = g["X"][:, 2] / SC
        arm = (g["reg"] == 2) | (g["reg"] == 3)
        m_h = ~((g["reg"] < 2) & (zr > 1.418))                 # the stand collar sits inside the yoke, not under it
        m_s = ~(arm & (g["S"] > 0.16))                         # sleeves may graze the seat wings without being trapped
        A0 = N + M                                             # first frame of the performance
        ip = lambda f: min(max(f - A0, 0), len(TR["T"]) - 1)
        mvd = lambda q, f: q if TR is None else q @ TR["D"][ip(f)][:, :3].T + TR["D"][ip(f)][:, 3]
        colls.append((C.Collider(lambda f: mvd(hv, f) + np.array([0, -0.01, 0.10]) * (1 - ramp(f, *tH)), hf, "cuda:0", m_h), tH[0]))
        if "seat" in gr:
            sv, sf = gr["seat"]
            colls.append((C.Collider(lambda f: sv + np.array([0, -0.30, -0.16]) * (1 - ramp(f, *tS)), sf, "cuda:0", m_s), tS[0]))
            cab = np.load("driver/collide.npz")
            for part, reg_, box in (("door", 3, ((-.80, -.10, .38), (-.55, .50, .80))), ("console", 2, ((-.145, .02, .30), (.10, .50, .60)))):      # the sleeves can touch the door card and the console, not enter them
                cv, cf = cab[part + "_V"].astype(float), cab[part + "_F"]
                cc = cv[cf].mean(1)
                cf = cf[((cc > box[0]) & (cc < box[1])).all(1)]
                u_, i_ = np.unique(cf, return_inverse=True)
                cv, cf = cv[u_], i_.reshape(-1, 3)
                nn_ = np.cross(cv[cf[:, 1]] - cv[cf[:, 0]], cv[cf[:, 2]] - cv[cf[:, 0]])
                want = np.array([1.0, 0, 0]) if part == "door" else np.array([-.3, 0, 1.0])      # faces look into the cabin
                flip = nn_ @ want < 0
                cf[flip] = cf[flip][:, ::-1]
                colls.append((C.Collider(lambda f, cv=cv: cv, cf, "cuda:0", (g["reg"] == reg_) & (g["S"] > .08)), N))
            from driver_grip import SDF
            sd_ = SDF(sv, sf)
            for s_ in "RL":
                q_ = BV[-1][W[:, BN.index(f"uparm.{s_}")] > .6].astype(float)
                d_ = sd_(q_)
                print("upper arm to seat, mm", s_, round(float(d_.min() * 1000), 1), "at", q_[d_.argmin()].round(3))
        for k in gr:
            if len(gr[k]) == 3:
                v_, f_, n_ = gr[k]
                gv = lambda f, k=k, v_=v_: v_ if TR is None else TR["belts"][k][ip(f)].reshape(-1, 3)
                belts.append((C.Collider(lambda f, gv=gv, n_=n_: gv(f) + n_ * 0.055 * (1 - ramp(f, *tB)), f_, "cuda:0", (~arm if k.startswith("sho") else (~arm & (zr < 1.12)))), tB[0]))
    # the glove cuffs close over the sleeves once the hands are on the wheel
    import driver_hand as HD
    H = HD.fists(0.0 if S is None else S["steer"][0], {s: Q[f"elb.{s}"] for s in "RL"}) if HD.path() is None else dict(R=np.zeros((1, 3)), L=np.zeros((1, 3)))
    tG = (N - 1, N + 14)
    for s in "RL":
        v_, f_ = cuff_sheet(Q[f"elb.{s}"], Q[f"wri.{s}"])
        n_ = G.vnormals(v_, f_)

        def gv(f, s=s, v_=v_):
            if TR is None or f <= N + M:
                return v_
            q_ = TR["Q"][min(f - N - M, len(TR["Q"]) - 1)]
            return cuff_sheet(q_[f"elb.{s}"], q_[f"wri.{s}"])[0]
        belts.append((C.Collider(lambda f, gv=gv, n_=n_: gv(f) + n_ * 0.030 * (1 - smooth(np.clip((f - tG[0]) / (tG[1] - tG[0]), 0, 1))), f_, "cuda:0", (g["reg"] == (2 if s == "R" else 3)) & (g["S"] > LT0 - .105)), tG[0]))
    if TR is not None:
        hold = np.repeat(BV[N:N + 1], M, 0)
        body2 = TR["body"] + np.einsum("tij,vj->tvi", TR["D"][:, :, :3], press).astype(np.float32) if GEAR else TR["body"]
        BV = np.concatenate([BV[: N + 1], hold[1:], body2, body2[-1:]])
        print("body track", len(BV), "first frame gap mm", round(float(np.abs(BV[N] - body2[0]).max() * 1000), 3))
    print("twist deg", {k: round(float(np.degrees(v)), 1) for k, v in Q.items() if k.startswith("twist")})
    rng = np.random.default_rng(int(A("seed", 1)))
    body = C.Collider(BV, F, "cuda:0")
    cl = make_cloth(g)
    an = Anchor(g, BV[0], F, W)
    el, wr = {s: Q[f"elb.{s}"] for s in "RL"}, {s: Q[f"wri.{s}"] for s in "RL"}
    kc = lambda i: smooth(np.clip((i - (N - 16)) / 26, 0, 1))
    def cuff(i):
        if i < N - 16:
            return None
        e_, w_ = el, wr
        if TR is not None and i > N + M:
            q_ = TR["Q"][min(i - N - M, len(TR["Q"]) - 1)]
            e_, w_ = {s: q_[f"elb.{s}"] for s in "RL"}, {s: q_[f"wri.{s}"] for s in "RL"}
        return (e_, w_, A("push", 0.004) * kc(i), np.radians(A("turn", 12.0)) * kc(i))
    bi = lambda i: i if TR is not None else min(i, N + 1)
    t = time.time()
    fr = []
    ns = int(A("nsub", 36))
    for i in range(N + M):
        damp = 0.55 if i < N else A("damp", 0.4)
        acc = np.array([0, 0, -9.81])
        if N <= i < N + M - 30:                               # the car shakes the cloth into place
            acc = acc + rng.normal(size=3) * np.array([3.0, 3.0, 5.0]) * A("shake", 1.0)
        elif i >= N + M - 30:
            damp = 0.7
        X = cl.frame(i, i + 1, [c for c, f0 in colls if i >= f0] + [body], [c for c, f0 in belts if i >= f0], nsub=ns, damp=damp, mu=(A("mu0", 0.04) if i < 92 or tH[0] - 4 < i < tB[1] + 6 else A("mu", 0.32)), iters=int(A("iters", 2)), g=acc,
                     soft=(an.i, an(BV[bi(i)], cuff(i)), an(BV[bi(i + 1)], cuff(i + 1)), an.k))
        if A("plastic", 1.0) > 0 and i > 45:
            cl.plastic(A("yld", 0.28), A("creep", 0.10) * (1.0 if i < N else 0.35), A("cap", 0.45))
        if i % 40 == 39 or i == N + M - 1:
            fr.append(X)
            v = np.linalg.norm(cl.v.numpy(), axis=1)
            print(i, "t", round(time.time() - t, 1), "vmax", v.max().round(3), "vmean", v.mean().round(4), "nan", np.isnan(X).any(), flush=True)
    if TR is not None:                                        # ---- the drive
        n = len(TR["T"])
        CL = np.zeros((n, len(g["X"]), 3), np.float32)
        CL[0] = X
        ns2 = int(A("nsub2", 40))
        for j in range(n - 1):
            i = N + M + j
            ay_, ax_, az_ = S["ay"][j], S["ax"][j], S["az"][j]
            q = S["rough"][j]
            acc = np.array([ay_ * 9.81 * .6, -ax_ * 9.81 * .6, -9.81])
            CL[j + 1] = X = cl.frame(i, i + 1, [c for c, f0 in colls] + [body], [c for c, f0 in belts], nsub=ns2, damp=.75, mu=A("mu", 0.32), iters=int(A("iters", 2)), g=acc,
                                     soft=(an.i, an(BV[i], cuff(i)), an(BV[i + 1], cuff(i + 1)), an.k))
            if j % 50 == 0:
                v = np.linalg.norm(cl.v.numpy(), axis=1)
                print("drive", j, "t", round(time.time() - t, 1), "vmax", v.max().round(2), "v99", np.percentile(v, 99).round(3), "nan", bool(np.isnan(X).any()), flush=True)
        body_full = FULL["body"] + np.einsum("tij,vj->tvi", FULL["D"][:, :, :3], press).astype(np.float32) if GEAR else FULL["body"]
        save_track("driver/track.npz", FULL, S_full, body_full, F)
        save_track("driver/track_sim.npz", TR, S, BV[N + M: N + M + n], F)      # what the cloth was simulated with
        np.save("driver/wheel_shake.npy", S_full["shake"].astype(np.float32))
        np.save("driver/cloth_sim.npy", CL)
        fr.append(CL[0])
    su, sv = strain(cl, fr[-1])
    for r, nm in enumerate(("front", "back", "sleeveR", "sleeveL", "legR", "legL")):
        m = g["treg"] == r
        print(f"strain {nm:8s} warp 5/50/95 {np.percentile(su[m], [5, 50, 95]).round(3)} weft {np.percentile(sv[m], [5, 50, 95]).round(3)}")
    v = np.linalg.norm(cl.v.numpy(), axis=1)
    for i in np.argsort(-v)[:14]:
        print("fast", "f b R L r l".split()[g["reg"][i]], "S", round(float(g["S"][i]), 3), "phi", round(float(np.degrees(g["PH"][i]))), "v", v[i].round(2), "x", fr[-1][i].round(3))
    print("verts faster than 0.3 m/s:", int((v > .3).sum()))
    np.savez(out, press=(press if GEAR else np.zeros_like(V)), su=su.astype(np.float32), sv=sv.astype(np.float32), gR=H["R"], gL=H["L"], X=fr[-1], F=g["F"], frames=np.array(fr, np.float32), body=BV[-1], bodyF=F, T=T1)


def save_track(path, TR, S, body, F):
    np.savez(path, T=TR["T"], hans=TR["hans"], helmet=TR["helmet"], buckle=TR["buckle"], **{k_ + s_: np.array([q_[f"{k_}.{s_}"] for q_ in TR["Q"]]) for k_ in ("sho", "elb", "wri") for s_ in "RL"}, body=body, bodyF=F,
             **{"belt_" + k: v for k, v in TR["belts"].items()}, **{k: v for k, v in S.items() if k != "fingers" and not k.startswith(("H_", "arm_", "wri_"))})


def armpath(frames=(1, 61, 136, 176, 196, 233, 294, 341, 400, 425)):
    """shoulder, elbow and wrist of every frame of the full performance, shake included -> driver/arm_path.npz, for whoever builds the gauntlets"""
    import driver_act
    V, F, W = load_body()
    S = with_path(driver_act.act())
    TR = track(S, V, W, head=False)
    o = {k + "_" + s: np.array([q[f"{k}.{s}"] for q in TR["Q"]]) for k in ("sho", "elb", "wri") for s in "RL"}
    H = {s: np.array([wrists_at(S, i)[1][s] for i in range(len(S["t"]))]) for s in "RL"}
    be = {}
    for s in "RL":
        f = o["wri_" + s] - o["elb_" + s]
        f /= np.linalg.norm(f, axis=1, keepdims=True)
        be[s] = np.degrees(np.arccos(np.clip((f * H[s][:, :, 2]).sum(1), -1, 1)))
        d = np.linalg.norm(np.diff(o["elb_" + s] - o["sho_" + s], axis=0), axis=1) * 1000
        print("bend", s, {t: round(float(be[s][t - 1]), 1) for t in frames}, "median %.1f largest %.1f at frame %d" % (np.median(be[s]), be[s].max(), be[s].argmax() + 1), "| elbow against shoulder, fastest mm per frame %.1f" % d.max(),
              "| elbow outside the shoulder cm", {t: round(float((o["elb_" + s] - o["sho_" + s])[t - 1, 0] * (100 if s == "R" else -100)), 1) for t in frames})
    np.savez("driver/arm_path.npz", steer=S["steer"], shake=S["shake"], bend_R=be["R"], bend_L=be["L"], **o)


def retrack():
    """new acting on finished cloth: only the full performance is computed again, the cloth rides on it (driver_bake.ride)"""
    import driver_act
    S, g = with_path(driver_act.act()), garment()
    V, F, W = load_body()
    TR = track(S, V, W)
    press = np.load("driver/drive0.npz")["press"]
    body = TR["body"] + np.einsum("tij,vj->tvi", TR["D"][:, :, :3], press).astype(np.float32)
    save_track("driver/track.npz", TR, S, body, F)
    np.save("driver/wheel_shake.npy", S["shake"].astype(np.float32))
    print("retracked", len(body), "frames | shake rms mm: hands", (S["shake"].std(0) * 1000).round(2))


if __name__ == "__main__":
    if sys.argv[1] == "retrack":
        retrack()
    elif sys.argv[1] == "armpath":
        armpath()
    elif sys.argv[1] == "drive":
        import driver_act
        drape(sys.argv[2], driver_act.act())
    else:
        drape(sys.argv[2])
