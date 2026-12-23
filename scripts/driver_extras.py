"""Everything that rides on the driver: HANS tethers, balaclava, epaulettes, harness buckle and slides, intercom lead.
All geometry is numpy so that the still and the animation use the same code. Extras(static).eval(state) -> {name: verts}
python driver_extras.py driver/drape.npz  -> driver/extras.npz + driver/fit.npz"""
import sys
import numpy as np
import driver_fit as FT
import driver_belts_mesh as BM
from driver_rig import J, SC, BN

RJ = {k: v * SC for k, v in J.items()}
X0 = -0.362


def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def vnormals(V, F):
    N = np.zeros_like(V)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-15)


def raycast(O, D, V, F):
    """first hit of each ray: triangle id, barycentrics (brute force, chunked)"""
    a, e1, e2 = V[F[:, 0]], V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]
    out = []
    for o, d in zip(O, D):
        p = np.cross(d, e2)
        det = (e1 * p).sum(1)
        ok = np.abs(det) > 1e-14
        inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
        s = o - a
        u = (s * p).sum(1) * inv
        q = np.cross(s, e1)
        v = (q @ d) * inv
        t = (e2 * q).sum(1) * inv
        k = ok & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & (t > 0)
        if not k.any():
            out.append((-1, 0, 0))
            continue
        i = np.where(k)[0][t[k].argmin()]
        out.append((i, u[i], v[i]))
    return np.array([x[0] for x in out]), np.array([[1 - x[1] - x[2], x[1], x[2]] for x in out])


class Bound:
    """points glued to the cloth: triangle + barycentrics + height"""

    def __init__(s, tri, bary, h):
        s.t, s.b, s.h = tri, bary, h

    def __call__(s, X, F, N):
        f = F[s.t]
        p = (X[f] * s.b[..., None]).sum(1)
        n = (N[f] * s.b[..., None]).sum(1)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        return p + n * np.asarray(s.h)[..., None], n


def lathe(prof, n=48):
    """profile [(r, z)] -> closed-ish surface of revolution about +Z"""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    V = np.array([[r * np.cos(t), r * np.sin(t), z] for r, z in prof for t in a])
    F = []
    m = len(prof)
    for i in range(m - 1):
        for j in range(n):
            p, q = i * n + j, i * n + (j + 1) % n
            F += [(p, q, q + n), (p, q + n, p + n)]
    return V, np.array(F)


def box_ring(w, h, bar, th, n=6):
    """rounded rectangular slide (three-bar adjuster) lying in xy, thickness th, as swept bars"""
    Vs, Fs, k = [], [], 0

    def rod(a, b, rx, rz):
        nonlocal k
        a, b = np.array(a, float), np.array(b, float)
        d = (b - a) / np.linalg.norm(b - a)
        s = np.cross([0, 0, 1.0], d)
        t = np.linspace(0, 2 * np.pi, 13)[:-1]
        sup = lambda c: np.sign(c) * np.abs(c) ** .55
        ring = np.array([s * rx * sup(np.cos(q)) + np.array([0, 0, rz]) * sup(np.sin(q)) for q in t])
        V = np.concatenate([a - d * rx * .2 + ring * .7, a + ring, b + ring, b + d * rx * .2 + ring * .7])
        F = [(i * 12 + j, i * 12 + (j + 1) % 12, (i + 1) * 12 + (j + 1) % 12, (i + 1) * 12 + j) for i in range(3) for j in range(12)]
        Vs.append(V)
        Fs.append(np.array([[p, q, r] for p, q, r, _ in F] + [[p, r, u] for p, _, r, u in F] + [[0, i + 1, i] for i in range(1, 11)] + [[36, 36 + i, 37 + i] for i in range(1, 11)]) + k)
        k += len(V)

    W, H = w / 2, h / 2
    for y in (-H, 0, H):
        rod((-W, y, 0), (W, y, 0), bar, th / 2)
    for x in (-W, W):
        rod((x, -H, 0), (x, H, 0), bar, th / 2)
    return np.concatenate(Vs), np.concatenate(Fs)


def tube(P, r, n=10, up=(0, 0, 1.0)):
    """swept round section; P (m,3), r scalar or (m,)"""
    m = len(P)
    r = np.broadcast_to(np.asarray(r, float), (m,))
    t = np.gradient(P, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    a = np.cross(t[0], up)
    a /= np.linalg.norm(a) + 1e-12
    A = []
    for i in range(m):                                         # parallel transport
        a = a - t[i] * (a @ t[i])
        a /= np.linalg.norm(a) + 1e-12
        A.append(a)
    A = np.array(A)
    B = np.cross(t, A)
    q = np.linspace(0, 2 * np.pi, n, endpoint=False)
    V = (P[:, None] + r[:, None, None] * (A[:, None] * np.cos(q)[None, :, None] + B[:, None] * np.sin(q)[None, :, None])).reshape(-1, 3)
    F = []
    for i in range(m - 1):
        for j in range(n):
            p, s = i * n + j, i * n + (j + 1) % n
            F += [(p, s, s + n), (p, s + n, p + n)]
    F += [(0, j + 1, j) for j in range(1, n - 1)] + [((m - 1) * n, (m - 1) * n + j, (m - 1) * n + j + 1) for j in range(1, n - 1)]
    return V, np.array(F)


def spline(P, n):
    """Catmull-Rom through P, resampled evenly"""
    P = np.asarray(P, float)
    Q = np.concatenate([[2 * P[0] - P[1]], P, [2 * P[-1] - P[-2]]])
    out = []
    for i in range(1, len(Q) - 2):
        t = np.linspace(0, 1, 40, endpoint=False)[:, None]
        a, b, c, d = Q[i - 1:i + 3]
        out.append(.5 * ((2 * b) + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    out = np.concatenate(out + [P[-1:]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(out, axis=0), axis=1))]
    q = np.linspace(0, s[-1], n)
    return np.stack([np.interp(q, s, out[:, i]) for i in range(3)], 1), s[-1]


def frame_of(n, up):
    n = n / np.linalg.norm(n)
    x = np.cross(up, n)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(n, x), n], 1)


VIS_AX = np.array([0.0, 0.0194, 0.2333])                       # hinge of the visor in the helmet frame
VIS_OPEN = np.radians(21.0)


def rings_bridge(a, b, n):
    """triangles joining two rings of n verts starting at a and b"""
    i = np.arange(n)
    j = (i + 1) % n
    return np.r_[np.c_[a + i, a + j, b + j], np.c_[a + i, b + j, b + i]]


def ironed(V, F, it=30, most=.0004):
    """the thinned mesh of the shell carries fine ripples that show in a highlight: taken out along the surface normal, by at most 0.4 mm"""
    from scipy.sparse import coo_matrix, diags
    V = np.asarray(V, float)
    e = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]
    A = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(V), len(V))).tocsr()
    A.data[:] = 1
    L = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    X = V.copy()
    for k in range(it):
        X = X + (.55 if k % 2 == 0 else -.575) * (L @ X - X)
    N = vnormals(X, F)
    return V + N * np.clip(((X - V) * N).sum(1), -most, most)[:, None]


class Extras:
    def __init__(s, drape):
        s.K = FT.kit()
        import driver_sim as DS
        s.g = DS.garment()
        s.F = s.g["F"]
        W = np.load("driver_src/weights.npz")["W"]
        s.Wb = W
        hd = W[:, [BN.index("head"), BN.index("neck")]].sum(1)
        bf = drape["bodyF"]
        s.hf0 = bf[(hd[bf] > .55).all(1)]
        s.hu, i = np.unique(s.hf0, return_inverse=True)
        s.hf = i.reshape(-1, 3)
        s.meta = {}
        s.shoulder()
        s.dev = FT.device()
        s.dev["Hans_shell"] = (ironed(*s.dev["Hans_shell"][:2]),) + tuple(s.dev["Hans_shell"][1:])
        s.shell = s.dev["Hans_shell"]
        z = np.load("driver/hans.npz")
        s.tp, s.tup, s.shuv = z["tether"], z["tether_up"], z["shell_uv"]
        s.slot = {}
        for side, sg in (("R", 1), ("L", -1)):                  # rear bar of the quick-release clip: the strap is sewn round it
            p = s.K[f"hans_fastener_{side}"]["V"]
            b = p[p[:, 1] < p[:, 1].min() + .0065]
            s.slot[side] = (b.mean(0), np.array([0, 0, 1.0]), b[:, 2].min(), b[:, 2].max())
        import driver_hand as HD
        s.hand = HD.load()

    # ------------------------------------------------ floating shoulder: flange round the armhole + badge epaulette
    def locate(s, reg, S_, P_):
        """triangle + barycentrics of cloth points given by limb coordinates (metres, radians)"""
        g = s.g
        m = np.where((g["reg"][s.F] == reg).all(1))[0]
        f = s.F[m]
        q = np.stack([g["S"][f], g["PH"][f] * .07], -1)
        wide = (g["PH"][f].max(1) - g["PH"][f].min(1)) > np.pi
        q, m = q[~wide], m[~wide]
        a, e1, e2 = q[:, 0], q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
        det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        det = np.where(np.abs(det) < 1e-14, 1e-14, det)
        ti, bc = [], []
        for x, y in zip(np.ravel(S_), np.ravel(P_) * .07):
            d0, d1 = x - a[:, 0], y - a[:, 1]
            u = (d0 * e2[:, 1] - d1 * e2[:, 0]) / det
            v = (e1[:, 0] * d1 - e1[:, 1] * d0) / det
            o = np.maximum.reduce([-u, -v, u + v - 1])
            i = o.argmin()
            uu, vv = np.clip(u[i], 0, 1), np.clip(v[i], 0, 1)
            k = max(uu + vv, 1)
            ti.append(m[i])
            bc.append([1 - (uu + vv) / k, uu / k, vv / k])
        return np.array(ti), np.array(bc)

    # outline of the cap (metres): u back -> front along the armhole, v neck -> armhole
    EW, EL = .140, .070

    def shoulder(s):
        """bind the shoulder pieces to the pattern: flange (black, stiff, sewn into the armhole on the body side) and cap (red, padded, on top of the shoulder)"""
        from driver_contact import Mesh
        X, F, g = s.g["X"], s.F, s.g
        N = vnormals(X, F)
        M = Mesh(X, F, False)

        def bind(P, h=0.0):
            d, q, f = M.dist(P.reshape(-1, 3), .2)
            a, b, c = (X[F[f, k]] for k in range(3))
            v0, v1, v2 = b - a, c - a, q - a
            d00, d01, d11, d20, d21 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1), (v2 * v0).sum(1), (v2 * v1).sum(1)
            k = d00 * d11 - d01 * d01
            v, w = (d11 * d20 - d01 * d21) / k, (d00 * d21 - d01 * d20) / k
            return Bound(f, np.stack([1 - v - w, v, w], 1), np.zeros(len(q)) + h), q

        def walk(P, dv, step, n):
            """n steps over the cloth in the (projected) direction dv"""
            out = [P]
            for _ in range(n):
                d, q, f = M.dist(P, .2)
                nn = np.cross(X[F[f, 1]] - X[F[f, 0]], X[F[f, 2]] - X[F[f, 0]])
                nn /= np.linalg.norm(nn, axis=1, keepdims=True)
                t = dv - nn * (nn @ dv)[:, None]
                t /= np.linalg.norm(t, axis=1, keepdims=True)
                P = M.dist(q + t * step, .2)[1]
                out.append(P)
            return np.array(out)

        s.fl, s.fa, s.ft, s.fb, s.ep, s.s0 = {}, {}, {}, {}, {}, {}
        s.nphi, s.nrow = 141, 8
        ph = np.radians(np.linspace(-152, 152, s.nphi))
        deg = np.degrees(ph)
        fade = sstep(152, 118, np.abs(deg))                    # runs out towards the armpit
        s.flen = (.021 + .011 * sstep(-20, -75, deg) - .003 * sstep(20, 80, deg)) * fade       # stands out furthest at the back
        for side, reg in (("R", 2), ("L", 3)):
            sg = 1 if side == "R" else -1
            m = g["reg"] == reg
            S, P = g["S"][m], g["PH"][m]
            s0 = np.array([np.percentile(S[np.abs(P - p) < np.radians(3)], 2) for p in ph])
            for _ in range(8):
                s0[1:-1] = .5 * s0[1:-1] + .25 * (s0[:-2] + s0[2:])
            s.s0[side] = (ph, s0)
            t, b = s.locate(reg, s0 + .0015, ph)
            A = (X[F[t]] * b[..., None]).sum(1)                # the armhole seam
            s.fa[side], _ = bind(A)
            inn = np.array([-sg * .97, 0.0, .05])
            s.ft[side], _ = bind(walk(A, inn, .007, 4)[-1])
            w = np.linspace(0, 1, s.nrow)
            t, b = s.locate(reg, s0[:, None] + .0015 + w[None] * np.maximum(s.flen, .004)[:, None], np.repeat(ph[:, None], s.nrow, 1))
            s.fl[side] = Bound(t, b, 0.0 * t)
            t, b = s.locate(reg, s0 + .030, ph)
            s.fb[side] = Bound(t, b, 0.0 * t)
            # cap: lattice over the shoulder, 45 mm behind and 95 mm in front of its highest point
            arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(A, axis=0), axis=1))]
            top = np.interp(0.0, deg, arc)
            ul = np.linspace(-.004, s.EW + .004, 60)
            a0 = np.stack([np.interp(top - .045 + ul, arc, A[:, i]) for i in range(3)], 1)
            lat = walk(a0, inn, .0036, 21)                     # (rows inward, u, 3)
            na, nb = 46, 19
            v = np.linspace(0, 1, nb)                          # 0 neck, 1 armhole
            q = np.zeros((na, nb, 3))
            uv = np.zeros((na, nb, 2))
            for j in range(nb):
                u0, u1 = .012 * (1 - v[j]), .112 + .028 * v[j] ** 1.3      # the front lower corner runs out to a point on the armhole side
                u = np.linspace(u0, u1, na)
                r = (1 - v[j]) * s.EL / .0036
                k = min(int(r), 20)
                row = lat[k] * (1 - (r - k)) + lat[k + 1] * (r - k)
                q[:, j] = np.stack([np.interp(u, ul, row[:, i]) for i in range(3)], 1)
                uv[:, j] = np.stack([u, np.full(na, v[j] * s.EL)], 1)
            s.ep[side], _ = bind(q)
            s.ens, s.euv = (na, nb), uv
        a, b = np.linspace(0, 1, s.ens[0])[:, None], np.linspace(0, 1, s.ens[1])[None]
        rim = np.minimum(np.minimum(a, 1 - a) * s.EW, np.minimum(b, 1 - b) * s.EL)
        pad = sstep(0, .010, rim)
        under = sstep(.10, .42, b) * np.ones_like(a)           # flat where the restraint's pad lies on it
        s.etop = .0014 + under * (.0024 + .0017 * pad) + .0005 * pad
        s.ebot = .0003 + under * .0012

    @staticmethod
    def two_sided(top, bot, uv):
        """closed piece from its upper and lower surface (n,m,3), uv (n,m,2) metres -> V, F, per-corner uv"""
        V, F, _ = BM.solid_uv(top, .001)
        n = top.shape[0] * top.shape[1]
        V = np.concatenate([top.reshape(-1, 3), bot.reshape(-1, 3)])
        if ((top - bot) * BM.normals(top)).sum() < 0:          # keep the faces looking outwards
            F = F[:, ::-1]
        q = uv.reshape(-1, 2)
        return V, F, np.r_[q, q][F]

    def flange_eval(s, side, X, F, N):
        A, n = s.fa[side](X, F, N)
        T, _ = s.ft[side](X, F, N)
        B, _ = s.fb[side](X, F, N)
        un = lambda q: q / (np.linalg.norm(q, axis=-1, keepdims=True) + 1e-12)

        def soft(q, k):
            q = q.copy()
            for _ in range(k):
                q[1:-1] = .5 * q[1:-1] + .25 * (q[:-2] + q[2:])
            return q

        d = un(soft(un(A - T), 8) * .60 + soft(un(B - A), 8) * .40)      # carries on in the direction of the shoulder while the sleeve falls away below
        n = soft(n, 6)
        n = un(n - d * (n * d).sum(1, keepdims=True))
        w = np.linspace(0, 1, s.nrow)[None, :, None]
        A2 = soft(A, 2)
        L = s.flen[:, None, None]
        g = A2[:, None] + d[:, None] * w * L + n[:, None] * (.0016 + .0022 * np.sin(np.pi * .5 * w) - .0030 * w ** 2 * (L / .03))
        q, nq = s.fl[side](X, F, N)
        q, nq = q.reshape(s.nphi, s.nrow, 3), nq.reshape(s.nphi, s.nrow, 3)
        lift = np.maximum(.0024 + .0022 * w[..., 0] - ((g - q) * nq).sum(2), 0)
        for _ in range(3):
            lift[1:-1] = np.maximum(lift[1:-1], .25 * lift[:-2] + .5 * lift[1:-1] + .25 * lift[2:])
        return g + nq * lift[..., None]

    def tuck(s, grids, Y, gap=.0007):
        """shoulder pieces run under the pads of the restraint, never into them; grids = surfaces (n,m,3) that move together, the uppermost first"""
        if not hasattr(s, "under"):
            from driver_contact import Mesh
            x, y = np.meshgrid(np.arange(-.170, .1701, .002), np.arange(-.120, .1801, .002), indexing="ij")
            o = np.c_[x.ravel(), y.ravel(), np.full(x.size, -.06)]
            d = Mesh(*FT.hans_mesh(), True).cross(o, o + [0, 0, .30])
            s.under = np.where(d >= 0, -.06 + d, 9.0).reshape(x.shape)
        q = (grids[0].reshape(-1, 3) - Y[:, 3]) @ Y[:, :3]
        i, j = np.rint((q[:, 0] + .170) / .002).astype(int), np.rint((q[:, 1] + .120) / .002).astype(int)
        ok = (i >= 0) & (i < s.under.shape[0]) & (j >= 0) & (j < s.under.shape[1])
        u = np.where(ok, s.under[np.clip(i, 0, s.under.shape[0] - 1), np.clip(j, 0, s.under.shape[1] - 1)], 9.0)
        d = q[:, 2] - u + gap
        d = np.where((d > 0) & (d < .034), d, 0).reshape(grids[0].shape[:2])
        for _ in range(6):
            p = np.pad(d, 1, mode="edge")
            d = np.maximum(d, .82 * np.maximum.reduce([p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]]))
        return [g - d[..., None] * Y[:, 2] for g in grids]

    def cap_eval(s, side, X, F, N):
        P, n = s.ep[side](X, F, N)
        P, n = P.reshape(*s.ens, 3), n.reshape(*s.ens, 3)
        g, m = P.copy(), n.copy()
        for _ in range(6):                                     # padded and stitched: it bridges the small folds of the suit
            for q in (g, m):
                q[1:-1] = .5 * q[1:-1] + .25 * (q[:-2] + q[2:])
                q[:, 1:-1] = .5 * q[:, 1:-1] + .25 * (q[:, :-2] + q[:, 2:])
        m /= np.linalg.norm(m, axis=2, keepdims=True)
        sink = np.maximum(((P - g) * n).sum(2), 0)
        for _ in range(3):
            sink[1:-1] = np.maximum(sink[1:-1], .25 * (sink[:-2] + 2 * sink[1:-1] + sink[2:]))
        g = g + m * sink[..., None]
        return g + m * s.etop[..., None], g + m * s.ebot[..., None]

    # ------------------------------------------------ sliding tether: one strap from clip to clip, running free under the guides behind the collar
    LEN = None

    def tether(s, st):
        H, Y = st["helmet"], st["hans"]
        mid = FT.ap(Y, s.tp)                                    # under the guides (right to left)
        up0 = Y[:, :3] @ s.tup
        ends, ups = {}, {}
        for side in "RL":
            c, u, _, _ = s.slot[side]
            ends[side] = FT.ap(H, (c + np.array([0, -.0015, 0]))[None])[0]
            ups[side] = H[:, :3] @ u
        # free spans: a strap with the length it has at rest hangs a little slack and pulls straight when the head goes forward
        span = {"R": (ends["R"], mid[0]), "L": (mid[-1], ends["L"])}
        L = {k: np.linalg.norm(b - a) for k, (a, b) in span.items()}
        if s.LEN is None:
            Extras.LEN = (L["R"] + L["L"]) * 1.045
        slack = max(s.LEN - (L["R"] + L["L"]), 0) / 2
        rows = []
        Rh = st["hans"][:, :3]
        for side in "RL":
            a, b = span[side]
            t = np.linspace(0, 1, 23)[:, None]
            sag = np.sqrt(max(3 / 8 * slack * L[side], 0))
            side_out = Rh @ np.array([1.0 if side == "R" else -1.0, 0, 0])
            d = (a * (1 - t) + b * t) + (side_out * .35 + np.array([0, 0, -1.0])) * sag * 4 * t * (1 - t) * .9
            u = np.linspace(0, 1, 23)[:, None]
            up_ = ups[side] * (1 - u) + up0 * u if side == "R" else up0 * (1 - u) + ups[side] * u
            rows.append((d, up_))
        P = np.concatenate([rows[0][0][:-1], mid, rows[1][0][1:]])
        U = np.concatenate([rows[0][1][:-1], np.repeat(up0[None], len(mid), 0), rows[1][1][1:]])
        for _ in range(3):                                     # ease the bend at the guides
            k = np.r_[np.arange(14, 30), np.arange(len(P) - 30, len(P) - 14)]
            P[k] = .5 * P[k] + .25 * (P[k - 1] + P[k + 1])
        tg = np.gradient(P, axis=0)
        tg /= np.linalg.norm(tg, axis=1, keepdims=True)
        U = U - tg * (U * tg).sum(1, keepdims=True)
        U /= np.linalg.norm(U, axis=1, keepdims=True)
        w = np.linspace(-.5, .5, 9) * .0195
        g = P[:, None] + U[:, None] * w[None, :, None]
        return g, L

    def eval(s, st):
        """st: X cloth, body, helmet (3x4), hans (3x4), belts {name: grid}, buckle; returns {name: (V, F, uv per corner or None)}"""
        out = {}
        X, F = st["X"], s.F
        N = vnormals(X, F)
        for side in "RL":
            g = s.flange_eval(side, X, F, N)
            g = s.tuck([g], st["hans"], .0020)[0]
            if side == "R":
                g = g[:, ::-1]
            v, f, uv = BM.solid_uv(g, .0026)
            if side == "R":
                uv = np.stack([.0 + uv[..., 0].max() - uv[..., 0], uv[..., 1]], -1)
            out[f"Flange_{side}"] = (v, f, uv)
            top, bot = s.tuck(s.cap_eval(side, X, F, N), st["hans"])
            out[f"Epaulette_{side}"] = s.two_sided(top, bot, s.euv)
        if st.get("gR") is not None:
            for side in "RL":
                out[f"Glove_{side}"] = (st["g" + side].astype(float), s.hand[side + "_f"], None)
        g, _ = s.tether(st)
        out["Tether"] = BM.solid_uv(g, .0014)
        n = BM.normals(g)                                      # sewn FIA tab near the right clip, folded over the strap
        out["Tether_label"] = BM.solid_uv(g[5:16] + n[5:16] * (.0011 * np.sign((n[8, 4] * (g[8, 4] - FT.ap(st["helmet"], np.zeros((1, 3)))[0])).sum())), .0004)
        if st.get("first", True):                              # rigid: only needed once
            for k, (v, f) in s.dev.items():
                out[k] = (FT.ap(st["hans"], v), f, s.shuv if k == "Hans_shell" else None)
        out.update(s.head(st))
        out.update(s.buckle(st))
        out.update(s.lead(st))
        return out

    # ------------------------------------------------ head: skin, eyes, brows, lashes, balaclava, ear cups, boom microphone
    def head(s, st):
        import driver_head as HE
        if not hasattr(s, "hd"):
            s.hd = HE.Head(s, FT.hans_mesh(), st)
        o = s.hd(st)
        H = st["head"]                                         # 3x4 rest -> car of the head bone
        R_, t_ = H[:, :3], H[:, 3] + st["helmet"][:, :3] @ np.array([0, HE.FWD, 0])
        eye = s.eyes()
        look = st.get("gaze", np.array([0.0, 0.0]))            # yaw (left +), pitch (up +) in radians, relative to the head
        for side in "RL":
            V, F_ = s.eyeball()
            cy, sy, cp, sp = np.cos(look[0]), np.sin(look[0]), np.cos(look[1]), np.sin(look[1])
            Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
            Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
            uv = .5 + .5 * V[F_][:, :, [0, 2]] / .0066
            uv[V[F_][:, :, 1] < .004] = 2.0
            o[f"Eye_{side}"] = ((V @ (Rz @ Rx).T + eye[side]) @ R_.T + t_, F_, uv)
        if not hasattr(s, "hair"):
            s.hair = s.grow_hair(eye)
        o["Hair"] = (s.hair[0] @ R_.T + H[:, 3] + (t_ - H[:, 3]) * HE.face(s.hair[0][:, 2] / HE.SC)[:, None], s.hair[1], None)
        Hm = st["helmet"]
        for side, sg in (("R", 1), ("L", -1)):                 # ear cups sit in the cheek pads
            V, F_ = lathe([(0, 0), (.020, .0), (.026, .003), (.028, .008), (.0275, .013), (.030, .014), (.031, .019), (.027, .022), (.018, .0215), (0, .021)], 28)
            V = V * [1.0, 1.22, 1.0]
            Q = np.stack([[0, 1.0, 0], [0, 0, 1.0 * sg], [sg, 0, 0]], 1)
            o[f"Earcup_{side}"] = (FT.ap(Hm, V[:, [1, 0, 2]] @ Q.T + np.array([sg * .072, .010, .182])), F_ if sg > 0 else F_[:, ::-1], None)
        for side, sg in (("R", 1), ("L", -1)):
            if not hasattr(s, "ck"):
                s.ck = {}
            if side not in s.ck:
                s.ck[side] = HE.cheek(sg)
            for nm, (V, F_, _) in zip(("Cheekpad_", "Cheekpipe_"), s.ck[side]):
                o[nm + side] = (FT.ap(Hm, V), F_, None)
        p, _ = spline([(-.094, .060, .118), (-.084, .098, .118), (-.056, .130, .122), (-.028, .141, .127), (-.016, .140, .128)], 60)
        o["Mic_boom"] = (*tube(FT.ap(Hm, p), .0022, 8), None)
        V, F_ = lathe([(0, -.009), (.004, -.009), (.0068, -.006), (.0072, 0), (.0068, .006), (.004, .009), (0, .0095)], 20)
        o["Mic_foam"] = (FT.ap(Hm, V[:, [2, 1, 0]] + np.array([-.009, .139, .129])), F_, None)
        return o

    def grow_hair(s, eye):
        """eyebrows and upper lashes as fine tapered fibres on the rest head"""
        d = np.load("driver_src/male.npz")
        V, F = d["V"] * SC, d["F"]
        keep = (V[F].mean(1)[:, 2] > 1.57) & (V[F].mean(1)[:, 1] > .08)
        F = F[keep]
        r = np.random.default_rng(8)
        Vs, Fs, k = [], [], 0

        def fibre(p, d0, d1, L, rad):
            nonlocal k
            t = np.linspace(0, 1, 4)[:, None]
            c = p + (d0 * t + (d1 - d0) * t ** 2 * .5) * L
            a = np.cross(d0, [0, 0, 1.0])
            a /= np.linalg.norm(a) + 1e-9
            b = np.cross(d0, a)
            q = np.radians([0, 120, 240])
            ring = a * np.cos(q)[:, None] + b * np.sin(q)[:, None]
            v = (c[:, None] + ring[None] * (rad * (1 - .85 * t))[:, None]).reshape(-1, 3)
            f = [(i * 3 + j, i * 3 + (j + 1) % 3, (i + 1) * 3 + (j + 1) % 3) for i in range(3) for j in range(3)] + [(i * 3 + j, (i + 1) * 3 + (j + 1) % 3, (i + 1) * 3 + j) for i in range(3) for j in range(3)]
            Vs.append(v)
            Fs.append(np.array(f) + k)
            k += len(v)

        def hit(x, z):
            O = np.c_[x, np.full(len(x), .40), z]
            t, b = raycast(O, np.tile([0, -1.0, 0], (len(O), 1)), V, F)
            p = (V[F[t]] * b[..., None]).sum(1)
            n = np.cross(V[F[t, 1]] - V[F[t, 0]], V[F[t, 2]] - V[F[t, 0]])
            return p, n / np.linalg.norm(n, axis=1, keepdims=True)

        for sg in (1, -1):
            n = 340
            u = r.random(n) ** .85
            x = sg * (.0135 + u * .0400)
            z = 1.6215 + .0065 * np.sin(np.pi * np.clip(u, 0, 1) ** .8) - .004 * u ** 3 + (r.random(n) - .5) * .0085 * (1 - .75 * u)
            p, nn = hit(x, z)
            for i in range(n):
                d0 = np.array([sg * (.75 + .3 * u[i]), 0, .62 - .75 * u[i]]) + r.normal(size=3) * .13
                d0 = d0 - nn[i] * (d0 @ nn[i]) + nn[i] * .30
                d0 /= np.linalg.norm(d0)
                fibre(p[i], d0, d0 - nn[i] * .5, .0055 + .004 * r.random(), .000055)
            c = eye["R" if sg > 0 else "L"]
            t = np.linspace(np.radians(12), np.radians(168), 90)
            x, z = c[0] + .0130 * np.cos(t), c[2] - .0006 + .0058 * np.sin(t)
            y = c[1] + np.sqrt(np.maximum(.0132 ** 2 - (x - c[0]) ** 2 - (z - c[2]) ** 2, 1e-9))
            for i in range(len(t)):
                d0 = np.array([(x[i] - c[0]) * 32, 1.0, .10]) + r.normal(size=3) * .08
                d0 /= np.linalg.norm(d0)
                fibre(np.array([x[i], y[i], z[i]]), d0, d0 + np.array([0, -.5, 1.3]), .0068 + .002 * r.random(), .00006)
        return np.concatenate(Vs), np.concatenate(Fs)

    def eyes(s):
        """eyeball centres in the rest body: deepest points of the sockets"""
        b = np.load("driver_src/male.npz")["V"] * SC
        z = np.load("driver/face.npz") if __import__("os").path.exists("driver/face.npz") else None
        if z is not None:
            return {"R": z["R"], "L": z["L"]}
        raise SystemExit("run driver_face.py first")

    @staticmethod
    def eyeball(r=.0121, n=28):
        a = np.linspace(0, np.pi, n)
        prof = []
        for t in a:                                            # cornea bulge along +Y
            k = r + .0011 * np.exp(-(t / .42) ** 2)
            prof.append((k * np.sin(t), k * np.cos(t)))
        V, F = lathe(prof[::-1], 32)
        return V[:, [0, 2, 1]] * [-1, 1, 1], F

    def buckle(s, st):
        o = {}
        c = st["buckle"]
        gR, gL = st["belts"]["shoR"], st["belts"]["shoL"]
        n = BM.normals(gR)[-6:].mean((0, 1)) + BM.normals(gL)[-6:].mean((0, 1))
        R = frame_of(n, np.array([0, 0, 1.0]))
        put = lambda V, p=c, Q=R: V @ Q.T + p
        V, F = lathe([(0, -.007), (.029, -.007), (.0305, -.0055), (.0305, .002), (.0285, .0042), (.0262, .0046)])
        o["Buckle_body"] = (put(V), F, None)
        V, F = lathe([(.0255, .003), (.0255, .0085), (.0245, .0102), (.0225, .0108), (.013, .0100), (.0, .0094)])
        o["Buckle_dial"] = (put(V), F, None)
        V, F = box_ring(.040, .001, .0032, .0058)
        o["Buckle_bar"] = (put(V + [0, 0, .0125]), F, None)
        for nm, g in st["belts"].items():                      # tongues joining every strap to the buckle
            e = g[-1].mean(0) if nm.startswith("sho") else g[0].mean(0)
            e2 = g[-4].mean(0) if nm.startswith("sho") else g[3].mean(0)
            d = c - e
            L = np.linalg.norm(d)
            w = np.linalg.norm(g[0][-1] - g[0][0]) * .5
            q = np.linspace(0, 1, 9)
            side = np.cross(n / np.linalg.norm(n), d / L)
            P = np.array([[e2 * (1 - t) + c * t + side * u * (w * (1 - t) + .009 * t) - n / np.linalg.norm(n) * .001 for u in np.linspace(-1, 1, 5)] for t in q])
            v, f = BM.solid(P, .0024)
            o[f"Tongue_{nm}"] = (v, f, None)
        for side, g in (("R", gR), ("L", gL)):
            i = int(len(g) * .70)
            nn = BM.normals(g)[i].mean(0)
            t = g[i + 1].mean(0) - g[i - 1].mean(0)
            Q = frame_of(nn, t)
            V, F = box_ring(.056, .030, .0030, .0056)
            o[f"Slide_{side}"] = (V @ Q.T + g[i].mean(0) + nn / np.linalg.norm(nn) * .0022, F, None)
            m = g[i - 24:i + 2] + BM.normals(g)[i - 24:i + 2] * np.linspace(.0052, .0026, 26)[:, None, None]
            o[f"Tail_{side}"] = BM.solid_uv(m, .0016)
        return o

    # ------------------------------------------------ intercom
    def tape_grid(s, LX=.1285):
        """a strip of cloth tape wrapped over the outer edge of the right yoke leg (yoke frame), and the lead's path under it"""
        if hasattr(s, "tape"):
            return s.tape
        sh = dict(V=s.shell[0], F=s.shell[1])
        xs = np.linspace(.1224, .1420, 90)                      # from the crest of the lip (the belt lies inside it) over the outer edge
        yc, G = .018, []
        for a in np.linspace(-.5, .5, 9) * .023:
            O = np.c_[xs, np.full(len(xs), yc + a), np.full(len(xs), .40)]
            t, b = raycast(O, np.tile([0, 0, -1.0], (len(O), 1)), sh["V"], sh["F"])
            z = np.where(t >= 0, (sh["V"][sh["F"][t]] * b[..., None]).sum(1)[:, 2], np.nan)
            ok = np.isfinite(z)
            xe = xs[ok].max()
            lip = np.nanmax(z)
            pts = [(x, q) for x, q in zip(xs[ok], z[ok])] + [(LX, np.interp(LX, xs[ok], z[ok]) + .0046), (xe + .0012, lip - .002), (xe + .0020, lip - .015)]
            pts = np.array(sorted(pts[:-1]) + [pts[-1]])
            h = []
            for p in pts:                                      # taut over the lead and the lip
                while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (p[1] - h[-1][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-1][0]) > 0:
                    h.pop()
                h.append(p)
            h = np.array(h)
            q = np.r_[0, np.cumsum(np.linalg.norm(np.diff(h, axis=0), axis=1))]
            w = np.linspace(0, q[-1], 25)
            G.append(np.c_[np.interp(w, q, h[:, 0]), np.full(25, yc + a), np.interp(w, q, h[:, 1])])
        G = np.array(G)
        n = BM.normals(G)
        n *= np.sign(n[..., 2].mean())
        zl = np.nanmean([G[k][np.abs(G[k][:, 0] - LX).argmin(), 2] for k in range(9)]) - .0026
        T1, T2 = np.array([LX, yc + .0130, zl]), np.array([LX, yc - .0130, zl])
        s.tape = (G + n * .0006, T1, T2, np.array([0, -1.0, 0]))
        return s.tape

    def lead_ends(s, st):
        """driven points: helmet exit (2), tape (2), plug tail (2), car socket (2)"""
        H, Y = st["helmet"], st["hans"]
        h = lambda *p: FT.ap(H, np.array([p], float))[0]
        _, T1, T2, dr = s.tape_grid()
        T1, T2 = FT.ap(Y, T1[None])[0], FT.ap(Y, T2[None])[0]
        dr = Y[:, :3] @ dr
        a = np.array([h(.097, .040, .094), h(.1010, .0390, .0855)])
        tb = np.array([T1 - dr * .010, T1])
        # behind the tape the lead climbs over the lip; the plug lies outside it on the shoulder panel
        d = dr * 1.0 + np.array([.16, 0, .10])
        d /= np.linalg.norm(d)
        q = FT.ap(Y, np.array([[.1440, -.034, .1030]]))[0]
        # the plug lies on the shoulder cap: never in it
        if "capR" not in st:
            X = st["X"]
            top, bot = s.cap_eval("R", X, s.F, vnormals(X, s.F))
            n = BM.normals(top)
            st["capR"] = (top.reshape(-1, 3), (n * np.sign(((top - bot) * n).sum())).reshape(-1, 3))
        cp, cn = st["capR"]
        P = q + d * np.linspace(-.004, .078, 9)[:, None]
        D = np.linalg.norm(P[:, None] - cp[None], axis=2)
        j = D.argmin(1)
        near = D[np.arange(9), j] < .035
        if near.any():
            h = ((P - cp[j]) * cn[j]).sum(1)[near]
            q = q + cn[j][near].mean(0) * max(float((.0078 - h).max()), 0)
        return a, tb, T2, q, d

    SOCKET = np.array([[-.052, -.232, .775], [-.040, -.245, .772]])      # on the cage, just out of frame

    EDGE = np.array([-.154, -.062, .828])                      # where the lead crosses the front edge of the right seat wing

    def wing(s, y, z):
        """point and outward normal on the outer face of the right seat wing"""
        if not hasattr(s, "wr"):
            from driver_belts import Ray
            q = np.load("driver/seat.npz")
            s.wr = Ray(q["V"], q["F"])
        f = lambda a, b: .10 - s.wr(np.array([[.10, a, b]]), np.array([[-1.0, 0, 0]]))[0]
        n = np.array([1.0, -(f(y + .004, z) - f(y - .004, z)) / .008, -(f(y, z + .004) - f(y, z - .004)) / .008])
        return np.array([f(y, z), y, z]), n / np.linalg.norm(n)

    def clips(s):
        """the two clips that hold the cable on the seat: centre of the cable, its direction, normal of the shell, foot"""
        if not hasattr(s, "cl"):
            s.cl = []
            for (y, z), (dy, dz) in (((-.084, .796), (-.62, -.78)), ((-.149, .738), (-.80, -.60))):
                p, n = s.wing(y, z)
                t = np.array([0, dy, dz])
                t = t - n * (n @ t)
                s.cl.append((p + n * .0062, t / np.linalg.norm(t), n, p))
        return s.cl

    def lead_colliders(s, st):
        from driver_belts import Ray
        from driver_contact import Mesh
        from driver_rope import OneSided
        import driver_belts as BL
        z = np.load("driver/seat.npz")
        seat, hm = Mesh(z["V"], z["F"], True), Mesh(*FT.hans_mesh(), True)
        s.cs, s.cb, s.cy = OneSided(st["X"], s.F), OneSided(*BL.tri(st["belts"]["shoR"]), lift=.0016), [st["hans"]]
        yoke = lambda p: hm.dist((p - s.cy[0][:, 3]) @ s.cy[0][:, :3], .04)[0]
        return [s.cb, yoke, s.cs], [lambda p: seat.dist(p, .04)[0], s.cs, s.cb], Ray(z["V"], z["F"])

    def lead_move(s, st):
        import driver_belts as BL
        s.cs.move(st["X"])
        s.cb.move(BL.tri(st["belts"]["shoR"])[0])
        s.cy[0] = st["hans"]

    def default_ropes(s, st, col=None):
        """settled centre lines: thin lead from the helmet over the shoulder belt to the tape in a loose bow; coiled lead from the plug over the edge of the seat wing, held there by two clips, to the car's socket"""
        from driver_rope import Rope
        sd1, sd2, ray = col or s.lead_colliders(st)
        a, tb, T2, q, d = s.lead_ends(st)
        fw = tb[0] - tb[1]                                     # out of the front of the tape, forwards, then up in one bow to the helmet
        fw /= np.linalg.norm(fw)
        mid = .45 * a[1] + .55 * tb[0] + fw * .034 + np.array([.020, 0, .012])
        p, L = spline([a[0], a[1], mid, tb[0] + fw * .016 + [0, 0, .004], tb[0], tb[1]], 34)
        r1 = Rope(p, L * 1.02, .0026, sdf=sd1, stiff=1.6, stiff2=.16)
        e = np.array([q + d * .070, q + d * .078])
        (c1, t1, n1, _), (c2, t2, n2, _) = s.clips()
        E = s.EDGE
        A, la = spline([e[0], e[1], e[1] + d * .008 + np.array([-.004, .012, .020]), E + [-.020, .010, .004], E + [.002, .009, .011], c1 - t1 * .004, c1 + t1 * .004], 30)
        B, lb = spline([c1 + t1 * .004, (c1 + c2) / 2 + n1 * .004 + np.array([0, .012, -.022]), c2 - t2 * .004, c2 + t2 * .004], 30)
        C, lc = spline([c2 + t2 * .004, (c2 + s.SOCKET[0]) / 2 + np.array([.02, 0, -.01]), s.SOCKET[0], s.SOCKET[1]], 16)
        s.coil_end = 58 / 73
        r2 = Rope(np.concatenate([A, B[1:], C[1:]]), None, .0052, sdf=sd2, ray=ray, stiff=1.2, stiff2=.05, h=np.r_[np.full(29, la * 1.03 / 29), np.full(29, lb * 1.08 / 29), np.full(15, lc * 1.01 / 15)], pins=(28, 29, 57, 58))
        for _ in range(36):
            r1.frame(a, tb, (0, 0, -9.81), sub=10, damp=6)
            r2.frame(e, s.SOCKET, (0, 0, -9.81), sub=10, damp=6)
        return r1, r2

    def lead(s, st):
        o = {}
        if "rope" not in st:
            r1, r2 = s.default_ropes(st)
            st["rope"] = (r1.x, r2.x)
        c1, c2 = st["rope"]
        c1 = c1.copy()
        for _ in range(3):
            c1[2:-2] = .5 * c1[2:-2] + .25 * (c1[1:-3] + c1[3:-1])
        p1, _ = spline(c1, 90)
        o["Lead_thin"] = (*tube(p1, .0021, 10), None)
        d0 = (p1[3] - p1[0]) / np.linalg.norm(p1[3] - p1[0])
        ax = np.array([p1[0] + d0 * t for t in np.linspace(-.004, .022, 13)])
        o["Lead_relief"] = (*tube(ax, .0040 - .0012 * np.linspace(0, 1, 13) + .0005 * (np.arange(13) % 2), 14), None)
        a, tb, T2, q, d = s.lead_ends(st)
        p2, _ = spline([tb[1], T2, T2 * .55 + q * .45 + [0, 0, .002], q + d * .004], 40)
        o["Lead_mid"] = (*tube(p2, .0021, 10), None)
        prf = [(.0, .0026), (.007, .0036), (.010, .0052), (.012, .0056), (.030, .0056), (.0305, .0064), (.033, .0064), (.0335, .0056), (.052, .0056), (.0525, .0062), (.058, .0062), (.0585, .0050), (.066, .0040), (.076, .0030)]
        o["Lead_plug"] = (*tube(np.array([q + d * t for t, _ in prf]), [r for _, r in prf], 24), None)
        # coil 9 mm outside, wire 2.6 mm; turns set unevenly as in any used cord; behind the second clip it runs on straight
        x_ = np.linspace(0, 1, len(c2))
        nd = np.linspace(0, 1, 1900)
        c = np.stack([np.interp(nd, x_, c2[:, i]) for i in range(3)], 1)
        for _ in range(60):
            c[1:-1] = .5 * c[1:-1] + .25 * (c[:-2] + c[2:])
        t = np.gradient(c, axis=0)
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        u = np.cross(t, [.2, -.3, 1.0])
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        w = np.cross(t, u)
        f0, f1 = 31.5 / 73, 58 / 73 + .004                     # plain cable over the ridge of the seat wing, the coil starts behind the first clip
        x = np.clip((nd - f0) / (f1 - f0), 0, 1)
        g_ = x + sum(a * np.sin(2 * np.pi * m * x + p) / (2 * np.pi * m) for a, m, p in ((.12, 2, .4), (.10, 5, 2.0), (.09, 9, 4.1), (.07, 17, 1.2)))
        k = sstep(0, .03, x) * sstep(1, .975, x) * .0032 * (1 + .05 * np.sin(2 * np.pi * 6 * x + 1) + .03 * np.sin(2 * np.pi * 13 * x))
        ph = 2 * np.pi * 34 * g_
        o["Lead_coil"] = (*tube(c + (u * np.cos(ph)[:, None] + w * np.sin(ph)[:, None]) * k[:, None], .0025 - .0012 * np.clip(k / .0032, 0, 1), 9), None)
        if not hasattr(s, "clipm"):
            tri = lambda F: F if F.shape[1] == 3 else np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]])
            vs, fs = [], []
            for (cc, tt, nn, foot), ri in zip(s.clips(), (.0031, .0052)):
                b = np.cross(tt, nn)
                Q = np.stack([nn, b, tt], 1)
                v1, q1 = lathe([(ri, -.004), (ri + .0012, -.004), (ri + .0012, .004), (ri, .004), (ri, -.004)], 28)
                v2 = np.array([[x, y, z] for x in (-.0002, .0018) for y in (.0030, .0185) for z in (-.004, .004)])
                q2 = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
                v3, q3 = lathe([(.0033, 0), (.0031, .0012), (.0021, .0022), (0, .0025)], 20)
                for v, q, o0 in ((v1 @ Q.T + cc, q1, 0), (v2 @ Q.T + foot, q2, 0), (v3 @ np.stack([b, tt, nn], 1).T + foot + b * .0128 + nn * .0018, q3, 0)):
                    fs.append(tri(np.asarray(q)) + sum(map(len, vs)))
                    vs.append(v)
            s.clipm = (np.concatenate(vs), np.concatenate(fs))
        o["Lead_clip"] = (*s.clipm, None)
        g = FT.ap(st["hans"], s.tape_grid()[0].reshape(-1, 3)).reshape(9, 25, 3)
        o["Tape"] = BM.solid_uv(g, .0004)
        # homologation label on the outer wing of the yoke, reads from behind the driver
        if not hasattr(s, "label"):
            sh = dict(V=s.shell[0], F=s.shell[1])
            Y0 = FT.hans_xf()
            cam = Y0[:, :3].T @ (np.array([.1686, -.1171, .9280]) - Y0[:, 3])      # stuck where the lens can read it
            c = np.array([.156, -.044, .064])
            d = (c - cam) / np.linalg.norm(c - cam)
            t, b = raycast(cam[None], d[None], sh["V"], sh["F"])
            f0 = sh["F"][t[0]]
            p0 = (sh["V"][f0] * b[0][:, None]).sum(0)
            nn = np.cross(sh["V"][f0[1]] - sh["V"][f0[0]], sh["V"][f0[2]] - sh["V"][f0[0]])
            nn /= np.linalg.norm(nn)
            nn *= -np.sign(nn @ d)
            e1 = np.array([0, 1.0, 0]) - nn * nn[1]
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(nn, e1)
            O = np.array([[p0 + e1 * a + e2 * q + nn * .03 for q in np.linspace(-.5, .5, 7) * .0150] for a in np.linspace(-.5, .5, 13) * .0345]).reshape(-1, 3)
            t, b = raycast(O, np.tile(-nn, (len(O), 1)), sh["V"], sh["F"])
            h = np.where(t >= 0, (((sh["V"][sh["F"][t]] * b[..., None]).sum(1) - O) @ -nn), .03)
            h = np.clip(h, .020, .040)
            p = (O - nn * h[:, None]).reshape(13, 7, 3)
            for _ in range(2):
                p[1:-1] = .5 * p[1:-1] + .25 * (p[:-2] + p[2:])
                p[:, 1:-1] = .5 * p[:, 1:-1] + .25 * (p[:, :-2] + p[:, 2:])
            p = p + nn * .0007
            print("label seat mm", (h.min() * 1000).round(1), (h.max() * 1000).round(1), "at", p0.round(3), "normal", nn.round(2))
            v, f = BM.tri_grid(p)
            if np.cross(v[f[0, 1]] - v[f[0, 0]], v[f[0, 2]] - v[f[0, 0]]) @ nn < 0:
                f = f[:, ::-1]
            vv, uu = np.meshgrid(np.linspace(0, 1, 7), np.linspace(0, 1, 13))
            s.label = (v, f, np.stack([uu, vv], -1).reshape(-1, 2)[f])
        o["Hans_label"] = (FT.ap(st["hans"], s.label[0]), s.label[1], s.label[2])
        return o





def state(d, belts=None, helmet=None, hans=None):
    b = np.load("driver/belts.npz")
    if "belt_shoR" in d:                                      # a frame of the drive (fr2drape): its own belts, helmet and restraint
        belts, helmet, hans, b = {k[5:]: d[k].astype(float) for k in d.files if k.startswith("belt_")}, d["helmet"], d["hans"], dict(buckle=d["buckle"])
    G = {k[5:]: b[k] for k in b.files if k.startswith("grid_")} if belts is None else belts
    from driver_rig import BN as BN_
    M_ = d["T"][BN_.index("head")]
    return dict(X=(d["Xf"] if "Xf" in d else d["X"]).astype(float), body=d["body"], gR=d["gR"], gL=d["gL"], head=M_, helmet=FT.helmet_xf(d["T"]) if helmet is None else helmet, hans=FT.hans_xf() if hans is None else hans, belts=G, buckle=b["buckle"])


def cap_mask():
    """cloth vertices that carry the shoulder caps (1 under the cap, fading out over 9 mm): the pads of the restraint keep more distance there"""
    import driver_sim as DS
    from scipy.spatial import cKDTree
    E = Extras.__new__(Extras)
    E.g = DS.garment()
    E.F = E.g["F"]
    E.shoulder()
    m = np.zeros(len(E.g["X"]))
    for s in "RL":
        P, _ = E.ep[s](E.g["X"], E.F, vnormals(E.g["X"], E.F))
        d, _ = cKDTree(P).query(E.g["X"])
        m = np.maximum(m, 1 - np.clip((d - .003) / .009, 0, 1))
    np.save("driver/cap_mask.npy", m)
    print("cap mask", int((m > .5).sum()), "verts")


if __name__ == "__main__":
    if sys.argv[1] == "capmask":
        cap_mask()
        sys.exit()
    d = np.load(sys.argv[1])
    E = Extras(d)
    st = state(d)
    o = E.eval(st)
    np.savez(sys.argv[1], **{**{k: d[k] for k in d.files}, "Xf": E.hd.tuck(st["X"], st["body"]).astype(np.float32)})      # the neck edge of the suit goes between the layers of the collar
    np.savez("driver/fit.npz", helmet=st["helmet"], hans=st["hans"], T=d["T"])
    sv = {}
    for n, (v, f, uv) in o.items():
        sv[n + "|V"], sv[n + "|F"] = v.astype(np.float32), f
        if uv is not None:
            sv[n + "|UV"] = uv
    np.savez("driver/extras.npz", names=np.array(list(o)), **sv)
    _, L_ = E.tether(st)
    print("tether free spans mm", {k: round(float(v * 1000), 1) for k, v in L_.items()}, "strap length", round(E.LEN * 1000, 1))
    print("extras", {k: len(v[1]) for k, v in o.items()})
