"""6-point harness as taut webbing: each strap line is the convex envelope (a pulled string) over body + suit allowance and the HANS yoke.
-> driver/belts.npz : strap grids (n_len, n_wid, 3) with outward normals, buckle frame, HANS collider, flesh press-in"""
import numpy as np
import warp as wp
import driver_fit as FT
import driver_sim as DS
import driver_pose as P
from driver_rig import skin, BN
from driver_grip import SDF

X0 = P.X0
SUIT = 0.0088                                                 # suit layers squeezed under webbing
SLOT = dict(R=(X0 + 0.094, -0.190, 0.801), L=(X0 - 0.094, -0.190, 0.801))


@wp.kernel
def k_ray(m: wp.uint64, o: wp.array(dtype=wp.vec3), d: wp.array(dtype=wp.vec3), t: wp.array(dtype=float)):
    i = wp.tid()
    q = wp.mesh_query_ray(m, o[i], d[i], 2.0)
    t[i] = 9.0
    if q.result:
        t[i] = q.t


class Ray:
    def __init__(self, V, F):
        self.m = wp.Mesh(points=wp.array(V.astype(np.float32), dtype=wp.vec3), indices=wp.array(F.astype(np.int32).ravel(), dtype=int))

    def __call__(self, O, D):
        t = wp.zeros(len(O), dtype=float)
        wp.launch(k_ray, len(O), [self.m.id, wp.array(np.asarray(O, np.float32), dtype=wp.vec3), wp.array(np.asarray(D, np.float32), dtype=wp.vec3), t])
        return t.numpy().astype(float)


def hull_chain(p, a, b, up):
    """outer taut chain from a to b over points p (all 2D), staying on the side 'up' (sign of cross)"""
    q = [a] + [x for x in p] + [b]
    out = []
    for x in q:
        while len(out) >= 2:
            u, v = out[-1] - out[-2], x - out[-1]
            if (u[0] * v[1] - u[1] * v[0]) * up >= 0:         # turns outward: middle point is slack
                out.pop()
            else:
                break
        out.append(x)
    return np.array(out)


def resample(c, n):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    q = np.linspace(0, s[-1], n)
    return np.stack([np.interp(q, s, c[:, i]) for i in range(c.shape[1])], 1), s[-1]


def round_corners(g, k=6):
    """webbing has thickness: soften hull kinks a little along the length, ends fixed"""
    for _ in range(k):
        m = g.copy()
        m[1:-1] = g[1:-1] * .5 + (g[:-2] + g[2:]) * .25
        g = m
    return g


def grid_normals(g):
    du = np.gradient(g, axis=0)
    dv = np.gradient(g, axis=1)
    n = np.cross(du, dv)
    return n / (np.linalg.norm(n, axis=2, keepdims=True) + 1e-12)


def build(out="driver/belts.npz"):
    V, F, W = DS.load_body()
    T, Q = DS.target_pose()
    B = skin(V, W, T).astype(float)
    K = FT.kit()
    HV, HF = FT.hans_mesh(K)
    import driver_hans as DH                                  # the straps run on the legs, beside the collar: only the legs count for them
    q_ = HV[HF].mean(1)
    u_, h_, _ = DH.leg_uv(q_[:, 0], q_[:, 1], q_[:, 2])
    HL = HF[(np.abs(q_[:, 0]) > .0615) & (h_ < .011) & (q_[:, 1] > -.106)]
    HV = FT.ap(FT.hans_xf(), HV)
    pr = FT.press(B, HV, HF)
    B = B + pr
    # arms must not catch the rays
    keep = W[:, [BN.index(b) for b in BN if b.split(".")[0] in ("uparm", "loarm", "hand", "head", "neck")]].sum(1) < .5
    Fb = F[keep[F].all(1)]
    rb, rh = Ray(B, Fb), Ray(HV, HL)
    lapk = keep & ~((W[:, [BN.index("thigh.R"), BN.index("thigh.L"), BN.index("shin.R"), BN.index("shin.L")]].sum(1) > .5) & (B[:, 1] > 0.315))
    rl = Ray(B, F[lapk[F].all(1)])
    R = {}
    C = np.array([0.03, 0.60])                                 # (y,z) pivot inside the chest
    zb = 0.478
    o = np.array([[X0, 0.8, zb]])
    by = 0.8 - rb(o, [[0, -1, 0]])[0]
    bk = np.array([X0, by + SUIT + 0.010, zb])                 # buckle centre
    nW = 11
    for s, sg in (("R", 1), ("L", -1)):
        a = np.array(SLOT[s])
        lines = []
        for w in np.linspace(-.5, .5, nW) * 0.050:
            end = bk + np.array([sg * 0.026 + w * .92, 0.004, 0.030])
            ph = np.radians(np.arange(168, -58, -0.6))
            # lateral position along the strap: beside the collar, along the yoke leg, in to the buckle
            xo = np.interp(-ph, -np.radians([168, 120, 90, 60, 38, 10, -15, -45]), [.096, .1005, .100, .095, .087, .070, .054, .030]) * sg
            D = np.stack([np.zeros_like(ph), np.cos(ph), np.sin(ph)], 1)
            O = np.c_[X0 + xo + w, np.full(len(ph), C[0]), np.full(len(ph), C[1])] + D * 0.55
            tb = 0.55 - rb(O, -D) + SUIT
            th = 0.55 - rh(O, -D) + 0.0022
            r = np.maximum(np.where(tb > 0, tb, 0), np.where(th > 0, th, 0))
            ok = r > 0.03
            p = np.stack([C[0] + r * np.cos(ph), C[1] + r * np.sin(ph)], 1)
            ok &= (p[:, 0] > a[1] + 0.02) & ((p[:, 1] > end[2] + 0.02) | (p[:, 0] < 0.05))
            q = hull_chain(p[ok], a[1:], end[1:], +1)
            q, L = resample(q, 150)
            ang = np.arctan2(q[:, 1] - C[1], q[:, 0] - C[0])
            ang = np.where(ang < -2.5, ang + 2 * np.pi, ang)
            xx = np.interp(-ang, -ph, xo)
            u = np.linspace(0, 1, len(q))
            xx = np.where(u < .12, np.interp(u, [0, .12], [sg * .096, np.interp(.12, u, xx)]), xx)
            xx = np.where(u > .90, np.interp(u, [.90, 1], [np.interp(.90, u, xx), sg * .026]), xx)
            lines.append(np.c_[X0 + xx + w, q])
        g = round_corners(np.array(lines).transpose(1, 0, 2), 3)
        from driver_contact import Mesh
        yk = Mesh(HV, HL, False)                              # clear the yoke's corners after smoothing
        hs = lambda p: yk.dist(p, .03)[0]
        cl = 0.0026
        for it in range(30):
            n = grid_normals(g)
            n = n * np.sign(((g - np.array([X0, 0.10, 0.60])) * n).sum(2).mean())
            mid = np.concatenate([g, (g[:, :1] + g[:, 1:2]) / 2, (g[:, -1:] + g[:, -2:-1]) / 2], 1)
            d = hs(mid.reshape(-1, 3)).reshape(mid.shape[:2])
            d2 = hs((mid - .5 * cl * np.concatenate([n, n[:, :1], n[:, -1:]], 1)).reshape(-1, 3)).reshape(mid.shape[:2])
            lift = np.where(np.minimum(np.abs(d), np.abs(d2)) < .03, np.maximum(cl - np.minimum(d, d2 + .5 * cl), 0), 0)
            lift[:3] = 0
            lift = lift.max(1)                                 # webbing is stiff across its width
            for _ in range(3):
                lift = np.maximum(lift, np.convolve(np.pad(lift, 2, mode="edge"), [.1, .25, .3, .25, .1], "valid"))
            lift[0] = lift[-1] = 0
            if lift.max() < 2e-4:
                break
            g = g + n * (lift * .8)[:, None, None]
        print("strap", s, "yoke clearance passes", it, "left mm", round(float(lift.max() * 1000), 2))
        R["sho" + s] = g
        # lap strap: plane tilted down towards the hip anchors
        lines = []
        for w in np.linspace(-.5, .5, nW) * 0.050:
            ph = np.radians(np.arange(2, 112, 1.5))
            c = np.array([X0, 0.215])
            zc = zb - 0.030 - 0.165 * np.clip(ph / np.radians(100), 0, 1) ** 1.15 + w * np.cos(ph * .35)
            D = np.stack([np.sin(ph) * sg, np.cos(ph), np.zeros_like(ph)], 1)
            O = np.c_[np.full(len(ph), c[0]), np.full(len(ph), c[1]), zc] + D * .5
            r = 0.5 - rl(O, -D) + SUIT
            p = np.stack([(c[0] + r * np.sin(ph) * sg - X0) * sg, c[1] + r * np.cos(ph)], 1)
            ok = r > .03
            a2 = np.array([0.034, bk[1] - 0.001])
            b2 = np.array([0.205, 0.085])
            q = hull_chain(p[ok], a2, b2, +1)
            q, L = resample(q, 90)
            an = np.arctan2(q[:, 0], q[:, 1] - c[1])
            zz = np.interp(an, ph, zc)
            zz = np.where(np.linspace(0, 1, 90) < .1, np.interp(np.linspace(0, 1, 90), [0, .1], [zb - .012 + w * .9, np.interp(.1, np.linspace(0, 1, 90), zz)]), zz)
            lines.append(np.c_[X0 + sg * q[:, 0], q[:, 1], zz])
        g = round_corners(np.array(lines).transpose(1, 0, 2), 4)
        R["lap" + s] = g if sg < 0 else g[:, ::-1]
        lines = []
        # crotch straps: from the buckle down over the lower belly and at once between the legs to the slot in the seat, not out along the thighs
        q = np.array([bk[1], zb]) + np.array([(0, -.030), (.030, -.041), (.060, -.053), (.086, -.069), (.102, -.090), (.107, -.116), (.101, -.146), (.090, -.178)])
        for _ in range(3):
            q = np.concatenate([q[:1], np.stack([.75 * q[:-1] + .25 * q[1:], .25 * q[:-1] + .75 * q[1:]], 1).reshape(-1, 2), q[-1:]])
        q, L = resample(q, 40)
        for w in np.linspace(-.5, .5, 5) * 0.036:
            lines.append(np.c_[np.full(len(q), X0 + sg * 0.021 + w), q])
        R["sub" + s] = round_corners(np.array(lines).transpose(1, 0, 2), 3)
    # orient normals away from the body
    ctr = np.array([X0, 0.12, 0.52])
    out_ = {}
    for k, g in R.items():
        n = grid_normals(g)
        if ((g - ctr) * n).sum(2).mean() < 0:
            g = g[:, ::-1]
        out_["grid_" + k] = g
        print(k, g.shape, "length", round(float(np.linalg.norm(np.diff(g[:, g.shape[1] // 2], axis=0), axis=1).sum()), 3))
    np.savez(out, buckle=bk, HV=HV, HF=HF, press=pr, **out_)


def tri(g):
    n, m = g.shape[:2]
    i = np.arange((n - 1) * (m - 1))
    r, c = i // (m - 1), i % (m - 1)
    a = r * m + c
    return g.reshape(-1, 3), np.r_[np.c_[a, a + m, a + m + 1], np.c_[a, a + m + 1, a + 1]]


if __name__ == "__main__":
    build()
