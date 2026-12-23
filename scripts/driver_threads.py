"""Cloth that shows through a belt or lies in the pads of the head restraint goes under them: one fixed small dent for the whole film, added by driver_shape.py.
python driver_threads.py v16 -> driver/shape_extra.npy"""
import sys

import numpy as np

import driver_belts as BL
import driver_finish as DF
import driver_fit as FT
import driver_shape as SH
from driver_contact import Mesh, ap, edges, inv
from scipy.spatial.transform import Rotation as Ro

pos = np.array([.1686, -.1171, .9280])                          # the lens of the shot, as in driver_capdip.py
RC = Ro.from_euler("xyz", [73.614, 1.685, 33.083], degrees=True).as_matrix()


def proj(P):
    d = (np.asarray(P) - pos) @ RC
    n = np.linalg.norm(d, axis=-1)
    d = d / n[..., None]
    th, ph = np.arccos(np.clip(-d[..., 2], -1, 1)), np.arctan2(d[..., 1], d[..., 0])
    a1, a3 = .0674129161576686, -9.66230022076014e-06
    r = th / a1
    for _ in range(20):
        r = r - (a1 * r + a3 * r ** 3 - th) / (a1 + 3 * a3 * r ** 2)
    return np.stack([960 + r * np.cos(ph) * 1920 / 36, 409 - r * np.sin(ph) * 1920 / 36], -1), n


def main(V):
    g, z, L, R, A, X, J = SH.setup(V)
    reg, F = g["reg"], g["F"]
    BK, ST = np.load("driver/bake.npz"), np.load("driver/seat.npz")
    tri = lambda f: f if f.shape[1] == 3 else np.r_[f[:, [0, 1, 2]], f[:, [0, 2, 3]]]
    N = SH.normals(X, F, L, 8)
    pad = np.zeros(len(X))
    hm = Mesh(*FT.hans_mesh(), True)
    for t in range(0, len(A), 5):                               # the deepest the cloth ever lies in the restraint
        p = inv(BK["hans"][t], np.asarray(A[t]).astype(float))
        k = np.where((np.abs(p) < .26).all(1) & (reg < 2))[0]
        d = hm.dist(p[k], .03)[0]
        pad[k] = np.maximum(pad[k], np.where(d < .0007, .0007 - d, 0))
    pad = np.minimum(pad, .0085)
    for _ in range(4):
        pad = np.maximum(pad, L @ pad)
    for _ in range(4):
        pad = .5 * pad + .5 * (L @ pad)
    vis = F[DF.visible_faces(g)]
    E, st = edges(vis), Mesh(ST["V"], ST["F"], False)
    su = Mesh(np.asarray(A[0]), vis, False)
    hs = Mesh(BK["Hans_shell|V"].astype(float), tri(BK["Hans_shell|F"]), False)

    def threads(t, extra=None):
        """edges of the cloth that the lens sees going through a belt in frame t"""
        x = np.asarray(A[t]).astype(float)
        if extra is not None:
            x = x + np.einsum("nij,nj->ni", R.M(t)[..., :3], extra)
        a, b, out, moved = x[E[:, 0]], x[E[:, 1]], [], False
        for n in ("lapR", "lapL", "shoR", "shoL"):
            v, f = BL.tri(z["belt_" + n][t].astype(float))
            m = Mesh(v, f, False)
            lo, hi = v.min(0) - .01, v.max(0) + .01
            k = np.where(((a > lo) & (a < hi)).all(1))[0]
            c = m.cross(a[k], b[k])
            k, c = k[c >= 0], c[c >= 0]
            if not len(k):
                continue
            e = b[k] - a[k]
            p = a[k] + e / np.linalg.norm(e, axis=1, keepdims=True) * c[:, None]
            px = proj(p)[0]
            o = np.tile(pos, (len(p), 1))
            u = p - pos
            q = p - u / np.linalg.norm(u, axis=1, keepdims=True) * .003
            if not moved:
                su.move(x)
                moved = True
            ok = (px[:, 0] > 0) & (px[:, 0] < 1920) & (px[:, 1] > 0) & (px[:, 1] < 818) & (su.cross(o, q) < 0) & (st.cross(o, q) < 0)
            ok &= hs.cross(inv(BK["hans"][t], o), inv(BK["hans"][t], q)) < 0
            out += k[ok].tolist()
        return out

    hit = {t: threads(t) for t in range(0, len(A), 2)}
    hit = {t: k for t, k in hit.items() if k}
    print("threads through belts seen in v16:", {t + 1: len(k) for t, k in hit.items()}, flush=True)
    near = sorted({min(max(t + d, 0), len(A) - 1) for t in hit for d in (-6, -3, 0, 1, 3)})
    base = np.zeros(len(X))
    base[np.unique([E[i] for k in hit.values() for i in k])] = 1
    best = None
    for depth, wide in ((0, 0), (.0028, 6), (.0045, 9), (.0070, 12), (.0100, 16), (-.0030, 6)):
        belt = base.copy()
        for _ in range(wide):
            belt = np.maximum(belt, np.minimum(1, 1.7 * (L @ belt)))
        for _ in range(5):
            belt = .5 * belt + .5 * (L @ belt)
        x = -N * (pad + depth * belt)[:, None]
        c = sum(len(threads(t, x)) for t in near)
        print("  depth mm %.1f, reach %d: threads seen in %d frames %d" % (depth * 1000, wide, len(near), c), flush=True)
        if best is None or c < best[0]:
            best = (c, depth, x)
    np.save("driver/shape_extra.npy", best[2])
    print("under the restraint: points", int((pad > 1e-4).sum()), "deepest mm", round(pad.max() * 1000, 1), "| belts: chosen depth mm", best[1] * 1000, "threads left", best[0])


if __name__ == "__main__":
    main(sys.argv[1])
