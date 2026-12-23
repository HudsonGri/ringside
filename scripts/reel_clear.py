"""Does a drone path hit a tree? python reel_clear.py "290:0,-24,14.5;310:0,-21,14;..." -> nearest twig per film frame (camera points in our car's level frame, linear between keys, smoothed like the shot)"""
import numpy as np, os, sys
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Ro
R = os.path.expanduser("~/ring/"); A = np.load(R + "out/anim.npz"); q = np.load(R + "geo/w_scatter.npz"); L = np.load(R + "geo/reel_libpts.npz"); kids = {}
for n in L.files: kids.setdefault(n.rsplit("_", 1)[0], []).append(n)
[v.sort() for v in kids.values()]
M = dict(SPRUCE="LIB_SPRUCE", SPRUCE_EDGE="LIB_SPRUCE_EDGE", BEECH_WALL="LIB_BEECH_WALL", CONIF_TALL="LIB_CONIF_TALL", BEECH_TALL="LIB_BEECH_TALL", BEECH_EDGE="LIB_BEECH_EDGE", YOUNG="LIB_YOUNG", USHRUB="LIB_SHRUB", BEECH_POLE="LIB_BEECH_POLE", LARCH="LIB_LARCH", LIMB="LIB_LIMB", LIMBTREE="LIB_BEECH_POLE", YSPRUCE="LIB_SPRUCE_EDGE", UYOUNG="LIB_YOUNG", OPEN="LIB_OPEN", YOPEN="LIB_YOUNG_OPEN", SLOPE="LIB_SLOPE", THICKET="LIB_THICKET", RAGGED="LIB_RAGGED", DARKPOLE="LIB_DARKPOLE")
def cam(keys, F):
    k = np.array(sorted(keys)); p = np.stack([np.interp(F, k[:, 0], k[:, i]) for i in (1, 2, 3)], 1); t = (F - 1) / 25; I = lambda n: np.interp(t, A["t"], A["ego_" + n]); y = I("yaw"); c, s = np.cos(y), np.sin(y); return np.c_[I("x") + c * p[:, 0] - s * p[:, 1], I("y") + s * p[:, 0] + c * p[:, 1], I("z") + p[:, 2]]
def clearance(C):
    T = cKDTree(C); best = np.full(len(C), 99.); who = [""] * len(C); mid = cKDTree(C[:, :2])
    for k, lib in M.items():
        P = q[k + "_p"].astype(float); d, _ = mid.query(P[:, :2], distance_upper_bound=16.)
        for i in np.flatnonzero(np.isfinite(d)):
            v = kids[lib][q[k + "_i"][i] % len(kids[lib])]; X = Ro.from_euler("xyz", q[k + "_r"][i]).apply(L[v] * q[k + "_s"][i]) + P[i]; X = X[X[:, 2] > C[:, 2].min() - 6]
            if len(X): e, j = cKDTree(X).query(C); w = e < best; best[w] = e[w]; [who.__setitem__(a, k) for a in np.flatnonzero(w)]
    return best, who
if __name__ == "__main__":
    for path in sys.argv[1:]:
        K = [(float(a.split(":")[0]), *map(float, a.split(":")[1].split(","))) for a in path.split(";")]; F = np.arange(K[0][0], K[-1][0] + 1); b, w = clearance(cam(K, F)); i = int(b.argmin()); print("CLEAR nearest twig %.1f m at frame %d (%s) | per 10 frames %s" % (b[i], F[i], w[i], b[::10].round(1).tolist()))
