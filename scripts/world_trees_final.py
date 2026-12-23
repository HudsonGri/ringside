"""Classify + clean tree list, add shrubs. -> geo/w_trees.npz (x,y,z,h,sp,s,d) sp: 0 spruce/fir, 1 bare broadleaf, 2 bare shrub"""
import numpy as np, os
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree
G = os.path.expanduser("~/ring/geo"); OUT = os.path.expanduser("~/ring/renders/world"); OFF = (352500., 5580800., 450.)
t = dict(np.load(G + "/w_trees_feat.npz")); X = np.c_[(t["rfl"] + 11.3) / 1.6, (t["pw"] - 4.3) / .95]
rng = np.random.default_rng(1); big = t["h"] > 8; mu = np.array([[1., 1.], [-1.4, -1.3]]); P = np.ones(2) / 2; C = [np.eye(2) * .5] * 2       # 2-class EM
for _ in range(60):
    L = np.stack([P[k] * np.exp(-.5 * np.einsum("ij,jk,ik->i", X[big] - mu[k], np.linalg.inv(C[k]), X[big] - mu[k])) / np.sqrt(np.linalg.det(C[k])) for k in range(2)], 1); r = L / (L.sum(1, keepdims=True) + 1e-12)
    for k in range(2): w = r[:, k:k + 1]; mu[k] = (w * X[big]).sum(0) / w.sum(); q = X[big] - mu[k]; C[k] = (w * q).T @ q / w.sum() + 1e-3 * np.eye(2); P[k] = w.mean()
L = np.stack([P[k] * np.exp(-.5 * np.einsum("ij,jk,ik->i", X - mu[k], np.linalg.inv(C[k]), X - mu[k])) / np.sqrt(np.linalg.det(C[k])) for k in range(2)], 1); pb = L[:, 1] / (L.sum(1) + 1e-12)
print("class centres rfl/pw:", [(round(m[0] * 1.6 - 11.3, 2), round(m[1] * .95 + 4.3, 2)) for m in mu], "share", P.round(2))
# stands are coherent: vote with neighbours within 7 m
K = cKDTree(np.c_[t["x"], t["y"]]); nb = K.query_ball_point(np.c_[t["x"], t["y"]], 7.0); pv = np.array([.5 * pb[i] + .5 * np.mean(pb[n]) for i, n in enumerate(nb)]); sp = (pv > .5).astype(int)
R = np.load(G + "/w_rasters.npz"); chm = np.clip(R["dom"] - R["dgm"], 0, 45); E0, N0 = int(R["E0"]), int(R["N0"]); sm = gaussian_filter(chm, .5); pk = (sm == maximum_filter(sm, 3)) & (sm > 1.1) & (sm < 5.5); jj, ii = np.nonzero(pk)
x, y = ii + E0 + .5 - OFF[0], jj + N0 + .5 - OFF[1]; T = np.load(G + "/w_track_raw_ext.npz"); KT = cKDTree(np.c_[T["x"], T["y"]]); ds, q = KT.query(np.c_[x, y]); d = (y - T["y"][q]) * T["tx"][q] - (x - T["x"][q]) * T["ty"][q]; s = T["S"][q]
al = np.interp(s, T["S"], np.full(len(T["S"]), 8.4)); far = K.query(np.c_[x, y])[0]; m = (np.abs(d) > al) & (far > 1.6) & (ds < 120); print("shrubs", m.sum())
keep = np.abs(t["d"]) > 8.0; print("trees dropped inside the corridor", (~keep).sum())
o = {k: np.r_[t[k][keep], v[m]] for k, v in dict(x=x, y=y, z=R["dgm"][jj, ii] - OFF[2], h=chm[jj, ii], s=s, d=d).items()}; o["sp"] = np.r_[sp[keep], np.full(m.sum(), 2)]
np.savez(G + "/w_trees.npz", **o)
for a in range(3300, 4700, 100):
    print(a, end=" ")
    for sd, n in ((1, "L"), (-1, "R")):
        for lo, hi in ((8, 22), (22, 45)): m = (o["s"] > a) & (o["s"] < a + 100) & (o["d"] * sd > lo) & (o["d"] * sd < hi); print(f"{n}{lo}-{hi}: con {np.sum(m & (o['sp'] == 0))} bare {np.sum(m & (o['sp'] == 1))} shr {np.sum(m & (o['sp'] == 2))}", end=" | ")
    print()
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.figure(figsize=(13, 13)); c = np.array(["#0a5c1a", "#b5651d", "#d8b36a"])[o["sp"]]; plt.scatter(o["x"], o["y"], c=c, s=np.clip(o["h"], 2, 35) * .55, lw=0); plt.plot(T["x"], T["y"], "k", lw=1.5)
for a in range(3300, 4701, 100): i = np.argmin(abs(T["S"] - a)); plt.text(T["x"][i], T["y"][i], str(a), fontsize=9, color="b")
plt.xlim(-420, 480); plt.ylim(-300, 760); plt.tight_layout(); plt.savefig(OUT + "/treemap.png", dpi=62)
