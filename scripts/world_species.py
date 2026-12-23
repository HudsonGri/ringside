"""Species features per tree: first-return ground share, canopy reflectance, crown porosity. Classify spruce/broadleaf -> geo/w_trees.npz"""
import laspy, numpy as np, os, rasterio
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
G = os.path.expanduser("~/ring/geo"); OUT = os.path.expanduser("~/ring/renders/world"); OFF = (352500., 5580800., 450.)
Rz = np.load(G + "/w_rasters.npz"); dgm = Rz["dgm"]; dom = Rz["dom"]; E0, N0 = int(Rz["E0"]), int(Rz["N0"]); H, W = dgm.shape
F = {k: np.zeros(W * H) for k in ("n1", "g1", "nr", "rf", "dep", "pw", "nc")}
for t in ("352_5580", "352_5581"):
    with laspy.open(f"{G}/las_{t}.laz") as f:
        for c in f.chunk_iterator(6_000_000):
            i = (np.asarray(c.x) - E0).astype(int).clip(0, W - 1); j = (np.asarray(c.y) - N0).astype(int).clip(0, H - 1); k = j * W + i; cl = np.asarray(c.classification); r1 = np.asarray(c.return_number) == 1; z = np.asarray(c.z)
            hh = z - dgm.ravel()[k]; can = hh > 3; B = lambda m, w=None: np.bincount(k[m], weights=None if w is None else w[m], minlength=W * H)
            F["n1"] += B(r1); F["g1"] += B(r1 & (hh < 1.0)); F["nc"] += B(can); F["rf"] += B(can, np.asarray(c["Reflectance"]).astype(float)); F["pw"] += B(can, np.asarray(c["Pulse width"]).astype(float)); F["nr"] += B(can & r1); F["dep"] += B(can & r1, (dom.ravel()[k] - z).clip(0, 30))
S = {k: gaussian_filter(v.reshape(H, W), 1.8) for k, v in F.items()}
g1 = S["g1"] / np.maximum(S["n1"], .2); rf = S["rf"] / np.maximum(S["nc"], .2); dep = S["dep"] / np.maximum(S["nr"], .2); pw = S["pw"] / np.maximum(S["nc"], .2)
t = dict(np.load(G + "/w_trees_raw.npz")); i = (t["x"] + OFF[0] - E0).astype(int); j = (t["y"] + OFF[1] - N0).astype(int)
for n, a in (("g1", g1), ("rfl", rf), ("dep", dep), ("pw", pw)): t[n] = a[j, i]
T = np.load(G + "/w_track_raw_ext.npz"); K = cKDTree(np.c_[T["x"], T["y"]]); dist, q = K.query(np.c_[t["x"], t["y"]]); t["s"] = T["S"][q]; t["d"] = (t["y"] - T["y"][q]) * T["tx"][q] - (t["x"] - T["x"][q]) * T["ty"][q]
s, d, h = t["s"], t["d"], t["h"]
A = (h > 10) & (((s > 3340) & (s < 3500)) | ((s > 3650) & (s < 3950))) & (d > 14) & (d < 60); Bm = (h > 18) & (s > 3600) & (s < 3800) & (d < -14) & (d > -45)
for n in ("g1", "rfl", "dep", "pw", "gf", "bright"): print(n, "spruce", np.percentile(t[n][A], [10, 50, 90]).round(3), "right slope", np.percentile(t[n][Bm], [10, 50, 90]).round(3))
np.savez(G + "/w_trees_feat.npz", **t)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 4, figsize=(26, 8)); m = h > 8
for a, n in zip(ax, ("g1", "rfl", "dep", "pw")):
    lo, hi = np.percentile(t[n][m], [3, 97]); p = a.scatter(t["x"][m], t["y"][m], c=t[n][m], s=5, cmap="turbo", vmin=lo, vmax=hi); a.plot(T["x"], T["y"], "k", lw=1); a.set_xlim(-450, 480); a.set_ylim(-300, 760); a.set_title(n); plt.colorbar(p, ax=a, shrink=.6)
plt.tight_layout(); plt.savefig(OUT + "/species.png", dpi=56)
