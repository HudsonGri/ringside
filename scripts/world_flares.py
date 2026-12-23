import numpy as np, os
from scipy.ndimage import gaussian_filter
G = os.path.expanduser("~/ring/geo"); OUT = os.path.expanduser("~/ring/renders/world")
A = np.load(G + "/w_strip_pts.npz")["A"]; q = np.load(G + "/w_pts_sd.npz"); s, d, z, cl = q["s"].astype(float), q["d"].astype(float), A[:, 2].astype(float), A[:, 5]
g = (cl == 2) & (np.abs(d) < 25); s0 = 3200; ns, nd = 1400, 200
i, j = (s - s0).astype(int).clip(0, ns - 1), ((d + 25) / .25).astype(int).clip(0, nd - 1); f = i * nd + j
c = np.bincount(f[g], minlength=ns * nd).reshape(ns, nd).astype(float); v = np.bincount(f[g], weights=z[g], minlength=ns * nd).reshape(ns, nd)
gz = gaussian_filter(v, (1.2, 1.5)) / np.maximum(gaussian_filter(c, (1.2, 1.5)), 1e-6); gz[gaussian_filter(c, (1.2, 1.5)) < .01] = np.nan
h = z - gz.reshape(-1)[f]; ok = np.abs(d) < 25
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
W = [(3280, 3340), (3500, 3570), (3620, 3650), (3960, 4030), (4120, 4210), (4300, 4380), (3780, 3820), (4400, 4500)]
fig, ax = plt.subplots(4, 2, figsize=(20, 20)); ax = ax.ravel()
for a, (lo, hi) in zip(ax, W):
    m = ok & (s > lo) & (s < hi) & (h > .25) & (h < 4.5); p = a.scatter(s[m], d[m], s=2.0, c=h[m], cmap="turbo", vmin=.2, vmax=4); a.set_xlim(lo, hi); a.set_ylim(-14, 14); a.set_title(f"{lo}-{hi}"); a.grid(alpha=.3); a.set_yticks(range(-14, 15, 2))
plt.colorbar(p, ax=ax.tolist(), shrink=.4); plt.savefig(OUT + "/flares.png", dpi=62, bbox_inches="tight")
