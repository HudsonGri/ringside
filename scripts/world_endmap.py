import numpy as np, os, rasterio
from scipy.ndimage import gaussian_filter
G = os.path.expanduser("~/ring/geo"); OUT = os.path.expanduser("~/ring/renders/world"); OFF = np.array([352500., 5580800., 450.])
A = np.load(G + "/w_strip_pts_ext.npz")["A"]; q = np.load(G + "/w_pts_sd_ext.npz"); s, d = q["s"].astype(float), q["d"].astype(float); x, y, z, cl = A[:, 0].astype(float), A[:, 1].astype(float), A[:, 2].astype(float), A[:, 5]; T = np.load(G + "/w_track_raw_ext.npz")
m = (s > 4280) & (s < 4712); x, y, z, cl = x[m], y[m], z[m], cl[m]; x0, y0 = x.min(), y.min(); r = .5; nx, ny = int((x.max() - x0) / r) + 1, int((y.max() - y0) / r) + 1; k = ((y - y0) / r).astype(int) * nx + ((x - x0) / r).astype(int); g = cl == 2
c = gaussian_filter(np.bincount(k[g], minlength=nx * ny).reshape(ny, nx).astype(float), 2); v = gaussian_filter(np.bincount(k[g], weights=z[g], minlength=nx * ny).reshape(ny, nx), 2); gz = np.where(c > .05, v / np.maximum(c, 1e-6), np.nan); h = z - gz.ravel()[k]
with rasterio.open(G + "/dop20_352_5580.jp2") as f:
    w = rasterio.windows.from_bounds(x0 + OFF[0] - 5, y0 + OFF[1] - 5, x.max() + OFF[0] + 5, y.max() + OFF[1] + 5, f.transform).intersection(rasterio.windows.Window(0, 0, f.width, f.height)); im = np.moveaxis(f.read([1, 2, 3], window=w), 0, -1); tr = f.window_transform(w)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(22, 21)); ext = (tr.c - OFF[0], tr.c - OFF[0] + im.shape[1] * tr.a, tr.f - OFF[1] + im.shape[0] * tr.e, tr.f - OFF[1])
ax[0].imshow(np.clip((im / 255.) ** .7, 0, 1), extent=ext); mm = (h > .35) & (h < 4.0); p = ax[1].scatter(x[mm], y[mm], c=h[mm], s=1.2, cmap="turbo", vmin=.3, vmax=3.5)
for a in ax:
    for e, col in ((T["hl"], "r"), (-T["hr"], "r")): a.plot(T["x"] - T["ty"] * e, T["y"] + T["tx"] * e, col, lw=.8)
    for t in range(4300, 4701, 20): i = np.argmin(abs(T["S"] - t)); a.text(T["x"][i], T["y"][i], str(t), color="w" if a is ax[0] else "k", fontsize=9)
    a.set_xlim(x0, x.max()); a.set_ylim(y0, y.max()); a.set_aspect("equal"); a.set_xticks(np.arange(int(x0 // 20 * 20), x.max(), 20)); a.set_yticks(np.arange(int(y0 // 20 * 20), y.max(), 20)); a.grid(alpha=.25)
plt.tight_layout(); plt.savefig(OUT + "/endmap.jpg", dpi=66)
