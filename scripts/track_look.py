import numpy as np, os, rasterio, sys
from rasterio.windows import from_bounds
from scipy.interpolate import splprep, splev
from scipy.ndimage import gaussian_filter1d
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
G = os.path.expanduser("~/ring/geo"); d = np.load(G + "/ring_line.npz")
S, X, Y, Z = d["S"], d["X"], d["Y"], d["Z"]
a, b = float(sys.argv[1]), float(sys.argv[2]); m = (S >= a) & (S <= b)
x, y, z, s = X[m], Y[m], Z[m], S[m]
xs, ys = gaussian_filter1d(x, 2), gaussian_filter1d(y, 2)
dx, dy = np.gradient(xs, s), np.gradient(ys, s); ddx, ddy = np.gradient(dx, s), np.gradient(dy, s); k = dx*ddy - dy*ddx
zs = gaussian_filter1d(z, 2)
fig, ax = plt.subplots(3, 1, figsize=(13, 8)); ax[0].plot(s, zs); ax[0].set_ylabel("z m"); ax[0].grid(); ax[1].plot(s, 100*np.gradient(zs, s)); ax[1].set_ylabel("grade %"); ax[1].grid(); ax[2].plot(s, k*1000); ax[2].set_ylabel("curv 1/km (+left)"); ax[2].grid(); plt.tight_layout(); plt.savefig(os.path.expanduser("~/ring/renders/prev/profile.png"), dpi=70)
with rasterio.open(G + "/dop20_352_5580.jp2") as r:
    pad = 60; w = from_bounds(x.min()-pad, y.min()-pad, x.max()+pad, y.max()+pad, r.transform); w = w.intersection(rasterio.windows.Window(0, 0, r.width, r.height))
    im = r.read([1, 2, 3], window=w); tr = r.window_transform(w); print("dop", im.shape, r.res, r.crs)
im = np.moveaxis(im, 0, -1)
fig, ax = plt.subplots(figsize=(14, 14*im.shape[0]/im.shape[1])); ax.imshow(im, extent=(tr.c, tr.c+im.shape[1]*tr.a, tr.f+im.shape[0]*tr.e, tr.f)); ax.plot(x, y, "y-", lw=.6)
for q in range(int(a), int(b), 100):
    i = np.argmin(abs(s-q)); ax.text(x[i], y[i], str(q), color="cyan", fontsize=9)
plt.tight_layout(); plt.savefig(os.path.expanduser("~/ring/renders/prev/ortho.jpg"), dpi=130)
