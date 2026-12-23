"""Per-tree positions, heights and species from laser data (leaf-off, March 2025). -> geo/w_trees.npz"""
import laspy, numpy as np, os, rasterio
from scipy.ndimage import maximum_filter, gaussian_filter, distance_transform_edt
from scipy.spatial import cKDTree
G = os.path.expanduser("~/ring/geo"); OUT = os.path.expanduser("~/ring/renders/world"); OFF = (352500., 5580800., 450.)
E0, N0, E1, N1 = 352000, 5580000, 353000, 5582000
W, H = E1 - E0, N1 - N0
tot = np.zeros(W * H); gr = np.zeros(W * H); top = np.full(W * H, -1e9); low = np.zeros(W * H); first = np.zeros(W * H)
for t in ("352_5580", "352_5581"):
    with laspy.open(f"{G}/las_{t}.laz") as f:
        for c in f.chunk_iterator(6_000_000):
            i = (np.asarray(c.x) - E0).astype(int).clip(0, W - 1); j = (np.asarray(c.y) - N0).astype(int).clip(0, H - 1); k = j * W + i; cl = np.asarray(c.classification)
            tot += np.bincount(k, minlength=W * H); gr += np.bincount(k[cl == 2], minlength=W * H); np.maximum.at(top, k, np.asarray(c.z)); first += np.bincount(k[np.asarray(c.return_number) == 1], minlength=W * H)
def load(kind):
    a = np.full((H, W), np.nan)
    for e in (352,):
        for n in (5580, 5581):
            with rasterio.open(f"{G}/{kind}_{e}_{n}.tif") as r: a[(n * 1000 - N0):(n * 1000 - N0) + 1000, (e * 1000 - E0):(e * 1000 - E0) + 1000] = r.read(1)[::-1][:1000, :1000]
    return a
dgm, dom = load("dgm1"), load("dom1"); chm = np.clip(dom - dgm, 0, 45); print("dgm", np.nanmin(dgm), np.nanmax(dgm), "chm p99", np.nanpercentile(chm, 99))
tot, gr = tot.reshape(H, W), gr.reshape(H, W); gf = gaussian_filter(gr, 1.6) / np.maximum(gaussian_filter(tot, 1.6), .3)     # ground fraction: high = bare broadleaf, low = conifer
with rasterio.open(G + "/dop20_352_5580.jp2") as r:
    im = r.read([1, 2, 3], window=rasterio.windows.Window(0, 0, 5000, 10000), out_shape=(3, 2000, 1000), resampling=rasterio.enums.Resampling.average).astype(float)[:, ::-1]
print("ortho", im.shape)
sm = gaussian_filter(chm, .7); sz = np.where(sm > 18, 5, 4); pk = np.zeros_like(sm, bool)
for w in (4, 5): m = maximum_filter(sm, footprint=np.hypot(*np.mgrid[-w // 2:w // 2 + 1, -w // 2:w // 2 + 1]) <= w / 2 + .3); pk |= (sm == m) & (sz == w)
pk &= sm > 3.0; jj, ii = np.nonzero(pk); h = chm[jj, ii]; h = np.maximum(h, sm[jj, ii]); print("trees", len(ii))
gfv = gf[jj, ii]; R, Gn, B = im[0][jj, ii], im[1][jj, ii], im[2][jj, ii]; bright = R + Gn + B
np.savez(G + "/w_trees_raw.npz", x=ii + E0 + .5 - OFF[0], y=jj + N0 + .5 - OFF[1], z=dgm[jj, ii] - OFF[2], h=h, gf=gfv, bright=bright, R=R, G=Gn, B=B)
np.savez(G + "/w_rasters.npz", dgm=dgm.astype(np.float32), dom=dom.astype(np.float32), gf=gf.astype(np.float32), E0=E0, N0=N0)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
L = np.load(G + "/ring_line.npz"); x0, x1, y0, y1 = -450, 480, -300, 760; ext = (E0 - OFF[0], E1 - OFF[0], N0 - OFF[1], N1 - OFF[1])
fig, ax = plt.subplots(1, 3, figsize=(24, 9.4))
ax[0].imshow(chm, origin="lower", extent=ext, cmap="viridis", vmax=35); ax[0].set_title("canopy height"); ax[1].imshow(np.where(chm > 3, gf, np.nan), origin="lower", extent=ext, cmap="RdYlGn_r", vmin=0, vmax=.6); ax[1].set_title("ground fraction under canopy (red = bare broadleaf, green = conifer)")
ax[2].imshow(np.moveaxis(im, 0, -1) / 255 * 1.5 % 1.0001, origin="lower", extent=ext); ax[2].set_title("ortho")
for a in ax: a.plot(L["X"] - OFF[0], L["Y"] - OFF[1], "w-", lw=1); a.set_xlim(x0, x1); a.set_ylim(y0, y1)
plt.tight_layout(); plt.savefig(OUT + "/canopy.png", dpi=60)
plt.figure(figsize=(7, 4)); plt.hist(gfv[h > 8], 80); plt.savefig(OUT + "/gf_hist.png", dpi=60)
