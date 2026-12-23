import numpy as np, os, sys, rasterio
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
G = os.path.expanduser("~/ring/geo"); OUT = os.path.expanduser("~/ring/renders/world")
OFF = np.array([352500.0, 5580800.0, 450.0])
A = np.load(G + "/w_strip_pts.npz")["A"]; L = np.load(G + "/w_ref_line.npz")
s, d, z, cl, rf = A[:, 3], A[:, 4], A[:, 2], A[:, 5], A[:, 6]
ds, dd = 0.25, 0.1; D = 16.0
sa = np.arange(3200, 4560, ds); nd = int(2 * D / dd)
def grid(mask, val, how="mean"):
    i = ((s[mask] - sa[0]) / ds).astype(int); j = ((D - d[mask]) / dd).astype(int); k = (i >= 0) & (i < len(sa)) & (j >= 0) & (j < nd)
    f = j[k] * len(sa) + i[k]; c = np.bincount(f, minlength=nd * len(sa)).astype(float); v = np.bincount(f, weights=val[mask][k], minlength=nd * len(sa))
    return np.where(c > 0, v / np.maximum(c, 1), np.nan).reshape(nd, len(sa)), c.reshape(nd, len(sa))
def fill(a):
    b = np.isnan(a); i = distance_transform_edt(b, return_distances=False, return_indices=True); return a[tuple(i)]
gnd = cl == 2
ref, c1 = grid(gnd & (np.abs(d) < D), rf)
zg, _ = grid(gnd & (np.abs(d) < D), z)
base = np.nanmedian(np.where(np.abs(D - (np.arange(nd) + .5) * dd)[:, None] < 3, zg, np.nan), axis=0); ii = np.isfinite(base); base = np.interp(sa, sa[ii], base[ii]); base = gaussian_filter1d(base, 8)
hh = z - np.interp(s, sa, base)
rail, c2 = grid((np.abs(d) < D) & (hh > 0.35) & (hh < 1.35), hh)
np.savez(G + "/w_strip_grid.npz", sa=sa, ref=ref, zg=zg, base=base, rail=c2, ds=ds, dd=dd, D=D)
with rasterio.open(G + "/dop20_352_5580.jp2") as r:
    x = np.interp(sa, L["s"], L["x"]); y = np.interp(sa, L["s"], L["y"]); tx = np.interp(sa, L["s"], L["tx"]); ty = np.interp(sa, L["s"], L["ty"])
    dv = D - (np.arange(nd) + .5) * dd
    px = x[None] - ty[None] * dv[:, None] + OFF[0]; py = y[None] + tx[None] * dv[:, None] + OFF[1]
    w = rasterio.windows.from_bounds(px.min() - 2, py.min() - 2, px.max() + 2, py.max() + 2, r.transform); w = w.round_offsets().round_lengths()
    im = r.read([1, 2, 3], window=w); tr = r.window_transform(w)
    cc = ((px - tr.c) / tr.a).astype(int).clip(0, im.shape[2] - 1); rr = ((py - tr.f) / tr.e).astype(int).clip(0, im.shape[1] - 1); orth = np.moveaxis(im[:, rr, cc], 0, -1)
orth = np.clip((orth / 255.0) ** 0.6 * 255, 0, 255).astype(np.uint8)
def norm(a, lo, hi): return (np.clip((fill(a) - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
def lab(im, s0):
    dr = ImageDraw.Draw(im)
    for q in range(int(s0 // 50 * 50), int(s0 + 341), 50):
        X = (q - s0) / ds
        if 0 <= X < im.width: dr.line([(X, 0), (X, im.height)], fill=(255, 255, 0)); dr.text((X + 2, 2), str(q), fill=(0, 255, 255))
    for q in (-10, -5, 0, 5, 10): dr.line([(0, (D - q) / dd), (im.width, (D - q) / dd)], fill=(255, 0, 0) if q == 0 else (110, 40, 40)); dr.text((2, (D - q) / dd), str(q), fill=(255, 160, 160))
    return im
refi, rai = norm(ref, -19, -4), (np.clip(c2 / 6, 0, 1) * 255).astype(np.uint8)
hi = norm(np.where(np.isnan(zg), np.nan, zg - base[None]), -0.6, 1.2)
W = int(340 / ds)
for n, s0 in enumerate(range(3200, 4560, 340)):
    a = int((s0 - sa[0]) / ds); sl = slice(a, a + W)
    rows = [np.repeat(refi[:, sl, None], 3, 2), np.repeat(rai[:, sl, None], 3, 2), np.repeat(hi[:, sl, None], 3, 2), orth[:, sl]]
    ims = [lab(Image.fromarray(np.ascontiguousarray(q)), s0) for q in rows]
    H = sum(i.height + 4 for i in ims); o = Image.new("RGB", (max(i.width for i in ims), H), "white"); yy = 0
    for i in ims: o.paste(i, (0, yy)); yy += i.height + 4
    o.save(f"{OUT}/strip_{n}.jpg", quality=88)
print("ok", ref.shape, np.nanpercentile(ref, [5, 50, 95]))
