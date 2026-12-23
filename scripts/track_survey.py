"""Stitch the Nordschleife from OSM, sample DGM1 along it, list named sections with grade/curvature. Saves geo/ring_line.npz"""
import json, os, re, sys, urllib.request, math
import numpy as np, rasterio
from pyproj import Transformer
G = os.path.expanduser("~/ring/geo")
d = json.load(open(G + "/osm_all.json")); N, W = d["nodes"], d["ways"]
T = Transformer.from_crs(4326, 25832, always_xy=True)
rw = {k: v for k, v in W.items() if v[1].get("highway") == "raceway" and v[1].get("name", "") not in ("Boxengasse", "Boxengasse an T13") and "Sprint" not in v[1].get("name", "")}
start = {v[0][0]: k for k, v in rw.items()}
cur = next(k for k, v in rw.items() if v[1].get("name") == "Hatzenbach"); seq = []
while cur and cur not in seq:
    seq.append(cur); cur = start.get(rw[cur][0][-1])
pts, names = [], []
for k in seq:
    for n in rw[k][0][(1 if pts else 0):]:
        lon, lat, _ = N[n]; pts.append(T.transform(lon, lat)); names.append(rw[k][1].get("name", "bridge" if rw[k][1].get("bridge") else "?"))
P = np.array(pts); s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
print("ways", len(seq), "length", s[-1])
# DGM tiles
listing = {}
def tile(kind, e, n):
    f = f"{G}/{kind}_{e}_{n}.tif"
    if os.path.exists(f): return f
    for y in range(2026, 2014, -1):
        u = f"https://geobasis-rlp.de/data/{kind}/current/tif/{kind}_32_{e}_{n}_1_rp_{y}.tif"
        try:
            urllib.request.urlretrieve(u, f + ".p"); os.rename(f + ".p", f); print("got", u); return f
        except Exception: pass
    print("missing", kind, e, n); return None
ds = {}
def z(x, y):
    e, n = int(x // 1000), int(y // 1000)
    if (e, n) not in ds:
        f = tile("dgm1", e, n); ds[(e, n)] = rasterio.open(f) if f else None
        if ds[(e, n)] is not None: ds[(e, n)] = (ds[(e, n)], ds[(e, n)].read(1))
    if ds[(e, n)] is None: return np.nan
    r, a = ds[(e, n)]; c, rr = ~r.transform * (x, y); return float(a[min(max(int(rr), 0), a.shape[0]-1), min(max(int(c), 0), a.shape[1]-1)])
S = np.arange(0, s[-1], 5.0); X = np.interp(S, s, P[:, 0]); Y = np.interp(S, s, P[:, 1]); Z = np.array([z(a, b) for a, b in zip(X, Y)])
nm = [names[min(np.searchsorted(s, q), len(names)-1)] for q in S]
np.savez(G + "/ring_line.npz", S=S, X=X, Y=Y, Z=Z, names=np.array(nm))
last = None
for i, n in enumerate(nm):
    if n != last:
        j = i
        while j + 1 < len(nm) and nm[j+1] == n: j += 1
        dz = Z[j] - Z[i]; print(f"{S[i]:7.0f} {n:28s} len {S[j]-S[i]:5.0f}  z {Z[i]:6.1f}->{Z[j]:6.1f} grade {100*dz/max(1,S[j]-S[i]):5.1f}%  utm {X[i]:.0f},{Y[i]:.0f}"); last = n
