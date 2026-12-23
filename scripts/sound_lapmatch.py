"""Locate the Fuchsroehre inside the Porsche 996 GT3 Nordschleife recording: simulate a lap on the OSM centreline, then Viterbi-match
(position, gear) to the rpm heard. usage: sound_lapmatch.py osm_all.json ring_gt3_int_rpm.npz out.npz plot.png"""
import json, sys, numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
osm, rp, out, plot = sys.argv[1:5]
d = json.load(open(osm)); N, W = d["nodes"], d["ways"]
rw = {k: v for k, v in W.items() if v[1].get("highway") == "raceway" and v[1].get("name", "") not in ("Boxengasse", "Boxengasse an T13") and "Sprint" not in v[1].get("name", "")}
start = {v[0][0]: k for k, v in rw.items()}; cur = next(k for k, v in rw.items() if v[1].get("name") == "Hatzenbach"); seq = []
while cur and cur not in seq: seq.append(cur); cur = start.get(rw[cur][0][-1])
la0, lo0 = 50.35, 6.95; P, nm = [], []
for k in seq:
    for n in rw[k][0][(1 if P else 0):]:
        lon, lat, _ = N[n]; P.append(((lon-lo0)*111320*np.cos(np.radians(la0)), (lat-la0)*110574*1.0)); nm.append(rw[k][1].get("name", "-"))
P = np.array(P); s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; S = np.arange(0, s[-1], 2.0)
x, y = (gaussian_filter1d(np.interp(S, s, P[:, i]), 6) for i in (0, 1)); dx, dy = np.gradient(x, S), np.gradient(y, S); k = np.abs(dx*np.gradient(dy, S) - dy*np.gradient(dx, S)); k = gaussian_filter1d(k, 4)
names = [nm[min(np.searchsorted(s, q), len(nm)-1)] for q in S]
g = 9.81; v = np.minimum(np.sqrt(1.22*g/np.maximum(k, 1e-5)), 75.0); kar = np.array([n == "Karussell" for n in names]); v[kar] = np.minimum(v[kar], 19)
for i in list(range(len(v)-2, -1, -1)): v[i] = min(v[i], np.sqrt(v[i+1]**2 + 2*0.95*g*2.0))
for i in range(1, len(v)):
    a = min(0.55*g, 255e3/1430/max(v[i-1], 5)) - 0.5*1.2*0.62*v[i-1]**2/1430 - 0.12; v[i] = min(v[i], np.sqrt(max(v[i-1]**2 + 2*a*2.0, 1)))
print("sim lap", (2.0/v).sum(), "s for", S[-1], "m")
z = np.load(rp); T = np.arange(0, 417, 0.1); R = np.interp(T, z["t"], median_filter(z["rpm"], 21))
ratio = {2: 2.15, 3: 1.56, 4: 1.21, 5: 0.97, 6: 0.83}; fin, circ = 3.44, 1.985
rpmk = {q: 60*r*fin/circ for q, r in ratio.items()}                     # rpm per m/s
lv = np.log(v); n = len(S); em_g = np.array([np.log(rpmk[q]) for q in ratio])
def emis(r):   # best gear, tolerate the tracker's 1.5x slips
    e = np.abs(np.log(r)[None] - (lv[None] + em_g[:, None])); return np.minimum(e.min(0), 0.30)/0.07
best = None; D = emis(R[0]); B = np.zeros((len(T), n), "int16")
sc = np.array([0.80, 0.87, 0.94, 1.0, 1.06, 1.13, 1.2]); pen = ((sc-1)/0.12)**2*0.10; idx = np.arange(n)
for i in range(1, len(T)):
    E = emis(R[i]); C = np.empty((len(sc), n))
    for j, c in enumerate(sc):
        p = idx - c*v*0.1/2.0; p0 = np.floor(p).astype(int); f = p-p0; ok = p0 >= 0; q = np.full(n, 1e9); a = D[np.clip(p0, 0, n-1)]; b = D[np.clip(p0+1, 0, n-1)]; q[ok] = (a*(1-f) + b*f)[ok] + pen[j]; C[j] = q
    b = C.argmin(0); D = C[b, idx] + E; B[i] = b
e = int(D.argmin()); print("total cost", D[e], "mean per frame", D[e]/len(T)); path = np.empty(len(T)); p = float(e)
for i in range(len(T)-1, -1, -1):
    path[i] = p; q = int(round(p)); p = p - sc[B[i, min(max(q, 0), n-1)]]*v[min(max(q, 0), n-1)]*0.1/2.0
sp = np.interp(path, idx, S); gi = np.array([np.argmin(np.abs(np.log(r) - (np.interp(q, idx, lv) + em_g))) + 2 for r, q in zip(R, path)]); vo = R/np.array([rpmk[q] for q in gi])
# robustness: cost of the best path that is forced to start elsewhere
alt = np.sort(D)[:1][0]; far = np.abs(idx-e) > 400; print("best cost elsewhere at the end", D[far].min(), "vs", D[e])
# uniqueness test: cheapest whole-lap path forced through each position at t0 = 47 s (mid Fuchsroehre), forward + backward
def sweep(order):
    D = emis(R[order[0]]); keep = None
    for i in order[1:]:
        C = np.empty((len(sc), n))
        for j, c in enumerate(sc):
            p = idx - c*v*0.1/2.0 if order[1] > order[0] else idx + c*v*0.1/2.0
            p0 = np.floor(p).astype(int); f = p-p0; ok = (p0 >= 0) & (p0 < n); q = np.full(n, 1e9); a = D[np.clip(p0, 0, n-1)]; b = D[np.clip(p0+1, 0, n-1)]; q[ok] = (a*(1-f) + b*f)[ok] + pen[j]; C[j] = q
        D = C.min(0) + emis(R[i])
    return D
i0 = 470; tot = sweep(list(range(0, i0+1))) + sweep(list(range(len(T)-1, i0-1, -1))) - emis(R[i0]); b0 = int(tot.argmin())
print(f"UNIQUENESS at t=47 s: best s={S[b0]:.0f} m cost {tot[b0]:.0f}; best alternative >300 m away: s={S[np.where(np.abs(idx-b0) > 150, tot, 1e9).argmin()]:.0f} m cost {np.where(np.abs(idx-b0) > 150, tot, 1e9).min():.0f}; s within +10 of best: {S[tot < tot[b0]+10].min():.0f}-{S[tot < tot[b0]+10].max():.0f}")
last = None
for t, q, u, gg in zip(T, sp, vo, gi):
    nn = names[int(min(q/2, n-1))]
    if nn != last: print(f"t {t:6.1f}  s {q:7.0f}  {nn:22s} v~{u*3.6:4.0f} km/h gear {gg}"); last = nn
np.savez(out, t=T, s=sp, v=vo, gear=gi, rpm=R)
fig, ax = plt.subplots(2, 1, figsize=(20, 9)); ax[0].plot(sp, vo*3.6, lw=.8, label="from recording"); ax[0].plot(S, v*3.6, lw=.6, label="lap sim"); ax[0].legend(); ax[0].grid(); ax[0].set_xlim(0, 20800)
ax[1].plot(T, sp); ax[1].grid(); plt.tight_layout(); plt.savefig(plot, dpi=55)
