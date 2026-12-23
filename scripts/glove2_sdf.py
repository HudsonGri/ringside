"""Glove version 2, 1/3: the wrapped scan (hand AND its real wrist and forearm) -> exact signed distance volume. blender -b --factory-startup -P glove2_sdf.py -- in=tmp/hand_wrap_R.npz out=tmp/g2_sdf.npz [vx=.0007]
Frame = wheel frame of driver_hand.py (x right, y up the rim, z towards the driver), metres."""
import numpy as np, os, sys
try: import openvdb as vdb
except ImportError: import pyopenvdb as vdb
a = dict(q.split("=", 1) for q in sys.argv[sys.argv.index("--")+1:] if "=" in q); R = os.path.expanduser("~/ring/"); D = np.load(R + a["in"]); v = D["v"].astype(float); V = np.c_[v[:, 0], v[:, 2], -v[:, 1]]; F = D["f"].astype(int); n = len(V)
par = np.arange(n)
def find(i):
    while par[i] != i: par[i] = par[par[i]]; i = par[i]
    return i
for t in F:
    r = [find(i) for i in t]; m = min(r)
    for q in r: par[q] = m
lab = np.array([find(i) for i in range(n)]); u, c = np.unique(lab, return_counts=True); k = lab == u[c.argmax()]; mp = -np.ones(n, int); mp[k] = np.arange(k.sum()); F = mp[F[k[F].all(1)]]; V = V[k]; print("PIECES", sorted(c.tolist(), reverse=True)[:6])
ed = set()
for t in F:
    for i in range(3): ed.add((t[i], t[(i+1) % 3]))
nxt = {b: a_ for (a_, b) in ed if (b, a_) not in ed}; seen = set(); add = []; ex = []
for s in list(nxt):
    if s in seen: continue
    loop = [s]; seen.add(s); q = nxt[s]
    while q != s and q in nxt and q not in seen: loop.append(q); seen.add(q); q = nxt[q]
    if len(loop) > 2: ci = len(V) + len(ex); ex.append(V[loop].mean(0)); add += [(loop[i], loop[(i+1) % len(loop)], ci) for i in range(len(loop))]; print("LOOP", len(loop), V[loop].mean(0).round(4), "size mm", round(float(np.ptp(V[loop], 0).max()*1000)))
if ex: V = np.vstack([V, ex]); F = np.vstack([F, add])
vx = float(a.get("vx", .0007)); half = int(np.ceil(.0125/vx)); g = vdb.FloatGrid.createLevelSetFromPolygons(V.astype(np.float32), triangles=F.astype(np.uint32), transform=vdb.createLinearTransform(vx), halfWidth=half); lo = np.floor(V.min(0)/vx).astype(int) - half - 2; hi = np.ceil(V.max(0)/vx).astype(int) + half + 3; A = np.empty(tuple(hi - lo), np.float32); g.copyToArray(A, ijk=tuple(int(x) for x in lo)); A *= 1000
if (A[A.shape[0]//2] < 0).mean() > .6: A = -A
np.savez(R + a["out"], s=A.astype(np.float16), lo=lo, vx=vx); print("SDF", A.shape, "mm range", float(A.min()), float(A.max()), "litres", round(float((A < 0).sum()*vx**3*1000), 3))
