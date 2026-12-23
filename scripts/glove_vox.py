"""1/2 scan -> dense signed volume. blender -b --factory-startup -P glove_vox.py   -> tmp/glove_vox.npz"""
import numpy as np, os
from collections import defaultdict
try: import openvdb as vdb
except ImportError: import pyopenvdb as vdb
R = os.path.expanduser("~/ring"); D = np.load(R + "/out/hand_wrap_R.npz"); V, F = D["v"].astype(np.float64), D["f"]; n = len(V); par = np.arange(n)
def find(i):
    while par[i] != i: par[i] = par[par[i]]; i = par[i]
    return i
for t in F:
    r = [find(i) for i in t]; m = min(r)
    for q in r: par[q] = m
lab = np.array([find(i) for i in range(n)]); u, c = np.unique(lab, return_counts=True); print("PIECES", sorted(c.tolist(), reverse=True)[:8]); k = lab == u[c.argmax()]; mp = -np.ones(n, int); mp[k] = np.arange(k.sum()); F = mp[F[k[F].all(1)]]; V = V[k]
ed = set()
for t in F:
    for i in range(3): ed.add((t[i], t[(i+1) % 3]))
nxt = {b: a_ for (a_, b) in ed if (b, a_) not in ed}; seen = set(); add = []; ex = []
for s in list(nxt):
    if s in seen: continue
    loop = [s]; seen.add(s); q = nxt[s]
    while q != s and q in nxt and q not in seen: loop.append(q); seen.add(q); q = nxt[q]
    if len(loop) > 2: ci = len(V) + len(ex); ex.append(V[loop].mean(0)); add += [(loop[i], loop[(i+1) % len(loop)], ci) for i in range(len(loop))]
if ex: V = np.vstack([V, ex]); F = np.vstack([F, add])
vx = .0009; g = vdb.FloatGrid.createLevelSetFromPolygons(V.astype(np.float32), triangles=F.astype(np.uint32), transform=vdb.createLinearTransform(vx), halfWidth=5.0); lo = np.floor(V.min(0)/vx).astype(int) - 10; hi = np.ceil(V.max(0)/vx).astype(int) + 10; A = np.empty(tuple(hi - lo), np.float32); g.copyToArray(A, ijk=tuple(int(x) for x in lo)); np.savez(R + "/tmp/glove_vox.npz", inside=A < 0, lo=lo, vx=vx); print("VOX", A.shape, "inside litres", float((A < 0).sum()*vx**3*1000), "loops", len(ex))
