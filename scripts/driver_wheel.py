"""Extract the steering wheel from ego_base.blend: loose parts near the column, rim fit. -> driver/wheel.npz  (blender -b scenes/ego_base.blend -P driver_wheel.py -- out.npz)"""
import bpy, sys, numpy as np
out = sys.argv[sys.argv.index("--") + 1]
o = bpy.data.objects["Interior_Interior_0"]
me = o.data
M = np.array(o.matrix_world)
V = np.array([v.co for v in me.vertices]) @ M[:3, :3].T + M[:3, 3]
P = [list(p.vertices) for p in me.polygons]
# union-find on welded positions
key = np.round(V, 4)
_, inv = np.unique(key, axis=0, return_inverse=True)
inv = inv.ravel()
par = np.arange(inv.max() + 1)


def find(a):
    while par[a] != a:
        par[a] = par[par[a]]
        a = par[a]
    return a


for p in P:
    a = find(inv[p[0]])
    for q in p[1:]:
        b = find(inv[q])
        if a != b:
            par[b] = a
root = np.array([find(a) for a in range(len(par))])[inv]
hub = np.array([-0.362, 0.455, 0.72])
rows = []
for r in np.unique(root):
    m = root == r
    v = V[m]
    if np.linalg.norm(v.mean(0) - hub) < 0.14 and np.abs(v - hub).max() < 0.26:
        rows.append((m.sum(), r, v.min(0).round(3), v.max(0).round(3)))
rows.sort(key=lambda r: -r[0])
for r in rows[:40]:
    print("PART", *r)
ids = [r[1] for r in rows]
sel = np.isin(root, ids)
F = []
for p in P:
    if sel[p[0]]:
        for i in range(1, len(p) - 1):
            F.append((p[0], p[i], p[i + 1]))
F = np.array(F)
u, F2 = np.unique(F, return_inverse=True)
F2 = F2.reshape(-1, 3)
np.savez(out, V=V[u], F=F2, part=root[u])
# seats: bounds of driver-side seat surfaces, for the pose
for z in np.arange(0.15, 1.0, 0.05):
    m = (abs(V[:, 2] - z) < 0.012) & (abs(V[:, 0] + 0.36) < 0.06)
    if m.any():
        print("SEAT z %.2f y" % z, np.unique(V[m, 1].round(2))[:14])
