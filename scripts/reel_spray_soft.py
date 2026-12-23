"""Mist as a shutter sees it: every volume of out/spray_reel and out/spray_reel_ego is smeared along the car by the way the air travels during half a frame and averaged with its neighbours in time.
blender -b --factory-startup -P scripts/reel_spray_soft.py   -> out/spray_soft, out/spray_soft_ego"""
import openvdb as V, numpy as np, os, glob, shutil, json
R = os.path.expanduser("~/ring/out/"); W = np.exp(-(np.arange(-5, 6)/2.4)**2/2); W /= W.sum(); K = 15
for a, b in (("spray_reel", "spray_soft"), ("spray_reel_ego", "spray_soft_ego")):
    F = sorted(glob.glob(R + a + "/s_*.vdb")); os.makedirs(R + b, exist_ok=True); shutil.copy(R + a + "/meta.json", R + b + "/meta.json"); G = [V.readAllGridMetadata(F[0])]; nm = G[0][0].name; lo, hi = np.array([10**6]*3), np.array([-10**6]*3)
    for f in F[::25]: q = V.read(f, nm).evalActiveVoxelBoundingBox(); lo = np.minimum(lo, q[0]); hi = np.maximum(hi, q[1])
    lo = lo - (2, 10, 1); hi = hi + (2, 10, 1); N = tuple(int(v) for v in hi - lo + 1); print("SOFT", a, len(F), "files", nm, lo, hi, flush=True); C = {}
    def get(i):
        i = min(max(i, 0), len(F) - 1)
        if i not in C:
            g = V.read(F[i], nm); d = np.zeros(N, np.float32); g.copyToArray(d, ijk=tuple(int(v) for v in lo)); c = np.cumsum(np.pad(d, ((0, 0), (K//2 + 1, K//2), (0, 0))), 1); C[i] = (c[:, K:] - c[:, :-K])/K
        return C[i]
    for i in range(len(F)):
        d = sum(w*get(i + k) for w, k in zip(W, range(-5, 6))).astype(np.float32); g0 = V.read(F[i], nm); g = V.FloatGrid(); g.name = nm; g.transform = g0.transform; g.gridClass = g0.gridClass; g.copyFromArray(d, ijk=tuple(int(v) for v in lo), tolerance=.0015); V.write(f"{R}{b}/s_{i+1:04d}.vdb", grids=[g]); [C.pop(k) for k in list(C) if k < i - 5]
    m = [float(get(i).sum()) for i in (100, 101)]; print("SOFT", b, "written", len(glob.glob(R + b + "/s_*.vdb")), m, flush=True)
