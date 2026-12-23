"""Rasterise the HP77 kit in UV space at any resolution: per-texel position (kit units, 1 u = 7.9 mm), smooth normal, part id, texel size.
Kit frame as in the bake: x = wearer's left, -y = front, z up. usage: helmet_atlas.py OBJ OUTDIR RES
-> atlas_RES.npz: idx (flat texel index), P, N, part, cm (texel size in units); parts: 0 shell, 1 rear spoiler, 2 visor strip, 3 visor glass"""
import sys, numpy as np
from numba import njit, prange
PARTS = {"helmet_shell": 0, "ped_rear_2020": 1, "visor_sticker": 2, "visor_glass": 3}
def load(obj):
    V, T, N, F, o, m = [], [], [], [], None, None
    for l in open(obj, errors="ignore"):
        k = l[:2]
        if k == "v ": V.append(l.split()[1:4])
        elif k == "vt": T.append(l.split()[1:3])
        elif k == "vn": N.append(l.split()[1:4])
        elif k in ("o ", "g "): o = l.split()[1] if len(l.split()) > 1 else None
        elif l.startswith("usemtl"): m = l.split()[1]
        elif k == "f ":
            q = [tuple((int(a) + n if int(a) < 0 else int(a) - 1) if a else 0 for a, n in zip(w.split("/"), (len(V), len(T), len(N)))) for w in l.split()[1:]]   # the kit uses relative indices
            for i in range(1, len(q) - 1): F.append((o, m, q[0], q[i], q[i+1]))
    V, T = (np.array(a, np.float64) for a in (V, T)); V = np.c_[V[:, 0], -V[:, 2], V[:, 1]]      # kit (y up, z front) -> bake frame
    tri = np.array([[f[2][0], f[3][0], f[4][0]] for f in F]); fn = np.cross(V[tri[:, 1]] - V[tri[:, 0]], V[tri[:, 2]] - V[tri[:, 0]]); N = np.zeros_like(V)
    for i in range(3): np.add.at(N, tri[:, i], fn)                   # area-weighted smooth normals (the file has none)
    return V, T, N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12), F
@njit(cache=True)
def raster(uv, P, N, pid, W, oP, oN, oI, oA):
    for t in range(len(uv)):
        x0, y0, x1, y1, x2, y2 = uv[t, 0, 0], uv[t, 0, 1], uv[t, 1, 0], uv[t, 1, 1], uv[t, 2, 0], uv[t, 2, 1]
        d = (x1 - x0)*(y2 - y0) - (x2 - x0)*(y1 - y0)
        if abs(d) < 1e-9: continue
        a3 = 0.0; e1 = P[t, 1] - P[t, 0]; e2 = P[t, 2] - P[t, 0]; cx = e1[1]*e2[2] - e1[2]*e2[1]; cy = e1[2]*e2[0] - e1[0]*e2[2]; cz = e1[0]*e2[1] - e1[1]*e2[0]; a3 = (cx*cx + cy*cy + cz*cz)**.5
        s = (a3 / abs(d))**.5
        for j in range(max(0, int(min(y0, y1, y2) - 1)), min(W - 1, int(max(y0, y1, y2) + 1)) + 1):
            for i in range(max(0, int(min(x0, x1, x2) - 1)), min(W - 1, int(max(x0, x1, x2) + 1)) + 1):
                px, py = i + .5, j + .5; b = ((px - x0)*(y2 - y0) - (x2 - x0)*(py - y0))/d; c = ((x1 - x0)*(py - y0) - (px - x0)*(y1 - y0))/d; a = 1 - b - c
                if a < -1e-6 or b < -1e-6 or c < -1e-6: continue
                n = a*N[t, 0] + b*N[t, 1] + c*N[t, 2]; L = (n[0]*n[0] + n[1]*n[1] + n[2]*n[2])**.5 + 1e-12
                for q in range(3): oP[j, i, q] = a*P[t, 0, q] + b*P[t, 1, q] + c*P[t, 2, q]; oN[j, i, q] = n[q]/L
                oI[j, i] = pid[t]; oA[j, i] = s
if __name__ == "__main__":
    V, T, N, F = load(sys.argv[1]); W = int(sys.argv[3]); names = sorted({f[0] for f in F})
    print("objects", names)
    k = [f for f in F if f[0] in PARTS and (f[0] != "helmet_shell" or f[1].startswith("paintMat")) and (f[0] != "ped_rear_2020" or f[1].startswith("paintMat"))]
    print("materials per part", {p: sorted({f[1] for f in F if f[0] == p}) for p in PARTS})
    tri = np.array([[f[2], f[3], f[4]] for f in k]); pid = np.array([PARTS[f[0]] for f in k], np.int8)
    uv = T[tri[..., 1]].copy(); uv[..., 1] = 1 - uv[..., 1]; print("uv range", uv.reshape(-1, 2).min(0), uv.reshape(-1, 2).max(0)); uv *= W
    P, Nn = V[tri[..., 0]], N[tri[..., 0]]
    for p, i in PARTS.items():
        q = P[pid == i].reshape(-1, 3)
        if len(q): print(p, "tris", (pid == i).sum(), "min", q.min(0).round(2), "max", q.max(0).round(2))
    oP, oN = np.zeros((W, W, 3), np.float32), np.zeros((W, W, 3), np.float32); oI, oA = np.full((W, W), -1, np.int8), np.zeros((W, W), np.float32)
    raster(uv, P, Nn, pid, W, oP, oN, oI, oA); m = oI >= 0; print("texels", m.sum(), "texel size units: median", np.median(oA[m]), {p: float(np.median(oA[oI == i])) for p, i in PARTS.items() if (oI == i).any()})
    np.savez(f"{sys.argv[2]}/atlas_{W}.npz", idx=np.flatnonzero(m).astype(np.int64), P=oP[m], N=oN[m], part=oI[m], cm=oA[m])
    np.savez(f"{sys.argv[2]}/mesh.npz", V=V, tri=np.array([[f[2][0], f[3][0], f[4][0]] for f in F]), uv=np.stack([T[[f[2+i][1] for f in F]] for i in range(3)], 1), nrm=N, obj=np.array([f[0] or "" for f in F]), mat=np.array([f[1] or "" for f in F]))
