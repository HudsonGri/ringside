"""webbing solids from the strap grids (no warp dependency, usable inside Blender)"""
import numpy as np

TH = 0.0016


def normals(g):
    n = np.cross(np.gradient(g, axis=0), np.gradient(g, axis=1))
    return n / (np.linalg.norm(n, axis=2, keepdims=True) + 1e-12)


def solid(g, th=TH):
    """closed strap of thickness th centred on the grid; returns verts, tris, uv (metres along, across)"""
    n = normals(g)
    a, b = g + n * th / 2, g - n * th / 2
    N, M = g.shape[:2]
    V = np.concatenate([a.reshape(-1, 3), b.reshape(-1, 3)])
    F = []
    o = N * M
    for i in range(N - 1):
        for j in range(M - 1):
            p = i * M + j
            F += [(p, p + M, p + M + 1), (p, p + M + 1, p + 1), (o + p, o + p + M + 1, o + p + M), (o + p, o + p + 1, o + p + M + 1)]
    for i in range(N - 1):
        for j, f in ((0, 1), (M - 1, 0)):
            p, q = i * M + j, (i + 1) * M + j
            F += [(p, o + p, o + q), (p, o + q, q)] if f else [(p, o + q, o + p), (p, q, o + q)]
    for i, f in ((0, 0), (N - 1, 1)):
        for j in range(M - 1):
            p, q = i * M + j, i * M + j + 1
            F += [(p, o + p, o + q), (p, o + q, q)] if f else [(p, o + q, o + p), (p, q, o + q)]
    return V, np.array(F)


def solid_uv(g, th=TH):
    """strap solid plus per-corner uv: u across (m), v along (m)"""
    V, F = solid(g, th)
    N, M = g.shape[:2]
    a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g[:, M // 2], axis=0), axis=1))]
    c = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g[N // 2], axis=0), axis=1))]
    uv = np.stack(np.meshgrid(c, a), -1).reshape(-1, 2)
    uv = np.r_[uv, uv]
    return V, F, uv[F]


def tri_grid(g, up=False):
    """single sheet from a grid; up: wind the faces so that normals point to +z"""
    n, m = g.shape[:2]
    i = np.arange((n - 1) * (m - 1))
    r, c = i // (m - 1), i % (m - 1)
    a = r * m + c
    V, F = g.reshape(-1, 3), np.r_[np.c_[a, a + m, a + m + 1], np.c_[a, a + m + 1, a + 1]]
    if up and np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])[:, 2].mean() < 0:
        F = F[:, ::-1]
    return V, F


def straps(npz):
    d = np.load(npz)
    return {k[5:]: solid(d[k]) for k in d.files if k.startswith("grid_")}
