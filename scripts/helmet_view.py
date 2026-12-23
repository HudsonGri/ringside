"""Fast CPU preview of the painted kit (no Blender): z-buffered G-buffer for any camera, then flat or lit shading. Import: from helmet_view import gbuf, VIEWS"""
import numpy as np, os
from numba import njit, prange
W_ = os.environ.get("HELMET_WORK", ".")
SKIP = ("ped_rear_legacy", "ped_ear", "ped_top", "front_spoiler", "hans_", "helmet_shell_padding")
C0 = np.array([0, -1.6, 26.6])
# name: (direction from helmet to camera, up)
VIEWS = dict(right=((-1, 0, 0), (0, 0, 1)), left=((1, 0, 0), (0, 0, 1)), front=((0, -1, 0), (0, 0, 1)), back=((0, 1, 0), (0, 0, 1)), top=((0, 0, 1), (0, -1, 0)),
             hero=((-.529, .192, .048), (0, 0, 1)), rq=((-.8, .75, .35), (0, 0, 1)), q34=((-.75, -.8, .35), (0, 0, 1)), rear34l=((.75, .8, .3), (0, 0, 1)))      # hero = the film camera seen from the helmet
@njit(cache=True)
def _ras(S, Z, A, W, H, zb, tid, bc):
    for t in range(len(S)):
        x0, y0, x1, y1, x2, y2 = S[t, 0, 0], S[t, 0, 1], S[t, 1, 0], S[t, 1, 1], S[t, 2, 0], S[t, 2, 1]; d = (x1-x0)*(y2-y0) - (x2-x0)*(y1-y0)
        if abs(d) < 1e-12: continue
        for j in range(max(0, int(min(y0, y1, y2) - .5)), min(H-1, int(max(y0, y1, y2) + .5)) + 1):
            for i in range(max(0, int(min(x0, x1, x2) - .5)), min(W-1, int(max(x0, x1, x2) + .5)) + 1):
                px, py = i + .5, j + .5; b = ((px-x0)*(y2-y0) - (x2-x0)*(py-y0))/d; c = ((x1-x0)*(py-y0) - (px-x0)*(y1-y0))/d; a = 1-b-c
                if a < 0 or b < 0 or c < 0: continue
                z = a*Z[t, 0] + b*Z[t, 1] + c*Z[t, 2]
                if z > zb[j, i]: zb[j, i] = z; tid[j, i] = t; bc[j, i, 0] = b; bc[j, i, 1] = c
_M = None
def mesh():
    global _M
    if _M is None:
        d = np.load(W_ + "/mesh.npz"); k = np.array([not str(o).startswith(SKIP) for o in d["obj"]]); _M = dict(V=d["V"], N=d["nrm"], tri=d["tri"][k], uv=d["uv"][k], obj=d["obj"][k].astype(str), mat=d["mat"][k].astype(str))
    return _M
def gbuf(view, W=900, H=None, ppu=None, hide=()):
    H = H or W; M = mesh(); f, up = (np.array(a, float) for a in (VIEWS[view] if isinstance(view, str) else view)); f /= np.linalg.norm(f); r = np.cross(up, f); r /= np.linalg.norm(r); u = np.cross(f, r); ppu = ppu or W/46
    k = np.ones(len(M["tri"]), bool)
    for h in hide: k &= np.char.find(M["obj"], h) < 0
    tri = M["tri"][k]; q = M["V"] - C0; S = np.stack([W/2 + (q @ r)*ppu, H/2 - (q @ u)*ppu], -1); Z = q @ f
    zb, ti, bc = np.full((H, W), -1e9), np.full((H, W), -1, np.int64), np.zeros((H, W, 2)); _ras(S[tri], Z[tri], None, W, H, zb, ti, bc)
    m = ti >= 0; t = ti[m]; w = np.c_[1 - bc[m].sum(1), bc[m]][:, :, None]; P = (M["V"][tri[t]]*w).sum(1); N = (M["N"][tri[t]]*w).sum(1); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12; uv = (M["uv"][k][t]*w).sum(1)
    return dict(m=m, P=P, N=N, uv=uv, mat=M["mat"][k][t], obj=M["obj"][k][t], f=f, r=r, u=u, ppu=ppu, W=W, H=H)
