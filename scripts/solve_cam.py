"""Fit camera pose + polynomial fisheye (theta = a1 r + a3 r^3 + a5 r^5, r in 'mm' on a 36 mm wide gate) to 2D-3D landmarks."""
import json, sys, numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Ro
L = json.load(open(sys.argv[1])); W, H = 1920, 818
P = np.array([l["p"] for l in L]); U = np.array([l["ref"] for l in L], float); w = np.array([l["w"] for l in L]); N = [l["name"] for l in L]
mm = 36.0 / W
def fwd(par, P):
    pos, rv, a1, a3 = par[:3], par[3:6], par[6], par[7]
    R = Ro.from_rotvec(rv).as_matrix()            # camera->world, looking down -Z
    d = (P - pos) @ R; d /= np.linalg.norm(d, axis=1, keepdims=True)
    th = np.arccos(np.clip(-d[:, 2], -1, 1)); ph = np.arctan2(d[:, 1], d[:, 0])
    # invert theta(r)
    r = th / a1
    for _ in range(30): r = r - (a1*r + a3*r**3 - th) / (a1 + 3*a3*r**2)
    return np.c_[W/2 + r*np.cos(ph)/mm, H/2 - r*np.sin(ph)/mm]
def res(par): return ((fwd(par, P) - U) * w[:, None]).ravel()
best = None
from itertools import product
for x, y, z, pitch, yaw in product((-.1, .2, .45), (-.7, -.3, .0), (0.95, 1.1), (-10, -25), (0, 12, 25)):
    R0 = (Ro.from_euler("z", yaw, degrees=True) * Ro.from_euler("x", 90 + pitch, degrees=True)).as_rotvec()
    try: s = least_squares(res, [x, y, z, *R0, .055, 0.0], loss="soft_l1", f_scale=12, max_nfev=400)
    except Exception: continue
    if best is None or s.cost < best.cost: best = s
p = best.x; e = fwd(p, P) - U
eul = Ro.from_rotvec(p[3:6]).as_euler("xyz", degrees=True)
print("pos", p[:3].round(4), "euler xyz deg", eul.round(3), "a1", p[6], "a3", p[7])
rh = 18.0; print("hfov deg", np.degrees(2*(p[6]*rh + p[7]*rh**3)), "cost", best.cost)
for n, q, a in zip(N, e, w): print(f"  {n:8s} err {q[0]:7.1f} {q[1]:7.1f}  w{a}")
json.dump(dict(pos=p[:3].tolist(), euler=eul.tolist(), a1=p[6], a3=p[7]), open(sys.argv[2], "w"))
