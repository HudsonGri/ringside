"""fit eyeballs behind the lids of the base head (rest pose, scaled) -> driver/face.npz (R, L centres, radius)"""
import numpy as np
from scipy.optimize import least_squares
from driver_rig import SC

RAD = 0.0121
V = np.load("driver_src/male.npz")["V"] * SC
F = np.load("driver_src/male.npz")["F"]
out = {}
for sg, s in ((1, "R"), (-1, "L")):
    c0 = np.array([sg * .0342, 1.6037])
    e = np.hypot((V[:, 0] - c0[0]) / .0128, (V[:, 2] - c0[1]) / .0056)
    m = (np.abs(e - 1) < .30) & (V[:, 1] > .118)
    P = V[m]
    f = lambda c: np.r_[(np.linalg.norm(P - c, axis=1) - RAD - .0006), (c[0] - c0[0]) * .6, (c[2] - c0[1]) * .6]
    r = least_squares(f, [c0[0], .1215, c0[1]], loss="soft_l1", f_scale=.0015)
    d = np.linalg.norm(P - r.x, axis=1)
    print(s, "rim verts", int(m.sum()), "centre", r.x.round(4), "rim distance mm", (np.percentile(d, [5, 50, 95]) * 1000).round(2))
    out[s] = r.x
np.savez("driver/face.npz", rad=RAD, **out)
np.savez("driver/face_dbg.npz", V=V, F=F)
