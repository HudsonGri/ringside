import numpy as np, os, sys, json
sys.path.insert(0, os.path.expanduser("~/ring/scripts")); import world_api
from scipy.optimize import least_squares
T = world_api.Track(); G = os.path.expanduser("~/ring/geo"); g = np.load(G + "/w_geo.npz"); L = np.load(G + "/w_lines.npz")
def W(s, d, dz=0.): return np.array([*T.frame(s, d)[0][:2], T.z(s, d) + dz])
hl = lambda s: np.interp(s, g["S"], g["hl"]); hr = lambda s: np.interp(s, g["S"], g["hr"])
f2, f1 = L["F2"], L["F1"]; a5 = L["A5"]; a1 = L["A2"]
pts = [("kerbL end", W(3681.5, hl(3681.5) + .2), (1103, 582), 1.), ("panel end foot", np.r_[f2[-1, :2], f2[-1, 2]], (293, 583), 1.), ("panel end top", np.r_[f2[-1, :2], f2[-1, 2] + 3.1], (318, 376), 1.), ("fence R start foot", np.r_[f1[0, :2], f1[0, 2]], (1236, 546), 1.), ("fence R start top", np.r_[f1[0, :2], f1[0, 2] + 2.9], (1240, 509), 1.)]
W_, H_ = 2000., 1125.
def proj(p, X):
    s, d, h, yaw, pit, f, roll = p; loc, fw, l, u = T.frame(s, d); hd = np.arctan2(fw[1], fw[0]) + yaw; F = np.array([np.cos(hd) * np.cos(pit), np.sin(hd) * np.cos(pit), np.sin(pit)]); R = np.array([np.sin(hd), -np.cos(hd), 0]); U = np.cross(R, F); v = X - (loc + [0, 0, h]); x, y, z = v @ R, v @ U, v @ F; q = f * np.array([x, -y]) / max(z, .1); c, n = np.cos(roll), np.sin(roll); return np.array([W_ / 2 + c * q[0] - n * q[1], H_ / 2 + n * q[0] + c * q[1]])
def line_res(p):      # white lines: left one leaves the frame at y=812 (x=0), right one leaves the bottom at x=1690
    out = []
    for side, tgt in ((1, ("x", 0., 812.)), (-1, ("y", 1125., 1690.))):
        ss = np.linspace(p[0] + .8, p[0] + 14, 60); q = np.array([proj(p, W(a, side * ((hl(a) if side > 0 else hr(a)) + .07))) for a in ss])
        if tgt[0] == "x": i = np.argmin(np.abs(q[:, 0] - tgt[1])); out.append(q[i, 1] - tgt[2])
        else: i = np.argmin(np.abs(q[:, 1] - tgt[1])); out.append(q[i, 0] - tgt[2])
    return out
def res(p): r = [w * v for n, X, t, w in pts for v in (proj(p, X) - t)]; return np.r_[r, .35 * np.array(line_res(p)), (p[2] - 1.62) * 60, p[6] * 300]
best = None
for s in (3608, 3614, 3618, 3622, 3626):
    for d in (-2, 0, 1.5):
        for f in (1450, 1650): r = least_squares(res, [s, d, 1.62, -.1, -.03, f, 0.], x_scale=[1, 1, .2, .05, .05, 100, .02], loss="soft_l1", f_scale=15); best = r if best is None or r.cost < best.cost else best
p = best.x; print("s %.2f d %.2f h %.2f yaw %.2f pitch %.2f f35 %.1f roll %.2f cost %.1f" % (p[0], p[1], p[2], np.degrees(p[3]), np.degrees(p[4]), p[5] * 36 / W_, np.degrees(p[6]), best.cost))
for n, X, t, w in pts: print("  %-20s err %s" % (n, (proj(p, X) - t).round(1)))
print("  lines err", np.round(line_res(p), 1)); json.dump(dict(s=p[0], d=p[1], h=p[2], yaw=np.degrees(p[3]), pitch=np.degrees(p[4]), lens=p[5] * 36 / W_, roll=np.degrees(p[6])), open(G + "/w_photocam.json", "w"))
