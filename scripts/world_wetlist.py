"""Wetness for the sound -> out/wetness.json {"s": track metres as in telemetry.csv, "w": 0..1 under OUR wheels, "puddles": [[s, "L"|"R"|"both", length m], ...]}
w: 0 dry, .8 closed water film, 1 standing water (mean of our four tyres). puddles: standing water that one of the two cars drives through and that is really in the picture before that; L/R = the left or right pair of wheels of the car that hits it.
"crossed_by" runs parallel to "puddles": ours, porsche or both; "t_ours", "t_porsche": film time at which the front wheels reach it (null if that car misses it)."""
import numpy as np, os, sys, json
sys.path.insert(0, os.path.expanduser("~/ring/scripts")); import world_wet as ww
# ---- the hero lens (same numbers as lib_ring.CAM): cam(f), proj(f, P) -> x, y in 1920x818, distance
from math import radians, cos, sin
R = os.path.expanduser("~/ring/"); g = np.load(R + "geo/w_geo.npz"); A = np.load(R + "out/anim.npz"); from scipy.spatial import cKDTree; K = cKDTree(np.c_[g["x"], g["y"]]); S = g["S"]
E = [radians(v) for v in (73.614, 1.685, 33.083)]; cx, sx, cy, sy, cz, sz = cos(E[0]), sin(E[0]), cos(E[1]), sin(E[1]), cos(E[2]), sin(E[2]); Rc = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]); k1, k3 = .0674129, -9.6623e-06; rr = np.linspace(0, 22, 4000); th = k1 * rr + k3 * rr ** 3
def cam(f): t = (f - 1) / 25; i = lambda k: float(np.interp(t, A["t"], A["ego_" + k])); yw, gr, bk = i("yaw"), i("grade") - i("pitch"), i("bank") + i("roll"); Rz = np.array([[cos(yw), -sin(yw), 0], [sin(yw), cos(yw), 0], [0, 0, 1]]); Rx = np.array([[1, 0, 0], [0, cos(gr), -sin(gr)], [0, sin(gr), cos(gr)]]); Ry = np.array([[cos(bk), 0, sin(bk)], [0, 1, 0], [-sin(bk), 0, cos(bk)]]); M = Rz @ Rx @ Ry; return M @ Rc, np.array([i("x"), i("y"), i("z") + i("heave")]) + M @ np.array([.1686, -.1171, .9280])
def proj(f, P): Rm, C = cam(f); v = (P - C) @ Rm; a = np.arctan2(np.hypot(v[:, 0], v[:, 1]), -v[:, 2]); r_ = np.interp(a, th, rr); h = np.maximum(np.hypot(v[:, 0], v[:, 1]), 1e-9); return 960 + 53.333 * r_ * v[:, 0] / h, 409 - 53.333 * r_ * v[:, 1] / h, np.linalg.norm(P - C, axis=1)
T = A["t"]; gx = lambda k, s: np.interp(s, S, g[k]); sg = np.arange(3300., 4400., .1)
def wheels(c):      # d of the left and right wheels along the lap
    o = {}
    for sd, la in (("L", -.80), ("R", .80)):
        yw = A[c + "_yaw"]; x, y = A[c + "_x"] + np.cos(yw) * la, A[c + "_y"] + np.sin(yw) * la; s = A[c + "_s"]; d = (y - gx("y", s)) * gx("tx", s) - (x - gx("x", s)) * gx("ty", s); o[sd] = np.interp(sg, s, d)
    return o
W = {c: wheels(c) for c in ("ego", "lead")}; lv = {(c, sd): [np.mean([ww.level(sg.astype(np.float32), (W[c][sd] + o).astype(np.float32))[j] for o in (-.09, 0, .09)], 0) for j in (0, 1)] for c in W for sd in "LR"}; rng_ = {c: (A[c + "_s"][0] - 1, A[c + "_s"][-1]) for c in W}
w = np.mean([.8 * lv["ego", sd][0] * (1 - lv["ego", sd][1]) + (.8 + .2 * lv["ego", sd][1]) * lv["ego", sd][1] for sd in "LR"], 0)
runs = []
for c in W:
    for sd in "LR":
        m = (lv[c, sd][1] > .45) & (sg > rng_[c][0]) & (sg < rng_[c][1] + 2); e = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0])); r = [[sg[a], sg[b - 1]] for a, b in zip(e[::2], e[1::2])]; q = []
        for a, b in r: q.append([a, b]) if not q or a - q[-1][1] > 1.2 else q[-1].__setitem__(1, b)
        runs += [(c, sd, a, b) for a, b in q if b - a >= .7]
yd = lambda x: np.interp(x, [940, 1100, 1150, 1300, 1450, 1600, 1750], [248, 258, 264, 276, 288, 298, 306])
def seen(c, sd, a, b):      # best visible height in pixels before the car reaches it
    best = 0; ss_ = np.linspace(a, b, 9); d = np.interp(ss_, sg, W[c][sd]); P = np.stack([np.c_[gx("x", ss_) - gx("ty", ss_) * (d + o), gx("y", ss_) + gx("tx", ss_) * (d + o), gx("zf", ss_) + (d + o) * gx("bank", ss_) + gx("crown", ss_) * (d + o) ** 2] for o in (-.25, 0, .25)]).reshape(-1, 3); th_ = np.interp(a, A["ego_s"], T) if a < A["ego_s"][-1] else T[-1]
    for f in range(max(1, int(th_ * 25) - 26), int(th_ * 25) + 2):
        t = (f - 1) / 25
        if t < 0 or t > T[-1]: continue
        X, Y, D = proj(f, P); i = lambda k: float(np.interp(t, T, A[k])); yl = i("lead_yaw"); c_, s_ = np.cos(yl), np.sin(yl); B = np.array([[i("lead_x") + c_ * u - s_ * v, i("lead_y") + s_ * u + c_ * v, i("lead_wz") + h] for u in (-.95, .95) for v in (-2.25, 2.2) for h in (.0, 1.3)]); BX, BY, BD = proj(f, B); car = (X > BX.min()) & (X < BX.max()) & (Y < BY.max()) & (Y > BY.min()) & (D > BD.min() - .3)
        ok = (X > 950) & (X < 1790) & (Y < yd(X) - 2) & (Y > 95) & (D > 5) & ~car & ~((X > 1200) & (X < 1312) & (Y > 170) & (Y < 246)) & ~((X > 1140) & (X < 1350) & (Y < 182)) & ~((X > 1645) & (X < 1745) & (Y > 222) & (Y < 306))
        if ok.sum() > 5: best = max(best, float(np.ptp(Y[ok])))
    return best
R9 = sorted([(a, b, c, sd, seen(c, sd, a, b)) for c, sd, a, b in runs]); vis = [r for r in R9 if r[4] >= 2.5]; out = []
for a, b, c, sd, px in vis:      # one puddle = everything that overlaps along the road
    k = next((q for q in out if a < q["b"] + .6 and b > q["a"] - .6), None)
    if k: k["a"], k["b"] = min(k["a"], a), max(k["b"], b); k["sd"].add(sd); k["c"].add(c); k["px"] = max(k["px"], px)
    else: out.append(dict(a=a, b=b, sd={sd}, c={c}, px=px))
hit = lambda c, s: None if s > A[c + "_s"][-1] or s < A[c + "_s"][0] else round(float(np.interp(s - 1.23, A[c + "_s"], T)), 2)
J = dict(s=[round(float(v), 1) for v in sg[::5]], w=[round(float(v), 3) for v in w[::5]], puddles=[[round(float(q["a"]), 1), "both" if len(q["sd"]) == 2 else next(iter(q["sd"])), round(float(q["b"] - q["a"]), 1)] for q in out], crossed_by=["both" if len(q["c"]) == 2 else {"ego": "ours", "lead": "porsche"}[next(iter(q["c"]))] for q in out], t_ours=[hit("ego", q["a"]) if "ego" in q["c"] else None for q in out], t_porsche=[hit("lead", q["a"]) if "lead" in q["c"] else None for q in out], seen_px=[round(q["px"], 1) for q in out], note="w: 0 dry, 0.8 closed water film, 1 standing water, mean of our four tyres. s of a puddle = where it begins. L/R = left or right wheels of the car that hits it.")
json.dump(J, open(os.path.expanduser("~/ring/out/wetness.json"), "w")); print("puddles crossed", len(R9), "visible", len(out)); print([(p, c, a, b, x) for p, c, a, b, x in zip(J["puddles"], J["crossed_by"], J["t_ours"], J["t_porsche"], J["seen_px"])]); print("w every 50 m", [(int(s), round(float(np.interp(s, sg, w)), 2)) for s in range(3345, 4350, 50)])
