"""What stands between the low sun and the car: terrain horizon and tree tops along the ray to the sun, per metre of road. -> geo/w_sun.npz, renders/world/sun_plan.png"""
import numpy as np, os, sys
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
R = os.path.expanduser("~/ring"); G = R + "/geo"; g = np.load(G + "/w_geo.npz"); S = g["S"]; I = lambda k, s: np.interp(s, S, g[k]); OFF = np.array([352500., 5580800., 450.])
AZ, EL = np.radians(-48.), np.radians(17.); H = np.array([np.cos(AZ), np.sin(AZ)]); TE = np.tan(EL)
M = np.load(G + "/w_mosaic.npz"); print({k: M[k].shape for k in M.files}); dg = M["dgm"].astype(float); dg = dg - (450. if np.nanmedian(dg) > 250 else 0.); X0, Y0 = float(M["X0"]), float(M["Y0"]); gz = lambda x, y: map_coordinates(dg, [y - Y0 - .5, x - X0 - .5], order=1, mode="nearest")
an = np.load(R + "/out/anim.npz"); es = an["ego_s"]; sq = np.arange(3345., 4350., 1.); ex, ey, ez = [np.interp(sq, es, an["ego_" + k]) for k in "xyz"]; ez = ez + 1.05
t = np.arange(4., 900., 1.); PX, PY = ex[:, None] + H[0] * t, ey[:, None] + H[1] * t; elv = np.degrees(np.arctan2(gz(PX, PY) - ez[:, None], t)); hor = elv.max(1); at = t[elv.argmax(1)]
q = np.load(G + "/w_scatter.npz"); T = []
for k, Hb in (("SPRUCE", (18.8, 17.7, 19.7, 16.8)), ("SPRUCE_EDGE", (18., 17., 19.)), ("CONIF_TALL", (32.7, 34.7, 29.7)), ("BEECH_WALL", (28.5, 25.5, 30.5, 22.5)), ("BEECH_TALL", (33.8, 36.4, 32.5)), ("BEECH_EDGE", (22., 19., 26.4, 17.5)), ("YOUNG", (11.7, 9.9, 14.2, 8.1)), ("UYOUNG", (11.7, 9.9, 14.2, 8.1)), ("OPEN", (25.9, 23.3, 27.5, 21.4)), ("YOPEN", (12.6, 11., 15., 10.2, 13.5))):
    p, sc, ix = q[k + "_p"], q[k + "_s"], q[k + "_i"]; hh = sc[:, 2] * np.array(Hb)[ix]; con = k in ("SPRUCE", "SPRUCE_EDGE", "CONIF_TALL"); T.append(np.c_[p, hh, np.full(len(p), 1. if con else 0.), np.where(con, .105 * hh + .9, .20 * hh)])
T = np.concatenate(T); K = cKDTree(T[:, :2]); nc = np.zeros(len(sq)); nb = np.zeros(len(sq)); far = np.zeros(len(sq))
for i in range(len(sq)):
    c = K.query_ball_point((ex[i] + H[0] * 75, ey[i] + H[1] * 75), 90.); q_ = T[c]; r = q_[:, :2] - [ex[i], ey[i]]; al = r @ H; la = np.abs(r @ np.array([-H[1], H[0]])); ray = ez[i] + al * TE; top = q_[:, 2] + q_[:, 3]; hr = (ray - q_[:, 2]) / q_[:, 3]; w = np.where(q_[:, 4] > 0, q_[:, 5] * np.clip(1.05 - hr, 0, 1) * 1.5, q_[:, 5] * np.where(hr < .25, .12, np.sqrt(np.clip(1 - ((hr - .62) / .40) ** 2, 0, 1)))); hit = (al > 2) & (hr > 0) & (hr < 1) & (la < w); nc[i] = np.sum(hit & (q_[:, 4] > 0)); nb[i] = np.sum(hit & (q_[:, 4] == 0)); far[i] = al[hit].max() if hit.any() else 0
np.savez(G + "/w_sun.npz", s=sq, hor=hor, hor_at=at, nc=nc, nb=nb, far=far)
WN = [(3370, 3450), (3560, 3630), (3735, 3790), (3890, 3950), (4085, 4180), (4225, 4345)]
print("s-range     terrain horizon deg (max, at m)   conifers on ray  bare crowns on ray  farthest blocker m")
for a in range(3345, 4345, 25): m = (sq >= a) & (sq < a + 25); w = any(a + 12 >= p and a + 12 <= q__ for p, q__ in WN); print("%d-%d %s  %5.1f at %4.0f   %5.1f   %5.1f   %4.0f" % (a, a + 25, "SUN " if w else "    ", hor[m].max(), at[m][hor[m].argmax()], nc[m].mean(), nb[m].mean(), far[m].max()))
# ---- the Porsche's wheels on the grass
import world_api
lx, ly, lyaw, ls = an["lead_x"], an["lead_y"], an["lead_yaw"], an["lead_s"]; tm = an["t"]; KT = cKDTree(np.c_[g["x"], g["y"]])
def sd(x, y): _, i = KT.query(np.c_[x, y]); return S[i] + (x - g["x"][i]) * g["tx"][i] + (y - g["y"][i]) * g["ty"][i], (y - g["y"][i]) * g["tx"][i] - (x - g["x"][i]) * g["ty"][i], i
f = np.c_[-np.sin(lyaw), np.cos(lyaw)]; rt = np.c_[np.cos(lyaw), np.sin(lyaw)]; wh = dict(FR=(1.226, .79), RR=(-1.226, .78), FL=(1.226, -.79), RL=(-1.226, -.78)); out = {}
for k, (a, b) in wh.items(): out[k] = sd(lx + f[:, 0] * a + rt[:, 0] * b, ly + f[:, 1] * a + rt[:, 1] * b)
print("time   lead_s   d of wheels FR RR FL RL | white line right, verge start right, rail right | slide deg, grass f r")
for tt in np.arange(10.7, 12.3, .08): i = np.searchsorted(tm, tt); j = out["RR"][2][i]; print("%.2f  %.1f  RRs %.1f  FR %.2f RR %.2f FL %.2f RL %.2f | %.2f %.2f %.2f | %.1f  %.2f %.2f" % (tt, ls[i], out["RR"][0][i], *[out[k][1][i] for k in ("FR", "RR", "FL", "RL")], -g["hr"][j], -g["d0R"][j], -g["aR"][j], np.degrees(an["lead_slide_yaw"][i]), an["lead_grass_f"][i], an["lead_grass_r"][i]))
