"""Dress the scanned hand: landmarks on the 3D fist <-> the flat glove pattern (gloveR atlas, 3072 px), thin-plate splines in between. venv.
in out/glove_R.npz + tmp/gv_*.npz (pick maps)  -> out/glove_R_uv.npz : coarse mesh v,f, per-corner uv, fore, finger weights"""
import numpy as np, os, sys, cv2
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
R = os.path.expanduser("~/ring"); D = np.load(R + "/out/glove_R.npz"); V, F, fore = D["v"].astype(float)*1000, D["f"], D["fore"]; c, ax, tw, te, hem = D["centre"]*1000, D["axis"], float(D["t_wrist"])*1000, float(D["t_end"])*1000, D["hem"]*1000
pv = {}
def pick(view, x, y):
    if view not in pv: q = np.load(R + f"/tmp/gv_{view}.npz"); pv[view] = (q["idx"], q["d"])
    I, d = pv[view]
    for r in (4, 8, 14, 22, 34):                                  # snap to the nearest visible surface
        w = I[max(0, y-r):y+r+1, max(0, x-r):x+r+1].ravel(); w = w[w >= 0]
        if len(w) > 6: return V[w[np.argmax(V[w] @ d)]]
    raise SystemExit(f"no surface at {view} {x},{y}")
ed = np.array([1.0, 0, 0]); ed -= (ed @ ax)*ax; ed /= np.linalg.norm(ed); er = np.cross(ed, ax); er *= np.sign(er[2]); wr = D["wrist"]*1000
def cuff(tf, al): t = tw + (te - tw)*tf; o = wr*(1 - tf) + hem*tf; r = np.interp(tf, [0, .5, 1], [33, 35, 38]); return o + r*(np.cos(al)*ed + np.sin(al)*er)
H = np.pi/2
back = [("top",455,560,1130,2200),("top",478,440,1240,2350),("top",470,325,1360,2480),("top",598,612,900,2270),("top",595,490,960,2470),("top",560,340,1000,2650),("top",675,575,690,2270),("top",668,465,660,2440),("top",620,345,620,2600),("top",735,530,470,2230),("top",712,445,360,2330),("top",672,355,250,2430),
 ("left",640,390,1330,1870),("left",560,425,1450,1900),("left",449,452,1580,1930),("left",330,435,1700,1960),("left",408,532,1080,2930),("left",356,584,560,2880),("left",335,646,90,2480),
 ("outside",400,330,1090,1950),("outside",360,440,1010,1760),("outside",300,520,1020,1540),("outside",470,470,830,1900),("outside",400,580,760,1660),("outside",540,620,600,1960),("outside",470,700,560,1720),("outside",560,740,440,2020),("outside",470,800,400,1760)]
P = [pick(v, x, y) for v, x, y, *_ in back]; U = [q[3:] for q in back]
for tf, row in ((0.0, ((1035,1290),(720,1400),(385,1510))), (.5, ((1030,900),(640,960),(180,1120))), (1.0, ((1005,480),(515,560),(12,760)))):
    for al, uv in zip((H, 0, -H), row): P.append(cuff(tf, al)); U.append(uv)
P, U = np.array(P), np.array(U, float); fb = RBFInterpolator(P, U, kernel="thin_plate_spline", smoothing=6.0)
palm = [("left",600,600,2050,1500),("left",530,690,2250,1600),("left",620,760,2350,1350),("left",690,700,2150,1180),("left",449,480,1560,1700),("left",330,470,1450,1670)]
Q = [pick(v, x, y) for v, x, y, *_ in palm]; W = [q[3:] for q in palm]
for tf, row in ((0.0, ((2005,960),(2360,1010),(2735,1080))), (.5, ((2010,560),(2440,620),(2860,760))), (1.0, ((2030,175),(2540,250),(3025,400)))):
    for al, uv in zip((H, 2*H, 3*H), row): Q.append(cuff(tf, al)); W.append(uv)
Q, W = np.array(Q), np.array(W, float); fp = RBFInterpolator(Q, W, kernel="thin_plate_spline", smoothing=6.0)
rim = np.array([149.3*np.cos(np.radians(4)), 5.2, 149.3*np.sin(np.radians(4))]); up = np.array([-np.sin(np.radians(4)), 0, np.cos(np.radians(4))]); inner = [rim + up*s + 23*np.array([np.cos(a_), np.sin(a_), 0]) for s in (-28, -8, 12, 30) for a_ in (0, 2.0, 4.0)]
zero = [pick("left", x, y) for x, y in ((700,560),(650,500),(560,478),(450,474))] + [cuff(tf, al) for tf in (0, .5, 1) for al in (H, -H)] + [pick("outside", 560, 805)]
S = np.concatenate([P[:28], [cuff(tf, 0) for tf in (0, .5, 1)], Q[:4], [cuff(tf, 2*H) for tf in (0, .5, 1)], inner, zero]); sv = np.r_[np.ones(31), -np.ones(4 + 3 + len(inner)), np.zeros(len(zero))]; fs = RBFInterpolator(S, sv, kernel="thin_plate_spline", smoothing=1.0)
# coarser mesh for the film: cluster to about 1.4 mm
g = float(1.4); key = np.floor(V/g).astype(np.int64); _, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.ravel(); n = inv.max() + 1; cnt = np.bincount(inv); v = np.stack([np.bincount(inv, V[:, i])/cnt for i in range(3)], 1); fo = np.bincount(inv, fore)/cnt; f = inv[F]; f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]; ks = np.sort(f, 1); _, u = np.unique(ks, axis=0, return_index=True); f = f[np.sort(u)]
for _ in range(2):                                               # relax the clustering steps
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); s_ = np.zeros_like(v); np.add.at(s_, e[:, 0], v[e[:, 1]]); np.add.at(s_, e[:, 1], v[e[:, 0]]); d_ = np.bincount(e.ravel(), minlength=n)[:, None]; v = v*.55 + .45*s_/np.maximum(d_, 1)
ub, up_, sd = fb(v), fp(v), fs(v); cen = sd[f].mean(1); dors = cen > 0; uv = np.where(dors[:, None, None], ub[f], up_[f])/3072.0; uv[..., 1] = 1 - uv[..., 1]
# fingers that pull the paddle: index + middle, from the knuckles on
gap = np.array([pick("top", x, y) for x, y in ((640, 560), (632, 470), (590, 350))]); q = v - rim; al = np.arctan2(q[:, 1], q[:, 0]); ga = np.arctan2((gap - rim)[:, 1], (gap - rim)[:, 0]); gs = (gap - rim) @ up; o = np.argsort(ga); sgap = np.interp(al, ga[o], gs[o]); mem = np.clip(((q @ up) - sgap)/3.0 + .5, 0, 1); fw = mem*np.clip((al - (ga.min() - .05))/.5, 0, 1)*(np.hypot(q[:, 0], q[:, 1]) < 62)*(fo < .01)
np.savez(R + "/out/glove_R_uv.npz", v=(v/1000).astype(np.float32), f=f.astype(np.int32), uv=uv.astype(np.float32), fore=fo.astype(np.float32), finger=fw.astype(np.float32), side=sd.astype(np.float32), dorsal=dors); print("GLOVE", v.shape, f.shape, "dorsal", dors.mean().round(2), "uv fit px (dorsal)", np.abs(fb(P) - U).mean().round(1), "finger verts", int((fw > .5).sum()))
L = cv2.imread(R + "/out/fabric/recolour/gloveL_color.png"); cv2.imwrite(R + "/renders/prev/_atlasL.jpg", cv2.resize(L, (700, 700), interpolation=cv2.INTER_AREA))
