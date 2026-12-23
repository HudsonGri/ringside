"""Glove version 2, 2/3: volume -> glove. The scan's own hand, wrist and forearm, a layer of cloth, four separate fingers, a cuff over the real forearm, open at the back. venv: python glove2_mesh.py [out=tmp/g2_rest.npz]
Result: v (wheel frame, metres, the pose of the scan), f, t (mm behind the wrist joint along the forearm), W per bone (order BON), joints and flexion axes."""
import numpy as np, sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glove2_lib as G; from scipy.ndimage import gaussian_filter, map_coordinates, label; from skimage.measure import marching_cubes
a = dict(q.split("=", 1) for q in sys.argv[1:] if "=" in q); D = np.load(a.get("sdf", "tmp/g2_sdf.npz")); lo, vx = D["lo"], float(D["vx"]); s = gaussian_filter(D["s"].astype(np.float32), 1.0/.7); H = np.load("tmp/g2_sep.npz"); U = np.load("tmp/g2_unroll.npz")
P = np.stack(np.meshgrid(*[((lo[i] + np.arange(s.shape[i]))*vx).astype(np.float32) for i in range(3)], indexing="ij"), -1); th, y, r = G.torus(P); th, y, r = th.astype(np.float32), y.astype(np.float32), r.astype(np.float32)
th = np.where(th > 60, th - 360, th)                               # the seam of the unrolled fist lies on the thumb (60 .. -300)
# ---------- forearm frame
WR = np.array([.1562, -.0305, .0532]); AX = np.array([.232, -.457, .858]); AX /= np.linalg.norm(AX); C0 = np.array([.1617, .0112, .0168]); T0 = (WR - C0) @ AX; t = ((P - WR) @ AX.astype(np.float32))*1000
ts = np.arange(-20, 118, 5.0); I = s < 0; cc = []; k_ = np.linalg.norm(P - WR, axis=-1) < .14
for q in ts: m = I & (abs(t - q) < 1.5) & k_ & (r > 26); cc.append(P[m].mean(0))
cc = np.array(cc); cc = np.stack([np.interp(ts, ts, gaussian_filter(np.r_[[c[0]]*4, c, [c[-1]]*4], 2)[4:-4]) for c in cc.T], 1); k_ = G.ss(5, 48, ts)[:, None]; cc = cc*(1 - k_) + (WR + AX*ts[:, None]/1000)*k_          # behind the wrist the cuff runs straight along the forearm
cc = cc - np.array([-.02, .88, .47])/np.linalg.norm([-.02, .88, .47])*(float(a.get("ulnar", 3.8))/1000*G.ss(-14, 12, ts)*(1 - G.ss(34, 68, ts)))[:, None]          # the first part of the cuff sits a little more under the heel of the hand: no step there
HEM = float(a.get("hem", 100)); print("centre line of the forearm (every 25 mm)", cc[::5].round(4).tolist())
wd = np.array([-.02, .88, .47]); wd -= AX*(wd @ AX); wd /= np.linalg.norm(wd); dp = np.cross(AX, wd); cx = np.stack([np.interp(t, ts, cc[:, i]) for i in range(3)], -1).astype(np.float32); q_ = P - cx; ew, ed = q_ @ wd.astype(np.float32)*1000, q_ @ dp.astype(np.float32)*1000; phi = np.arctan2(ed, ew)
# ---------- cloth thickness
fore = G.ss(-14, 14, t)*(np.hypot(ew, ed) < 75); off = 1.35 + .35*G.ss(-112, -80, th)*(th < 0) + np.interp(t, [-20, 5, 30, 50, 75, HEM], [0, .7, 2.6, 4.9, 5.4, 5.6])*fore
f = s - off
tube = (np.sqrt((ew/np.interp(t, [0, 12, 30, 55, HEM], [32.6, 33.4, 35.0, 37.0, 38.6]))**2 + (ed/np.interp(t, [0, 12, 30, 55, HEM], [25.5, 26.6, 30.6, 35.0, 37.0]))**2) - 1)*36; h = G.ss(6, 48, t)*fore; f = f*(1 - h) + tube*h      # from the wrist on a cuff of its own: it has to hold the sleeve (inner radius from 33 mm), not follow the thick forearm of the scan
f = f + (.55*np.sin(3*phi + .4 + .02*t)*G.ss(30, 90, t) + .35*np.sin(5*phi + 2.2 - .03*t)*G.ss(25, 80, t))*fore                   # it does not lie like a pipe
bore = f + 2.1; f = np.where(t > 40, np.maximum(f, -bore), f); f = np.maximum(f, t - HEM - .8*np.sin(2*phi + 1)); band = G.ss(HEM - 9.5, HEM - 8.3, t); f = f - .55*band*(f > -1.0)
# ---------- joints: under the corners of the unrolled profile
SEP = [G.curve(H[k][:, :2]) for k in "abc"]; Rm, ut, uy = U["R"], U["th"], U["y"]; surf = lambda a_, b_: Rm[max(0, int(np.argmin(abs(uy - b_))) - 3):int(np.argmin(abs(uy - b_))) + 4, max(0, int(round(90 - a_)) - 2):int(round(90 - a_)) + 3].max()
FG = ("index", "middle", "ring", "little"); mid = [lambda q: SEP[0](q) + 10.5, lambda q: (SEP[0](q) + SEP[1](q))/2, lambda q: (SEP[1](q) + SEP[2](q))/2, lambda q: SEP[2](q) - 8.5]
MCP = [(-60, 38, 11.5), (-74, 20, 12), (-88, -3, 11.5), (-99, -25, 10.5)]; PIP, DIP, TIP = (-143, -163, -166, -160), (-196, -221, -218, -201), (-225, -272, -249, -226); J = {}; A = {}
for i, k in enumerate(FG):
    pts = [G.untorus(MCP[i][0], MCP[i][1], surf(*MCP[i][:2]) - MCP[i][2])] + [G.untorus(q, mid[i](q), surf(q, mid[i](q)) - dd) for q, dd in ((PIP[i], 9.0), (DIP[i], 7.6), (TIP[i], 6.5))]; J[k] = np.array(pts); n_ = np.cross(pts[1] - pts[0], pts[2] - pts[1]); A[k] = n_/np.linalg.norm(n_); print(k, "joints r", [round(float(G.torus(p)[2]), 1) for p in pts], "bones mm", [round(float(np.linalg.norm(pts[j+1] - pts[j])*1000), 1) for j in range(3)], "axis", A[k].round(2))
J["thumb"] = np.array([G.untorus(16, 40, 33), G.untorus(66, 40, 31), G.untorus(112, 38, 30)]); A["thumb"] = np.array([-np.sin(G.AN), np.cos(G.AN), 0])
RAD = dict(index=(9.8, 9.4, 8.6, 8.0), middle=(10.0, 9.6, 8.8, 8.2), ring=(9.6, 9.0, 8.4, 7.8), little=(8.6, 7.9, 7.3, 6.8), thumb=(11.5, 10.2, 9.2)); GL = 1.3
def tube_of(k):                                                    # a finger of full thickness round its bones
    o = np.full(f.shape, 60, np.float32); p, r0 = J[k], RAD[k]
    for j in range(len(p) - 1):
        b_ = (p[j+1] - p[j]).astype(np.float32); u_ = np.clip(((P - p[j].astype(np.float32)) @ b_)/float(b_ @ b_), 0, 1); d_ = np.linalg.norm(P - p[j].astype(np.float32) - u_[..., None]*b_, axis=-1)*1000 - (r0[j] + (r0[j+1] - r0[j])*u_) - GL; o = np.minimum(o, d_)
    return o
def smin(A_, B_, k): h = np.maximum(k - np.abs(A_ - B_), 0)/k; return np.minimum(A_, B_) - h*h*k*.25
# ---------- the bar it closes round
inner = []
for q in (-150, -180, -210): P_ = G.untorus(np.full(60, q), np.full(60, 14.0), np.arange(10, 40, .5)); v_ = map_coordinates(s, (P_/vx - lo).T, order=1); inner.append(float(np.arange(10, 40, .5)[np.argmax(v_ < 0)]))
print("inside of the middle finger at -150/-180/-210 deg: r =", inner); RB = float(a.get("bar", 21.2)); f = np.maximum(f, np.where(np.abs(y) < 85, RB - r, -50))
TB = {k: tube_of(k) for k in FG + ("thumb",)}
for k in FG + ("thumb",): f = smin(f, np.where((r < 27) | (k == "thumb"), TB[k], 50), 2.5)          # pads: the scan has them pressed flat on its bar
# the last joint of every finger is a full round end of its own. The scan has them pressed into the palm and under the thumb, which leaves torn edges as soon as a finger opens
low = np.min([TB[k] for k in FG + ("thumb",)], 0); thf = np.where((th > 20) & (y < 31), th - 360, th)
for i, k in enumerate(FG):
    w_ = G.ss(DIP[i] + 8, DIP[i] - 12, thf)*(TB[k] <= low + 1e-3)*(1 - G.ss(2.6, 3.4, TB[k])); f = f*(1 - w_) + TB[k]*w_
# ---------- fingers: a real gap between them, rounded sides
def smax(A, B, k): h = np.maximum(k - np.abs(A - B), 0)/k; return np.maximum(A, B) + h*h*k*.25
START = [-94, -103, -113]; GAP = float(a.get("gap", .85))
for g_, st in zip(SEP, START):
    x = th; c = g_(x); sl = np.gradient(g_(np.arange(-300, 61.0)))[np.clip((x + 300).astype(int), 0, 360)]/np.maximum(r*np.pi/180, .3); d = np.abs(y - c)/np.sqrt(1 + sl*sl); ramp = G.ss(st, st - 17, x)*G.ss(-300, -286, x); b = GAP*ramp - d - (1 - ramp)*16; b = np.where((x < st) & (x > -300), b, -50); f = smax(f, b.astype(np.float32), 6.5)
x = np.where(th < -200, th + 360, th)                             # 60 .. 160: where thumb, index and middle finger meet in front of the rim
for k in ("index", "middle"):                                     # thumb against them: parted halfway between their bones
    ramp = G.ss(50, 62, x)*(1 - G.ss(4, 7, np.minimum(TB["thumb"], TB[k]))); b = (GAP + .1)*ramp - np.abs(TB["thumb"] - TB[k])/2 - (1 - ramp)*16; f = smax(f, np.where(ramp > 0, b, -50).astype(np.float32), 4.0)
x = np.where(th < -200, th + 360, th); ramp = G.ss(50, 60, x)*(x < 175)*(1 - G.ss(27, 32, y)); f = smax(f, np.where(ramp > 0, (low - 1.0)*ramp - (1 - ramp)*16, -50).astype(np.float32), 2.5)          # nothing hangs between thumb and fingers
f = gaussian_filter(f, .8)
L_, n = label(f < 0); keep = np.bincount(L_.ravel())[1:].argmax() + 1; f = np.where((f < 0) & (L_ != keep), .5, f); v, fc, _, _ = marching_cubes(f, 0.0); v = (v + lo)*vx; print("marching cubes", v.shape, fc.shape, "pieces", n)
g = float(a.get("cell", 1.05))/1000; key = np.floor(v/g).astype(np.int64); _, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.ravel(); m = inv.max() + 1; cnt = np.bincount(inv); V = np.stack([np.bincount(inv, v[:, i])/cnt for i in range(3)], 1); F = inv[fc]; F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]; _, u = np.unique(np.sort(F, 1), axis=0, return_index=True); F = F[np.sort(u)]
e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); d_ = np.maximum(np.bincount(e.ravel(), minlength=m), 1)[:, None]
def lapl(X): S = np.zeros_like(X); np.add.at(S, e[:, 0], X[e[:, 1]]); np.add.at(S, e[:, 1], X[e[:, 0]]); return S/d_
for _ in range(5): V = V + .5*(lapl(V) - V); V = V - .52*(lapl(V) - V)              # Taubin: takes the steps out, keeps the size
# ---------- bones and weights
TH, Y, R = G.torus(V); TH = np.where(TH > 60, TH - 360, TH); T = ((V - WR) @ AX)*1000; 
BON = ["hand", "fore"] + [f"{k}{j}" for k in FG for j in range(3)] + ["thumb0", "thumb1"]; W = np.zeros((len(V), len(BON)))
own = np.zeros((len(V), 4)); lims = [np.full(len(V), 99.0)] + [q(TH) for q in SEP] + [np.full(len(V), -99.0)]
for i in range(4):
    soft = np.interp(TH, [-125, -100], [.15, 5.0]); up_ = G.ss(-soft, soft, lims[i] - Y); dn = G.ss(-soft, soft, Y - lims[i+1]); own[:, i] = up_*dn
at = lambda q: map_coordinates(q, (V/vx - lo).T, order=1); DT = {k: at(TB[k]) for k in FG + ("thumb",)}; TT = np.where(TH < -200, TH + 360, TH); TH = np.where((TH > 20) & (Y < 31) & (np.min([DT[k] for k in FG], 0) < 3) & (DT["thumb"] > 3), TH - 360, TH); thumb = G.ss(-.5, .5, np.minimum(DT["index"], DT["middle"]) - DT["thumb"])*G.ss(40, 58, TT)          # beyond the web the nearer finger owns the skin
own /= np.maximum(own.sum(1, keepdims=True), 1e-9); body = T < 12
for i, k in enumerate(FG):
    a0 = MCP[i][0]; on = own[:, i]*G.ss(a0 - 8, a0 - 38, TH)*body*(1 - thumb); near = G.ss(3.2, 1.6, DT[k])*G.ss(DIP[i] + 12, DIP[i] - 6, TH)*(1 - thumb)*(DT[k] <= np.min([DT[q] for q in FG], 0) + 1e-6); on = on*np.where(TH < TIP[i] - 12, near, 1); on = np.maximum(on, near); b1 = G.ss(PIP[i] + 11, PIP[i] - 11, TH); b2 = G.ss(DIP[i] + 11, DIP[i] - 11, TH)
    W[:, BON.index(k + "0")] = on*(1 - b1); W[:, BON.index(k + "1")] = on*b1*(1 - b2); W[:, BON.index(k + "2")] = on*b2
tz = (TT > 0) & (TT < 160) & (T < 0); w0 = tz*G.ss(6, 34, TT)*np.clip(G.ss(20, 30, Y)*(1 - G.ss(40, 58, TT)) + thumb*G.ss(13, 9, DT["thumb"]), 0, 1); w1 = w0*G.ss(56, 76, TT); W[:, BON.index("thumb0")] = w0 - w1; W[:, BON.index("thumb1")] = w1
W[:, 1] = G.ss(-26, 30, T); W[:, 2:] *= (1 - W[:, 1])[:, None]; tot = W[:, 1:].sum(1); W[:, 1:] /= np.maximum(tot, 1)[:, None]
for _ in range(3): W[:, :] = .5*W + .5*lapl(W)                                                       # no steps in the weights
W[:, 0] = np.clip(1 - W[:, 1:].sum(1), 0, 1); W /= W.sum(1, keepdims=True); print("GLOVE", V.shape, F.shape, "box mm", (np.ptp(V, 0)*1000).round(0), "weights", dict(zip(BON, (W > .5).sum(0).tolist())))
np.savez(a.get("out", "tmp/g2_rest.npz"), v=V, f=F.astype(np.int32), t=T, phi=np.arctan2(((V - np.stack([np.interp(T, ts, cc[:, i]) for i in range(3)], 1)) @ dp), ((V - np.stack([np.interp(T, ts, cc[:, i]) for i in range(3)], 1)) @ wd)), W=W, bones=np.array(BON), wrist=WR, axis=AX, wd=wd, dp=dp, cts=ts, cc=cc, hem=HEM, **{"J_" + k: q for k, q in J.items()}, **{"A_" + k: q for k, q in A.items()})
