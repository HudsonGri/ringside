"""Scan pose -> driving grip: thumb wrapped round the rim (bent at its two real joints), fist opened to our thicker rim and curved along it. venv.
in out/hand_scan_R.npz -> out/hand_scan_R.npz is kept, result in out/hand_wrap_R.npz   options: a1= first joint deg, a2= second joint deg, rise= upward part, grow= mm"""
import numpy as np, os, sys
a = dict(q.split("=", 1) for q in sys.argv[1:] if "=" in q); R = os.path.expanduser("~/ring"); D = np.load(R + "/out/hand_scan_R.npz"); V, F = D["v"].astype(float)*1000, D["f"]
an = np.radians(float(a.get("ang", 4))); rc, yc = 149.3, 5.2; C = np.array([rc*np.cos(an), yc, rc*np.sin(an)]); up = np.array([-np.sin(an), 0, np.cos(an)]); out = np.array([np.cos(an), 0, np.sin(an)]); fy = np.array([0, 1.0, 0])
q = V - C; X, Y, S = q @ out, q @ fy, q @ up; rho = np.hypot(X, Y)
# thumb: everything that stands above the fist on the hub / driver side
hi = (S > np.percentile(S[(rho < 60)], 99.9) - 22) & (rho < 60); tip = q[hi].mean(0); smax = S[hi].max(); lvl = lambda s0, w=3: np.array([q[(abs(S - s0) < w) & (np.linalg.norm(np.stack([X - tip @ out, Y - tip @ fy], 1), axis=1) < 20)].mean(0)])[0]
pt, pm = lvl(smax - 8), lvl(smax - 34); u0 = pt - pm; u0 /= np.linalg.norm(u0); L = float(a.get("len", 58)); B0 = pt + u0*8 - u0*L; print("thumb tip s", smax.round(1), "axis", (u0 @ out).round(2), (u0 @ fy).round(2), (u0 @ up).round(2), "base (out,y,s)", np.array([B0 @ out, B0 @ fy, B0 @ up]).round(1))
t = (q - B0) @ u0; off = q - B0 - t[:, None]*u0; dist = np.linalg.norm(off, axis=1)
# directions: at the base, go round the rim from the driver's side over the hub side to the far side
b2 = np.array([B0 @ out, B0 @ fy]); b2 /= np.linalg.norm(b2); tang = b2[1]*out - b2[0]*fy; inw = np.radians(float(a.get("inw", 24))); tang = tang*np.cos(inw) - (b2[0]*out + b2[1]*fy)*np.sin(inw); rise = float(a.get("rise", .20)); u1 = tang + rise*up; u1 /= np.linalg.norm(u1); k1 = np.cross(u0, u1); full = np.degrees(np.arctan2(np.linalg.norm(k1), u0 @ u1)); k1 /= np.linalg.norm(k1); a1 = np.radians(float(a.get("a1", full))); a2 = np.radians(float(a.get("a2", 58))); k2 = np.cross(u1, -(b2[0]*out + b2[1]*fy)); k2 /= np.linalg.norm(k2); print("bend to wrap: full first angle %.0f deg, used %.0f + %.0f" % (full, np.degrees(a1), np.degrees(a2)))
def rod(k, th): K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); return np.eye(3) + np.sin(th)*K + (1 - np.cos(th))*K @ K
ss = lambda x, p, r: (lambda u: u*u*(3 - 2*u))(np.clip((x - p)/(r - p), 0, 1)); T0, j2 = -16.0, L - 29.0; grid = np.arange(T0, L + 14, .5); Rm = [rod(k2, a2*ss(g, j2 - 10, j2 + 10)) @ rod(k1, a1*ss(g, T0, 14)) for g in grid]; c = np.zeros((len(grid), 3)); c[0] = B0 + u0*T0
for i in range(1, len(grid)): c[i] = c[i-1] + (Rm[i] + Rm[i-1])/2 @ u0*.5
Rm = np.array(Rm); gi = np.clip((t - T0)/.5, 0, len(grid) - 1.001); i0 = gi.astype(int); fr = (gi - i0)[:, None]; pos = c[i0]*(1 - fr) + c[i0+1]*fr; Rq = Rm[i0]*(1 - fr[..., None]) + Rm[i0+1]*fr[..., None]; new = pos + np.einsum("nij,nj->ni", Rq, off)
# which vertices follow: the thumb itself, fading out over web and ball of the thumb
from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
n = len(V); up_ = (t > 4) & (dist < 24); e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); k = up_[e].all(1); g_ = coo_matrix((np.ones(k.sum()), (e[k, 0], e[k, 1])), shape=(n, n)); _, lab = connected_components(g_, directed=False); seed = np.argmax(np.where(dist < 14, t, -1e9)); body = lab == lab[seed]; w = np.where(body, 1.0, 0.0); low = (t <= 4) & (t > T0); w = np.where(low, 1 - ss(dist, 13, 27), w); print("thumb vertices", int(body.sum()), "blend zone", int(low.sum()))
for _ in range(6):                                              # feather the mask over the surface
    s_ = np.zeros(n); d_ = np.zeros(n); np.add.at(s_, e[:, 0], w[e[:, 1]]); np.add.at(d_, e[:, 0], 1); np.add.at(s_, e[:, 1], w[e[:, 0]]); np.add.at(d_, e[:, 1], 1); w = np.where(body & (t > 8), 1, .4*w + .6*s_/np.maximum(d_, 1))
q = q*(1 - w[:, None]) + new*w[:, None]
# open the fist to our rim, lay it along the curve of the wheel
X, Y, S = q @ out, q @ fy, q @ up; rho = np.hypot(X, Y); ex = float(a.get("open", 3.0))*(1 - ss(rho, 40, 80)); X, Y = X*(1 + ex/np.maximum(rho, 1)), Y*(1 + ex/np.maximum(rho, 1)); wb = 1 - ss(rho, 52, 105); al = S/(rc); Xb, Sb = (rc + X)*np.cos(al) - rc, (rc + X)*np.sin(al); X, S = X*(1 - wb) + Xb*wb, S*(1 - wb) + Sb*wb
P = C + X[:, None]*out + Y[:, None]*fy + S[:, None]*up; np.savez(R + "/out/hand_wrap_R.npz", v=(P/1000).astype(np.float32), f=F, thumb=w.astype(np.float32)); tt = P[body & (t > L - 6)].mean(0) - C if (body & (t > L - 6)).any() else None; print("tip now (out,y,s)", None if tt is None else np.array([tt @ out, tt @ fy, tt @ up]).round(1))
