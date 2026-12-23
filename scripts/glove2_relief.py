"""Folds of a worn race glove, laid on the rest mesh of glove2_mesh.py (tmp/g2_rest.npz -> tmp/g2_rest.npz, plain mesh kept as tmp/g2_plain.npz). Heights in mm along the skin, small: the hand carries the shape."""
import numpy as np, sys, os, shutil; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import glove2_lib as G
src, dst = "tmp/g2_plain.npz", "tmp/g2_rest.npz"
if "new" in sys.argv or not os.path.exists(src): shutil.copy(dst, src)
D = dict(np.load(src)); v, F, T, phi, W, B = D["v"], D["f"], D["t"], D["phi"], D["W"], D["bones"].tolist(); n = len(v); k = float(next((q[2:] for q in sys.argv if q.startswith("k=")), 1)); rg = np.random.default_rng(12)
N = np.zeros_like(v); fn = np.cross(v[F[:, 1]] - v[F[:, 0]], v[F[:, 2]] - v[F[:, 0]]); [np.add.at(N, F[:, i], fn) for i in range(3)]; N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-15
th, y, r = G.torus(v); TH = np.where(th > 60, th - 360, th); U = np.c_[TH*np.pi/180*40, y]; out = G.ss(24.5, 29, r)*(T < 8); h = np.zeros(n)
def line(P, pts):                                                   # signed distance and place 0..1 along a drawn curve
    p = np.array(pts, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; from scipy.interpolate import PchipInterpolator; f = PchipInterpolator(s/s[-1], p)(np.linspace(0, 1, 50)); d2, sg, t = np.full(len(P), 1e9), np.ones(len(P)), np.zeros(len(P))
    for i in range(49): e = f[i+1] - f[i]; w = P - f[i]; c = np.clip(w @ e/(e @ e), 0, 1); q = ((w - c[:, None]*e)**2).sum(1); m = q < d2; d2[m], t[m] = q[m], (i + c[m])/49; sg[m] = np.sign(e[0]*w[m, 1] - e[1]*w[m, 0])
    return np.sqrt(d2)*sg, t
def fold(P, pts, depth, width, mask, ridge=.45, wob=.8):
    global h; d, t = line(P, pts); d = d + wob*np.sin(7*t + rg.uniform(0, 6)) + .4*wob*np.sin(17*t + rg.uniform(0, 6)); e = np.sin(np.pi*np.clip(t, .03, .97))**.6; h += depth*e*mask*(-np.exp(-(d/width)**2) + ridge*np.exp(-((d - 2.1*width)/(1.4*width))**2) + .5*ridge*np.exp(-((d + 2.3*width)/(1.6*width))**2))
m = lambda a, b: (a*np.pi/180*40, b)
# pulls between the knuckles towards the wrist, and from the first knuckle to the thumb
for pts, dep, wd in (([m(-70, 29), m(-52, 27), m(-34, 21), m(-18, 14)], .55, 2.4), ([m(-83, 9), m(-64, 7), m(-44, 2), m(-26, -4)], .60, 2.6), ([m(-95, -15), m(-76, -17), m(-56, -20), m(-38, -24)], .60, 2.6), ([m(-56, 43), m(-42, 40), m(-26, 38), m(-10, 37)], .85, 2.0), ([m(-46, 34), m(-32, 32), m(-16, 32), m(0, 33)], .65, 2.2), ([m(-104, -33), m(-84, -36), m(-62, -40), m(-42, -42)], .75, 2.8)): fold(U, pts, dep*k, wd, out)
for a0, y0, y1, dep in ((-128, 33, 50, .45), (-156, 32, 47, .55), (-140, 10, 27, .40), (-178, 8, 24, .55), (-143, -13, 5, .40), (-180, -12, 1, .50), (-140, -31, -17, .40), (-172, -31, -17, .45)): fold(U, [m(a0, y0), m(a0 - 1.5, (y0 + y1)/2), m(a0, y1)], dep*k, 1.15, out, .5, .3)
# knuckles under the cloth, hollows between them, the first tendons behind them, the middle joints
kn = float(next((q[3:] for q in sys.argv if q.startswith("kn=")), 1)); FGS = ("index", "middle", "ring", "little"); KC = []
def at(c, w): return np.exp(-(((v - c)*1000)**2).sum(1)/w**2)
for i, kf in enumerate(FGS):
    J0, J1 = D["J_" + kf][0], D["J_" + kf][1]; (a_, b_, c_), (a1, b1_, c1) = [tuple(float(q) for q in G.torus(p)) for p in (J0, J1)]; KC.append((a_, b_, c_)); h += kn*(2.3, 2.5, 2.1, 1.7)[i]*at(G.untorus(a_, b_, c_ + 11.5), 9.0); h += kn*(1.1, 1.1, .9, .7)[i]*at(G.untorus(a1, b1_, c1 + 10.0), 7.0)
    if i < 3: d, t = line(U, [m(a_ + 6, b_), m(a_ + 24, b_*.86), m(a_ + 46, b_*.66)]); h += kn*(.55, .60, .45)[i]*np.exp(-(d/2.8)**2)*np.sin(np.pi*np.clip(t, .02, .98))*out
for i in range(3): (a0, b0, c0), (a1, b1_, c1) = KC[i], KC[i+1]; h -= kn*1.5*at(G.untorus((a0 + a1)/2 - 8, (b0 + b1_)/2, (c0 + c1)/2 + 10.5), 6.5)
# a closed fist pulls the cloth tight between the knuckles: fine creases that run from the hollows over the back of the hand
if kn:
    keep_ = rg.bit_generator.state                                # everything behind the hand keeps the folds it had
    for i in range(3):
        (a0, b0, c0), (a1, b1_, c1) = KC[i], KC[i+1]; am, bm = (a0 + a1)/2, (b0 + b1_)/2
        for db, dep, ln in ((-2.2, .50, 26), (1.8, .60, 34), (4.4, .38, 20)): fold(U, [m(am - 10, bm + db), m(am + 6, bm*.96 + db*1.25), m(am + ln, bm*.80 + db*1.7)], dep, .95, out, .55, .45)
    rg.bit_generator.state = keep_
# where the wrist bends the cloth is pushed together: rings, deep on the side of the little finger, nearly gone on the thumb side
C = np.c_[T, phi*32]; uln = .5 - .5*np.cos(phi); rgn = G.ss(-16, -4, T)*G.ss(44, 28, T)
for t0, dep, wd, sl in ((-5, .55, 2.2, .10), (4.5, .85, 2.3, -.07), (14, .95, 2.5, .09), (24, .70, 2.7, -.05), (34, .45, 3.0, .06)):
    d = T - t0 - sl*phi*32*.6 - 2.2*np.sin(2*phi + rg.uniform(0, 6)) - 1.0*np.sin(5*phi + rg.uniform(0, 6)); a = (.22 + .78*uln)*(.65 + .35*np.sin(1.7*phi + rg.uniform(0, 6))); h += dep*k*a*rgn*(-np.exp(-(d/wd)**2) + .55*np.exp(-((np.abs(d) - 2.1*wd)/(1.25*wd))**2))
# the cuff: broad slanting dents of a stiff knitted sleeve
q = G.ss(18, 34, T)*G.ss(97, 88, T)
for i in range(9):
    p0 = rg.uniform(-np.pi, np.pi); t0 = rg.uniform(30, 84); L = rg.uniform(22, 44); an = rg.uniform(-.9, .9); dphi = np.angle(np.exp(1j*(phi - p0)))*36; a_ = (T - t0)*np.cos(an) + dphi*np.sin(an); b_ = -(T - t0)*np.sin(an) + dphi*np.cos(an); wd = rg.uniform(3.2, 5.5); h += -rg.uniform(.5, 1.0)*k*q*np.exp(-(b_/wd)**2)*np.exp(-(a_/L)**2) + .45*k*q*np.exp(-((b_ - 2*wd)/(1.3*wd))**2)*np.exp(-(a_/L)**2)
ph_ = phi*36
for _ in range(10): a, l = rg.uniform(0, np.pi), rg.uniform(11, 26); h += .07*k*np.where(T < 5, np.sin((U @ [np.cos(a), np.sin(a)])*2*np.pi/l + rg.uniform(0, 6))*out, np.sin((T*np.cos(a) + ph_*np.sin(a))*2*np.pi/l + rg.uniform(0, 6))*q)
e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); c = np.maximum(np.bincount(e.ravel(), minlength=n), 1)
for _ in range(2): h = .55*h + .45*(np.bincount(e[:, 0], h[e[:, 1]], n) + np.bincount(e[:, 1], h[e[:, 0]], n))/c
D["v"] = v + N*h[:, None]/1000; np.savez(dst, **D); print("relief mm", h.min().round(2), h.max().round(2), "rms", h.std().round(2))
