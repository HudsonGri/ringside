"""Things rushing past, from the real geometry (v3).
Every rail post (2 m pitch), fence post, trunk near the road and sign is a small reflector at its true track position. The car's own outside noise goes out, bounces and comes back through the side
window: delay 2r/c read at audio rate, so the Doppler sweep, the pitch drop and the flanging against the direct noise come out of the distances. No whoosh samples are used.
Echo strength re a wall 6 m away: strip or trunk of radius a -> sqrt(a/(a+d))*6/d, plate of area S -> min(1, 2S/(lambda*r))*6/d. The window adds a cos^2 aperture, which is what makes a pass short."""
import os, numpy as np
from sound_engine import cubic
SR = 48000; C0 = 343.0
def scene(geo, lo, hi):
    """-> s, d, amplitude, kind (0 post, 1 fence, 2 tree, 3 sign, 4 fence end) for everything between track positions lo and hi"""
    S, D, A, K = [], [], [], []; put = lambda s, d, a, k: (S.append(np.atleast_1d(s).astype(float)), D.append(np.atleast_1d(d).astype(float)), A.append(np.broadcast_to(np.asarray(a, float), np.shape(np.atleast_1d(s))).copy()), K.append(np.full(np.shape(np.atleast_1d(s)), k)))
    f = geo+"/track.npz"; have = os.path.exists(f); p = np.arange(np.floor(lo/2)*2+.16, hi, 2.0); strip = lambda a, d: np.sqrt(a/(a+np.abs(d)))*6/np.abs(d)
    if have: T = np.load(f, allow_pickle=True); dl, dr = np.interp(p, T["s"], T["armco_l"])+.1, -np.interp(p, T["s"], T["armco_r"])-.1
    else: print("sound_pass: no track.npz, rails assumed at 7 m"); dl, dr = np.full(len(p), 7.), np.full(len(p), -6.5)
    beat = 1+.35*(np.arange(len(p)) % 2); put(p, dl, strip(.045, dl)*beat, 0); put(p, dr, strip(.045, dr)*beat, 0)
    if have and os.path.exists(geo+"/w_lines.npz"):
        L = np.load(geo+"/w_lines.npz"); x, y, tx, ty, s = (T[k] for k in ("x", "y", "tx", "ty", "s"))
        for k in L.files:
            if not (k.startswith("F") and L[k].ndim == 2): continue
            q = L[k][::5]; i = np.array([np.argmin((x-a)**2+(y-b)**2) for a, b in q[:, :2]]); d = (q[:, 1]-y[i])*tx[i]-(q[:, 0]-x[i])*ty[i]; m = (s[i] > lo) & (s[i] < hi) & (np.abs(d) < 16)
            if m.any(): put(s[i][m], d[m], strip(.03, d[m])*1.3, 1); e = np.where(m)[0][[0, -1]]; put(s[i][e], d[e], .30*6/np.abs(d[e]), 4)
    f = geo+"/w_passby.npz"      # written by the world scripts: every sign, hut, mast and trunk that is really in the picture (metres, d + = left)
    if os.path.exists(f):
        W = np.load(f, allow_pickle=True); m = (W["tree_s"] > lo) & (W["tree_s"] < hi) & (np.abs(W["tree_d"]) < 17); put(W["tree_s"][m], W["tree_d"][m], strip(.0085*W["tree_h"][m], W["tree_d"][m])*.75, 2); m = (W["pole_s"] > lo) & (W["pole_s"] < hi); put(W["pole_s"][m], W["pole_d"][m], strip(.05, W["pole_d"][m])*1.5, 1)
        for s_, d, w, h in zip(W["sign_s"], W["sign_d"], W["sign_w"], W["sign_h"]):
            if lo < s_ < hi: put(s_, d, min(1, 2*w*h/(.34*abs(d)))*6/abs(d), 3)
    else: print("sound_pass: no w_passby.npz, so no signs, huts or trees")
    return tuple(np.concatenate(q) for q in (S, D, A, K))
def render(src, s, dcar, geo, gains=(1., 1., 1., 1., 1.), width=3.2, h=.8, aperture=2.0):
    """src: outside noise (mono, 48 k); s: track position of the car per sample; dcar: its lateral offset (+ = left). Returns left/right window signals and a log of the strongest passes"""
    n = len(src); lo, hi = s[0]-45, s[-1]+45; S, D, A, K = scene(geo, lo, hi); y = np.zeros((n, 2)); mono = s+np.arange(n)*1e-9; log = []; x = np.r_[src, np.zeros(8)].astype("float32")
    for sj, dj, aj, kj in zip(S, D, A, K):
        i = int(np.interp(sj, mono, np.arange(n))); d = abs(dj-dcar[min(i, n-1)]); W = width*d; a, b = np.interp([sj-W, sj+W], mono, np.arange(n)).astype(int)
        if b-a < 200: continue
        q = np.arange(a, b); u = sj-s[a:b]; r2 = u*u+d*d+h*h; r = np.sqrt(r2); g = aj*gains[int(kj)]*(np.sqrt(d*d+h*h)/r)**(1.5+aperture); e = np.minimum(1, np.minimum(q-a, b-q)/(.12*(b-a))); y[a:b, 0 if dj > 0 else 1] += cubic(x, np.clip(q-2*r/C0*SR, 2, n))*g*e
        if kj >= 3 or aj*gains[int(kj)] > .14: log.append((round(i/SR, 2), round(float(sj), 1), round(float(dj), 1), int(kj), round(float(aj*gains[int(kj)]), 2)))
    return y, sorted(log), {k: int((K == k).sum()) for k in range(5)}
