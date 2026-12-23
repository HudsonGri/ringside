"""Moulds the driver's pads: distance from the shell to his suit at every point of the shell, over the whole film.
blender -b --factory-startup -P seat_fit.py -- env.npz OUT.npz      (env.npz: points of suit, restraint, belts and helmet in the car frame, one set per film frame)"""
import sys, os, numpy as np, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import seat_own as S
from mathutils.kdtree import KDTree
E = np.load(sys.argv[-2]); OUT = sys.argv[-1]; sh = S.Shape(S.K); sh.nudge(S.NUDGE); sh.pull(np.array([p for p, _ in S.PULLS]) - [S.X0, 0, 0], np.array([n for _, n in S.PULLS])); nt, ns = 104, 65; s, t = np.meshgrid(np.linspace(-1, 1, ns), np.linspace(0, 1, nt)); P, N = sh.at(s.ravel(), t.ravel()); kd = KDTree(len(P)); [kd.insert(p, i) for i, p in enumerate(P.tolist())]; kd.balance(); F = E["frames"]; T0 = time.time()
def field(Q, far=.13):
    Q = Q - [S.X0, 0, 0]; Q = Q[(np.abs(Q[:, 0]) < .30) & (Q[:, 1] > -.24) & (Q[:, 1] < .56) & (Q[:, 2] > .12)]; h = np.full(len(P), np.inf); r = [kd.find(q) for q in Q.tolist()]; i = np.array([q[1] for q in r]); d = ((Q - P[i])*N[i]).sum(1); lat = np.linalg.norm(Q - P[i] - N[i]*d[:, None], axis=1); ok = (d < far) & (d > -.03) & (lat < .014); np.minimum.at(h, i[ok], d[ok]); return h
A = np.stack([field(E[f"suit_{f}"]) for f in F[::2]]); print("FIT suit", A.shape, "%.0f s" % (time.time() - T0)); hard = np.min([field(np.concatenate([E[f"{k}_{f}"][::2] for k in ("hans", "belts")])) for f in F[::4]], 0) - .004
def smooth(H, W, it):
    H, W = (H*W).reshape(nt, ns), W.reshape(nt, ns)
    for _ in range(it):
        for ax in (0, 1):
            pad = [(1, 1) if q == ax else (0, 0) for q in (0, 1)]; f = lambda A_: np.take(np.pad(A_, pad, mode="edge"), range(0, A_.shape[ax]), ax)*.25 + A_*.5 + np.take(np.pad(A_, pad, mode="edge"), range(2, A_.shape[ax] + 2), ax)*.25; H, W = f(H), f(W)
    return H/np.maximum(W, 1e-9), W
ok = np.isfinite(A); n = ok.sum(0); B = np.where(ok, A, np.nan)
with np.errstate(all="ignore"): import warnings; warnings.simplefilter("ignore"); q = np.nanpercentile(B, 30, axis=0)
have = (n > len(A)*.3) & np.isfinite(q); H, W = smooth(np.where(have, q, 0), have.astype(float), 13); H = H + .0026; C = np.clip(W*1.9 - .22, 0, 1); C = smooth(C.ravel(), np.ones(C.size), 3)[0]; hh, hw = smooth(np.where(np.isfinite(hard), hard, 0), np.isfinite(hard).astype(float), 2); H = np.where(hw > .15, np.minimum(H, hh), H); C = np.maximum(C, np.clip(hw*2, 0, 1)); np.savez_compressed(OUT, H=H.astype(np.float32), C=C.astype(np.float32)); print("FIT points with the body", int(have.sum()), "of", len(P), "| foam mm along the middle", (H[::7, ns//2]*1000).round().tolist(), "confidence", C[::7, ns//2].round(1).tolist())
