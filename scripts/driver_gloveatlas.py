"""Where every texel of the glove maps lies on the hand: rest position, finger, way along it (mm from the knuckle), angle round it. python driver_gloveatlas.py -> tmp/glove_atlas.npz (3072 x 3072)"""
import os

import numpy as np

R = os.path.expanduser("~/ring")
D, U = np.load(R + "/tmp/g2_rest.npz"), np.load(R + "/tmp/g2_uv.npz")
V, F, W, bones, uv = D["v"], D["f"], D["W"], [str(b) for b in D["bones"]], U["uv"]
S = 3072
FING = ["index", "middle", "ring", "little", "thumb"]
nz = lambda q: q / (np.linalg.norm(q, axis=-1, keepdims=True) + 1e-12)
wf = np.stack([W[:, [i for i, b in enumerate(bones) if b.startswith(f)]].sum(1) for f in FING], 1)
fid = np.where(wf.max(1) > .5, wf.argmax(1), -1)
along, ang, rad = np.zeros(len(V)), np.zeros(len(V)), np.zeros(len(V))
LEN = {}
for k, f in enumerate(FING):
    J, A = D["J_" + f], nz(D["A_" + f])
    seg = np.diff(J, axis=0)
    L = np.linalg.norm(seg, axis=1)
    cum = np.r_[0, np.cumsum(L)]
    LEN[f] = cum[-1]
    m = np.where(wf[:, k] > .02)[0]
    best, a_, g_, r_ = np.full(len(m), 9.0), np.zeros(len(m)), np.zeros(len(m)), np.zeros(len(m))
    for i in range(len(seg)):
        d = seg[i] / L[i]
        q = V[m] - J[i]
        t = q @ d
        lo, hi = (-9 if i == 0 else 0), (9 if i == len(seg) - 1 else L[i])
        tc = np.clip(t, lo, hi)
        e = q - tc[:, None] * d
        n = np.linalg.norm(q - np.clip(t, 0, L[i])[:, None] * d, axis=1)
        s = nz(A - (A @ d) * d)
        u = np.cross(d, s)
        b = n < best
        best[b], a_[b], r_[b] = n[b], (cum[i] + t)[b], np.linalg.norm(e, axis=1)[b]
        g_[b] = np.degrees(np.arctan2(e @ s, e @ u))[b]         # 0 = one flat side (back or palm), +-90 = the flanks
    k2 = fid[m] == k
    along[m[k2]], ang[m[k2]], rad[m[k2]] = a_[k2] * 1000, g_[k2], r_[k2] * 1000
px = uv * S
px[..., 1] = S - px[..., 1]
P, I, B = np.full((S, S), -1, np.int32), None, np.zeros((S, S, 3), np.float32)
lo, hi = np.floor(px.min(1)).astype(int), np.ceil(px.max(1)).astype(int)
for i in range(len(F)):
    x0, y0, x1, y1 = max(lo[i, 0], 0), max(lo[i, 1], 0), min(hi[i, 0], S - 1), min(hi[i, 1], S - 1)
    if x1 < x0 or y1 < y0:
        continue
    a, b, c = px[i]
    det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
    if abs(det) < 1e-9:
        continue
    X, Y = np.meshgrid(np.arange(x0, x1 + 1) + .5, np.arange(y0, y1 + 1) + .5)
    w1 = ((X - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (Y - a[1])) / det
    w2 = ((b[0] - a[0]) * (Y - a[1]) - (X - a[0]) * (b[1] - a[1])) / det
    w0 = 1 - w1 - w2
    k = (w0 > -.02) & (w1 > -.02) & (w2 > -.02)
    if k.any():
        yy, xx = np.where(k)
        P[y0 + yy, x0 + xx] = i
        B[y0 + yy, x0 + xx] = np.stack([w0[k], w1[k], w2[k]], 1)
on = P >= 0
f3 = F[P[on]]
b3 = B[on]
out = dict(face=P)
pos = np.zeros((S, S, 3), np.float32)
pos[on] = (V[f3] * b3[..., None]).sum(1)
near = b3.argmax(1)
vn = f3[np.arange(len(f3)), near]
finger = np.full((S, S), -1, np.int8)
finger[on] = fid[vn]
al, an = np.zeros((S, S), np.float32), np.zeros((S, S), np.float32)
al[on] = (along[f3] * b3).sum(1)
z = (np.exp(1j * np.radians(ang[f3])) * b3).sum(1)
an[on] = np.degrees(np.angle(z))
dors = np.zeros((S, S), bool)
dors[on] = U["dorsal"][P[on]]
np.savez(R + "/tmp/glove_atlas.npz", face=P, pos=pos, finger=finger, along=al, ang=an, dorsal=dors, length=np.array([LEN[f] * 1000 for f in FING]))
print("ATLAS covered %.3f" % on.mean(), {f: (round(LEN[f] * 1000), int((finger == k).sum())) for k, f in enumerate(FING)})
for k, f in enumerate(FING):
    q = (finger == k) & (al > 15) & (al < 50)
    if q.any():
        h = np.histogram(an[q], bins=[-180, -135, -90, -45, 0, 45, 90, 135, 180], weights=dors[q].astype(float))[0] / np.maximum(np.histogram(an[q], bins=[-180, -135, -90, -45, 0, 45, 90, 135, 180])[0], 1)
        print(f, "share dorsal per 45 deg from -180:", h.round(2).tolist())
