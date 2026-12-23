"""Same mesh, better hand: moves the vertices of out/glove_R_uv.npz onto a sharper version of the scan surface (finger grooves open, knuckles and tendons readable, thinner cloth). Topology, UV and weights stay. venv.
python glove_sharpen.py [grow=1.3] [boost=.75]  -> out/glove_R_uv.npz (old one kept as glove_R_uv_soft.npz)"""
import numpy as np, os, sys, shutil
from scipy.ndimage import gaussian_filter, distance_transform_edt as edt, label, map_coordinates as mc
a = dict(q.split("=", 1) for q in sys.argv[1:] if "=" in q); R = os.path.expanduser("~/ring"); f0 = R + "/out/glove_R_uv.npz"; fs = R + "/out/glove_R_uv_soft.npz"
if not os.path.exists(fs): shutil.copy(f0, fs)
D = np.load(R + "/tmp/glove_vox.npz"); I, lo, vx = D["inside"], D["lo"], float(D["vx"]); L, _ = label(I); I = L == np.bincount(L.ravel())[1:].argmax() + 1
s = np.where(I, -edt(I), edt(~I)).astype(np.float32)*vx*1000; s = gaussian_filter(s, 1.0); g, b = float(a.get("grow", 1.3)), float(a.get("boost", .75))
wide = gaussian_filter(s, 5.5); mid = gaussian_filter(s, 2.6); q = s + b*(s - wide) + .55*b*(s - mid) - g; q = gaussian_filter(q, 1.0)          # unsharp mask on the distance field: grooves sink, knuckles rise
N = np.load(fs); v = N["v"].astype(float); w = np.clip(1 - N["fore"]/.35, 0, 1); G = np.gradient(q, vx*1000)
P = v.copy()
for _ in range(7):
    c = (P/vx - lo).T; val = mc(q, c, order=1, mode="nearest"); gr = np.stack([mc(k, c, order=1, mode="nearest") for k in G], 1); n2 = (gr**2).sum(1); st = np.clip(val/np.maximum(np.sqrt(n2), .35), -1.2, 1.2)[:, None]*gr/np.maximum(np.sqrt(n2), 1e-3)[:, None]; P -= .7*st*1e-3
d = (P - v); m = np.linalg.norm(d, axis=1)*1000; lim = 4.5; d *= np.minimum(1, lim/np.maximum(m, 1e-6))[:, None]
f = N["f"]; e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
for _ in range(2):                                               # smooth the displacement a little, never the shape
    t = np.zeros_like(d); np.add.at(t, e[:, 0], d[e[:, 1]]); np.add.at(t, e[:, 1], d[e[:, 0]]); k = np.bincount(e.ravel(), minlength=len(v))[:, None]; d = .5*d + .5*t/np.maximum(k, 1)
v2 = v + d*w[:, None]; mm = np.linalg.norm(v2 - v, axis=1)*1000; print("moved mm: median %.2f, 95%% %.2f, max %.2f" % (np.median(mm[w > .5]), np.percentile(mm[w > .5], 95), mm.max()))
np.savez(f0, **{**{k: N[k] for k in N.files}, "v": v2.astype(np.float32)})
