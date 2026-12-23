"""2/2 gloved hand from the scan volume: thickness, smoothed skin, creases between the fingers kept, gauntlet cuff. Run in the venv: python glove_mesh.py [grow=2.0]  -> out/glove_R.npz (v,f in the STEER_PIVOT frame, fore = 0 hand .. 1 forearm)"""
import numpy as np, os, sys
from scipy.ndimage import gaussian_filter, distance_transform_edt as edt, label
from skimage.measure import marching_cubes
a = dict(q.split("=", 1) for q in sys.argv[1:] if "=" in q); R = os.path.expanduser("~/ring"); D = np.load(R + "/tmp/glove_vox.npz"); I, lo, vx = D["inside"], D["lo"], float(D["vx"]); L, k = label(I); I = L == np.bincount(L.ravel())[1:].argmax() + 1
s = np.where(I, -edt(I), edt(~I)).astype(np.float32)*vx*1000; grow = float(a.get("grow", 2.0)); s = gaussian_filter(s, 1.9) - grow; s = gaussian_filter(s, 2.0); P = np.stack(np.meshgrid(*[(lo[i] + np.arange(s.shape[i]))*vx for i in range(3)], indexing="ij"), -1)
# forearm axis from the volume: slices along the far end
W = P[I]; C0 = np.median(W[np.linalg.norm(W - np.array([.149, 0, .01]), axis=1) < .045], 0); far = W[np.linalg.norm(W - C0, axis=1) > .13]; mid = W[(np.linalg.norm(W - C0, axis=1) > .085) & (np.linalg.norm(W - C0, axis=1) < .10)]; ax = far.mean(0) - mid.mean(0); ax /= np.linalg.norm(ax); print("hand centre", C0.round(4), "forearm axis", ax.round(3))
t = (P - C0) @ ax; o = P - C0 - t[..., None]*ax
# girth along the forearm -> wrist = narrowest place
ts = np.arange(.02, .19, .004); gi = [np.sqrt(((t > q - .002) & (t < q + .002) & I).sum()*vx**3/.004/np.pi) for q in ts]; iw = 3 + int(np.argmin(gi[3:28])); tw = ts[iw]; print("equivalent radius mm by t:", [(round(float(q)*1000), round(float(g_)*1000, 1)) for q, g_ in zip(ts, gi)][::3], "wrist t", tw.round(3))
cs = {}
for q in np.arange(tw - .01, .175, .004): m = (abs(t - q) < .003) & I; cs[q] = P[m].mean(0) if m.any() else None
qs = np.array([q for q in cs if cs[q] is not None]); cc = np.array([cs[q] for q in qs]); cx = np.stack([np.interp(t, qs, cc[:, i]) for i in range(3)], -1); rad = np.linalg.norm(P - cx, axis=-1)*1000
end = tw + float(a.get("cuff", 85))/1000; rc = np.interp(t, [tw - .012, tw + .012, tw + .045, end], [31.0, 32.5, 35.0, 38.0]); cuff = np.maximum(rad - rc, np.maximum(tw - .004 - t, t - end)*1000)      # gauntlet: a stiff sleeve, slightly wider than wrist and forearm
hand = np.maximum(s, (t - (tw + .02))*1000); u = 6.0; h = np.clip(.5 + .5*(cuff - hand)/u, 0, 1); f = cuff*(1 - h) + hand*h - u*h*(1 - h); f = gaussian_filter(f, 1.0)      # smooth union
bore = np.maximum(rad - (rc - 2.2), (end - .055 - t)*1000); f = np.maximum(f, -bore)                                                               # open at the back, 2.2 mm cloth
v, fc, nn, _ = marching_cubes(f, 0.0); v = (v + lo)*vx; tv = (v - C0) @ ax; fore = np.clip((tv - (tw - .018))/.050, 0, 1); fore = fore*fore*(3 - 2*fore); print("MESH", v.shape, fc.shape, "wrist t", tw, "end", end)
np.savez(R + "/out/glove_R.npz", v=v.astype(np.float32), f=fc.astype(np.int32), fore=fore.astype(np.float32), t=tv.astype(np.float32), wrist=C0 + ax*tw, axis=ax, hem=np.array([np.interp(end, qs, cc[:, i]) for i in range(3)]), t_wrist=tw, t_end=end, centre=C0)
