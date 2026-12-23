"""The printed pattern of the glove on the new mesh: same landmark splines as glove_uv.py, the new cuff is laid out like the old one by length and angle. in tmp/g2_rest.npz -> tmp/g2_uv.npz (uv per corner)"""
import os, sys, numpy as np
src = open(os.path.expanduser("~/ring/scripts/glove_uv.py")).read().split("# coarser mesh for the film")[0]; exec(src)
D2 = np.load(R + "/tmp/g2_rest.npz"); vw = D2["v"]*1000; f2 = D2["f"]; T = D2["t"]; piv = np.stack([vw[:, 0], -vw[:, 2], vw[:, 1]], 1); hem2 = float(D2["hem"])
toP = lambda u: np.array([u[0], -u[2], u[1]]); w2, a2 = toP(D2["wrist"])*1000, toP(D2["axis"]); e1 = np.array([1.0, 0, 0]); e1 -= (e1 @ a2)*a2; e1 /= np.linalg.norm(e1); e2 = np.cross(e1, a2); e2 *= np.sign(e2[2]); q = piv - w2; al = np.arctan2(q @ e2, q @ e1); al = al - np.radians(float(os.environ.get("CUFFTURN", 40)))*np.clip((T - 10)/30, 0, 1)          # the lettering sits on the back of the cuff, where the lens sees it
tf0 = ((D2["wrist"]*0).sum()); tf = np.clip(T/hem2, -.2, 1.02); t_ = tw + (te - tw)*tf; o_ = wr*(1 - tf[:, None]) + hem*tf[:, None]; r_ = np.interp(tf, [0, .5, 1], [33, 35, 38]); cu = o_ + r_[:, None]*(np.cos(al)[:, None]*ed + np.sin(al)[:, None]*er); k = np.clip((T + 4)/30, 0, 1); k = (k*k*(3 - 2*k))[:, None]; src_p = piv*(1 - k) + cu*k
print("old wrist", wr.round(1), "new wrist", w2.round(1), "axes", ax.round(3), a2.round(3), "old length", round(te - tw, 1), "new", hem2)
ub, up_, sd = fb(src_p), fp(src_p), fs(src_p); cen = sd[f2].mean(1); dors = cen > 0; uv = np.where(dors[:, None, None], ub[f2], up_[f2])/3072.0; uv[..., 1] = 1 - uv[..., 1]
# how much a print is stretched: long edges in the atlas against millimetres on the hand
el = np.linalg.norm(piv[f2[:, 0]] - piv[f2[:, 1]], axis=1); eu = np.linalg.norm((uv[:, 0] - uv[:, 1])*3072, axis=1); s_ = eu/np.maximum(el, .05); print("atlas pixels per mm: p5 %.1f median %.1f p95 %.1f" % tuple(np.percentile(s_, [5, 50, 95])), "outside the atlas", int(((uv < 0) | (uv > 1)).any((1, 2)).sum()), "dorsal", dors.mean().round(2))
np.savez(R + "/tmp/g2_uv.npz", uv=uv.astype(np.float32), dorsal=dors, side=sd.astype(np.float32))
