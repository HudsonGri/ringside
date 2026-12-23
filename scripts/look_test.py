"""look_test.py EXR OUT.jpg  : one frame under several grades, side by side"""
import sys, os, cv2, numpy as np; sys.path.insert(0, os.path.expanduser("~/ring/scripts")); import grade as G
f, out = sys.argv[1:3]; c, s, l, k = G.read(f); V = {"now": {}, "A deep": dict(ev=2.75, ltm=.95, ltm_hi=.76, contrast=1.30), "B deeper": dict(ev=2.65, ltm=1.05, ltm_hi=.76, contrast=1.32, pivot=.19), "C film": dict(ev=2.7, ltm=1.0, ltm_hi=.70, contrast=1.36, pivot=.18, shadow=(.90, 1.0, 1.08), sat=1.08)}
o = []
for n, d in V.items():
    p = dict(G.P); p.update(d); v = (G.grade(c, s, l, 1, p, 0.0, k)[..., ::-1]*255).astype(np.uint8); g = cv2.cvtColor(v, cv2.COLOR_BGR2GRAY); print(n, "dash face", int(np.median(g[410:470, 1380:1580])), "dash top", int(np.median(g[290:350, 1150:1600])), "ext", int(np.median(g[110:240, 1000:1800])), "p90", int(np.percentile(g, 90)), "sleeve", int(np.median(g[660:790, 700:900])))
    v = cv2.resize(v, (960, 409), interpolation=cv2.INTER_AREA); cv2.putText(v, n, (10, 26), 0, .8, (0, 255, 255), 2); o.append(v)
cv2.imwrite(out, np.vstack([np.hstack(o[:2]), np.hstack(o[2:])]), [cv2.IMWRITE_JPEG_QUALITY, 92])
