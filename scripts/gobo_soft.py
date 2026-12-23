"""the cabin sun swells and fades with the forest as a whole (about 5 frames from shade to sun); all edges inside the cabin come from the car itself: window frames, cage, seats. venv"""
import cv2, json, numpy as np, os, sys
from scipy.ndimage import gaussian_filter1d
R = os.path.expanduser("~/ring/out/"); j = json.load(open(R + "gobo.json")); i = cv2.imread(R + "gobo_mb.png", -1); r = (i[..., 0] if i.ndim == 3 else i).astype(np.float32)/255; H, W = r.shape; m = (j["S1"] - j["S0"])/W; sg = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0
row = lambda v: int(H*(1 - (v - j["V0"])/(j["V1"] - j["V0"]))); b = r[row(4.0):row(1.0)].mean(0); q = .80*gaussian_filter1d(b, sg/m) + .20*gaussian_filter1d(b, 2.2/m); lo, hi = np.percentile(q, [12, 93]); q = np.clip((q - lo)/(hi - lo), 0, 1); q = q*q*(3 - 2*q)
cv2.imwrite(R + "gobo_soft.png", (np.repeat(q[None], H, 0)*255 + .5).astype(np.uint8)); d = np.abs(np.diff(q[::int(2.45/m)])); print("largest step per frame %.2f | mean level %.2f | share in sun %.2f" % (d.max(), q.mean(), (q > .5).mean()))
