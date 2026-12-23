"""out/screens/gopro_feed_raw/*.exr -> out/screens/gopro_feed/f_####.jpg : small-sensor action camera look (wide, contrasty, slightly over-sharpened, own auto exposure). Run in the venv."""
import os, sys, glob, re, json, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import grade
from concurrent.futures import ProcessPoolExecutor
R = os.path.expanduser("~/ring"); A_ = dict(q.split("=", 1) for q in sys.argv[1:] if "=" in q); I = A_.get("raw", R + "/out/screens/gopro_feed_raw"); O = A_.get("out", R + "/out/screens/gopro_feed")          # raw=, out=, lag= : folders; the screen in the car gets 640 wide pictures, the clip the full size
def num(f): return int(re.search(r"(\d+)\.exr$", f).group(1))
def meter(f): c, *_ = grade.read(f); q = c[:int(c.shape[0]*.68)] @ grade.Y; return float(np.log2(np.percentile(q, 60) + 1e-3))
def dev(a):
    f, ev = a; c, *_ = grade.read(f); c = np.maximum(np.nan_to_num(c), 0)*2.0**ev; S = c.shape[1]/1920; c = grade.local_tone(c, dict(ltm=.72, ltm_hi=.72, ltm_pivot=.16, detail=1.12), max(S, .33)); L = np.maximum(c @ grade.Y, 1e-7); c = c*((.18*(L/.18)**1.16)/L)[..., None]
    d = grade.curve(c, .012); g = (d @ grade.Y)[..., None]; d = g + (d - g)*1.16; v = grade.oetf(np.clip(d, 0, 1)).astype(np.float32); v = v + .75*(v - cv2.GaussianBlur(v, (0, 0), .9*max(1, c.shape[1]/960))); r = np.random.default_rng(num(f)).standard_normal(v.shape).astype(np.float32)*.006
    cv2.imwrite(f"{O}/f_{num(f):04d}.jpg", (np.clip(v + r, 0, 1)[..., ::-1]*255 + .5).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 93]); return num(f)
if __name__ == "__main__":
    os.makedirs(O, exist_ok=True); fs = sorted(glob.glob(I + "/f_*.exr"), key=num); have = [num(f) for f in fs]; miss = sorted(set(range(1, 426)) - set(have)); print("raw", len(fs), "missing", miss[:20])
    with ProcessPoolExecutor(int(A_.get("workers", 7))) as ex:
        m = np.array(list(ex.map(meter, fs))); x = np.empty_like(m); x[0] = m[:12].mean()
        for i in range(1, len(m)): x[i] = x[i-1] + (m[i] - x[i-1])*.10                       # quick auto exposure, never quite settled
        ev = np.log2(.34) - x; print("ev", ev.min().round(2), ev.max().round(2)); print("developed", len(list(ex.map(dev, zip(fs, ev)))))
    Q = A_.get("lag", R + "/out/screens/gopro_lag"); os.makedirs(Q, exist_ok=True)             # what the screen shows at film frame n: the picture of 3 frames earlier, never before the first
    for n in range(1, 426): i = cv2.imread(f"{O}/f_{max(1, n - 3):04d}.jpg"); cv2.imwrite(f"{Q}/f_{n:04d}.jpg", i if i.shape[1] <= 640 else cv2.resize(i, (640, 360), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 94])
    print("lag sequence", len(os.listdir(Q)))
