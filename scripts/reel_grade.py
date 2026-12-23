"""Grade reel tests like the film, without the cabin windows. python reel_grade.py IN_DIR OUT_DIR [ev=2.3] [vig=.12] [w=0]   -> OUT_DIR/g_####.jpg (or NAME.jpg)"""
import sys, os, glob, re, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import grade as G
from concurrent.futures import ProcessPoolExecutor
def one(a):
    f, o, p, n = a; c, s, l, k = G.read(f); v = G.grade(c, s, l, n, p, 0.0, k); cv2.imwrite(o, (v[..., ::-1] * 255 + .5).astype(np.uint8), [1, 95]); return o
if __name__ == "__main__":
    A, O = sys.argv[1:3]; k = dict(q.split("=", 1) for q in sys.argv[3:]); os.makedirs(O, exist_ok=True); p = dict(G.P, windows=(), vig=float(k.get("vig", .12)), ev=float(k.get("ev", 2.3))); J = []
    for f in sorted(glob.glob(A + "/*.exr") if os.path.isdir(A) else glob.glob(A)): b = os.path.basename(f)[:-4]; m = re.fullmatch(r"f_(\d+)", b); J.append((f, f"{O}/{'g_' + m.group(1) if m else b}.jpg", dict(p, ev=float(k.get("ev_" + b.split("_")[-1], p["ev"]))), int(m.group(1)) if m else 1))
    with ProcessPoolExecutor(8) as e: print("GRADED", len(list(e.map(one, J))))
