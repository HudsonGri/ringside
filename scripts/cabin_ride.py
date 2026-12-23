"""Keyframes for the cabin exposure: cabin_ride.py EXRDIR EVFILE_IN EVFILE_OUT [share=.5] [limit=.45]   measures driver and console (no windows), smooths over about half a second and takes 'share' of the swing out"""
import sys, os, re, glob, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import grade
from concurrent.futures import ProcessPoolExecutor
def one(f): c = grade.read(f)[0]; H, W = c.shape[:2]; S = W/1920; q = (c[int(480*S):int(800*S):4, int(660*S):int(1330*S):4] @ grade.Y).ravel(); return float(np.log2(np.percentile(q, 60) + 3e-4))
if __name__ == "__main__":
    k = dict(q.split("=", 1) for q in sys.argv[4:]); fs = sorted(glob.glob(sys.argv[1] + "/*.exr")); n = [int(re.search(r"(\d+)\.exr$", f).group(1)) for f in fs]; J = json.load(open(sys.argv[2]))
    with ProcessPoolExecutor(int(k.get("workers", 4))) as ex: m = np.array(list(ex.map(one, fs, chunksize=4)))
    s = 9.0; x = np.arange(-30, 31); g = np.exp(-x*x/(2*s*s)); g /= g.sum(); sm = np.convolve(np.pad(m, 30, mode="edge"), g, "valid"); ref = np.median(sm); v = np.clip(-(sm - ref)*float(k.get("share", .5)), -float(k.get("limit", .45)), float(k.get("limit", .45))); J["cabin"] = {str(a): round(float(b), 4) for a, b in zip(n, v)}; json.dump(J, open(sys.argv[3], "w")); print("frames", len(n), "cabin level in stops", (m - ref).min().round(2), (m - ref).max().round(2), "| ride", v.min().round(2), v.max().round(2)); print(" ".join(f"{a}:{b:+.2f}" for a, b in zip(n, v) if a % 20 == 1))
