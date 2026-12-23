"""S4: film = points + finished world, added in linear light (both passes carry the front in themselves, no mask needed).
python reel_scan_comp.py POINTS_DIR WORLD_DIR OUT_DIR [gain=1.0]   reads f_####.exr from both, writes f_####.exr with the layers of the world pass, points added to every Combined RGB. Grade the result."""
import OpenEXR, numpy as np, sys, os, glob
A, B, O = sys.argv[1:4]; kw = dict(q.split("=") for q in sys.argv[4:]); gain = float(kw.get("gain", 1)); os.makedirs(O, exist_ok=True)
def chans(f): e = OpenEXR.File(f, separate_channels=True); return e, [(i, n, c) for i, p in enumerate(e.parts) for n, c in p.channels.items()]
for fb in sorted(glob.glob(B + "/f_*.exr")):
    fa = A + "/" + os.path.basename(fb)
    if not os.path.exists(fa): continue
    _, ca = chans(fa); eb, cb = chans(fb); pa = {n[-1]: np.asarray(c.pixels, np.float32) for i, n, c in ca if "Combined" in n and n[-1] in "RGB" and n.count("Combined_") == 0}
    for i, n, c in cb:
        if "Combined" in n and "Combined_" not in n and n[-1] in "RGB": c.pixels[:] = (np.asarray(c.pixels, np.float32) + gain * pa[n[-1]]).astype(c.pixels.dtype)
    eb.write(O + "/" + os.path.basename(fb)); print("COMP", os.path.basename(fb), flush=True)
