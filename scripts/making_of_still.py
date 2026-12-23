"""How the shot was built, on one frozen moment: wireframe, clay, sunlight alone, the outside alone, finished; then the finished picture starts moving. making_of_still.py OUTDIR FRAME passes=DIR film=DIR(graded png) [w=1920]
passes=DIR holds wire.png clay.png sun.png plate.png"""
import sys, os, cv2, numpy as np
from concurrent.futures import ProcessPoolExecutor
from PIL import Image, ImageDraw, ImageFont
out, F0 = sys.argv[1], int(sys.argv[2]); D = dict(q.split("=", 1) for q in sys.argv[3:]); W = int(D.get("w", 1920)); H = 818*W//1920; HALF = 8
SEG = [(1, "wire", "Wireframe", "every part is geometry"), (54, "clay", "Clay", "one grey material, the real light"), (104, "sun", "Sunlight only", "daylight, screens and lamps come later"), (154, "plate", "Outside only", "Fuchsröhre, built from laser survey data"), (208, "final", "Finished", "")]; RUN = 250; N = RUN + 425 - F0
FT = lambda s, n: ImageFont.truetype(os.path.expanduser("~/ring/progress/fonts/") + n, s)
def rd(p):
    i = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if i is None: raise SystemExit("missing " + p)
    i = i.astype(np.float32)/(65535 if i.dtype == np.uint16 else 255); return i if i.shape[1] == W else cv2.resize(i, (W, H), interpolation=cv2.INTER_CUBIC)
_c, _t = {}, {}
def src(j):
    if j not in _c: k = SEG[j][1]; _c[j] = rd(f"{D['film']}/g_{F0:04d}.png") if k == "final" else rd(f"{D['passes']}/{k}.png")
    return _c[j]
def label(j):
    if j not in _t:
        S = W/1920; im = Image.new("L", (W, H), 0); d = ImageDraw.Draw(im); a, b = SEG[j][2:]; x, y = int(64*S), int(H - (96 if b else 72)*S); d.text((x, y), a, font=FT(int(38*S), "bc600.ttf"), fill=255)
        if b: d.text((x, y + int(44*S)), b, font=FT(int(21*S), "b400.ttf"), fill=205)
        _t[j] = np.asarray(im, np.float32)[..., None]/255
    return _t[j]
def frame(f):
    if f > RUN: im = rd(f"{D['film']}/g_{F0 + f - RUN:04d}.png"); lab = [(4, max(0, 1 - (f - RUN)/15))]; x = None
    else:
        j = max(i for i, s in enumerate(SEG) if s[0] <= f); a = b = x = None
        if j + 1 < len(SEG) and f >= SEG[j+1][0] - HALF: a, b, u = j, j + 1, (f - (SEG[j+1][0] - HALF) + .5)/(2*HALF)
        elif j and f < SEG[j][0] + HALF: a, b, u = j - 1, j, (f - (SEG[j][0] - HALF) + .5)/(2*HALF)
        if a is None: im = src(j); lab = [(j, 1.)]
        else: u = u*u*(3 - 2*u); x = u*(W + 40) - 20; m = np.clip(x - np.arange(W), 0, 1)[None, :, None]; im = src(b)*m + src(a)*(1 - m); ln = np.clip(1.6 - np.abs(np.arange(W) - x)*1920/W, 0, 1)[None, :, None]; im = im*(1 - ln) + np.array([.93, .95, .96])*ln; lab = [(a, 1., "r"), (b, 1., "l")]
    for q in lab:
        L = label(q[0])*.92*q[1]
        if len(q) > 2: L = L*(np.arange(W)[None, :, None] < x if q[2] == "l" else np.arange(W)[None, :, None] >= x)
        im = im*(1 - .55*cv2.GaussianBlur(L[..., 0], (0, 0), 5*W/1920)[..., None]); im = im*(1 - L) + L*.96
    cv2.imwrite(f"{out}/g_{f:04d}.png", (np.clip(im, 0, 1)*255 + .5).astype(np.uint8)); return f
if __name__ == "__main__":
    os.makedirs(out, exist_ok=True)
    with ProcessPoolExecutor(6) as ex: print("making of", len(list(ex.map(frame, range(1, N + 1), chunksize=12))), "frames, film starts to run at", RUN)
