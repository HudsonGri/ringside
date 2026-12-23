"""Making-of film on the timeline of the shot: wireframe, clay, sunlight alone, the outside alone, finished picture; each wipes into the next. Runs on graded frames.
making_of.py OUTDIR final=DIR wire=DIR clay=DIR sun=DIR plate=DIR [w=1920]      cv2 + PIL, venv"""
import sys, os, cv2, numpy as np
from concurrent.futures import ProcessPoolExecutor
from PIL import Image, ImageDraw, ImageFont
out = sys.argv[1]; D = dict(q.split("=", 1) for q in sys.argv[2:]); W = int(D.pop("w", 1920)); H = round(W*818/1920)//2*2; HALF = 7
SEG = [(1, "wire", "Wireframe", "every part is geometry"), (76, "clay", "Clay", "one grey material, real light and motion"), (151, "sun", "Sunlight only", "daylight, screens and lamps added later"), (226, "plate", "Outside only", "Fuchsröhre, built from laser survey data"), (319, "final", "Final", "")]
FT = lambda s, n: ImageFont.truetype(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "progress", "fonts", n), s) if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "progress", "fonts", n)) else ImageFont.truetype(os.path.expanduser("~/ring/assets/fonts/SairaCondensed-SemiBold.ttf"), s)
def load(k, f):
    p = f"{D[k]}/g_{f:04d}.png"; i = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if i is None: raise SystemExit("missing " + p)
    i = i.astype(np.float32)/(65535 if i.dtype == np.uint16 else 255); return i if i.shape[1] == W else cv2.resize(i, (W, H), interpolation=cv2.INTER_CUBIC)
_t = {}
def label(j):
    if j not in _t:
        S = W/1920; im = Image.new("L", (W, H), 0); d = ImageDraw.Draw(im); a, b = SEG[j][2:]; x, y = int(64*S), int(H - (96 if b else 72)*S); d.text((x, y), a, font=FT(int(38*S), "bc600.ttf"), fill=255)
        if b: d.text((x, y + int(44*S)), b, font=FT(int(21*S), "b400.ttf"), fill=205)
        _t[j] = np.asarray(im, np.float32)[..., None]/255
    return _t[j]
def frame(f):
    j = max(i for i, s in enumerate(SEG) if s[0] <= f); nxt = SEG[j + 1][0] if j + 1 < len(SEG) else None; a, b, x = None, None, None
    if nxt and f >= nxt - HALF: a, b, u = j, j + 1, (f - (nxt - HALF) + .5)/(2*HALF)
    elif j and f < SEG[j][0] + HALF: a, b, u = j - 1, j, (f - (SEG[j][0] - HALF) + .5)/(2*HALF)
    if a is None: im = load(SEG[j][1], f); lab = [(j, 1.0)]
    else:
        u = u*u*(3 - 2*u); x = u*(W + 40) - 20; A, B = load(SEG[a][1], f), load(SEG[b][1], f); m = np.clip(x - np.arange(W), 0, 1)[None, :, None]; im = B*m + A*(1 - m); ln = np.clip(1.6 - np.abs(np.arange(W) - x)*1920/W, 0, 1)[None, :, None]; im = im*(1 - ln) + np.array([.93, .95, .96])*ln; lab = [(a, 1.0, "r"), (b, 1.0, "l")]
    for q in lab:
        L = label(q[0])*(.92 if q[0] < len(SEG) - 1 or f < SEG[-1][0] + 60 else .92*max(0, 1 - (f - SEG[-1][0] - 60)/15))
        if len(q) > 2: L = L*(np.arange(W)[None, :, None] < x if q[2] == "l" else np.arange(W)[None, :, None] >= x)
        im = im*(1 - .55*cv2.GaussianBlur(L[..., 0], (0, 0), 5*W/1920)[..., None]); im = im*(1 - L) + L*.96
    cv2.imwrite(f"{out}/g_{f:04d}.png", (np.clip(im, 0, 1)*255 + .5).astype(np.uint8)); return f
if __name__ == "__main__":
    os.makedirs(out, exist_ok=True); r = range(1, 426)
    with ProcessPoolExecutor(7) as ex: print("making of", len(list(ex.map(frame, r, chunksize=8))), "frames")
