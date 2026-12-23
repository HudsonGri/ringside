"""Reel pictures -> graded. reel_finish.py EXRDIR OUTDIR shot=S23 [w=] [workers=8] [ext=jpg|png]   film look inside the car, an open look outside, blended by reel.look()"""
import sys, os, glob, re, json, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "../cloud"), "/app"]; import grade as G, reel
from concurrent.futures import ProcessPoolExecutor
EV = None
def ev_film():
    global EV
    if EV is None: p = next((q for q in (os.path.join(HERE, "../data/exposure_4k.json"), "/app/exposure_4k.json", os.path.expanduser("~/ring/tmp/exposure_R5.json")) if os.path.exists(q)), None); EV = json.load(open(p)) if p else {}
    return EV
ROW7 = {55: 1512, 56: 1513, 57: 1509, 58: 1508, 59: 1517, 60: 1530, 61: 1530, 64: 1538, 66: 1551, 68: 1563, 70: 1576, 71: 1580, 72: 1590}
def ease_line(c, n):
    """S7, pictures 55 to 72: 2.7 m in front of the lens Blender changes the resolution of the road's textures, below that line the wet road is a tenth brighter. The step is measured in the picture and spread over 500 rows; only on the open road left of the car"""
    h, w = c.shape[:2]; k = h/1636; r0 = float(np.interp(n, list(ROW7), list(ROW7.values())))*k; s = lambda x: 1/(1 + np.exp(-np.clip(x, -40, 40))); top = int(r0 - 190*k); Y = np.log(np.maximum(c[top:, :int(960*k)] @ G.Y, 1e-4)); q = np.arange(top, h, dtype=np.float32); X, R, A, B = [], [], [], []
    for x in np.arange(30, 930, 100):                               # where exactly, how strong and how sharp: a least-squares fit per strip of 100 columns
        L = np.median(Y[:, int(x*k):int((x + 100)*k)], 1); best = None
        for d in range(-36, 13, 2):
            for v in (3.0, 6.0, 10.0):
                M = np.stack([np.ones_like(q), (q - r0)/100, ((q - r0)/100)**2, s((q - r0 - d*k)/(v*k))], 1); u, res = np.linalg.lstsq(M, L, rcond=None)[:2]; e = float(res[0]) if len(res) else 9e9
                if best is None or e < best[0]: best = (e, r0 + d*k, float(u[3]), v*k)
        X.append((x + 50)*k); R.append(best[1]); A.append(np.clip(best[2], 0, .25)); B.append(best[3])
    X, R, A = map(np.array, (X, R, A)); g = A > .02
    if g.sum() < 3: return c, 0.0
    P = np.polyfit(X[g], R[g], 1, w=A[g]); e = np.abs(np.polyval(P, X) - R); g &= e < 10*k
    if g.sum() >= 3: P = np.polyfit(X[g], R[g], 1, w=A[g])
    a = float(np.median(A[g])); v = float(np.median(np.array(B)[g])); xx = np.arange(w, dtype=np.float32); rr = np.arange(h, dtype=np.float32)[:, None] - np.polyval(P, np.minimum(xx, 1000*k))[None].astype(np.float32); m = np.clip((1040*k - xx)/(240*k), 0, 1); m = m*m*(3 - 2*m); ax = np.interp(xx, X[g], A[g]).astype(np.float32); ax = cv2.GaussianBlur(ax[None], (0, 0), 90*k)[0]
    return c*np.exp(ax[None]*m[None]*(s(rr/(80*k)) - s(rr/v)))[..., None].astype(np.float32), a
def graphite(c, k):
    """the glove from close up: its grey-blue knit is darker and calmer, violet patches of its colour map go (k = share); red, white, skin, metal and the saturated navy of the suit stay"""
    s = lambda x, a, b: np.clip((x - a)/(b - a), 0, 1)**2*(3 - 2*np.clip((x - a)/(b - a), 0, 1)); r, g, b = (np.maximum(c[..., i], 1e-5) for i in range(3)); q = b/r; w = s(q, 1.06, 1.24)*(1 - s(q, 2.3, 3.2)); v = s(r/g, .88, 1.02)*s(b/g, 1.08, 1.25); w = np.maximum(w, v)*(1 - s(r/g, 1.08, 1.22)); Y = (c @ G.Y); t = np.stack([Y*.86, Y*1.0, Y*1.24], -1)*.60; w = cv2.GaussianBlur((w*k).astype(np.float32), (0, 0), 1.2*c.shape[1]/3840)[..., None]
    return c*(1 - w) + t.astype(np.float32)*w
def picture(f, shot, n, w=0):
    L = reel.look(shot, n); c = G.read(f)[0] if isinstance(f, str) else sum(np.nan_to_num(np.maximum(G.read(p)[0], 0), posinf=80)*g for p, g in f)          # f: one file, or [(file, share), ...] for a cross-fade in linear light
    if shot == "S7" and 55 <= n <= 72: c = ease_line(np.nan_to_num(np.maximum(c, 0), posinf=80), n)[0]
    if L.get("glove"): c = graphite(np.nan_to_num(np.maximum(c, 0), posinf=80), L["glove"])
    if w and w != c.shape[1]: c = cv2.resize(c, (w, round(c.shape[0]*w/c.shape[1])), interpolation=cv2.INTER_AREA)
    e = ev_film(); ff = str(int(min(425, max(1, round(L["filmframe"]))))); m = L["film"]; p = dict(G.P); p["vig"] = p["vig"]*m + .10*(1 - m); p["ca"] = p["ca"]*m + .35*(1 - m); p["corner"] = p["corner"]*m + .25*(1 - m); p["windows"] = tuple((1 - (1 - q[0])*m,) + tuple(q[1:]) for q in p["windows"]) if m > 0 else (); p["cabev"] = e.get("cabin", {}).get(ff, 0.0)*m; p["seed"] = 77; p.update(L.get("grade", {}))
    return G.grade(c, None, None, n, p, e.get("offset", {}).get(ff, 0.0)*m + L["ev"], None)
def job(a):
    f, o, shot, w = a; n = int(re.search(r"(\d+)\.exr$", f).group(1)); v = picture(f, shot, n, w)[..., ::-1]; png = o.endswith("png")
    cv2.imwrite(o, (v*65535 + .5).astype(np.uint16) if png else (v*255 + .5).astype(np.uint8), [] if png else [cv2.IMWRITE_JPEG_QUALITY, 93]); return n
if __name__ == "__main__":
    ind, outd = sys.argv[1:3]; k = dict(q.split("=", 1) for q in sys.argv[3:]); os.makedirs(outd, exist_ok=True); fs = sorted(glob.glob(ind + "/f_*.exr")); J = [(f, f"{outd}/g_{int(re.search(r'(\d+).exr$', f).group(1)):04d}.{k.get('ext', 'jpg')}", k["shot"], int(k.get("w", 0))) for f in fs]
    with ProcessPoolExecutor(int(k.get("workers", 8))) as ex: print("graded", len(list(ex.map(job, J))))
