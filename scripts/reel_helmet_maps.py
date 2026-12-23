"""Paint stages of the GRIFFITH helmet for the reel (shot S5). Runs the finished drawing (helmet_design.py) once, but keeps two unfinished states of the same helmet:
  s2  base colours only: pearl, black, bare carbon panels          s3  the same with the candy orange laid in         (the finished state are the film's own maps)
  carbon  the bare shell: 2x2 twill over everything, exactly where the finished paint later leaves it showing (R warp/weft, G bulge of the tow, B single fibres)
usage: HELMET_WORK=dir reel_helmet_maps.py RES OUTDIR"""
import sys, os, json, numpy as np, cv2, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); from helmet_paintkit import *
T0 = time.time(); RES = int(sys.argv[1]); OUT = sys.argv[2]; W_ = os.environ["HELMET_WORK"]; os.makedirs(OUT, exist_ok=True)
a = np.load(f"{W_}/atlas_{RES}.npz"); idx, part = a["idx"], a["part"]; S = Surf(a["P"], a["N"], a["cm"], part); P, N, ax = S.P, S.N, S.ax; n = len(P); y, z = P[:, 1], P[:, 2]; shell = part <= 1; del a
PEARL = (np.array([.865, .865, .862]), 0.0, .36, .28); BLACK = (np.array([.0085, .0085, .0095]), 0.0, .30, 0.0); CHROME = (np.array([.90, .90, .915]), 1.0, .135, .05); SATIN = (np.array([.80, .805, .83]), 1.0, .27, .35)
GOLD = (np.array([.93, .62, .22]), 1.0, .20, .10); SILVERPEARL = (np.array([.72, .725, .74]), .55, .30, .55); CANDY_HI, CANDY_LO = np.array([1.0, .150, .010]), np.array([.62, .018, .004])
class St:
    def __init__(s): s.C = np.tile(PEARL[0].astype(np.float32), (n, 1)); s.M, s.R, s.F = (np.full(n, v, np.float32) for v in PEARL[1:]); s.K = np.zeros(n, np.float32)
ST = dict(s2=St(), s3=St()); C, M, R, F, H, ANI = None, None, None, None, np.zeros(n, np.float32), np.zeros(n, np.float32); MODE = "auto"
def lay(al, col, m=None, r=None, f=None, h=0.0):
    raw = col; al = np.asarray(al, np.float32)
    if isinstance(col, tuple): col, m, r, f = col
    mm, ff = (float(np.mean(v)) for v in (m, f)); kind = "base" if mm < .2 else "candy" if ff >= .5 else "metal"
    if MODE == "metal" and raw is not BLACK: kind = "metal"
    if MODE == "candy" and kind == "base" and raw is not BLACK: kind = "candy"
    if kind == "metal": return
    k = al > 1e-4; q = al[k]; cc = col[k] if getattr(col, "ndim", 1) == 2 else col; is_c = 1.0 if raw is globals().get("CARBON") else 0.0
    for nm in (("s2", "s3") if kind == "base" else ("s3",)):
        s = ST[nm]; s.C[k] += (cc - s.C[k])*q[:, None]; s.K[k] += (is_c - s.K[k])*q
        for A, v in ((s.M, m), (s.R, r), (s.F, f)): A[k] += ((v[k] if isinstance(v, np.ndarray) else v) - A[k])*q
src = open(HERE + "/helmet_design.py").read(); cut = lambda s, a_, b_: s[:s.index(a_)] + s[s.index(b_):]
src = cut(src, "# ---------------------------------------------------------------- names and number", "# ---------------------------------------------------------------- visor strip")       # lettering and decals belong to the finished state only
src = cut(src, "lay(S.cov(flat_(MK[\"prized\"]", "# ---------------------------------------------------------------- visor: M = 1"); src = cut(src, "vg = part == 3; me_", "# ---------------------------------------------------------------- exposed carbon"); src = src[:src.index("k_ = carbon > .01")]
src = src.replace("# the Nordschleife, ghosted", "MODE = 'metal'\n# the Nordschleife").replace("# ---------------------------------------------------------------- crown stripe", "MODE = 'auto'\n#").replace("# ---------------------------------------------------------------- blade in silver leaf", "MODE = 'metal'\n#").replace("# ---------------------------------------------------------------- free pinstripes", "MODE = 'auto'\n#").replace("# ---------------------------------------------------------------- candy swoosh", "MODE = 'candy'\n#").replace("# ---------------------------------------------------------------- visor strip", "MODE = 'auto'\n#")
exec(src); print("drawing", f"{time.time()-T0:.0f}s", flush=True)
for s in ST.values(): k_ = s.K > .01; q = s.K[k_]; s.C[k_] = s.C[k_]*(1 - q[:, None]) + cc_[k_]*q[:, None]; s.R[k_] = s.R[k_]*(1 - q) + (np.where(warp, .28, .42) + .10*(fib - .5))[k_]*q
# ---- the bare shell. Sides as in the drawing; the crown is its own patch of cloth, cut and laid over the sides, as on the real shell
top_ = (N[:, 2] > .74 + .05*np.sin(y*.55)) & (part == 0) & (z > 26); U2, V2 = P[:, 0]/tw + .06*(noise(P, .35, 25) - .5)*6, y/tw + .06*(noise(P, .35, 26) - .5)*6; Ua, Va = np.where(top_, U2, U_), np.where(top_, V2, V_); iu, iv = np.floor(Ua), np.floor(Va); fu, fv = Ua - iu, Va - iv; wp_ = np.mod(iu + iv, 4) < 2
bl = np.where(wp_, np.sin(np.pi*fu), np.sin(np.pi*fv)); fb = noise(np.c_[np.where(wp_, Ua*9, Ua*.6), np.where(wp_, Va*.6, Va*9), ax*0], 1.0, 23, 2); tow = noise(np.c_[np.where(wp_, iu, iu*0 + 7), np.where(wp_, iv*0 + 3, iv), ax*0], 1.0, 29, 1)
edge = np.abs(N[:, 2] - .74 - .05*np.sin(y*.55))*(part == 0) + 9*((part != 0) | (z <= 26)); ply = np.exp(-(edge/.012)**2).astype(np.float32); cb = np.stack([wp_.astype(np.float32), bl*(1 - .8*ply), np.clip(.5 + .9*(fb - .5) + .35*(tow - .5), 0, 1)], 1).astype(np.float32)
def lin2srgb(x): x = np.clip(x, 0, 1); return np.where(x <= .0031308, 12.92*x, 1.055*np.power(x, 1/2.4) - .055)
mask = np.zeros(RES*RES, bool); mask[idx] = True; mask = mask.reshape(RES, RES); _, lab = cv2.distanceTransformWithLabels((~mask).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); dist = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
look = np.zeros(lab.max() + 1, np.int64); look[lab[mask]] = np.flatnonzero(mask); fill = (~mask) & (dist < 40*RES/4096); srcp = look[lab[fill]]
def out(nm, V):
    im = np.zeros((RES*RES, V.shape[1]), np.float32); im[idx] = V; im = im.reshape(RES, RES, -1); f = im.reshape(-1, im.shape[2]); im[fill] = f[srcp]; cv2.imwrite(f"{OUT}/{nm}.png", (np.clip(im, 0, 1)[..., ::-1]*255 + .5).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 4])
for nm, s in ST.items(): out(f"reel_{nm}_base", lin2srgb(s.C).astype(np.float32)); out(f"reel_{nm}_mrf", np.stack([s.M, s.R, s.F], 1))
out("reel_carbon", cb); print("maps", RES, n, f"{time.time()-T0:.0f}s")
