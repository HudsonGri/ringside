"""Paint the GRIFFITH helmet: layers of masked paint -> texture maps. usage: HELMET_WORK=dir helmet_maps.py RES OUTDIR [osm_all.json]
maps: base (sRGB), mrf (R metallic, G roughness, B flake, A brushed metal), hcx (R height, G coat, B grit), use (R dust film, G finger grease, B stuck dirt)"""
import sys, os, json, numpy as np, cv2, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from helmet_paintkit import *
T0 = time.time(); RES = int(sys.argv[1]); OUT = sys.argv[2]; W_ = os.environ["HELMET_WORK"]; os.makedirs(OUT, exist_ok=True)
a = np.load(f"{W_}/atlas_{RES}.npz"); idx, part = a["idx"], a["part"]; S = Surf(a["P"], a["N"], a["cm"], part); P, N, ax = S.P, S.N, S.ax; n = len(P); y, z = P[:, 1], P[:, 2]; shell = part <= 1
# ---------------------------------------------------------------- paint chips (linear albedo / metal tint, metallic, roughness, flake)
PEARL = (np.array([.865, .865, .862]), 0.0, .36, .28); BLACK = (np.array([.0085, .0085, .0095]), 0.0, .30, 0.0); CHROME = (np.array([.90, .90, .915]), 1.0, .135, .05); SATIN = (np.array([.80, .805, .83]), 1.0, .27, .35)
GOLD = (np.array([.93, .62, .22]), 1.0, .20, .10); SILVERPEARL = (np.array([.72, .725, .74]), .55, .30, .55)
CANDY_HI, CANDY_LO = np.array([1.0, .150, .010]), np.array([.62, .018, .004])
C = np.tile(PEARL[0].astype(np.float32), (n, 1)); M, R, F, H = (np.full(n, v, np.float32) for v in (PEARL[1], PEARL[2], PEARL[3], 0.0))
ANI = np.zeros(n, np.float32)
def lay(al, col, m=None, r=None, f=None, h=0.0):
    al = np.asarray(al, np.float32); k = al > 1e-4
    if isinstance(col, tuple): col, m, r, f = col
    q = al[k]; cc = col[k] if getattr(col, "ndim", 1) == 2 else col; C[k] += (cc - C[k])*q[:, None]
    for A, v in ((M, m), (R, r), (F, f)): A[k] += ((v[k] if isinstance(v, np.ndarray) else v) - A[k])*q
    H[k] += h*q; ANI[k] -= ANI[k]*q                                   # whatever is laid on top also covers the brushing
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "helmet_design.py")).read())
# ---------------------------------------------------------------- write maps
def lin2srgb(x): x = np.clip(x, 0, 1); return np.where(x <= .0031308, 12.92*x, 1.055*np.power(x, 1/2.4) - .055)
def put(V):
    im = np.zeros((RES*RES, V.shape[1]), np.float32); im[idx] = V; return im.reshape(RES, RES, -1)
mask = np.zeros(RES*RES, bool); mask[idx] = True; mask = mask.reshape(RES, RES)
_, lab = cv2.distanceTransformWithLabels((~mask).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); dist = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
look = np.zeros(lab.max() + 1, np.int64); look[lab[mask]] = np.flatnonzero(mask); fill = (~mask) & (dist < 40*RES/4096); src = look[lab[fill]]
def pad(im): f = im.reshape(-1, im.shape[2]); im[fill] = f[src]; return im
base = pad(put(lin2srgb(C).astype(np.float32))); mrf = pad(put(np.stack([M, R, F, .02 + .98*ANI], 1))); hcx = pad(put(np.stack([np.clip(.5 + H, 0, 1), COAT, DIRT], 1))); use = pad(put(USE))
for nm, im in (("base", base), ("mrf", mrf), ("hcx", hcx), ("use", use)): cv2.imwrite(f"{OUT}/hp77_{nm}.png", (np.clip(im, 0, 1)[..., [2, 1, 0, 3][:im.shape[2]]]*255 + .5).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 4])
print("maps", RES, "texels", n, f"{time.time()-T0:.1f}s")
