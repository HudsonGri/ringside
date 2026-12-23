"""Quick lit preview from the maps with a cockpit-like environment. helmet_quick.py MAPDIR OUT.jpg [size] [views,comma]"""
import sys, os, numpy as np, cv2; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from helmet_view import *
D, out = sys.argv[1:3]; W = int(sys.argv[3]) if len(sys.argv) > 3 else 900; vs = (sys.argv[4] if len(sys.argv) > 4 else "hero,right,back,top,q34,rq").split(",")
B, Q, X = (cv2.imread(f"{D}/hp77_{k}.png")[..., ::-1].astype(np.float32)/255 for k in ("base", "mrf", "hcx")); RES = B.shape[0]
s2l = lambda v: np.where(v <= .04045, v/12.92, ((v + .055)/1.055)**2.4)
def env(R, r):                                                   # helmet frame: -y forward, -x = car right. windscreen ahead, side windows, dark roof and floor
    az = np.degrees(np.arctan2(-R[:, 0], -R[:, 1])); el = np.degrees(np.arcsin(np.clip(R[:, 2], -1, 1))); w = 4 + r*70
    box = lambda v, a, b: 1/(1 + np.exp(-(v - a)/w*3)) * 1/(1 + np.exp((v - b)/w*3))
    ws = box(az, -48, 62)*box(el, -4, 20); rw = box(az, 72, 118)*box(el, -8, 10); lw = box(az, -125, -62)*box(el, -10, 12); return .020 + 1.25*ws*(.75 + .25*np.sin(R[:, 0]*9)) + .95*rw*(.6 + .4*(el < 2)) + .9*lw + .05*box(el, -90, -10)
def shade(v, studio=False):
    g = gbuf(v, W); uv = g["uv"]; i = np.clip(((1 - uv[:, 1])*RES).astype(int), 0, RES-1); j = np.clip((uv[:, 0]*RES).astype(int), 0, RES-1); mt = g["mat"]; pt = np.isin(mt, ["paintMat", "visorStickerMat"])
    c = np.where(pt[:, None], s2l(B[i, j]), .02); m = np.where(pt, Q[i, j, 0], 0); r = np.where(pt, Q[i, j, 1], .35); gl = mt == "visorGlassMat"; c[gl] = (.55, .20, .05); m[gl] = 1; r[gl] = .05
    V, N = g["f"], g["N"]; nv = np.clip(N @ V, 0, 1); R = 2*nv[:, None]*N - V; fr = .04 + .96*(1 - nv)**5
    if studio: L = lambda R_, r_: .25 + .9*np.exp(-np.maximum(0, 1 - R_ @ np.array([-.5, -.35, .79]))/(.02 + r_*.35)) + .35*np.clip(R_[:, 2], 0, 1)
    else: L = env
    dif = L(N, 1.0); col = c*(1 - m)[:, None]*dif[:, None]*.9 + c*m[:, None]*L(R, r)[:, None]; col = col*(1 - fr[:, None]) + (fr*L(R, .03))[:, None]
    im = np.full((W, W, 3), .012, np.float32); im[g["m"]] = col*(1.0 if studio else 1.9); x = im*.9; return np.clip((x*(2.51*x + .03))/(x*(2.43*x + .59) + .14), 0, 1)**(1/2.2)
ims = [shade(v, studio=(v != "hero")) for v in vs]; k = 3; rows = [np.hstack(ims[a:a+k] + [np.zeros_like(ims[0])]*(k - len(ims[a:a+k]))) for a in range(0, len(ims), k)]; cv2.imwrite(out, (np.vstack(rows)[..., ::-1]*255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 90])
