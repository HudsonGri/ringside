"""relight_test.py OUT.jpg FRAMEDIR f1,f2,..  : try light balances and power windows on finished EXRs (light groups are stored noisy, so only their blurred ratio is used)"""
import sys, os, re, cv2, json, numpy as np; sys.path.insert(0, os.path.expanduser("~/ring/scripts")); import grade as G, OpenEXR
out, d, fr = sys.argv[1:4]; fr = [int(q) for q in fr.split(",")]
def groups(f):
    ch = {}
    with OpenEXR.File(f, separate_channels=False) as e:
        for part in e.parts:
            for k, c in part.channels.items(): ch[k] = np.asarray(c.pixels, np.float32)
    g = {k.split("Combined_")[1]: v[..., :3] for k, v in ch.items() if "Combined_" in k}; c = next(v[..., :3] for k, v in ch.items() if k.endswith("Combined")); return c.copy(), g
def window(H, W, x, y, rx, ry, soft, rot=0):
    yy, xx = np.mgrid[:H, :W].astype(np.float32); S = W/1920; a = np.radians(rot); u = ((xx - x*S)*np.cos(a) + (yy - y*S)*np.sin(a))/(rx*S); v = (-(xx - x*S)*np.sin(a) + (yy - y*S)*np.cos(a))/(ry*S); r = np.hypot(u, v); q = np.clip((1 + soft - r)/(2*soft), 0, 1); return q*q*(3 - 2*q)
def relit(c, g, w):
    s0 = sum(g.values()); s1 = sum(v*w.get(k, 1.0) for k, v in g.items()); b = lambda q: cv2.GaussianBlur(q, (0, 0), 2.2); r = (b(s1 @ G.Y) + 1e-5)/(b(s0 @ G.Y) + 1e-5); return c*r[..., None]
V = json.load(open(sys.argv[4])) if len(sys.argv) > 4 else {}
rows = []
for f in fr:
    c, g = groups(f"{d}/f_{f:04d}.exr"); H, W = c.shape[:2]; o = []
    for n, q in V.items():
        x = relit(c, g, q.get("w", {}))
        for win in q.get("win", []): x = x*(1 + (win[0] - 1)*window(H, W, *win[1:]))[..., None]
        p = dict(G.P); p.update(q.get("p", {})); v = (G.grade(x, None, None, f, p, 0.0, None)[..., ::-1]*255).astype(np.uint8); l = cv2.cvtColor(v, cv2.COLOR_BGR2GRAY); print(f, n, "sleeve", int(np.median(l[660:790, 700:900])), "helmet", int(np.median(l[90:420, 230:620])), "dash face", int(np.median(l[410:470, 1380:1580])), "console", int(np.median(l[560:760, 1080:1260])), "ext", int(np.median(l[110:240, 1000:1800])), "full", int(np.median(l)))
        v = cv2.resize(v, (960, 409), interpolation=cv2.INTER_AREA); cv2.putText(v, f"{f} {n}", (10, 26), 0, .8, (0, 255, 255), 2); o.append(v)
    rows.append(np.hstack(o))
cv2.imwrite(out, np.vstack(rows), [1, 91])
