"""Forest edge as a light mask for the cabin sun: x = distance along the track, y = height above road. White = light passes. -> out/gobo.png + out/gobo.json (run in the venv)"""
import numpy as np, cv2, json, os, math
R = os.path.expanduser("~/ring"); rng = np.random.default_rng(17); px = .06; S0, S1, V0, V1 = 3290.0, 4430.0, -4.0, 26.0; W, H = int((S1 - S0)/px), int((V1 - V0)/px); im = np.full((H, W), 255, np.uint8)
WIN = [(3366, 3452), (3556, 3634), (3728, 3796), (3886, 3956), (4078, 4184), (4222, 4352)]                 # sun windows, as cut in the real forest edge
s = np.arange(S0, S1, 1.0); op = np.zeros_like(s)
for a, b in WIN: op = np.maximum(op, 1/(1 + np.exp(-(s - a)/2.6)) * 1/(1 + np.exp((s - b)/2.6)))
nz = np.interp(s, np.arange(S0, S1 + 40, 17), rng.standard_normal(len(np.arange(S0, S1 + 40, 17)))); nz2 = np.interp(s, np.arange(S0, S1 + 20, 7), rng.standard_normal(len(np.arange(S0, S1 + 20, 7))))
openness = np.clip(op*(.93 + .20*nz + .10*nz2), .035, 1.0); openness[(op > .5) & (openness < .22)] = .12                   # clumps inside the windows: pulses of shade
def X(q): return (q - S0)/px
def Y(v): return H - 1 - (v - V0)/px
def limb(x, y, ang, ln, w, depth):
    n = max(2, int(ln/.5)); p = [(x, y)]
    for i in range(n): ang += rng.normal(0, .10); x += math.sin(ang)*ln/n; y += math.cos(ang)*ln/n; p.append((x, y))
    for i in range(n): cv2.line(im, (int(X(p[i][0])*16), int(Y(p[i][1])*16)), (int(X(p[i+1][0])*16), int(Y(p[i+1][1])*16)), 0, max(1, int(round(w*(1 - .55*i/n)/px))), cv2.LINE_AA, 4)
    if depth > 0:
        for _ in range(rng.integers(2, 5)): j = rng.integers(1, n + 1); limb(p[j][0], p[j][1], ang + rng.choice((-1, 1))*rng.uniform(.4, 1.1), ln*rng.uniform(.35, .65), w*.42, depth - 1)
q = S0
while q < S1:                                                   # trunks and bare crowns
    o = float(np.interp(q, s, openness)); q += rng.exponential(1.0)*(.55 + 7.2*o**1.4) + .25; w = rng.lognormal(math.log(.26), .35); limb(q, V0, rng.normal(0, .05), rng.uniform(10, 24), w, 2 if o > .3 else 3)
mask = im.astype(np.float32)/255
# undergrowth, twigs and leftover leaves: denser in the closed forest, a veil in the windows
def fb(c, seed):
    r = np.random.default_rng(seed); g = r.standard_normal((max(2, int(H*px/c) + 2), max(2, int(W*px/c) + 2))).astype(np.float32); return cv2.resize(g, (W, H), interpolation=cv2.INTER_CUBIC)
n = .40*fb(3.2, 1) + .34*fb(1.1, 2) + .26*fb(.42, 3) + .16*fb(.18, 4); n /= n.std(); o = cv2.resize(openness[None].astype(np.float32), (W, 1), interpolation=cv2.INTER_LINEAR); v = (V0 + (H - 1 - np.arange(H))*px)[:, None]
low = np.clip((2.3 - v)/1.6, 0, 1); thr = np.interp(o, [0, .035, .12, .3, .6, 1.0], [-1.9, -1.75, -.75, .55, 1.35, 2.1]) - 1.2*low*(1 - .6*o); mask *= np.clip((thr - n)/.22 + .5, 0, 1)
mask = cv2.GaussianBlur(mask, (0, 0), 1.0); cv2.imwrite(R + "/out/gobo.png", (mask*255 + .5).astype(np.uint8)); json.dump(dict(S0=S0, S1=S1, V0=V0, V1=V1, windows=WIN), open(R + "/out/gobo.json", "w"))
A = np.load(R + "/out/anim.npz"); v_at = np.interp(S0 + (np.arange(W) + .5)*px, A["ego_s"], A["ego_v"]); ci = np.cumsum(np.pad(mask, ((0, 0), (1, 0))).astype(np.float64), 1); hw = np.maximum((v_at*.0124*1.25/px).astype(int), 1); lo_, hi_ = np.clip(np.arange(W) - hw, 0, W), np.clip(np.arange(W) + hw + 1, 0, W); mb = (ci[:, hi_] - ci[:, lo_])/(hi_ - lo_)      # one shutter of travel
cv2.imwrite(R + "/out/gobo_mb.png", (np.clip(mb, 0, 1)*255 + .5).astype(np.uint8))
row = mask[int(Y(6.5)):int(Y(2.0))].mean(0); print("GOBO", mask.shape, "mean light by 40 m:", [(int(a), round(float(row[int((a - S0)/px):int((a + 40 - S0)/px)].mean()), 2)) for a in range(3300, 4400, 40)])
