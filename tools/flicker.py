"""flicker.py VIDEO|DIR OUT.jpg [top=12] : finds things that exist for one frame only (pops, simulation snaps, denoiser flashes).
For every 32 px tile: how far frame t lies from what its neighbours t-1 and t+1 agree on, after local motion search; judged against the tile's own usual level."""
import cv2, sys, os, glob, numpy as np
src, out = sys.argv[1:3]; top = int(sys.argv[3]) if len(sys.argv) > 3 else 12; F = []
if os.path.isdir(src): F = [cv2.imread(f) for f in sorted(glob.glob(src + "/*.png"))]
else:
    c = cv2.VideoCapture(src)
    while True:
        ok, f = c.read()
        if not ok: break
        F.append(f)
W = 960; H = int(round(W*F[0].shape[0]/F[0].shape[1])); G = [cv2.GaussianBlur(cv2.cvtColor(cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY), (0, 0), 1.2).astype(np.float32) for f in F]; T = 32; nx, ny = W//T, H//T; R = np.zeros((len(F), ny, nx), np.float32)
def best(a, b):                                                  # per tile: smallest difference within +-6 px
    d = None
    for dy in range(-6, 7, 2):
        for dx in range(-6, 7, 2):
            q = cv2.blur(np.abs(a - np.roll(b, (dy, dx), (0, 1))), (T, T)); d = q if d is None else np.minimum(d, q)
    return d[T//2::T, T//2::T][:ny, :nx]
for t in range(1, len(F) - 1): R[t] = np.minimum(best(G[t], G[t-1]), best(G[t], G[t+1])) - .6*best(G[t-1], G[t+1])
glass = np.zeros((ny, nx), bool); glass[int(.10*ny):int(.40*ny), int(.41*nx):int(.97*nx)] = True          # outside rushes past: judged apart
o = []; used = []
for name, m in (("cabin", ~glass), ("glass", glass)):
    q = R*m[None]; med = np.median(R, 0); s = (q - med)/(np.median(np.abs(R - med), 0) + .6); s *= m[None]*(R > 1.6); idx = np.argsort(-s.ravel())
    n = 0
    for i in idx:
        t, y, x = np.unravel_index(i, s.shape)
        if s[t, y, x] < 4 or n >= (top if name == "cabin" else top//3): break
        if any(abs(t - a) <= 1 and abs(y - b) <= 2 and abs(x - c_) <= 2 for a, b, c_ in used): continue
        used.append((t, y, x)); n += 1; print(f"{name} frame {t+1:3d} at hero px ({int((x+.5)*T*1920/W)}, {int((y+.5)*T*1920/W)}) score {s[t, y, x]:.1f} level {R[t, y, x]:.1f}")
        k = F[0].shape[1]/W; x0 = int(np.clip((x + .5)*T*k - 90, 0, F[0].shape[1] - 181)); y0 = int(np.clip((y + .5)*T*k - 60, 0, F[0].shape[0] - 121)); r = np.hstack([cv2.resize(F[t + j][y0:y0+120, x0:x0+180], (300, 200), interpolation=cv2.INTER_CUBIC) for j in (-1, 0, 1)]); cv2.putText(r, f"{t}  {t+1}  {t+2}", (6, 20), 0, .6, (0, 255, 255), 2); o.append(r)
print("frames", len(F), "whole-frame jumps:", [(int(i) + 2, round(float(v), 1)) for i, v in sorted(((i, v) for i, v in enumerate(np.diff([g.mean() for g in G]))), key=lambda q: -abs(q[1]))[:6]])
if o:
    while len(o) % 2: o.append(np.zeros_like(o[0]))
    cv2.imwrite(out, np.vstack([np.hstack(o[i:i+2]) for i in range(0, len(o), 2)]), [1, 90])
