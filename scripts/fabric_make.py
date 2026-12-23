"""CC0 cloth scans (Poly Haven) + a synthetic crease map -> out/fabric/*.png. Run in the venv.
twill = denim_fabric_05 (matte twill, 271 mm), stretch = bi_stretch (265 mm), knit = cotton_jersey (264 mm). Only their structure is used: shade is high-passed to mean 1, colour comes from the suit."""
import os, json, urllib.request, numpy as np, cv2
R = os.path.expanduser("~/ring"); S = R + "/assets/fabric"; O = R + "/out/fabric"; os.makedirs(S, exist_ok=True); os.makedirs(O, exist_ok=True); UA = {"User-Agent": "Mozilla/5.0 (asset fetch)"}
def wblur(I, s): k = int(4*s); return cv2.GaussianBlur(np.pad(I, k, mode="wrap"), (0, 0), s)[k:-k, k:-k]
def get(u, f):
    if not os.path.exists(f): open(f, "wb").write(urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=90).read())
    return f
MM = {}
for tag, a, mm in (("twill", "denim_fabric_05", 271), ("stretch", "bi_stretch", 265), ("knit", "cotton_jersey", 264)):
    j = json.load(open(get(f"https://api.polyhaven.com/files/{a}", f"{S}/{a}.json"))); pick = {}
    for want, keys in (("diff", ("Diffuse", "diffuse", "diff")), ("nor", ("nor_gl",)), ("disp", ("Displacement", "disp"))):
        k = next((q for q in keys if q in j), None); d = j[k]["4k"]; e = d.get("png") or d.get("jpg"); pick[want] = get(e["url"], f"{S}/{a}_{want}." + e["url"].rsplit(".", 1)[1])
    d = cv2.imread(pick["diff"]).astype(np.float32)/255; L = (d**2.2) @ np.array([.0722, .7152, .2126], np.float32); hp = L/wblur(L, 90); hp = np.clip(hp/hp.mean(), .35, 1.9)
    cv2.imwrite(f"{O}/{tag}_shade.png", (hp/2*255).astype(np.uint8)); n = cv2.imread(pick["nor"], cv2.IMREAD_UNCHANGED); n = (n/257).astype(np.uint8) if n.dtype == np.uint16 else n; cv2.imwrite(f"{O}/{tag}_nor.png", n[..., :3]); MM[tag] = mm; print(tag, d.shape, "shade std %.3f" % hp.std())
# creases: many tapered, slightly curved ridges with a sharp crest, like washed multi-layer Nomex; tile 520 mm, 3072 px
N, T = 3072, .52; px = T/N; rng = np.random.default_rng(23); H = np.zeros((N, N), np.float32); yy = np.arange(N)
def crease(cx, cy, ang, ln, w, amp):
    n = max(6, int(ln/px/7)); t = np.linspace(-.5, .5, n); bend = rng.normal(0, .35); a = ang + bend*t + np.cumsum(rng.normal(0, .035, n)); dx = np.cumsum(np.cos(a))*ln/n; dy = np.cumsum(np.sin(a))*ln/n; dx -= dx.mean(); dy -= dy.mean(); X, Y = (cx + dx)/px, (cy + dy)/px; m = int(3.2*w/px) + 2
    x0, x1, y0, y1 = int(X.min()) - m, int(X.max()) + m, int(Y.min()) - m, int(Y.max()) + m; gx, gy = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1)); d2 = np.full(gx.shape, 1e9, np.float32); tt = np.zeros(gx.shape, np.float32)
    for i in range(n - 1):
        ax, ay, bx, by = X[i], Y[i], X[i+1], Y[i+1]; vx, vy = bx - ax, by - ay; u = np.clip(((gx - ax)*vx + (gy - ay)*vy)/(vx*vx + vy*vy + 1e-9), 0, 1); q = (gx - ax - u*vx)**2 + (gy - ay - u*vy)**2; k = q < d2; d2[k] = q[k]; tt[k] = ((i + u)/(n - 1))[k]
    d = np.sqrt(d2)*px/w; tap = np.clip(np.sin(np.pi*tt), 0, 1)**.7; h = amp*tap*(np.exp(-d*1.6) - .32*np.exp(-(d/2.1)**2)); np.add.at(H, (gy % N, gx % N), h.astype(np.float32))
for k, (cnt, l0, l1, w0, w1, a0) in enumerate(((120, .05, .16, .006, .012, .85), (520, .018, .06, .0025, .006, .42), (1500, .006, .022, .0011, .0028, .17))):
    for _ in range(cnt): crease(rng.uniform(0, T), rng.uniform(0, T), rng.normal(.0, .55) + (np.pi/2 if rng.random() < .38 else 0), rng.uniform(l0, l1), rng.uniform(w0, w1), a0*rng.lognormal(0, .45)*(1 if rng.random() < .62 else -1))
H -= H.mean(); s = H.std(); H = np.tanh(H/(2.6*s))*2.6*s; print("crease height std (mm)", round(float(H.std()), 3), "range", H.min().round(2), H.max().round(2)); h16 = ((H - H.min())/(H.max() - H.min())*65535).astype(np.uint16); cv2.imwrite(O + "/crease_height.png", h16)
fine = H - wblur(H, 26); r = np.clip(.5 + .5*fine/(2.2*fine.std()), 0, 1); cv2.imwrite(O + "/crease_ridge.png", (r*255).astype(np.uint8)); json.dump(dict(mm=MM, crease_m=T, crease_range_mm=float(H.max() - H.min())), open(O + "/fabric.json", "w"))
cv2.imwrite(O + "/_prev.jpg", np.hstack([cv2.resize((h16/257).astype(np.uint8), (900, 900), interpolation=cv2.INTER_AREA)] + [cv2.cvtColor(cv2.imread(f"{O}/{t}_shade.png")[:900, :900], cv2.COLOR_BGR2GRAY) for t in ("twill", "stretch")]))
