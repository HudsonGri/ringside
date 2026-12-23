"""Scene-linear multilayer EXR -> graded frame. A model of one real camera, in the order light meets it:
  lens    10 mm f/5.6 class full-frame ultra-wide (Voigtlander Hyper-Wide type, as used for the car cameras on F1): veiling glare, bloom, ten-point stars on hot glints, lateral colour growing towards the edge, soft corners, natural falloff
  iris    ridden during the shot: follows the light with a lag, so a burst of sun blooms first and is then pulled down
  sensor  VENICE 2 class full frame: photon noise + read noise added in linear light, recorded as S-Gamut3.Cine / S-Log3 in 10 bit
  grade   contrast, balance and shoulder worked in log, then Rec.709
usage: grade.py INDIR OUTDIR [look=file.json] [ev=] [workers=6] [ride=0|1] [evfile=]     writes 16-bit PNG + OUTDIR/exposure.json"""
import numpy as np, cv2, os, sys, glob, re, json
from concurrent.futures import ProcessPoolExecutor
import OpenEXR
cv2.setNumThreads(1)
P = dict(ev=2.8, ride=1.05, ride_max=1.4, t_close=.30, t_open=.95,                                # iris: share of a light change it corrects, limit in stops, seconds to close / to open
         veil=.006, bloom=.048, bloom_t=.9, star=.0035, star_t=6.0, halo=.004, ca=1.15, corner=1.05, vig=.30, mtf=.60, sharp=.30,
         shot=1.1e-4, read=6e-4, grain=.0036,                                                      # sensor noise at .18 grey = 1 unit exposure; fine grain added in the grade
         ltm=.77, ltm_hi=.80, ltm_pivot=.10, detail=1.05, contrast=1.28, pivot=.20, toe=.013, sat=1.02, black=.0030, hue=.62,          # set beside stills from the F1 film: deep but open blacks, cool shadows, warm rolled-off highlights
         shadow=(.940, 1.000, 1.050), mid=(1.0, 1.0, 1.0), high=(1.038, 1.005, .945), screens=1.0, lamps=1.0, key=1.0, seed=11,
         windows=((.90, 800, 740, 340, 170, .55, 0), (.90, 1500, 770, 560, 190, .60, -12), (.92, 1190, 770, 210, 130, .75, 0), (.48, 250, 610, 430, 250, .75, 40)), green=.70, orange=1.0)                    # colourist's windows, fixed to the car: the light dies away from the windscreen towards the lens; green = how much of the yellow-green saturation stays
Y = np.array([.2126, .7152, .0722], np.float32)
# ---------- colour spaces
def npm(pr, w=(.3127, .3290)):
    M = np.array([[x/y, 1, (1-x-y)/y] for x, y in pr]).T; W = np.array([w[0]/w[1], 1, (1-w[0]-w[1])/w[1]]); return M * np.linalg.solve(M, W)
M709, MSG3C = npm([(.64, .33), (.30, .60), (.15, .06)]), npm([(.766, .275), (.225, .800), (.089, -.087)]); TO = (np.linalg.inv(MSG3C) @ M709).astype(np.float32); FROM = np.linalg.inv(TO).astype(np.float32)
def slog3(x): return np.where(x >= .01125, (420 + np.log10((np.maximum(x, 0) + .01)/.19)*261.5)/1023, (x*(171.2102946929 - 95)/.01125 + 95)/1023)
def slog3_inv(v): return np.where(v >= 171.2102946929/1023, 10**((v*1023 - 420)/261.5)*.19 - .01, (v*1023 - 95)*.01125/(171.2102946929 - 95))
# ---------- io
def read(f):
    with OpenEXR.File(f, separate_channels=False) as e:
        ch = {}
        for part in e.parts:
            for k, c in part.channels.items(): ch[k] = np.asarray(c.pixels, np.float32)
    def lay(n):
        for k, v in ch.items():
            if v.ndim == 3 and re.search(n, k): return v[..., :3]
        return None
    c = lay(r"Combined(\.|$)|^RGBA?$"); c = c if c is not None else next(v[..., :3] for v in ch.values() if v.ndim == 3)
    return c.copy(), lay(r"screens"), lay(r"lamps"), lay(r"key")
def blur(im, s):
    if s < 8: return cv2.GaussianBlur(im, (0, 0), s)
    k = max(1, int(s // 4)); h, w = im.shape[:2]; q = cv2.resize(im, (max(8, w//k), max(8, h//k)), interpolation=cv2.INTER_AREA); return cv2.resize(cv2.GaussianBlur(q, (0, 0), s/k), (w, h), interpolation=cv2.INTER_CUBIC)
def guided(I, r, eps):                                          # edge-preserving base layer of log luminance (no halos round the window frames)
    b = lambda q: cv2.blur(q, (2*r+1, 2*r+1), borderType=cv2.BORDER_REFLECT); m = b(I); v = b(I*I) - m*m; a = v/(v + eps); return b(a)*I + b(m - a*m)
def local_tone(c, p, S):                                         # the colourist's windows: ease the big ratio between cabin and daylight, keep the texture
    L = np.maximum(c @ Y, 1e-6); l = np.log2(L + 2e-4); base = guided(l, int(46*S), .55); base = guided(base, int(18*S), .25); det = l - base
    t = np.log2(p["ltm_pivot"]); d = base - t; nb = t + np.where(d < 0, d*p["ltm"], d*p["ltm_hi"]); return c * (2.0 ** (nb + det*p["detail"] - l))[..., None]
def window(H, W, x, y, rx, ry, soft, rot=0):
    yy, xx = np.mgrid[:H, :W].astype(np.float32); S = W/1920; a = np.radians(rot); u = ((xx - x*S)*np.cos(a) + (yy - y*S)*np.sin(a))/(rx*S); v = (-(xx - x*S)*np.sin(a) + (yy - y*S)*np.cos(a))/(ry*S); q = np.clip((1 + soft - np.hypot(u, v))/(2*soft), 0, 1); return q*q*(3 - 2*q)
def curve(x, toe=.010):                                          # display curve: near-linear mids, long shoulder, small toe
    x = np.maximum(x, 0); y = x * x / (x + toe); w = 6.5; return np.clip((y*(1 + y/(w*w))/(1 + y)) * 1.22, 0, 1)
def oetf(x): return np.where(x <= .0031308, 12.92*x, 1.055*np.power(np.maximum(x, 1e-9), 1/2.4) - .055)
_star = {}
def star_kernel(S):                                              # diffraction of a ten-blade iris: ten thin rays
    if S in _star: return _star[S]
    n = int(61*S)*2 + 1; yy, xx = np.mgrid[:n, :n].astype(np.float32) - n//2; r = np.hypot(xx, yy) + 1e-3; a = np.arctan2(yy, xx) + .31; d = np.abs((a*10/(2*np.pi) + .5) % 1 - .5)*(2*np.pi/10)*r
    k = np.exp(-(d/(.55*S))**2) * np.exp(-r/(15*S)) / (1 + r/(3*S)); k[r < 1.2*S] = 0; _star[S] = k / k.sum(); return _star[S]
def grade(c, scr, lmp, f, p, ev_off=0.0, key=None):
    H, W = c.shape[:2]; S = W / 1920
    if scr is not None: c = c + scr * (p["screens"] - 1)
    if lmp is not None: c = c + lmp * (p["lamps"] - 1)
    if key is not None and p["key"] != 1: c = c + key * (p["key"] - 1)
    c = np.nan_to_num(np.maximum(c, 0), posinf=80) * 2.0 ** (p["ev"] + ev_off); c = np.minimum(c, 80)
    # ---- lens
    L = c @ Y; hi = c * np.clip((L - p["bloom_t"]) / (L + 1e-6), 0, 1)[..., None]
    b = .44*blur(hi, 2.0*S) + .30*blur(hi, 8*S) + .17*blur(hi, 32*S) + .09*blur(hi, 120*S); c = c * (1 - p["bloom"]*.4) + p["bloom"] * b * 1.6
    if p["star"] > 0:
        g = np.minimum(c * np.clip((L - p["star_t"]) / (L + 1e-6), 0, 1)[..., None], 60)
        if g.max() > 0: c = c + p["star"] * 22 * cv2.filter2D(g, -1, star_kernel(round(S, 3)), borderType=cv2.BORDER_CONSTANT)
    ha = blur(hi, 5*S) * p["halo"]; c[..., 0] += ha[..., 0]*1.7; c[..., 1] += ha[..., 1]*.45
    c = c + p["veil"] * blur(c, 260*S)                            # light bouncing inside the lens: lifts blacks towards the windscreen colour
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); cx, cy = W/2, H/2; r = np.hypot(xx - cx, yy - cy)/(W/2); o = []
    for ch, k in ((0, 1), (1, 0), (2, -1)):
        if k == 0: o.append(c[..., ch]); continue
        q = 1 - k*p["ca"]*S*r*r/(W/2); o.append(cv2.remap(c[..., ch], (xx-cx)*q + cx, (yy-cy)*q + cy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))
    c = np.maximum(np.stack(o, -1), 0); w_ = np.clip((r - .62)/.46, 0, 1)[..., None]**1.6; c = c*(1 - w_) + cv2.GaussianBlur(c, (0, 0), max(.3, p["corner"]*S))*w_
    c = blur(c, p["mtf"]*(S if S <= 1 else S**.35)) / ((1 + p["vig"]*(r*r*.86))**2)[..., None]          # above 1920 the lens resolves more: softness grows slower than the picture
    # ---- sensor: noise belongs to the light, not to the picture
    rg = np.random.default_rng(p["seed"]*100003 + f); n = rg.standard_normal((H, W, 3)).astype(np.float32); n = cv2.GaussianBlur(n, (0, 0), .55*max(S, .7))*1.55; n[..., 2] *= 1.45; n[..., 0] *= 1.15
    c = c + n*np.sqrt(p["shot"]*np.maximum(c, 0) + p["read"]**2)
    v = slog3(c @ TO.T); v = np.round(v*1023)/1023 if W >= 1900 else v; c = np.maximum(slog3_inv(v) @ FROM.T, 0).astype(np.float32)      # recorded: S-Gamut3.Cine / S-Log3
    # ---- grade
    if p.get("cabev"): c = c * (2.0 ** (p["cabev"]*cv2.GaussianBlur(cabin(H, W).astype(np.float32), (0, 0), 9*S)))[..., None]        # keyframed cabin exposure: takes about half of the swings between forest shade and sun out of the cabin, the windows keep theirs
    for w in p["windows"]: c = c*(1 + (w[0] - 1)*window(H, W, *w[1:]))[..., None]
    c = local_tone(c, p, S); L = np.maximum(c @ Y, 1e-7); G = p["pivot"]*(L/p["pivot"])**p["contrast"] / L; c = c * G[..., None]; L = L*G
    d = curve(c, p["toe"]); k_ = curve(L, p["toe"])/np.maximum(L, 1e-7); e = c*k_[..., None]; m_ = np.clip((e.max(-1) - 1.0)/2.2, 0, 1)[..., None]**.8; e = e*(1 - m_) + (e @ Y)[..., None]*m_; d = d*(1 - p["hue"]) + np.clip(e, 0, 1)*p["hue"]      # part per-channel (film-like), part hue-true
    Ld = d @ Y; s = np.sqrt(np.clip(Ld, 0, 1))[..., None]; ws, wh = (1 - s)**2.2, s**2.2; d = d * (np.array(p["shadow"], np.float32)*ws + np.array(p["mid"], np.float32)*(1 - ws - wh) + np.array(p["high"], np.float32)*wh)
    gm = np.clip((d[..., 1] - np.maximum(d[..., 0]*.97, d[..., 2]))/(d[..., 1] + 1e-4)*7, 0, 1)[..., None]*(1 - p["green"]); Ld = (d @ Y)[..., None]; d = d*(1 - gm) + (Ld + (d - Ld)*.15)*gm      # sunlit turf goes olive, not neon
    mx_, mn_ = d.max(-1), d.min(-1); hu = (d[..., 1] - d[..., 2])/(d[..., 0] - d[..., 2] + 1e-4); oq = (np.clip((d[..., 0] - np.maximum(d[..., 1], d[..., 2]))/(mx_ + 1e-4)*3.4 - .72, 0, 1)*np.clip(hu*7, 0, 1)*np.clip((.62 - hu)*6, 0, 1))[..., None]*p["orange"]      # orange qualifier: paint under a white sky goes salmon; pull it back to what the eye remembers
    Ld = (d @ Y)[..., None]; d = np.maximum((Ld + (d - Ld)*(1 + .12*oq))*(1 - .20*oq), 0)
    Ld = (d @ Y)[..., None]; d = Ld + (d - Ld)*p["sat"]; d = d*(1 - p["black"]) + p["black"]*np.array([.72, 1.0, 1.10], np.float32)
    v = oetf(np.clip(d, 0, 1)); v = v + p["sharp"]*(v - blur(v, 1.1*(S if S <= 1 else S**.5)))
    if p["grain"] > 0:
        g = rg.standard_normal((H, W)).astype(np.float32); sg = .70*(S if S <= 1 else S**.6); g = cv2.GaussianBlur(g, (0, 0), sg)*(1.9*sg/.70 if S > 1 else 1.9); y = v.mean(-1); v = v + (g*p["grain"]*(.35 + np.exp(-((y - .30)/.27)**2)))[..., None]
    return np.clip(v, 0, 1)
def metric(f):                                                   # what the operator's waveform sees: centre-weighted log average, highlights counted extra
    c, *_ = read(f); q = cv2.resize(c, (96, 41), interpolation=cv2.INTER_AREA) @ Y; yy, xx = np.mgrid[:41, :96]; w = np.exp(-((xx - 50)/38)**2 - ((yy - 19)/20)**2) + .15; return float((np.log2(q + 1.5e-3)*w).sum()/w.sum())
def ride(m, p, fps=25.0):                                        # iris: 2nd-order follower, faster to close than to open; returns stops to add per frame
    ref = np.median(m); x = m[:10].mean(); v = 0.0; out = []
    for q in m:
        T_ = p["t_close"] if q > x else p["t_open"]; w = 2.2/T_
        for _ in range(4): v += (w*w*(q - x) - 1.7*w*v)/(fps*4); x += v/(fps*4)
        out.append(np.clip(-(x - ref)*p["ride"], -p["ride_max"], p["ride_max"]))
    return np.array(out)
def patched(c, n, p):                                            # later detail renders of a part of the frame, blended into the finished frame in linear light: same scene, same motion, same noise seed, so only what changed shows
    for d, x0, y0, fe in p.get("patch", ()):
        f = f"{d}/f_{n:04d}.exr"
        if not os.path.exists(f): continue
        q = read(f)[0]; h, w = q.shape[:2]; yy, xx = np.mgrid[:h, :w].astype(np.float32); m = np.clip(np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy))/fe, 0, 1); m = (m*m*(3 - 2*m))[..., None]; c[y0:y0+h, x0:x0+w] = c[y0:y0+h, x0:x0+w]*(1 - m) + q*m
    return c
_cab = {}
def cabin(H, W):                                                 # 1 inside the car, 0 on the windows (fixed to the car, with a margin for the shake)
    if (H, W) not in _cab:
        q = np.zeros((818, 1920), np.uint8)
        for P_ in ([(770, 122), (1000, 92), (1400, 80), (1700, 104), (1868, 146), (1812, 268), (1650, 308), (1240, 296), (960, 266), (880, 220)], [(600, 190), (790, 190), (790, 300), (760, 350), (640, 350), (600, 300)], [(100, 190), (260, 170), (270, 300), (240, 390), (200, 370), (110, 240)]): cv2.fillPoly(q, [np.array(P_, np.int32)], 1)
        _cab[H, W] = cv2.resize(1 - cv2.dilate(q, np.ones((19, 19), np.uint8)), (W, H), interpolation=cv2.INTER_NEAREST)
    return _cab[H, W]
def despark(c, f, n, k=3.5, r=None, p=None):                                # a glint of the small sun on a screw or trim edge that lives for one frame only is an artefact: hold it down to what the frames before and after show there
    g = [f"{os.path.dirname(f)}/f_{n + d:04d}.exr" for d in (-1, 1)]
    if not all(os.path.exists(q) and os.path.getsize(q) > 10000 for q in g): return c
    r = r or max(4, round(7*c.shape[1]/1920)); e = np.ones((2*r + 1, 2*r + 1), np.uint8); m = np.maximum(*[cv2.dilate((patched(read(q)[0], n + d, p) if p and p.get("patch") else read(q)[0]) @ Y, e) for q, d in zip(g, (-1, 1))]); L = c @ Y; hot = ((L > k*m + .003)*cabin(*L.shape)).astype(np.uint8)
    if not hot.any(): return c
    hot = cv2.GaussianBlur(cv2.dilate(hot, np.ones((7, 7), np.uint8)).astype(np.float32), (0, 0), 1.0); s = np.minimum(1, (m*1.05 + .0005)/np.maximum(L, 1e-6)); return c*(1 - hot*(1 - s))[..., None]
def job(a):
    f, o, n, p, e = a; c, s, l, k = read(f); c = patched(c, n, p); c = despark(c, f, n, p=p) if p.get("despark", 1) else c; v = grade(c, s, l, n, p, e, k); cv2.imwrite(o, (v[..., ::-1]*65535 + .5).astype(np.uint16)); return o
if __name__ == "__main__":
    ind, outd = sys.argv[1:3]; k = dict(q.split("=", 1) for q in sys.argv[3:]); os.makedirs(outd, exist_ok=True); p = dict(P)
    if "look" in k and os.path.exists(k["look"]): p.update(json.load(open(k["look"])))
    if "ev" in k: p["ev"] = float(k["ev"])
    if "patch" in k: p["patch"] = [(d, int(x), int(y), float(fe)) for d, x, y, fe in (q.split(",") for q in k["patch"].split("+"))]          # patch=DIR,x0,y0,feather[+DIR,...]
    fs = sorted(glob.glob(ind + "/*.exr")); num = [int(re.search(r"(\d+)\.exr$", f).group(1)) for f in fs]
    with ProcessPoolExecutor(int(k.get("workers", 6))) as ex:
        off = np.zeros(len(fs)); m = None; cab = {}
        if "evfile" in k: d = json.load(open(k["evfile"])); off = np.array([d["offset"].get(str(n), 0.0) for n in num]); cab = d.get("cabin", {})
        elif len(fs) > 20 and k.get("ride", "1") != "0": m = np.array(list(ex.map(metric, fs))); off = ride(m, p)
        for o in ex.map(job, [(f, f"{outd}/g_{n:04d}.png", n, dict(p, cabev=cab.get(str(n), 0.0)), e) for f, n, e in zip(fs, num, off)]): pass
    json.dump(dict(ev=p["ev"], cabin=cab, offset={str(n): round(float(e), 4) for n, e in zip(num, off)}, meter=None if m is None else [round(float(q), 3) for q in m]), open(outd + "/exposure.json", "w"))
    print("graded", len(fs), "iris ride", off.min().round(2), "to", off.max().round(2), "stops")
