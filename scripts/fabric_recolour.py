"""Blue suit maps -> the real GP Tech v4 white/black/red (article 3354024-213) and the matching white/red/black gloves. Layout, seams and dirt stay as they are; only colour changes.
in: out/fabric/src/*_color.png, suit_mask.png   out: out/fabric/recolour/*.png + out/fabric/shell_shade.png (fine woven shell, ambientCG Fabric082A, CC0). Run in the venv."""
import os, cv2, glob, numpy as np
import sys
R = os.path.expanduser("~/ring/out/fabric/"); S, O = R + "src/", R + (sys.argv[1] if len(sys.argv) > 1 else "recolour/"); os.makedirs(O, exist_ok=True)
ss = lambda x, a, b: (lambda u: u*u*(3 - 2*u))(np.clip((x - a)/(b - a), 0, 1)); c = lambda r, g, b: np.array([b, g, r], np.float32)/255
NAVY = len(sys.argv) > 2 and sys.argv[2] == "navy"               # article 3354024-7081: blue navy / black / red, white outlined logos. Default is 3354024-213: white / black / red
CREAM, RED, GREY = c(238, 234, 226), c(203, 30, 34), c(150, 150, 148); BLUE = c(47, 58, 86)
MAIN, LOGO, INK, THREAD = (BLUE, c(196, 195, 192), c(196, 195, 192), c(20, 24, 36)) if NAVY else (CREAM, RED, c(27, 27, 30), c(128, 125, 120))
def near(m, r): k = 2*r + 1; q = cv2.resize(m, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA); q = cv2.blur(q, (max(3, k//4), max(3, k//4))); return cv2.resize(q, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_LINEAR)
def recolour(f, main, logo_on_main, rad):
    I = cv2.imread(S + f)[..., :3].astype(np.float32)/255; b, g, r = I[..., 0], I[..., 1], I[..., 2]; L = I @ np.array([.0722, .7152, .2126], np.float32); mx, mn = I.max(-1), I.min(-1)
    blue = ss(b - r, .035, .13); white = ss(mn, .42, .66)*(1 - ss(mx - mn, .16, .34)); nb = near(blue, rad); dark = (1 - blue)*(1 - white)*(1 - ss(r - b, .12, .3)); nd = near(dark, rad); onmain = white*ss(nb - .8*nd, -.02, .12)
    med = np.median(L[blue > .9]) if (blue > .9).any() else .2; var = np.clip(L/med, .78, 1.22); var = (cv2.GaussianBlur(var, (0, 0), 10) if f.startswith("suit") else var)**.30; out = I.copy()          # stains stay, painted threads go: they were 2 mm apart, Nomex has 0.3
    st = ss(L/med, 1.20, 1.75)*blue*(1 - white) if f.startswith("suit") else np.zeros_like(L); print("stitches", round(float((st > .5).mean()), 4))          # topstitching: on white cloth the thread reads as a fine grey dash with a shadow, not as nothing
    out = out*(1 - blue[..., None]) + (main*var[..., None])*blue[..., None]; out = out*(1 - .62*st[..., None]) + THREAD*.62*st[..., None]; out = out*(1 - onmain[..., None]) + logo_on_main*onmain[..., None]
    red = ss(r - np.maximum(g, b), .25, .5)*(1 - blue); out = out*(1 - red[..., None]) + (RED*np.clip(r/.82, .6, 1.1)[..., None])*red[..., None]
    print(f, I.shape, "main %.2f logo-on-main %.4f" % (blue.mean(), onmain.mean())); return out
o = recolour("suit_color.png", MAIN, LOGO, 60); m = cv2.imread(S + "suit_mask.png")[..., 0].astype(np.float32)/255; w = ss(o.min(-1), .5, .75); d = (m*.15*w)[..., None]; o = o*(1 - d) + o*c(176, 164, 146)*1.05*d
for bx in (() if NAVY else ((138, 768, 36, 82), (418, 768, 36, 82))):              # sleeve wordmark: the outline font dissolves into a scribble at film size, so keep the letter bodies and drop the outline
    k = o.shape[0]/900; x0, y0, x1, y1 = [int(v*k) for v in (bx[0], bx[1], bx[0] + bx[2], bx[1] + bx[3])]; p = o[y0:y1, x0:x1].copy(); red = cv2.morphologyEx(((p.min(-1) > .5) if NAVY else ((p[..., 2] - p[..., 1]) > .25)).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)); n_, lb, st_, _ = cv2.connectedComponentsWithStats(1 - red, connectivity=4)
    keep = [i for i in range(1, n_) if st_[i, 4] > 40 and st_[i, 0] > 0 and st_[i, 1] > 0 and st_[i, 0] + st_[i, 2] < p.shape[1] and st_[i, 1] + st_[i, 3] < p.shape[0]]; bd = np.isin(lb, keep).astype(np.float32); gl = cv2.GaussianBlur(cv2.erode(bd, np.ones((5, 5))) if NAVY else cv2.dilate(bd, np.ones((3, 3))), (0, 0), 1.0)[..., None]; w = cv2.GaussianBlur(cv2.dilate(red, np.ones((9, 9), np.uint8)).astype(np.float32), (0, 0), 1.5)[..., None]
    p = p*(1 - w) + MAIN*(1.0 if NAVY else .965)*w; o[y0:y1, x0:x1] = p*(1 - gl) + INK*gl; print("wordmark letters", len(keep))
# the ground between the pattern pieces was suit blue; as white it would bleed into the black panels along every seam. Grow each piece outwards instead
from scipy.ndimage import distance_transform_edt as edt
raw = cv2.imread(S + "suit_color.png")[..., :3]; bg = (np.abs(raw.astype(np.int16) - raw[10, 10].astype(np.int16)).max(-1) <= 1); n_, lab, st, _ = cv2.connectedComponentsWithStats(bg.astype(np.uint8), connectivity=4); big = np.isin(lab, [k for k in range(1, n_) if st[k, 4] > 20000]); big = cv2.dilate(big.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; ix = edt(big, return_distances=False, return_indices=True); o = o[ix[0], ix[1]]; print("ground filled: %.2f of the map" % big.mean()); cv2.imwrite(O + "suit_color.png", (np.clip(o, 0, 1)*255 + .5).astype(np.uint8))
for s in "LR":
    if os.path.exists(S + f"glove{s}_color.png"):
        g = np.clip(recolour(f"glove{s}_color.png", c(44, 53, 78) if NAVY else c(228, 225, 220), c(205, 203, 198) if NAVY else GREY, 26), 0, 1); k = g.shape[0]/900; po = np.zeros(g.shape[:2], np.uint8); cv2.fillPoly(po, [(np.array([(372, 500), (404, 498), (450, 520), (492, 538), (522, 566), (520, 610), (470, 612), (420, 604), (384, 590), (366, 545)])*k).astype(np.int32)], 1)
        w = po*(np.ones_like(g[..., 0]) if NAVY else ss(g.min(-1), .30, .55)); w = cv2.GaussianBlur(w.astype(np.float32), (0, 0), 1.2)[..., None]; tone = np.clip(g.mean(-1, keepdims=True)/(.24 if NAVY else .86), .6, 1.12); g = g*(1 - w) + (c(66, 68, 76) if NAVY else c(96, 96, 101))*tone*w      # the thumb is suede like the palm: white it stood on the black grip like a peg
        cv2.imwrite(O + f"glove{s}_color.png", (np.clip(g, 0, 1)*255 + .5).astype(np.uint8))
    e = cv2.imread(S + f"epaulette{s}_color.png"); done = O + f"epaulette{s}_color.png"
    if NAVY and e is not None:                                    # cap in the suit's own navy, white star outline stays
        cv2.imwrite(done, (np.clip(recolour(f"epaulette{s}_color.png", BLUE, c(172, 172, 171), 40), 0, 1)*255 + .5).astype(np.uint8)); continue
    if e is None or np.median(e[..., 2].astype(int) - e[..., 0]) > 60: os.path.exists(done) and os.remove(done); continue          # the new shoulder cap already comes in the real red
    if True: cv2.imwrite(O + f"epaulette{s}_color.png", (np.clip(recolour(f"epaulette{s}_color.png", RED, c(228, 224, 216), 40), 0, 1)*255 + .5).astype(np.uint8))
a = glob.glob(os.path.expanduser("~/ring/assets/fabric/f082a/*Color*.png"))
if a:
    q = cv2.imread(a[0]).astype(np.float32)/255; l = (q**2.2) @ np.array([.0722, .7152, .2126], np.float32); k = 360; hp = l/cv2.GaussianBlur(np.pad(l, k, mode="wrap"), (0, 0), 90)[k:-k, k:-k]; print("shell scan", q.shape, "std %.3f" % hp.std()); cv2.imwrite(R + "shell_shade.png", (np.clip(hp/hp.mean()/2, 0, 1)*255).astype(np.uint8))
t = lambda f, s=700: cv2.resize(cv2.imread(O + f), (s, s), interpolation=cv2.INTER_AREA); z = cv2.imread(R + "shell_shade.png"); cv2.imwrite(R + "_rec.jpg", np.hstack([t("suit_color.png"), t("gloveR_color.png"), t("epauletteR_color.png"), z[:700, :700] if z is not None else t("suit_color.png")*0]), [cv2.IMWRITE_JPEG_QUALITY, 90])
