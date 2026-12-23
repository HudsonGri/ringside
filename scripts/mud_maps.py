"""Mud thrown up by the car ahead, painted hit by hit: clod, streaks torn back by the wind, satellites. venv/bin/python mud_maps.py   -> reel_car/tex/mud_{top,front,right,left}.png   R thickness, G arrival (0..1 over film frames 283..307), B dust film"""
import numpy as np, cv2, os
O = os.path.expanduser("~/ring/reel_car/tex/"); PPM = 2200; rg = np.random.default_rng(7)
def noise(h, w, cell, oct=4, ani=(1, 1)):                          # value noise 0..1, cell in pixels
    o = np.zeros((h, w), np.float32); a = 1.; s = 0.
    for k in range(oct): c = cell/2**k; g = rg.random((max(3, int(h/(c*ani[0])) + 3), max(3, int(w/(c*ani[1])) + 3))).astype(np.float32); o += a*cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC); s += a; a *= .55
    return np.clip(o/s, 0, 1)
# letterings and logos that must stay readable: map -> (centre, half size in metres, slope in degrees, clods from this radius on). Horizontal and vertical as in the map
CLEAR = {"right": ((.02, .222, .262, .034, 0, .0022), (.118, .683, .092, .036, -11.5, .0022), (.42, .634, .200, .044, 0, .0022), (.42, .437, .115, .122, 0, .0050), (-1.78, .6625, .061, .057, 0, .0022), (1.92, .392, .076, .072, 0, .0030)), "top": ((.461, 1.80, .197, .068, 0, .0022), (-.40, 1.80, .150, .115, 0, .0040), (0, 1.98, .073, .071, 0, .0022))}
CLEAR["left"] = tuple((.105, .6855, *q[2:]) if q[1] == .683 else q for q in CLEAR["right"])
def keep_clear(m):                                                 # a clod that touches a lettering goes as a whole; a long smear ends in a ragged edge before it. Small specks and the road film stay
    if m.n not in CLEAR: return
    r2 = np.random.default_rng(11); n, L, st, _ = cv2.connectedComponentsWithStats((m.H > .04).astype(np.uint8), connectivity=8); gone = cut = 0
    for cx, cy, hw, hh, an, rmin in CLEAR[m.n]:
        R = int((np.hypot(hw, hh) + .06)*PPM); px, py = int((cx - m.h0)*PPM), int((m.v1 - cy)*PPM); a0, a1, b0, b1 = max(0, px - R), min(m.w, px + R), max(0, py - R), min(m.h, py + R); yy, xx = np.mgrid[b0:b1, a0:a1]; X, Y = (xx + .5)/PPM + m.h0 - cx, m.v1 - (yy + .5)/PPM - cy; t = np.radians(an); U, V = X*np.cos(t) + Y*np.sin(t), -X*np.sin(t) + Y*np.cos(t); d = np.hypot(np.maximum(np.abs(U) - hw, 0), np.maximum(np.abs(V) - hh, 0)); l = L[b0:b1, a0:a1]
        for i in np.unique(l[d <= 0]):
            if i == 0 or np.sqrt(st[i, 4]/np.pi)/PPM < rmin: continue
            if max(st[i, 2], st[i, 3])/PPM < .090:
                x0, y0, w, h = st[i, :4]; s_ = (slice(max(0, y0 - 3), y0 + h + 3), slice(max(0, x0 - 3), x0 + w + 3)); k = cv2.dilate((L[s_] == i).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; k &= (L[s_] == i) | (L[s_] == 0); m.H[s_][k] = 0; gone += 1
            else: g = cv2.resize(r2.random((R//7 + 3, R//7 + 3)).astype(np.float32), (a1 - a0, b1 - b0), interpolation=cv2.INTER_CUBIC); k = l == i; s = S(d + (g - .5)*.014, .003, .009); H = m.H[b0:b1, a0:a1]; H[k] = np.minimum(H[k], (H*s)[k]); cut += 1
    print("CLEAR", m.n, "clods taken off", gone, "smears shortened", cut)
S = lambda x, a, b: (lambda t: t*t*(3 - 2*t))(np.clip((x - a)/(b - a), 0, 1))
class Map:
    def __init__(s, name, h0, h1, v0, v1): s.n, s.h0, s.v1 = name, h0, v1; s.w, s.h = int((h1 - h0)*PPM), int((v1 - v0)*PPM); s.H = np.zeros((s.h, s.w), np.float32); s.A = np.ones((s.h, s.w), np.float32); s.D = np.zeros((s.h, s.w), np.float32)
    def hit(s, u, v, r, d, el=.6, tail=0., arr=.5, sat=10):          # position and radius in metres, d = where the wind drags it
        cx, cy = (u - s.h0)*PPM, (s.v1 - v)*PPM; R = r*PPM; d = np.array([d[0], -d[1]], float); d /= np.hypot(*d); back, fwd = int(R*2.6 + 4), int(R*(2.6 + el*2) + tail*PPM*1.1 + 4); W = max(back, fwd); x0, y0, x1, y1 = int(cx - W), int(cy - W), int(cx + W), int(cy + W); a0, b0, a1, b1 = max(0, x0), max(0, y0), min(s.w, x1), min(s.h, y1)
        if a1 - a0 < 3 or b1 - b0 < 3: return
        yy, xx = np.mgrid[b0:b1, a0:a1].astype(np.float32); xx -= cx; yy -= cy; X = xx*d[0] + yy*d[1]; Y = -xx*d[1] + yy*d[0]; h, w = X.shape; n1 = noise(h, w, max(4, R*.9), 4); q = np.hypot(np.where(X > 0, X/(1 + el), X), Y)/max(R, .8); n2 = noise(h, w, max(3, R*.28), 3); H = S(.96 + 1.35*(n1 - .5) + .55*(n2 - .5) - q, 0, .42)*(.42 + .58*n2)
        if tail:                                                   # streaks: noise stretched along the wind, thinning out
            T = tail*PPM; th = np.arctan2(d[1], d[0]); st = cv2.warpAffine(noise(h, w, max(5, R*.24), 3, (1, 14)), cv2.getRotationMatrix2D((w/2, h/2), -np.degrees(th), 1.), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT); t = np.clip(X/T, 0, 1); wd = np.abs(Y)/(R*(.95 + .35*t)); H = np.maximum(H, (X > 0)*(X < T)*S(st - (.36 + .40*t + .28*wd**2), 0, .10)*(.75 - .45*t))
        s.H[b0:b1, a0:a1] = np.maximum(s.H[b0:b1, a0:a1], H); A = s.A[b0:b1, a0:a1]; A[H > .04] = np.minimum(A[H > .04], arr)
        for _ in range(int(sat*3.2)):
            an = rg.normal(0, .95) if rg.random() < .72 else rg.uniform(-np.pi, np.pi); rr = R*(1.15 + rg.exponential(1.15)); c = np.array([np.cos(an), np.sin(an)]); e = c[0]*d + c[1]*np.array([-d[1], d[0]]); p = np.array([cx, cy]) + e*rr; k = max(.55, R*rg.uniform(.012, .062)*(1.9 if rg.random() < .10 else 1)); e = e*.55 + d*min(1, rr/(R*3)); s.dot(p, k, k*(1 + rg.exponential(1.1)), np.degrees(np.arctan2(e[1], e[0])), arr)
    def dot(s, p, k, l, ang, arr):
        W = int(l + 3); a0, b0 = int(p[0]) - W, int(p[1]) - W; a1, b1 = a0 + 2*W + 1, b0 + 2*W + 1
        if a0 < 0 or b0 < 0 or a1 >= s.w or b1 >= s.h: return
        t = np.radians(ang); yy, xx = np.mgrid[b0:b1, a0:a1].astype(np.float32); xx -= p[0]; yy -= p[1]; X, Y = xx*np.cos(t) + yy*np.sin(t), -xx*np.sin(t) + yy*np.cos(t); H = np.clip((1.25 - np.hypot(X/l, Y/k))*max(k, 1)*.9, 0, 1)*rg.uniform(.45, .9); s.H[b0:b1, a0:a1] = np.maximum(s.H[b0:b1, a0:a1], H); A = s.A[b0:b1, a0:a1]; A[H > .04] = np.minimum(A[H > .04], arr)
    def cluster(s, c, spread, n, size, d, el=.7, tail=(0, 0), sat=8, arr=(0, 1)):          # hits come in bursts, not evenly
        for _ in range(n): u, v = c[0] + rg.normal(0, spread[0]), c[1] + rg.normal(0, spread[1]); r = size[0]*(size[1]/size[0])**(rg.random()**2.4); dd = (d[0] + rg.normal(0, .16), d[1] + rg.normal(0, .16)); s.hit(u, v, r, dd, el*rg.uniform(.4, 1.6), rg.uniform(*tail)*(r/size[1])**.5 if tail[1] else 0, float(np.clip(rg.uniform(*arr), 0, .98)), sat)
    def film(s, f): s.D = np.maximum(s.D, np.clip(f, 0, 1))
    def grid(s): return np.meshgrid(s.h0 + (np.arange(s.w) + .5)/PPM, s.v1 - (np.arange(s.h) + .5)/PPM)
    def save(s): keep_clear(s); im = np.dstack([s.D, s.A, s.H]); im = (np.clip(im, 0, 1)*255 + .5).astype(np.uint8); cv2.imwrite(O + "mud_" + s.n + ".png", im); print("MUD", s.n, im.shape, "covered %.1f %%" % (100*(s.H > .15).mean()))
def mist(m, n, f):                                                # fine spatter between the big ones
    U, V_ = f(n)
    for u, v in zip(U, V_): k = .55 + rg.exponential(.75); m.dot(np.array([(u - m.h0)*PPM, (m.v1 - v)*PPM]), min(k, 5), min(k, 5)*(1 + rg.exponential(.6)), rg.uniform(0, 180), rg.random()*.95)
# bonnet from above (x, y): a handful of real smears, mostly right half and front edge, little else
m = Map("top", -1.1, 1.1, .75, 2.6)
for u, v, r, tl, arr in ((.47, 2.10, .034, .42, .05), (-.18, 2.20, .021, .26, .16), (.80, 1.84, .030, .36, .30), (.20, 1.70, .017, .22, .42), (-.62, 1.98, .024, .30, .55), (.60, 1.32, .019, .20, .70), (-.36, 1.45, .013, .16, .84)): m.hit(u, v, r, (rg.normal(0, .12), -1), 1.1, tl, arr, 34)
for c, n in (((.55, 2.08), 26), ((.78, 1.75), 16), ((-.60, 2.0), 12), ((.1, 2.25), 14), ((.42, 1.45), 7)): m.cluster(c, (.10, .07), n, (.0012, .010), (0, -1), 1.1, (0, .05), 5)
mist(m, 1500, lambda n: (np.where(rg.random(n) < .7, rg.normal(.45, .28, n), rg.uniform(-.9, .9, n)), 2.4 - np.abs(rg.normal(0, .38, n)))); X, Y = m.grid(); m.film(.55*S(Y, 1.7, 2.35)*S(noise(m.h, m.w, 500, 5), .35, .75)*(.55 + .45*S(X, -.2, .8))); m.save()
# nose from the front (x, z): the lower half takes most of it
m = Map("front", -1.1, 1.1, .05, .85)
for _ in range(20): u = rg.uniform(-.95, 1.0); m.hit(u + .12, rg.uniform(.10, .40), rg.uniform(.012, .030), (.5*np.sign(u), 1), .6, rg.uniform(.04, .12), rg.random()*.9, 34)
for c, n in (((.62, .26), 90), ((.86, .38), 70), ((.25, .20), 60), ((-.35, .22), 50), ((-.78, .30), 50), ((.55, .52), 30), ((-.2, .50), 18), ((.70, .15), 130), ((.30, .13), 90), ((-.30, .14), 80), ((-.75, .16), 90)): m.cluster(c, (.13, .07), n, (.0015, .015), (.4*np.sign(c[0]), 1), .5, (0, .03), 6)
X, Z = m.grid(); mist(m, 5200, lambda n: (np.where(rg.random(n) < .6, rg.normal(.5, .32, n), rg.uniform(-1, 1, n)), .10 + rg.exponential(.16, n))); m.film(S(Z, .60, .16)*S(noise(m.h, m.w, 420, 5), .12, .48)*1.0); m.save()
# flanks (y, z): fans behind the wheels, spatter thinning to the rear and upwards; the right side is the verge side
for nm, k in (("right", 1.), ("left", .38)):
    m = Map(nm, -2.5, 2.6, .04, 1.12); d = (-1, .16)
    for c, sp, n in (((.80, .32), (.13, .11), 120), ((.50, .28), (.22, .10), 110), ((.05, .24), (.32, .08), 90), ((-.60, .32), (.20, .11), 90), ((-1.86, .42), (.12, .14), 100), ((-2.1, .52), (.12, .12), 50), ((1.95, .32), (.16, .10), 80), ((1.62, .62), (.14, .05), 26), ((.2, .55), (.40, .12), 40), ((-1.0, .75), (.35, .08), 20)): m.cluster(c, sp, int(n*k), (.0015, .017), d, 1.0, (0, .07), 5)
    for _ in range(int(26*k)): m.hit(rg.choice([rg.normal(.68, .12), rg.normal(-1.86, .12), rg.normal(-.55, .18), rg.normal(1.95, .14)]), rg.uniform(.12, .48), rg.uniform(.018, .046), (d[0], d[1] + rg.normal(0, .2)), .9, rg.uniform(.06, .20), rg.random()*.95, 34)
    mist(m, int(8000*k), lambda n: (np.choose(rg.integers(0, 4, n), [rg.normal(.72, .22, n), rg.normal(-1.9, .16, n), rg.uniform(-.7, .9, n), rg.normal(1.95, .2, n)]), .10 + rg.exponential(.17, n))); Y, Z = m.grid(); beh = np.maximum(S(Y, .98, .92)*S(Y, -.35, .80), S(Y, -1.70, -1.76)*S(Y, -2.45, -1.85)); nz = noise(m.h, m.w, 520, 5, (1, 2)); m.film(np.maximum(beh*S(Z, .80, .20), .55*S(Z, .42, .08))*S(nz, .22, .66)*(.55 + .45*k)); m.save()
