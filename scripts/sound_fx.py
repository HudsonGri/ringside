"""One-off and driver sounds (v3), every one cut from a real recording and placed by telemetry, events.json and glass_hits.json.
All functions return stereo at 48 k; levels are peak-referenced, 1.0 = rms of our V12 on full load inside the cabin."""
import os, json, numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d, gaussian_filter1d, median_filter, maximum_filter1d
import sound_track as T
from sound_engine import cubic
SR = 48000; db = lambda x: 10**(np.asarray(x)/20)
def bp(x, a=None, b=None, o=2): return signal.sosfilt(signal.butter(o, (a, b) if a and b else (a or b), "bp" if a and b else ("hp" if a else "lp"), fs=SR, output="sos"), x, axis=0)
def zbp(x, a=None, b=None, o=2): return signal.sosfiltfilt(signal.butter(o, (a, b) if a and b else (a or b), "bp" if a and b else ("hp" if a else "lp"), fs=SR, output="sos"), x, axis=0)
def pan(m, p): a = (np.clip(p, -1, 1)+1)*np.pi/4; return np.stack([m*np.cos(a)*2**.5, m*np.sin(a)*2**.5], 1)
def win(t, a, b, r=.012): return np.clip((t-a)/r, 0, 1)*np.clip((b-t)/r, 0, 1)
def nz(n, f0, f1, seed):
    """band-limited unit noise used as a control signal, 48 k"""
    m = n//48+400; x = np.random.default_rng(seed).standard_normal(m); x = signal.sosfiltfilt(signal.butter(2, (f0, f1), "bp", fs=1000, output="sos"), x); x = x/x.std(); return np.interp(np.arange(n)/48, np.arange(m)-200, x)
class Lib:
    def __init__(s, src): s.src, s.c = src, {}
    def full(s, k):
        if k not in s.c: f = [f"{s.src}/{k}{e}" for e in (".flac", ".wav") if os.path.exists(f"{s.src}/{k}{e}")][0]; s.c[k] = T.load(f)[0].astype(float)
        return s.c[k]
    def cut(s, k, t, dur, pre=.004, hp=None, lp=None, tail=.5, rate=1.0):
        """a slice starting pre seconds before t, faded in over pre and out over the last part, peak 1"""
        x = s.full(k).mean(1); a = max(0, int((t-pre-.05)*SR)); y = x[a:int((t+dur+.02)*SR)]; y = zbp(y, hp, lp) if (hp or lp) else y; y = y[int((t-pre)*SR)-a:]; n = min(len(y), int((dur+pre)*SR)); y = y[:n]*np.minimum(1, np.arange(n)/max(1, pre*SR)); q = int(tail*n); y[n-q:] *= .5+.5*np.cos(np.pi*np.arange(q)/q)
        if rate != 1.0: y = np.interp(np.arange(0, n-1, rate), np.arange(n), y)
        return y/(np.abs(y).max()+1e-12)
def put(y, x, t, g=1.0, p=0.0):
    i = int(t*SR); x = pan(x, p) if x.ndim == 1 else x; j = max(0, -i); n = min(len(x)-j, len(y)-max(i, 0))
    if n > 0: y[max(i, 0):max(i, 0)+n] += x[j:j+n]*g
def putw(y, x, t, g=1.0, p=0.0):
    """like put, but placed by time as well as level (up to 0.6 ms between the ears), which is what makes a shower of small hits wide"""
    d = int(round(abs(p)*29)); z = pan(np.r_[x, np.zeros(d)], p*.85); far = 0 if p > 0 else 1; z[:, far] = np.r_[np.zeros(d), z[:len(z)-d, far]]; put(y, z, t, g)
def ticks(x, hp, num, ms, lead=.8, decay=5.0, snr=13):
    """isolated single impacts picked out of a dense recording"""
    h = zbp(x, hp, None, 3); e = np.sqrt(uniform_filter1d(h**2, 48).clip(0))[::48]; r = 20*np.log10(e/(median_filter(e, 101)+1e-7)+1e-9); pk, _ = signal.find_peaks(r, height=snr, distance=20); o = pk[np.argsort(-r[pk])[:num]]; L, a = int(ms*48), int(lead*48); C = [h[p*48-a:p*48-a+L] for p in o if p*48 > a and p*48+L < len(h)]; w = np.exp(-np.maximum(np.arange(L)-a, 0)/(decay*48))*np.minimum(1, np.arange(L)/24); return [c*w/np.abs(c*w).max() for c in C]

# ---------------------------------------------------------------- our car
CLICK, LETGO = .043, .120      # s: the paddle is at its stop this long before the gear changes, and is let go this long after it (fingers and paddles are animated to the same numbers)
def shifts(Q, lib, rng):
    """a gear change as an action. paddle: a real shift paddle and the crack of a sequential lever, left as recorded, then the paddle springing back. gearbox: one gear out, the next one in, the metal of the same race lever,
    placed in the hole the ignition cut leaves. kick: the jolt through the car: a blow in the chest, a knock in the floor, one rebound of the driveline, loose hardware answering"""
    n = Q["n"]; c_, y, k_ = (np.zeros((n+SR, 2)) for _ in range(3)); T4 = (16.091, 14.143, 10.670, 5.392, 12.612); clk = lib.cut("paddle_rs4", 10.691, .11, .008, 140, None, .6); rel = lib.cut("paddle_rs4", 7.595, .08, .008, 250, None, .6); hit = lib.cut("car_drop", 1.136, .16, .010, 34, 170, .8)
    rat = [(lib.full(k).mean(1), w) for k, w in (("rattle_lock", .5), ("rattle_screws", .3), ("rattle_runner", .45))]
    for i, (ts, a, b) in enumerate(Q["shifts"]):
        up = b > a; p = -.12 if up else -.42; crack = lib.cut("lever_wrc", T4[i % 5], .13, .005, 220, None, .75); out = lib.cut("lever_wrc", T4[(i+2) % 5], .05, .004, 260, 5200, .8, 1.10); go = lib.cut("lever_wrc", T4[(i+1) % 5], .13, .004, 120, 4200, .8, .80)
        put(c_, clk, ts-CLICK-.005, 1.25 if up else 1.10, p); put(c_, crack, ts-CLICK-.003, 1.10 if up else .95, p); put(c_, rel, ts+LETGO, .60, p); put(c_, lib.cut("lever_wrc", T4[(i+3) % 5], .03, .003, 1200, None, .8), ts+LETGO+.002, .30, p)
        put(y, out, ts-.021, .55, .06); put(y, go, ts+.003, 1.0, .05)
        put(k_, hit, ts+.012, 1.0, 0); put(k_, zbp(lib.cut("body_dirt", .081, .10, .006, 90, 420, .8, rng.uniform(.9, 1.05)), 90, 420), ts+.013, .62, 0); put(k_, hit, ts+.108, -.34, 0); d = np.arange(int(.17*SR))/SR
        for x, w in rat: j = int(rng.integers(int(.5*SR), len(x)-int(.7*SR))); z = zbp(x[j:j+len(d)], 900, 7500); put(k_, z/np.sqrt((z**2).mean())*np.minimum(1, d/.004)*np.exp(-d/.048), ts+.020+rng.uniform(0, .008), .075*w*(1.15 if up else 1.0), rng.uniform(-.55, .55))
    return c_[:n], y[:n], k_[:n]
def bangs(Q, lib, pops, rng):
    """the exhaust when drive comes back. Upshift: the crack of a real gear change recorded inside a cabin (AMG GT R), its front edge sharpened by an Aventador pop. Downshift: a McLaren or Aventador bark with the blip
    (cabin recordings were tried there too and sounded less like a gear change)"""
    y = np.zeros((Q["n"]+SR, 2)); sh = Q["shifts"]; k = 1 if len(sh) > 1 and sh[0][0] < 3 else 0      # the change at 1.5 s came last: drawn last, so that the older four keep the barks they had
    for ts, a, b in sh[k:]+sh[:k]:
        if b > a: x = lib.cut("amg_int", 7.566, .125, .014, 95, None, .72); put(y, np.tanh(2.2*x)/np.tanh(2.2), ts+.027, 2.6, 0); put(y, pops.get(rng, ("avt",)), ts+.024, 1.7, 0)
        else: put(y, pops.get(rng, ("570s", "avt")), ts-.030, 1.5, 0)
    return y[:Q["n"]]
def bugs(Q, ev, lib, rng):
    """wet, dull and small: a soft body bursting on laminated screen; harder at higher speed"""
    y = np.zeros((Q["n"]+SR, 2)); log = []
    for i, t in enumerate(ev.get("bug_hits", [])):
        r = rng.uniform(.90, 1.12); p = rng.uniform(-.28, .34); g = (.62, .54, .66, .66, .60)[i % 5]*(float(np.interp(t, Q["t"], Q["v"]))/62)**2
        put(y, lib.cut("splat_tomato", (1.632, 1.967)[i % 2], .13, .006, 170, 7000, .7, r), t-.002, g, p); put(y, lib.cut("splat_soft", .121, .10, .005, 180, 4200, .8, r), t, g*.55, p); put(y, lib.cut("splat_orange", .385, .12, .012, 700, 8000, .7, r), t+.006, g*.22, p); log.append(t)
    return y[:Q["n"]], log
SLIDE = ((11.504, .385), (11.568, .50), (11.616, .565), (11.736, .215), (11.784, -.235), (11.860, .03), (12.008, .64), (12.064, -.60))      # s, x: the eight wet clods that slide on for .35 s after they land ("moon" in cockpit_dirttex.py, start frames 288.6 ... 302.6)
def glass(Q, hits, lib, rng, rain=None, end=14.1):
    """dirt on the windscreen, heard from inside, one sound per landing in the list that also paints the dirt (glass_hits_r2.json): (hail) the specks under 3 mm as a dense real texture, gravel on glass, following their mass
    per film frame; (grit) one tick per grain; (clods) one lump of falling soil, left whole, per clod; (crumbs) what comes loose afterwards and rattles down the glass and over the cowl: a real slide of small pebbles, thinning out
    by itself. Recordings of real windscreen impacts were tried: they sound like breaking glass or a shot, so they are not used"""
    n = Q["n"]; t = Q["t"]; mk = lambda: np.zeros((n+SR, 2)); A, G, C_, R = mk(), mk(), mk(), mk(); hits = sorted(hits, key=lambda h: h[0]); T0 = np.array([h[0] for h in hits]); k0 = float(T0.min()); thick = k0+.14
    d = np.zeros(int(n/SR*100)+8)
    if rain:
        for u, N, _, m3 in rain: d[int(round(u*100))-2:int(round(u*100))+2] += m3/np.sqrt(max(N, 1))      # rms of N specks, each hitting with its mass
    else: d[:] = np.histogram(T0, np.arange(0, len(d)+1)/100)[0]
    d = gaussian_filter1d(d, 1.6); d = np.interp(np.arange(n)/480, np.arange(len(d)), d/np.percentile(d[d > d.max()*.2], 80)).clip(0, 1.4)
    x = lib.full("hail_glass"); i0 = int((k0-.05)*SR); L = min(n-i0, int(3.2*SR)); h = x[int(3.2*SR):int(3.2*SR)+L]; h = np.stack([zbp(h[:, c], 700, 9500) for c in range(2)], 1); A[i0:i0+L] = h/h.std()*(d[i0:i0+L])[:, None]
    bank = ticks(x.mean(1), 1500, 90, 22, decay=3.2)+ticks(lib.full("grit_drop").mean(1), 900, 60, 20, decay=3.2, snr=9)
    soil = [("soil_debris", a, b) for a, b in ((.045, .26), (.904, .20), (1.136, .30), (1.712, .24), (1.840, .26))]+[("rock_dirt", a, b) for a, b in ((.644, .30), (2.968, .28), (6.222, .30), (8.626, .30))]; nc = ns = 0; sm = lib.cut("splat_orange", .13, .38, .03, 450, 6000, .5, 1.0)      # a short wet smear
    for u, xx, yy, s, k in hits:
        p = float(np.clip(xx*1.05-.08, -.88, .88)); k = int(k)
        if k == 1: putw(G, bank[rng.integers(len(bank))], u, .34*(s/.004)**1.6*rng.uniform(.6, 1.3)*float(np.interp(u, [k0+1.35, k0+1.45, k0+2.0, k0+2.35], [1.0, 2.6, 3.2, 5.0])), p)      # late ones land in the open: single ticks
        elif k == 0: nm, a, b = soil[rng.integers(len(soil))]; r = float(np.clip((.016/max(s, .004))**.35, .78, 1.45))*rng.uniform(.93, 1.07); z = lib.cut(nm, a, b, .004, 150, 8500, .75, r); g = (max(s, .003)/.016)**1.15; putw(C_, z, u, 1.2*g, p); putw(C_, lib.cut("hood_land", (.75, 12.42, 19.68, 30.22)[rng.integers(4)], .08, .006, 120, 800, .85, 1.25*rng.uniform(.9, 1.12)), u-.002, .26*g, p*.7); nc += 1; j = [q for q in SLIDE if abs(u-q[0]) < .0025 and abs(xx-q[1]) < .05]; ns += len(j); [putw(C_, sm, u+.015, .75*g, p) for _ in j]
        elif k == 2: putw(G, lib.cut("splat_soft", .121, .05, .004, 500, 3800, .8, rng.uniform(.88, 1.16)), u, .17*(s/.03)**.5, p)
        else: putw(C_, lib.cut("body_dirt", .453, .07, .006, 120, 1400, .7, rng.uniform(.88, 1.16)), u, .60, p); putw(C_, lib.cut("grass_drag", .30, .10, .010, 700, 7000, .7), u, .22, p)
    sl = lib.full("pebble_roll"); a = thick+.62; m = int((end+.35-a)*SR); z = np.stack([zbp(sl[int(4.75*SR):int(4.75*SR)+m, c], 650, 9000) for c in range(2)], 1); m = len(z); q = a+np.arange(m)/SR; e = np.interp(q, [a, a+.40, a+1.1, end-.3, end+.3], [0, 1, 1.4, 2.1, 0]); lo = np.stack([zbp(z[:, c], None, 3400) for c in range(2)], 1); cowl = np.interp(q, [a+.8, a+1.6], [0, 1])[:, None]; R[int(a*SR):int(a*SR)+m] += (z*(1-.75*cowl)+lo*1.15*cowl)*e[:, None]/np.sqrt((z[:int(1.0*SR)]**2).mean())
    return dict(hail=A[:n], grit=G[:n], clods=C_[:n], crumbs=R[:n]), dict(landings=len(hits), clods=nc, slides=ns, specks=int(sum(q[1] for q in rain)) if rain else 0, first=round(k0, 2), last=round(float(T0.max()), 2))
def barrage(Q, hits, ev, lib, rng, total=2700):
    """the dirt the Porsche throws at us: (arches) stones and mud drumming on body, arches and floor, the layer that carries the moment; (singles) the lumps seen landing on the screen,
    each on its own; (grit) about 2,700 single grains as a light top; (crunch) our right wheels over the dirt on the road; (late) last crumbs rolling off. Timed by the simulated strikes"""
    n = Q["n"]; t = Q["t"]; T0 = np.sort(np.array(hits)[:, 0]); a, b = ev.get("lead_grass") or (T0[0]-.2, T0[0]+.6); mk = lambda: np.zeros((n+SR, 2)); G, A_, L_, K = (mk() for _ in range(4)); wave = lambda q: np.interp(q, [a+.17, a+.27, b+.15, b+.38, b+.52, b+1.10, b+1.35, b+1.95], [0, 1, 1, .35, .75, .75, .32, 0])
    def times(m, sd=.045): q = rng.choice(T0, 4*m)+rng.normal(.008, sd, 4*m); q = q[rng.random(4*m) < wave(q)]; return np.sort(q[:m])
    size = lambda m, med, s, lo, hi: np.clip(rng.lognormal(np.log(med), s, m), lo, hi)
    # grit: single grains picked out of real gravel and hail, plus the roar of crushed rock underneath
    bank = ticks(lib.full("grit_drop").mean(1), 900, 90, 20, decay=3.5, snr=9)+ticks(lib.full("hail_glass").mean(1), 1500, 60, 20, decay=3.0)+ticks(lib.full("crushed_mono")[int(.6*SR):int(17*SR)].mean(1), 900, 80, 24, decay=4.5, snr=8)
    q = times(total); sz = size(len(q), .0030, .60, .0012, .012)
    for u, s in zip(q, sz): putw(G, bank[rng.integers(len(bank))], u, .20*(s/.003)**.9, np.clip(rng.normal(.10, .62), -1, 1))
    dens = np.histogram(q, np.arange(0, n/SR+.011, .01))[0].astype(float); d = np.interp(np.arange(n)/480, np.arange(len(dens)), gaussian_filter1d(dens, 2.2)); d /= max(d.max(), 1e-9)
    st = lib.full("crushed_st"); j = int(a*SR); roar = np.zeros((n, 2)); off = 0
    for t0, sec in ((.75, 2.2), (7.2, 2.2)): seg = st[int(t0*SR):int((t0+sec)*SR)]; i = j+off; m = min(len(seg), n-i); f = np.minimum(1, np.minimum(np.arange(m), np.arange(m)[::-1])/(.06*SR))[:, None]; roar[i:i+m] += seg[:m]/seg.std()*f; off += int((sec-.06)*SR)
    G[:n] += zbp(roar, 700, 11000)*(.042*d**.8)[:, None]
    for u, g in ((T0[0]-.004, .8), (a+.47, 1.0), (a+.71, .9), (b+.62, .8), (b+.93, .7)): putw(G, lib.cut("grit_throw", .175, .30, .010, 350, None, .6, rng.uniform(.92, 1.08)), u, g*.85, rng.uniform(-.25, .5))      # whole handfuls
    # single lumps. Only the biggest lump of each cluster that is SEEN landing on the screen gets its own hit; the bodywork is left to the gravel layer below, which sounds more natural than any built-up hit
    hood = (.75, 12.42, 19.68, 30.22); log = []; gc = sorted((h[0], h[1], h[3]) for h in hits if h[4] == 0); hero = []
    for c in sorted(gc, key=lambda c: -c[2]):
        if c[2] > .012 and all(abs(c[0]-q[0]) > .045 for q in hero): hero.append(c)
    td = np.concatenate([lib.full("tile_debris")[int(t0*SR):int(t1*SR)].mean(1) for t0, t1 in ((.35, 1.35), (2.8, 4.3), (5.4, 8.8), (9.9, 14.8), (16.1, 19.2))]); slab = ticks(td, 130, 26, 170, lead=2.0, decay=48, snr=7)      # whole impacts of debris on a hard roof, left complete
    def lump(y, u, x, s, g):      # earlier versions stacked a shovel, a stone and a bonnet: each fine alone, but the sum did not sound like dirt
        r = float(np.clip((.018/s)**.35, .75, 1.3))*rng.uniform(.92, 1.08); z = slab[rng.integers(len(slab))]; z = np.interp(np.arange(0, len(z)-1, r), np.arange(len(z)), z); p = float(np.clip(x+.08, -.9, .95)); putw(y, z, u-.002, 1.6*g, p)
        putw(y, lib.cut("hood_land", hood[rng.integers(4)], .10, .008, 110, 700, .85, 1.15*rng.uniform(.9, 1.15)), u-.004, .30*g, p*.7)
        putw(y, lib.cut("mud_splat", .06, .10, .006, 300, 6000, .8, r), u+.002, .28*g, p)
    singles = []
    for u, x, s in sorted(hero): z = np.zeros((int(.30*SR), 2)); lump(z, .03, x, s, (s/.018)**.45); singles.append((float(u), z)); log.append((round(float(u), 3), round(float(1000*s))))
    # wheel arches and floor: low tok-tok-tok and the grind of gravel under the seat
    tk = [x for t0 in (.45, 5.6, 10.1, 16.3) for x in ticks(lib.full("tile_debris")[int(t0*SR):int((t0+3)*SR)].mean(1), 250, 14, 45, decay=11, snr=8)]; tk = [zbp(np.r_[np.zeros(96), c, np.zeros(400)], 130, 1700) for c in tk]; tk = [c/np.abs(c).max() for c in tk]
    for u, s in zip(times(330, .06), size(330, .007, .5, .003, .02)): putw(A_, tk[rng.integers(len(tk))], u+.02, .50*(s/.007)**.9, np.clip(rng.normal(.22, .55), -1, 1))
    x = lib.full("gravel_int").mean(1); x = zbp(x[int(9*SR):int(9*SR)+n], 110, 1500); x = x/x.std(); mod = np.clip(1+.55*nz(n, 8, 30, 71), .1, 3); A_[:n] += pan(x*mod, .12)*(.16*d**.7)[:, None]
    # our own right wheels through it: position decides
    s_ = Q["s"]; ls = np.interp([a, b], t, s_+Q["dist"]); w = np.clip((s_-ls[0]-6)/7, 0, 1)*np.clip((ls[1]+6-s_)/12, 0, 1); x = np.resize(lib.full("crushed_mono")[int(6.0*SR):int(10.5*SR)].mean(1), 2*n); x = np.interp(np.arange(n)*.74, np.arange(len(x)), x); x = zbp(x, 160, 4200); x = x/x.std(); K[:n] += pan(x*w*np.clip(1+.5*nz(n, 12, 40, 73), .1, 3), .48)*.30
    # late: the last crumbs rolling and sliding off, taken whole from the end of real gravel drops (single metallic pings were tried: they sounded pasted on)
    for k, (t0, u, d_, g, w) in enumerate(((9.35, b+.85, .75, 1.0, 1.0), (11.2, b+1.30, .55, .9, -1.0), (17.6, b+.22, .45, .5, 1.0))): seg = zbp(st[int(t0*SR):int((t0+d_)*SR)], 350, 10000); f = np.minimum(1, np.minimum(np.arange(len(seg)), np.arange(len(seg))[::-1])/(.09*SR))[:, None]; seg = seg/np.sqrt((seg**2).mean())*f*.22*g; put(L_, seg[:, ::int(w)] if w < 0 else seg, u)
    return dict(grit=G[:n], arches=A_[:n], crunch=K[:n], late=L_[:n]), singles, log
def thumps(Q, lib, rng):
    """what the seat of the pants feels: chassis thumps on the peaks of the same vibration that shakes the camera, plus a 26-75 Hz shake bed that follows it"""
    n = Q["n"]; y = np.zeros((n+SR, 2)); v = Q["vib"]; v = v/np.median(v); pk, _ = signal.find_peaks(v[::48], height=1.55, distance=70); log = []; G = [("car_drop", 1.136), ("car_drop", 1.515), ("car_drop", 1.850), ("body_dirt", .081)]
    for i in pk:
        t = i/1000; a = float(v[i*48]); nm, u = G[rng.integers(4)]; g = min(3.2, 1.05*(a-1.05)**.9)*(.75+.25*Q["v"][i*48]/60); put(y, lib.cut(nm, u, .15, .010, 30, 150, .7, rng.uniform(.85, 1.2)), t-.006, g, 0); put(y, lib.cut("stones_impact", 7.334, .07, .006, 160, 900, .7, rng.uniform(.9, 1.2)), t, g*.16, rng.uniform(-.4, .4)); log.append((round(t, 2), round(g, 2)))
    b = lib.full("bumps_int"); b = zbp(b.mean(1), 38, 85, 3); e = np.sqrt(uniform_filter1d(b**2, SR//2))+1e-6; b = (b/e)[:n] if len(b) > n else np.resize(b/e, n); env = gaussian_filter1d(v[::48], 9); env = np.interp(np.arange(n)/48, np.arange(len(env)), env); bed = b*(env**1.6)*(Q["v"]/65)**1.3*(1+.9*np.clip(Q["az"], 0, 1.1)); return y[:n], np.stack([bed, bed], 1), log
def scrape(Q, lib, rng):
    """floor kissing the road at the bottom of the compression"""
    n = Q["n"]; y = np.zeros((n+SR, 2)); a = gaussian_filter1d(Q["az"][::48], 12); pk, _ = signal.find_peaks(a, height=.82, distance=160); log = []
    for j, i in enumerate(pk[np.argsort(-a[pk])][:3]): g = float(np.clip((a[i]-.72)/.38, .15, 1)); d = .20+.16*g; put(y, lib.cut("car_scrape", (1.86, 2.20, 3.38)[j], d, .03, 160, 7500, .6, rng.uniform(.9, 1.1)), i/1000-.07, .60*g, rng.uniform(-.3, .3)); log.append((round(i/1000, 2), round(g, 2)))
    return y[:n], log

# ---------------------------------------------------------------- the driver
def driver(Q, ev, lib, rng):
    """breath through a cracked visor, held under load; a short startled gasp just before the first lumps land (he sees it coming), a long exhale once it is over; suit, belts, seat and helmet moving with the load"""
    n = Q["n"]; t = Q["t"]; br, mv, hv = (np.zeros((n+2*SR, 2)) for _ in range(3)); log = []; P = -.40; G = np.hypot(Q["ax"], np.hypot(Q["ay"], np.maximum(Q["az"], 0))); gr = ev.get("lead_grass"); tg = gr[0]+.135 if gr else None; te = (ev.get("kerb") or [0, tg+2.4 if tg else 0])[1]+.24 if gr else None
    exs = [("breath_grunt", a, d) for a, d in ((.90, .42), (3.72, .50), (8.72, .42), (10.40, .46), (16.62, .40))]; ins = [("breath_mask", a, d) for a, d in ((.41, .19), (.97, .22), (1.58, .22), (2.18, .22))]; q = .30; mode = "ex"; last = -9
    voice = lambda x: bp(x, 190, 4200)+.55*bp(x, 380, 1150, 1)      # shell and padding: chest and mid survive, top is dulled, the cracked visor leaks a little
    while q < n/SR-.4:
        if tg and tg-1.0 < q < te: q = te; mode = "ex*"; continue
        if mode.startswith("ex") and mode != "ex*" and G[int(q*SR)] > 1.10: q += .03; continue            # braced: breath held through the load
        nm, a, d = (exs if mode.startswith("ex") else ins)[rng.integers(5 if mode.startswith("ex") else 4)]; r = rng.uniform(.94, 1.06)*(.80 if mode == "ex*" else 1.0); x = lib.cut(nm, a+.02, d, .02, 160, None, .6, r); x = x/np.sqrt((x**2).mean()); g = {"ex": .12, "in": .08, "ex*": .27}[mode]; put(br, voice(x), q, g, P); log.append((round(q, 2), mode)); q += len(x)/SR+(.06 if mode.startswith("ex") else .20)+rng.uniform(0, .16); mode = "in" if mode.startswith("ex") else "ex"
    if tg: x = lib.cut("gasp_owen", .215, .30, .015, 170, None, .35, .97); x = x/np.sqrt((x**2).mean()); put(br, voice(x), tg, .46, P); log.append((round(tg, 2), "gasp"))
    # load changes -> belts and seat; arms -> suit; both as rate of change, 1-9 Hz
    rate = lambda x: np.abs(np.gradient(gaussian_filter1d(x[::48], 16))*1000); J = rate(Q["ax"])+rate(Q["ay"])+.6*rate(Q["az"]); A = rate(Q["steer"]); up = lambda c: np.interp(np.arange(n)/48, np.arange(len(c)), c); J = up(gaussian_filter1d(1.25*np.tanh(J/11.0), 22)); A = up(gaussian_filter1d(np.clip(A/70., 0, 1.5), 20)); hold = np.clip((G-.7)/.8, 0, 1)
    def loop(k, a, b, hp, lp, seed, rate_=1.0): x = lib.full(k).mean(1)[int(a*SR):int(b*SR)]; x = zbp(x, hp, lp); e = np.sqrt(uniform_filter1d(x**2, SR//4))+1e-5; x = np.clip(x/e, -6, 6); return x[((np.arange(n)*rate_)+np.random.default_rng(seed).integers(len(x))).astype(int) % len(x)]
    creak = loop("creak_biker", 2.7, 4.1, 350, 6000, 1, .85)*.8+loop("creak_leather", 32.6, 36.2, 500, 7000, 2, .9)*.5; belt = loop("belt_s2000", 2.0, 14.0, 500, 8000, 3); suit = loop("gear_army", .3, 30.0, 300, 7000, 4)
    mv[:n] += pan(creak*(J**1.5*.75+hold*J*.5), P+.05)*.17+pan(belt*J**1.3, P-.1)*.13+pan(suit*(A**1.2*.8+J**1.2*.6), P)*.10
    # helmet shell on the head restraint: at hard vibration, when the brakes bite and at the startle
    kn = [(float(i)/1000, .30*min(2, float(Q["vib"][i*48]/np.median(Q["vib"]))-1.2)) for i in signal.find_peaks(Q["vib"][::48]/np.median(Q["vib"]), height=1.75, distance=90)[0]]+([(tg+.03, .34), (tg+.42, .40)] if tg else [])
    for a, g in kn: put(hv, lib.cut("body_dirt", .453, .06, .006, 130, 1500, .7, rng.uniform(1.0, 1.3)), a+.012, g, P); put(hv, lib.cut("lever_wrc", 5.667, .02, .003, 1500, 6000, .7, rng.uniform(.7, .9)), a+.013, g*.16, P)
    if tg: put(hv, lib.cut("cloth_shake", .14, .30, .05, 200, 6500, .5), tg+.02, .42, P)
    return br[:n], mv[:n], hv[:n], log

# ---------------------------------------------------------------- the Porsche on the grass
def grass_mod(Q, ev):
    """its engine while two wheels are on wet turf: a short flare as the loaded rear wheel lets go, then hop and flutter with the throttle shut, a dip, and the bite when it comes back"""
    gr = ev.get("lead_grass"); n = Q["n"]; t = Q["t"]
    if not gr: return np.zeros(n), np.ones(n), np.zeros(n), np.zeros(n)
    a, b = gr; r = np.interp(t, [a, a+.08, a+.19, a+.31, a+.46, b-.03, b+.05, b+.10, b+.20, b+.34], [0, 260, 640, 80, -330, -260, 60, 230, 130, 0]); on = win(t, a, b, .05); hop = nz(n, 9, 17, 21); r = r+on*hop*105; am = db(on*(2.6*hop+1.6*nz(n, 22, 45, 22))); load = np.interp(t, [a-.06, a, a+.17, a+.24], [0, .75, .95, 0])*(t > a-.06)*(t < a+.24); return r, am, load, on
def grass_noise(Q, ev, lib, rng):
    """turf ripping under the right-hand wheels, the wheels dropping off and climbing back on, clods in its arches, then the tyres catching"""
    gr = ev.get("lead_grass"); n = Q["n"]; y = np.zeros(n+SR); t = Q["t"]
    if not gr: return y[:n], y[:n]
    a, b = gr; g = np.clip(Q.get("grass_f", 0)*.45+Q.get("grass_r", 0)*.75, 0, 1.2) if "grass_r" in Q else win(t, a, b, .03); g = gaussian_filter1d(g[::48], 6); g = np.interp(np.arange(n)/48, np.arange(len(g)), g); i0 = int((a-.05)*SR); L = int((b-a+.55)*SR); rip = np.zeros(n)
    for k, (nm, t0, r, w) in enumerate((("dirt_skids", 9.2, 1.0, 1.0), ("dirt_skids", 23.6, .72, .8), ("dirt_skid2", 3.0, 1.12, .7))): x = zbp(lib.full(nm).mean(1)[int(t0*SR):int((t0+3.0)*SR)], 70, 9000); x = x/x.std(); x = np.interp(np.arange(0, L)*r, np.arange(len(x)), x); rip[i0:i0+L] += x[:max(0, min(L, n-i0))]*w
    hop = 1+.65*nz(n, 9, 26, 31)+.35*nz(n, 28, 60, 32); tail = g+.16*np.exp(-np.maximum(t-b, 0)/.16)*(t > b); rip = rip*np.clip(hop, .08, 3)*tail*(1+.25*win(t, a+.25, b-.1, .1)); ru = lib.full("grass_rustle").mean(1)[int(20*SR):int(20*SR)+n]; ru = zbp(ru, 1500, 9000); rip += ru/ru.std()*tail*.35
    for u, gg, sp in ((a, 9.0, 1.0), (a+.052, 11.0, .9), (a+.21, 4.5, 1.2), (a+.36, 6.0, 1.05), (a+.50, 4.5, 1.15), (a+.63, 5.0, 1.0), (b-.045, 9.0, .95), (b+.004, 12.0, .85)): put_m = lib.cut("body_dirt", .081, .11, .006, 60, 1500, .7, sp*rng.uniform(.95, 1.05)); q = int(u*SR); y[q:q+len(put_m)] += put_m*gg; c = lib.cut("car_drop", .496, .12, .008, 70, 900, .7, sp); y[q:q+len(c)] += c*gg*.8
    arch = ticks(lib.full("pebbles")[:, 0], 700, 60, 18, decay=3.5)
    for u in a+.06+np.sort(rng.beta(1.6, 1.8, 150))*(b-a+.45): q = int(u*SR); c = arch[rng.integers(len(arch))]; y[q:q+len(c)] += c*rng.lognormal(np.log(.8), .6)
    # catch: tail swings back across wet asphalt
    sk = lib.full("skid_wet").mean(1)[int(17.6*SR):int(20.8*SR)]; sk = zbp(sk, 450, 5500); sk = sk/sk.std(); yaw = np.abs(Q["lead_yaw"]) if "lead_yaw" in Q else np.zeros(n); e = np.clip(np.degrees(yaw)/4.0, 0, 1)*np.clip((t-b+.03)/.05, 0, 1)+.45*np.clip(np.degrees(yaw)/8, 0, 1)*win(t, a+.1, b, .1); e = gaussian_filter1d(e[::48], 8); return (rip*1.0+y[:n]), sk[(np.arange(n)*1.08).astype(int) % len(sk)]*np.interp(np.arange(n)/48, np.arange(len(e)), e)
