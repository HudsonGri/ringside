"""Wet road (mix v5): what tyres do with water, heard inside the car. Every sound is cut from a real recording; data/wetness.json drives it.
hiss     tyres on wet asphalt: whole swells out of real cars passing on wet roads, laid over each other, louder where the film under our wheels is thicker.
         The swells are kept as recorded: evened out, the same recordings turn into static (checked with a listening model)
arches   water thrown against liners and floor: splashes of real water jets, pitched down, cut off by the bodywork
puddles  every puddle our wheels cross, at the film time given in the table, front wheels first, rear wheels 2.7 m later, left or right; long water, long sheet
spray    the car ahead: its tyres in the same puddles, heard through our screen from where it is, and its mist ticking on our glass
All functions return stereo at 48 k. Table: s, w (0 dry, .8 closed film, 1 standing water), puddles [[s, "L"/"R"/"both", length m]], t_ours, t_porsche (film time at the front wheels or null)"""
import os, json, numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d, gaussian_filter1d
import sound_fx as X
SR = 48000; db = lambda x: 10**(np.asarray(x)/20)
BASE = 2.70      # m, wheelbase
SIDE = {"L": -1, "R": 1, "both": 0}
SHAPE_T, SHAPE_W = [0, 10.2, 11.2, 12], [.76, .80, .15, .02]      # only if there is no table
GAIN_W, GAIN_DB = [0, .05, .20, .45, .70, .85, 1.0], [-60, -38, -20, -9, -2.5, 0, 3.5]      # how loud a water film is: hardly anything on damp tarmac, steep until the film closes
def table(f, Q):
    """wetness under our wheels and under the Porsche's on the 48 k time line, puddles as (time, side, length) for both cars"""
    t, s = Q["t"], Q["s"]; v = np.maximum(Q["v"], 5); end = t[-1]-.3
    if not (f and os.path.exists(f)): return np.interp(t, SHAPE_T, SHAPE_W), np.interp(t+Q["dist"]/v, SHAPE_T, SHAPE_W), [(2.1, -1, 9.), (7.4, 1, 9.), (9.0, 0, 12.)], [], dict(source="built-in shape")
    j = json.load(open(f)); a, w = np.array(j["s"], float), np.clip(np.array(j["w"], float), 0, 1); W, Wl = np.interp(s, a, w), np.interp(s+Q["dist"], a, w); P, PL = [], []
    for i, (p, side, L) in enumerate(j.get("puddles", [])):
        by = (j.get("crossed_by") or ["both"]*999)[i]; to = j["t_ours"][i] if "t_ours" in j else (float(np.interp(p, s, t)) if by != "porsche" and s[0] < p < s[-1] else None); tp = j["t_porsche"][i] if "t_porsche" in j else None
        if to is not None and 0 < to < end: P.append((float(to), SIDE.get(side, 0), float(L)))
        if tp is not None and 0 < tp < end: PL.append((float(tp), SIDE.get(side, 0), float(L)))
    return W, Wl, sorted(P), sorted(PL), dict(source=os.path.basename(f), puddles_ours=len(P), puddles_porsche=len(PL), mean_wetness={f"{q}-{q+2} s": round(float(W[(t >= q) & (t < q+2)].mean()), 2) for q in range(0, 17, 2)})
def carried(W, Q, t0, L=16.0):
    """after t0: the tread carries water on from the last wet strip for some 16 m (the figure world_trackgeo.py uses for the tyre marks), so a drier patch of a few metres thins the hiss on a damp road but does not cut it"""
    s, w = Q["s"][::48], W[::48].copy(); d = np.exp(-np.maximum(np.diff(s, prepend=s[0]), 0)/L)
    for i in range(1, len(w)): w[i] = max(w[i], w[i-1]*d[i])
    w = np.maximum(w, .85*uniform_filter1d(w, 1000)); w = np.interp(np.arange(len(W)), np.arange(len(w))*48, w); k = np.clip((Q["t"]-t0)/.4, 0, 1); return W*(1-k)+np.maximum(w, W)*k
def fir_db(f_, d, taps=2047): f = np.linspace(0, SR/2, 4097); return signal.minimum_phase(signal.firwin2(taps, f, db(np.interp(np.log2(np.maximum(f, 1)), np.log2(f_), d)), fs=SR), method="homomorphic", half=False)
BODY_F, BODY_D = [60, 200, 350, 600, 1000, 1700, 2800, 4500, 7000, 10000, 14000, 20000], [-40, -28, -17, -10, -6, -3, 0, 1, 0, -5, -14, -34]      # stripped car, plastic windows: the top comes in, the bottom belongs to the engine. The airy top (8-12 kHz) is what makes it read as wet: 2 dB less there and it does not
PASS = {"wet_ren14": (9.35, 1.15, .40), "wet_ren12": (10.15, .95, .26), "wet_by": (2.30, .80, .20), "wet_slush11": (5.42, .42, .14)}      # loud part of each pass: centre, half width, share
def swells(lib, n, seed, rate=3.0, att=.25, dec=.45, spread=2.5):
    r = np.random.default_rng(seed); o = np.zeros(n+4*SR); K = list(PASS); p = np.array([PASS[k][2] for k in K]); src = {}; h = fir_db(BODY_F, BODY_D); t = 0.
    for k in K: c, w, _ = PASS[k]; x = lib.full(k).mean(1)[int((c-w)*SR):int((c+w)*SR)]; x = signal.fftconvolve(X.zbp(x, 120, None), h, "same"); m = len(x); src[k] = x/np.sqrt((x[m//4:3*m//4]**2).mean())
    while t < n/SR+1.2:
        t += r.exponential(1/rate); x = src[K[r.choice(len(K), p=p/p.sum())]]; a, d = att*r.uniform(.6, 1.6), dec*r.uniform(.6, 1.6); L = min(len(x), int((a+3*d)*SR)); i = int(r.integers(0, max(1, len(x)-L))); q = np.arange(L)/SR; e = np.sin(.5*np.pi*np.clip(q/a, 0, 1))**2*np.exp(-np.maximum(q-a, 0)/d)*np.clip((L-np.arange(L))/(.06*SR), 0, 1); u = int(t*SR); z = x[i:i+L]*e*db(r.normal(0, spread)); m = min(L, len(o)-u)
        if m > 0: o[u:u+m] += z[:m]
    y = o[SR:SR+n]; return y/y.std()
def hiss(Q, W, lib, seed=61):
    n = Q["n"]; g = db(np.interp(gaussian_filter1d(W, .012*SR), GAIN_W, GAIN_DB))*(Q["v"]/66.0)**1.5; a, b, c = (swells(lib, n, seed+k) for k in range(3)); y = np.stack([a+.45*c, b+.45*c], 1)/1.0966
    return y*g[:, None]
def arches(Q, W, lib, seed=71):
    n = Q["n"]; x = lib.full("water_squirts"); y = np.zeros((n, 2)); v = Q["v"]/66.0
    for c in (0, 1):
        for j, (t0, r, g) in enumerate(((2.0+7*c, .58, 1.0), (24.0+9*c, .47, .8))): z = x[int(t0*SR):int((t0+(n/SR)*r+1)*SR), c]; z = np.interp(np.arange(n)*r, np.arange(len(z)), z); z = X.zbp(z, 130, 1500, 2); z = z/z.std(); y[:, c] += z*g*np.clip(1+.60*X.nz(n, 3, 14, seed+4*c+j)+.25*X.nz(n, 14, 45, seed+20+4*c+j), .06, 3.2)
    return y/y.std()*(db(np.interp(gaussian_filter1d(W, .02*SR), GAIN_W, np.array(GAIN_DB)*1.25))*v**2.2)[:, None]
def splash(lib, rng, L, v, wide=1.0):
    """one wheel through standing water: the sheet as recorded on a real puddled road, a slap of water at its front edge, drops falling back; L metres long"""
    d = float(np.clip(L/max(v, 20), .03, .30)); m = int((d+.62)*SR); y = np.zeros(m); t = np.arange(m)/SR; sl = lib.full("wet_slush11").mean(1); a = float(rng.uniform(4.98, 5.20)); s = np.resize(X.zbp(sl[int(a*SR):int((a+.78)*SR)], 170, None), m); s = s-.72*X.zbp(s, 200, 1300, 1); s = s/np.sqrt((s**2).mean()); y += s*np.clip(t/.010, 0, 1)*np.where(t < d, 1, np.exp(-(t-d)/.13))*.50
    def add(x, u, g): i = int(u*SR); k = min(len(x), m-i); y[i:i+k] += x[:k]*g
    b = lib.full("water_blow").mean(1)[int(.075*SR):int(1.0*SR)]; b = X.zbp(b, 110, None); b = np.interp(np.arange(0, len(b)-1, float(rng.uniform(.85, 1.15))), np.arange(len(b)), b); b = b/np.abs(b).max()*np.minimum(1, np.arange(len(b))/(.003*SR)); add(b*np.minimum(1, np.arange(len(b))[::-1]/(.2*SR)), .001, 1.5*wide)
    if L > 6: w = lib.full("water_sheet").mean(1)[int(float(rng.uniform(.95, 1.15))*SR):int(1.9*SR)]; w = X.zbp(w, 200, None); w = w/np.sqrt((w**2).mean()); e = np.clip(np.arange(len(w))/(.02*SR), 0, 1)*np.minimum(1, np.arange(len(w))[::-1]/(.35*SR)); add(w*e, .02, .30)
    add(lib.cut("car_drop", 1.515, .12, .006, 45, 260, .8, float(rng.uniform(.95, 1.15))), 0, .55); return y
def weight(L): return float(np.clip((L/7.0)**.55, .35, 1.45))      # a car's length of water is a splash, a hand's width only a swell
def puddles(Q, P, lib, seed=81):
    n = Q["n"]; y = np.zeros((n+SR, 2)); rng = np.random.default_rng(seed); log = []
    for t, side, L in P:
        v = float(np.interp(t, Q["t"], Q["v"])); g = weight(L)*(v/66.0)**1.5
        for dt, ga, w in ((0., 1.0, .72), (BASE/v, .66, .60)):
            for sd in ((-1, 1) if side == 0 else (side,)): X.putw(y, splash(lib, rng, L, v), t+dt+(float(rng.uniform(0, .008)) if side == 0 else 0), g*ga*(.74 if side == 0 else 1), w*sd)
        log.append((round(t, 2), {-1: "L", 0: "both", 1: "R"}[side], L, round(g, 2)))
    return y[:n], log
def spray(Q, Wl, PL, lib, seed=91):
    """the car ahead: the hiss of its tyres and its splashes (they reach us dist/c later), and the mist it leaves on our screen"""
    n = Q["n"]; v = Q["v"]/66.0; far = np.clip(11.0/np.maximum(Q["dist"], 6), 0, 1.7)**1.3; rng = np.random.default_rng(seed); g = db(np.interp(gaussian_filter1d(Wl, .012*SR), GAIN_W, GAIN_DB))
    h = X.zbp(swells(lib, n, seed+1, 3.4, .22, .40), 420, 5200)*g*v**2*far; sp = np.zeros((n+SR, 2))
    for t, side, L in PL: vv = float(np.interp(t, Q["t"], Q["v"])); d = float(np.interp(t, Q["t"], Q["dist"])); X.put(sp, X.zbp(splash(lib, rng, L, vv, .6), 350, 5000), t+d/343., weight(L)*(vv/66)**1.5*min(1.7, 11/d)**1.3, .20+.06*side)
    x = lib.full("drops_window"); a = x[int(6*SR):int(6*SR)+n]; a = np.stack([X.zbp(a[:, c], 1100, 8500) for c in (0, 1)], 1); near = np.clip((19-Q["dist"])/8.5, 0, 1); drops = a/a.std()*(g*near**1.1*v**1.5*np.clip(1+.55*X.nz(n, 1.2, 6, seed), .12, 2.6))[:, None]
    return X.pan(h, .20)+sp[:n]*.9, drops
