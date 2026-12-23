"""Sound of the behind-the-scenes reel: 54.6 s at 125 bpm (12 pictures per beat). S1, S11 and S12 are the film's own mix; everything between is built from the film's stems and from real recordings (sources: sound_fetch.py, notes/sound.md).
usage: sound_reel.py OUTDIR --work WORKDIR [--film audio/v6] [--cuts cuts.json] [--only S2,S3] [--level layer=dB ...]
Picture and sound share one time line: T(shot, beat). Slow motion and the frozen moment read the film's stems along the picture's own time curve. Tuned parts (drone, metal rings, rubbed glass, pump) are brought to
the harmonic series of our V12 at the moment the film returns (8098 rpm: one engine cycle = 67.5 Hz, U = half of that), so the whole reel leans towards that engine note."""
import sys, os, json, argparse, numpy as np, soundfile as sf
from scipy import signal
from scipy.ndimage import uniform_filter1d, gaussian_filter1d, median_filter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sound_track as TR, sound_engine as E, sound_cabin as C, sound_fx as X, sound_wet as WT, sound_mix as M
SR, FPS, BT = 48000, 25, .48; U = 8098/240.0; db = lambda x: 10**(np.asarray(x)/20); zbp = X.zbp; fir, filt = M.fir, M.filt
# reel pictures, counted from 1, first and last
CUTS = dict(S1=(1, 141), S2=(142, 381), S3=(382, 453), S4=(454, 549), S5=(550, 669), S6=(670, 765), S7=(766, 849), S8=(850, 945), S9=(946, 1005), S10=(1006, 1077), S11=(1078, 1197), S12=(1198, 1308), BLACK=(1309, 1366))
FILM = dict(S1=143, S7=200, S8=280, S9=286, S11=161, S12=281)      # film picture on the first picture of the shot
SLOW = dict(S1=1., S7=1., S8=1/8, S9=1/2, S11=1., S12=1.)
STOP6, FIVE6 = 718, 755      # reel pictures of S6: the paddle reaches its stop (film 6.987 s, one seventh speed); the rev counter, which the camera has reached by then, flips from 4 to 5 and its needle drops (the display follows five film pictures late)
SILENT = 1355      # from here on the black is silent
def P(n): return (n-1)/FPS      # start of reel picture n
def T(k, b=0.): return (CUTS[k][0]-1)/FPS+b*BT
def pic(k, t): return (np.asarray(t)-T(k))*FPS+1      # picture of the shot, counted from 1
# measured from the locked picture: camera paths and wipes in cloud/reel.py and cloud/reel_build.py, the flight in scripts/reel_front.py, the helmet film picture by picture
DRONE = dict(n=(229, 241, 249, 264, 280, 297, 312), v12=(18.4, 18.8, 19.7, 20.8, 19.2, 16.1, 13.4), cup=(17.2, 17.0, 19.0, 25.0, 28.3, 27.5, 28.0), high=(17, 17, 19.3, 19.4, 10.4, 7.5, 5.5), behind=(0, 0, .05, .45, .9, 1, 1))      # pictures of S2+S3; metres from the drone to each exhaust, its height, how far it has come round behind the cars
FRONT4, DONE4, FLY4 = 37, 73, (3672., 95.)      # S4: the finished world overtakes the camera, is complete; track position of its first picture (m) and speed (m/s)
CAM7 = dict(n=(1, 26, 54, 84), exhaust=(1.63, 1.95, 2.6, 3.03), wheel=(1.1, 1.85, 3.0, 3.9), back=(2.05, 2.7, 4.05, 5.1))      # S7: metres from the camera to the Porsche's exhaust and rear wheel, and behind its middle
PASS9 = dict(at=40, near=2.0, speed=30., pitch=.68)      # S9: the Porsche's rear wheel is at the lens on picture 40; closest distance (m); closing speed (m/s of film time; the real one is 10, too slow to be heard as a pass); how fast the recordings run (at the picture's own .5 both cars sound like trucks)
OURS9 = dict(n=(1, 12, 24, 34, 42, 50, 60), nose=(15.5, 13.0, 10.4, 8.3, 6.7, 5.2, 3.5), side=(.45, .40, .22, .12, .05, .02, 0))      # our car from the same camera: metres to its nose, direction
WIPES11, HALF11 = (25, 49, 73, 97), 5      # S11: pictures on which a wipe is in the middle, half its length; the line runs from left to right
def END(k): return CUTS[k][1]/FPS
def ft(k, t):
    """film time shown (and heard) at reel time t"""
    t = np.asarray(t, float); x = t-T(k)
    if k in FILM: return (FILM[k]-1)/FPS+x*SLOW[k]
    if k == "S6": return 7.03-X.CLICK+(t-(STOP6-1)/FPS)/7
    if k in ("S2", "S3"):      # one move: runs down over one beat to film picture 290, stands, runs up again over the last beat of S2 to picture 296
        x = t-T("S2"); y = t-(T("S3")-BT); s = 289/FPS; return np.where(x < BT, s-BT/2+x-x*x/(2*BT), np.where(y < 0, s, np.where(y < BT, s+np.maximum(y, 0)**2/(2*BT), s+BT/2+y-BT)))

# ---------------------------------------------------------------- tools
N = 0
def new(): return np.zeros((N+8*SR, 2))
def rd(x, pos):
    """read x (mono or stereo) at fractional sample positions"""
    pos = np.asarray(pos, float); ok = ((pos > 2) & (pos < len(x)-4)).astype(float); p = np.clip(pos, 2, len(x)-4); return E.cubic(x, p)*ok if x.ndim == 1 else np.stack([E.cubic(x[:, c], p)*ok for c in range(x.shape[1])], 1)
def add(y, x, t, g=1., p=0., wide=False):
    """x (its time zero at reel time t) into y"""
    (X.putw if wide and x.ndim == 1 else X.put)(y, x, t, g, p)
KB1, KA1 = [1.53512485958697, -2.69169618940638, 1.19839281085285], [1, -1.69065929318241, .73248077421585]; KB2, KA2 = [1., -2., 1.], [1, -1.99004745483398, .99007225036621]
def kw(x): return signal.lfilter(KB2, KA2, signal.lfilter(KB1, KA1, x, axis=0), axis=0)
def loud(x, w=.4):
    """momentary loudness curve (LUFS, window w) every 10 ms"""
    y = kw(x if x.ndim == 2 else np.stack([x, x], 1)); return -.691+10*np.log10(uniform_filter1d((y**2).sum(1), int(w*SR))[::480]+1e-12)
def fit(x, L, a=None, b=None, w=.4, q=100):
    """bring x to L LUFS: its loudest window (q=100), or a percentile q of the loudness between a and b seconds"""
    e = loud(x, w); e = e[int((a or 0)*100):int(b*100) if b else None]; return x*db(L-np.percentile(e, q))
def ramp(t, pts):
    """piecewise curve through (time, value), eased"""
    a, v = np.array([p[0] for p in pts], float), np.array([p[1] for p in pts], float); i = np.clip(np.searchsorted(a, t, "right")-1, 0, len(a)-2); u = np.clip((t-a[i])/np.maximum(a[i+1]-a[i], 1e-9), 0, 1); return v[i]+(v[i+1]-v[i])*u*u*(3-2*u)
def env(n, a, d=0., curve=1.): t = np.arange(n)/SR; e = np.clip(t/max(a, 1e-5), 0, 1); e = e*e*(3-2*e); return e*(np.exp(-np.maximum(t-a, 0)/d) if d else 1.)**curve
def edges(x, a=.004, b=.02): n = len(x); w = np.minimum(1, np.arange(n)/(a*SR))*np.minimum(1, np.arange(n)[::-1]/(b*SR)); w = .5-.5*np.cos(np.pi*w); return x*(w[:, None] if x.ndim == 2 else w)
def sweep(x, cut, kind="lp", o=2):
    """low- or high-pass whose corner follows cut (Hz, per sample): a bank of fixed filters, cross-faded, so nothing whistles"""
    F = np.geomspace(40, 20000, 24); u = np.interp(np.log(np.clip(cut, 41, 19000)), np.log(F), np.arange(len(F))); y = np.zeros_like(x, float); lo, hi = int(u.min()), min(len(F)-1, int(np.ceil(u.max())))
    for i in range(lo, hi+1): w = np.clip(1-np.abs(u-i), 0, 1); y += X.bp(x, None, F[i], o)*(w[:, None] if x.ndim == 2 else w) if kind == "lp" else X.bp(x, F[i], None, o)*(w[:, None] if x.ndim == 2 else w)
    return y
class Lib(X.Lib):
    """recordings of the film and of the reel; hit(): one event, cut so that its attack is at a known place"""
    def __init__(s, dirs): s.dirs, s.c = dirs, {}
    def full(s, k):
        if k not in s.c: s.c[k] = TR.load([f"{d}/{k}{e}" for d in s.dirs for e in (".flac", ".wav") if os.path.exists(f"{d}/{k}{e}")][0])[0].astype(float)
        return s.c[k]
    def attack(s, k, t, r=.05):
        x = s.full(k).mean(1); i = max(0, int((t-r)*SR)); y = x[i:int((t+r)*SR)]; e = uniform_filter1d(y**2, 48)+1e-12; d = np.log(e[96:]/e[:-96])*np.sqrt(e[96:]); return (i+int(d.argmax())+72)/SR
    def hit(s, k, t, dur, hp=None, lp=None, rate=1., tail=.6, pre=.006, snap=True, stereo=False):
        """-> samples (peak 1), seconds from their start to the attack"""
        t = s.attack(k, t) if snap else t; x = s.full(k); x = x[:, :2] if stereo and x.shape[1] > 1 else x.mean(1); a = max(0, int((t-pre-.06)*SR)); y = x[a:int((t+dur+.05)*SR)]; y = zbp(y, hp, lp) if hp or lp else y; y = y[int((t-pre)*SR)-a:]; n = min(len(y), int((dur+pre)*SR)); y = y[:n]
        w = np.minimum(1, np.arange(n)/max(1, pre*.8*SR)); q = max(1, int(tail*n)); w[n-q:] *= .5+.5*np.cos(np.pi*np.arange(q)/q); y = y*(w[:, None] if y.ndim == 2 else w); y = rd(np.r_[y, np.zeros((8,)+y.shape[1:])], np.arange(0, n-1, rate)) if rate != 1 else y; return y/(np.abs(y).max()+1e-12), pre/rate
def at(y, h, t, g=1., p=0., wide=False): add(y, h[0], t-h[1], g, p, wide)      # attack exactly at reel time t
def room(lib, key, shots, dur=2.6, skip=.0, flat=.65, seed=0):
    """impulse response of a real place: a single shot fired there, its own colour partly taken out, noise floor faded. One shot per ear for mono recordings"""
    H = []
    for c in range(2):
        x = lib.full(key); x = x[:, min(c, x.shape[1]-1)]; t = lib.attack(key, shots[c % len(shots)], .12); y = x[int((t-.001)*SR):int((t+dur)*SR)].copy(); e = np.sqrt(uniform_filter1d(y**2, int(.03*SR))); fl = np.median(e[-int(.4*SR):]); k = np.argmax(e < 2.2*fl) if (e < 2.2*fl).any() else len(y)-1; k = max(k, int(.5*SR)); u = np.arange(len(y)); y *= np.where(u < k, 1, np.exp(-(u-k)/(.10*SR))); y[:int(skip*SR)] = 0; y = np.pad(y, (0, len(y)))
        S = np.fft.rfft(y); f = np.fft.rfftfreq(len(y), 1/SR); lf = np.log2(np.maximum(f, 20)); g = np.linspace(lf[1], lf[-1], 300); P = gaussian_filter1d(np.interp(g, lf, gaussian_filter1d(np.abs(S), 6)), 9); P = np.interp(lf, g, P); y = np.fft.irfft(S/np.maximum(P, P.max()*.02)**flat)[:int(dur*SR)]; y = X.bp(y, 70, None, 2); H.append(edges(y, .0002, .2))
    H = np.stack(H, 1); return H/np.sqrt((H**2).sum(0).mean())
def conv(x, H): x = x if x.ndim == 2 else np.stack([x, x], 1); return np.stack([signal.oaconvolve(x[:, c], H[:, c]) for c in range(2)], 1)
_dec = {}
def decor(x, ms=14, seed=5, amt=1.):
    """mono -> two unrelated ears of the same colour (short noise all-passes above 180 Hz, bass stays in the middle)"""
    if (ms, seed) not in _dec:
        r = np.random.default_rng(seed); n = int(ms*48)
        H = []
        for c in range(2): h = np.zeros(2048); h[:n] = r.standard_normal(n)*np.exp(-np.arange(n)/(n/3)); S = np.fft.rfft(h); H.append(np.fft.irfft(S/np.abs(S))*np.r_[np.ones(1500), np.linspace(1, 0, 548)])
        _dec[ms, seed] = np.stack(H, 1)
    lo = X.bp(x, None, 180, 2); hi = x-lo; w = np.stack([signal.oaconvolve(hi, _dec[ms, seed][:, c])[:len(x)] for c in range(2)], 1); return (lo+hi*(1-amt))[:, None]+w*amt
def loopread(x, n, start, rate=1., xf=.35):
    """n samples from a longer steady recording, looped with cross-fades if it is too short"""
    L = len(x); out = np.zeros((n,)+x.shape[1:]); q = int(xf*SR); i, p = 0, start*SR
    while i < n:
        m = min(n-i+q, int((L-6-p)/rate)); z = rd(x, p+np.arange(m)*rate); w = np.minimum(1, np.arange(m)/q) if i else np.ones(m); w = w*np.minimum(1, np.arange(m)[::-1]/q) if i+m-q < n else w; w = np.sin(.5*np.pi*w); e = min(m, n-i); out[i:i+e] += (z*(w[:, None] if z.ndim == 2 else w))[:e]; i += m-q; p = min(start, .3)*SR
    return out

# ---------------------------------------------------------------- materials
LEV = {}      # --level layer=dB
class Kit:
    def __init__(k, work, film, data):
        k.work, k.film, k.an, k.cache = work, film, work+"/an", work+"/reel/cache"; os.makedirs(k.cache, exist_ok=True); k.lib = Lib([work+"/reel/src", work+"/src"]); k.mix = TR.load(film+"/mix.wav")[0].astype(float); k.ev = json.load(open(data+"/events.json")); k.data = data;
        k.Q = M.telemetry(data+"/telemetry.csv", data+"/anim.npz"); k._s = {}; k.names = sorted(f[5:-4] for f in os.listdir(film+"/stems") if f.endswith(".wav")); d = np.array(M.EQ4); c = 1000*2.0**(np.arange(-15, 12)/3); k.eq = fir(np.r_[20, c, 20000], np.r_[d[0], d, d[-1]-4])
        i, j = int(5.5*SR), int(11.4*SR); k.gain = 1.; w = k.stem(*k.names)[i:j]; k.gain = float(np.sqrt((k.mix[i:j]**2).mean()/(w**2).mean())); k._s = {q: v*k.gain for q, v in k._s.items()}
    def stem(k, *names):
        """film stems at the level and colour they have in the finished film mix"""
        for q in names:
            if q not in k._s: k._s[q] = filt(X.bp(sf.read(f"{k.film}/stems/stem_{q}.wav")[0], 28, None, 2), k.eq)*k.gain
        return sum(k._s[q] for q in names)
    def keep(k, name, make):
        f = f"{k.cache}/{name}.npy"
        if not os.path.exists(f): np.save(f, np.asarray(make(), "float32"))
        return np.load(f).astype(float)
    def v12(k):
        """our car from outside, at its exhaust, along the film's own revs and throttle; 1.0 = rms on full load"""
        def make():
            Q, n, an, src = k.Q, k.Q["n"], k.an, k.work+"/src"; P = M.Pops(an+"/pops.npz"); rpm = M.shuffle(dict(Q, rpm=M.shiver(Q, an, Q["rpm"], Q["s"], Q["shifts"]))); L, A = M.load_curve(Q, Q["thr"], Q["shifts"], surge=M.SURGE); a = .5*np.pi*L**.75; r = lambda x, m: x/np.sqrt((x[m]**2).mean())
            on = r(X.bp(E.Bank("avt_on", src+"/avt_onboard.flac", an+"/avt_onboard_rpm.npz", M.AVT_ON, an).render(rpm, seed=31), 45), Q["thr"] > .9); off = r(X.bp(E.Bank("avt_off", src+"/avt_onboard.flac", an+"/avt_onboard_rpm.npz", M.AVT_OFF, an).render(rpm, seed=32), 45), Q["thr"] < .1)
            cr, _ = M.crackle(Q, M.overrun(Q, Q["thr"], rpm, Q["shifts"]), P, np.random.default_rng(701), n); return (on*np.sin(a)+off*db(-7.5)*np.cos(a))*A+cr.mean(1)*1.1+X.bangs(Q, k.lib, P, np.random.default_rng(702)).mean(1)*.55
        return k.keep("v12_out", make)
    def cup(k):
        """the Porsche from outside, same scale"""
        def make():
            Q, n, an, src = k.Q, k.Q["n"], k.an, k.work+"/src"; P = M.Pops(an+"/pops.npz"); B1 = E.Bank("cup_on", src+"/cup997_onboard.flac", an+"/cup997_onboard_rpm.npz", M.CUP_ON, an, orders=(1.5, 3)); B0 = E.Bank("cup_off", src+"/cup997_onboard.flac", an+"/cup997_onboard_rpm.npz", M.CUP_OFF, an, orders=(1.5, 3))
            L, A = M.load_curve(Q, Q["lthr"], Q["lshifts"], surge=.8); dr, am, ld, _ = X.grass_mod(Q, k.ev); rpm = M.shiver(Q, an, Q["lrpm"], Q["s"]+Q["dist"], Q["lshifts"], .3)+dr; a = .5*np.pi*np.maximum(L, ld)**.75; y = (B1.render(rpm, seed=41)*np.sin(a)+B0.render(rpm, seed=42)*np.cos(a))*A*am; y = y/np.sqrt((y[Q["lthr"] > .9]**2).mean())
            cr, _ = M.crackle(Q, M.overrun(Q, Q["lthr"], rpm, Q["lshifts"])*.8, P, np.random.default_rng(703), n, mid=-7, kinds=("amg", "viper")); q = dict(Q, shifts=Q["lshifts"]); return y+cr.mean(1)*1.1+X.bangs(q, k.lib, P, np.random.default_rng(704)).mean(1)*.45
        return k.keep("cup_out", make)
    def full(k, who):
        """a car on full load along the film's revs, whatever its throttle does at that moment: for slow motion, where a car that only coasts would sound parked. intake = a mid-mounted twelve recorded in its own engine bay"""
        def make():
            Q, n, an, src = k.Q, k.Q["n"], k.an, k.work+"/src"; rpm = M.shuffle(dict(Q, rpm=M.shiver(Q, an, Q["rpm"], Q["s"], Q["shifts"]))) if who != "cup" else M.shiver(Q, an, Q["lrpm"], Q["s"]+Q["dist"], Q["lshifts"], .3)
            B = dict(cup=lambda: E.Bank("cup_on", src+"/cup997_onboard.flac", an+"/cup997_onboard_rpm.npz", M.CUP_ON, an, orders=(1.5, 3)), v12=lambda: E.Bank("avt_on", src+"/avt_onboard.flac", an+"/avt_onboard_rpm.npz", M.AVT_ON, an), intake=lambda: E.Bank("tr_on", src+"/testarossa.flac", an+"/testarossa_rpm.npz", C.TR_ON, an))[who](); y = X.bp(B.render(rpm, seed=51), 50); return y/y.std()
        return k.keep("full_"+who, make)
    def steady(k, seed):
        """24 s of the V12 on full load at the revs it has when the film returns (8098), not moving at all"""
        return k.keep(f"steady{seed}", lambda: X.bp(E.Bank("avt_on", k.work+"/src/avt_onboard.flac", k.an+"/avt_onboard_rpm.npz", M.AVT_ON, k.an).render(np.full(24*SR, 8098.), grain=.42, xf=.12, seed=seed), 45))
    def drone(k, n, rate=1/6, start=0.):
        """the same engine with time slowed down six times: a standing tone on U = 33.7 Hz (half speed of an engine cycle), strongest at 67 and 135 Hz, well away from mains hum. Two takes a hair apart, one per ear, both wandering a few cents as a real engine does"""
        w = 1+.004*X.nz(n, .1, .6, 77)+.0015*X.nz(n, 2, 7, 78); y = np.stack([rd(k.steady(s), (start+q)*SR+np.cumsum(w)*rate*(1+e)) for s, q, e in ((61, 1.0, .0012), (62, 5.0, -.0012))], 1); m = y.mean(1); lo = X.bp(m, None, 90, 2); return y-X.bp(y, None, 90, 2)+lo[:, None]
    def deep(k, n, start=0.):
        """the drone of the reel: the V12 at one twelfth of its speed, slow enough to hear a huge engine turning over instead of a synthesizer (compared at 1/3 to 1/24 with a listening model), with a little of the 1/6 tone"""
        a, b = k.drone(n, 1/12, start), k.drone(n, 1/6, start+2.); y = a/a.std()+.4*b/b.std(); return y/y.std()
    def rooms(k):
        if not hasattr(k, "_r"): k._r = dict(forest=room(k.lib, "ir_forest", (.39, 6.58), 2.4), valley=room(k.lib, "ir_valley", (14.89, 27.56), 3.2, flat=.5), field=room(k.lib, "ir_open", (.85, 5.57), 1.8))
        return k._r
RELAY = (1.04, 1.70, 2.32, 2.98, 3.62, 4.26, 4.90, 8.44, 9.06, 9.70); LEVER = (16.092, 14.144, 10.671, 5.393, 12.613, 6.962, 9.186, 3.155, 17.639)
def beat(k, i=0, dec=.105, lp=900, body=.75):
    """one engine beat: a fraction of a second of the V12 at one sixth of its speed, with the blow of a car body dropped on its wheels in front of it"""
    n = int(.62*SR); x = k.drone(n, 1/6, 1.3*(i % 6)).mean(1); x = zbp(x, 38, lp)*env(n, .003, dec); x = np.tanh(1.6*x/np.abs(x).max()); h, p = k.lib.hit("car_drop", 1.136, .30, 32, 190, .92, .8); y = np.zeros(n); y[:n] = x*.8; j = int(p*SR); m = min(len(h)-j, n); y[:m] += h[j:j+m]*body; return edges(y/np.abs(y).max(), .0008, .1), 0.
def relay(k, i): return k.lib.hit("relay_bmw", RELAY[i % len(RELAY)], .060, 450, None, 1.0, .7, .002)
def gear(k, i, dur=.12, rate=1., hp=170, lp=None): return k.lib.hit("lever_wrc", LEVER[i % len(LEVER)], dur, hp, lp, rate, .75, .003)
def pump(k, n, start=1.2):
    """a fuel pump, tuned to 3U, one stroke per sixteenth"""
    x = loopread(k.lib.full("fuelpump")[int(1*SR):int(9.5*SR)], n, start, 101.2/103.9); x = X.bp(x, 90, 7000); t = np.arange(n)/SR; q = (t/(BT/4)) % 1; return x/x.std()*(.22+.78*np.minimum(1, q/.10)*np.exp(-np.maximum(q-.10, 0)/.33))[:, None]
def wet_out(k, n, seed, rate=3.):
    """tyres on a wet road heard outside: whole swells of real passes, not coloured by a cabin"""
    WT.BODY_D = [-14, -5, -2, -1, 0, 0, 0, 0, 0, -1, -3, -20]; return np.stack([WT.swells(k.lib, n, seed+c, rate) for c in (0, 1)], 1)

# ---------------------------------------------------------------- S2 + S3: time stops, the camera leaves the car, clay, time starts, drone
def shot2(k, S, t):
    """beats from the first picture of S2: 0-1 time runs down | 1-5 dead still, inside | 5 through the windscreen | 6-9 outside, the driver behind dirty glass | 8-14 clay runs out over the valley | 14-17 colours return | 17-19 still, high | 19-20 time starts"""
    lib, t0 = k.lib, T("S2"); b = (t-t0)/BT; i0, i1 = int(t0*SR), int(T("S3")*SR); r = np.random.default_rng(22); W = k.rooms(); seg = slice(i0, i1)
    # the film's sound sinks with time itself: the engine runs down along the picture's own curve; a floor of one eighth keeps it a deep tone, not silence
    x = np.arange(int(1.9*SR))/SR; v = np.maximum(1-x/BT, .125); pos = (ft("S2", t0)+np.cumsum(v)/SR)*SR; eng = rd(k.stem("engine", "crackle_shifts", "lead_porsche", "road", "body_shake", "gear_whine", "tyre_scrub"), pos); eng = sweep(eng, ramp(x, [(0, 18000), (.30, 5000), (.52, 900), (1.2, 260), (1.9, 120)]))*ramp(x, [(0, 1), (.36, .9), (.60, .28), (1.2, .10), (1.9, 0)])[:, None]; add(S["freeze"], eng, t0)
    # what was in the air stays there: earth, grit, water and wind of that instant, held in ever fewer, ever longer grains
    air = k.stem("glass_hits", "debris_on_car", "lead_grass", "splashes", "wet_road", "spray_ahead", "wind", "wake_buffet", "passing"); pos = (ft("S2", t0)+np.cumsum(np.maximum(1-x/.42, 0))/SR)*SR; z = rd(air, pos)*ramp(x, [(0, 1), (.10, 1), (.40, 0), (1.9, 0)])[:, None]; add(S["freeze"], z, t0)
    u = .05
    while u < 3.6:
        L = int(np.interp(u, [0, .5, 3], [.07, .16, .42])*SR); q = float(ft("S2", t0)+min(u, .24)+r.uniform(-.10, .03)); g = rd(air, q*SR+np.arange(L)*float(np.interp(u, [0, .6, 3], [1, .72, .5])))*np.hanning(L)[:, None]; m = g.mean(1); g = X.pan(m, float(r.uniform(-.9, .9)))*.7+g*.4; add(S["freeze"], g, t0+u-L/SR/2, float(np.interp(u, [0, .15, .40, .62, 1.2, 3.6], [.0, .50, .50, .13, .05, .012]))); u += float(r.exponential(np.interp(u, [0, .5, 1.5, 3], [.020, .024, .07, .20])))
    # and its echo leaves over the valley
    tail = k.mix[int((ft("S2", t0)-.32)*SR):int(ft("S2", t0)*SR)]; e = conv(edges(tail, .1, .004), W["valley"]); e = sweep(e, np.interp(np.arange(len(e))/SR, [0, .4, 1.4, 3], [6000, 3000, 1200, 500])); e = e*ramp(np.arange(len(e))/SR, [(0, 0), (.30, 0), (.42, 1), (3.4, 1)])[:, None]; add(S["freeze"], fit(e, -23.5), t0-.32)
    # time stands: one soft, heavy stop
    h = lib.hit("car_drop", 1.136, .5, 26, 120, .62, .8); at(S["freeze"], h, t0+BT, db(-11)); ring = lib.full("tank")[:, :2]; ring = zbp(rd(ring, np.arange(int(3.6*SR))*101.2/92.7), 40, 420); ring = ring/np.abs(ring).max(); add(S["freeze"], edges(ring, .02, 1.2), t0+BT, db(-21))
    # the engine as a standing tone
    n = i1-i0; B = b[seg]; d = X.bp(k.deep(n), 28, None); d2 = k.drone(n, 1/6, 6.); d2 = d2/d2.std(); cut = ramp(B, [(0, 120), (1, 420), (4.2, 480), (5.0, 130), (5.7, 700), (8, 560), (11, 900), (14, 170), (15.6, 760), (17, 380), (18, 170), (19.2, 220), (20, 900)]); dr = sweep(d, cut, o=2)+.40*sweep(X.bp(d2, 150), cut*2.2, o=2)*ramp(B, [(0, 0), (5.2, 0), (6.5, 1), (12, .8), (14, 0), (15, .7), (17, .2), (20, 0)])[:, None]
    lvl = ramp(B, [(0, -60), (.55, -30), (1.3, -2), (4.4, -1), (5, -7), (5.8, 0), (8, 0), (11, 2.5), (13.6, -3), (16, 0), (17.4, -7), (19, -8), (19.8, -3), (20, -30)]); slow = 1+.13*X.nz(n, .12, .5, 41); dr = dr/dr[int(2*SR):int(4*SR)].std()*(db(lvl)*slow)[:, None]; S["drone"][seg] += fit(dr, -26.0+LEV.get("drone", 0), 1, 2.1)
    # the room: air standing in the car, then the open valley
    bed = X.zbp(loopread(lib.full("bunker"), n, 3.0), 160, 6000); bed = bed/bed.std(); tree = X.zbp(loopread(lib.full("treeline"), n, 8.0, .92), 260, None); tree = tree/tree.std(); grey = ramp(B, [(8, 0), (10, .55), (14, 1), (15.2, .35), (17, 0)])
    a1 = bed*db(ramp(B, [(0, -50), (.8, -16), (1.6, 0), (4.6, 0), (5.3, -14), (20, -30)]))[:, None]; a2 = sweep(tree, 9000*(1-grey)**1.5+700)*db(ramp(B, [(0, -60), (4.7, -40), (5.5, -5), (8, -4), (12, -7), (14, -13), (16.5, 1), (17.5, 2), (19, 3), (19.6, 5), (20, -6)]))[:, None]; S["air"][seg] += fit(a1, -43, 1, 2.2)+fit(a2, -35.5, 7.6, 9)
    # water that hangs, and falls once in a while: single real drops, each with the room it was recorded in
    DR = [(1.75, .18, .5), (2.5, -.5, .7), (3.25, .62, .45), (3.75, -.1, .8), (4.5, .35, .5), (6.25, -.65, .55), (6.75, .4, .8), (7.5, -.2, .6), (8.25, .7, .45), (14.75, -.55, .5), (15.25, .3, .7), (15.75, -.15, .5), (16.25, .6, .8), (17.25, -.4, .45), (18.25, .15, .6)]; src = [("cavedrip", q) for q in (5.47, 7.98, 10.54, 12.54, 15.06, 17.29, 22.07, 24.75)]; dw = X.ticks(lib.full("drops_window").mean(1), 700, 12, 45, decay=9, snr=9)
    for j, (q, p, g) in enumerate(DR):
        z = dw[j % len(dw)]; z = rd(np.r_[z, np.zeros(8)], np.arange(0, len(z)-1, .62+.25*((j*7) % 5)/4)); w = conv(z, W["field"])[:int(1.6*SR)]; w = w/np.abs(w).max(); far = .55 if q > 16.5 else .30; up = np.interp(q, [5, 6, 9, 14.7, 15.2, 17, 18], [0, -3, -4, -9, -4, 0, 2]); add(S["air"], z/np.abs(z).max(), t0+q*BT, db(-11.5+up)*g**.6*(1-far), p, True); add(S["air"], w, t0+q*BT, db(-22+up)*g**.6*(1+far))
    # through the windscreen: water, earth, glass, very near; the sound of the room goes dull and opens on the other side
    tm = t0+5*BT; y = new(); z, p = lib.hit("mudtex", .90, .62, 90, 5200, .60, .7, .16, False, True); add(y, z, tm-p-.05, 1.); z, p = lib.hit("mudstep", .42, .55, 70, 3800, .55, .7, .20, False, True); add(y, z[:, ::-1], tm-p, .8); z, p = lib.hit("water_sheet", 1.0, .7, 200, 7000, .72, .8, .25, False); add(y, decor(z, 9, 8), tm-p+.06, .30); h = lib.hit("splat_soft", .121, .22, 60, 900, .5, .8); at(y, h, tm, .7)
    q = slice(int((tm-1)*SR), int((tm+1.6)*SR)); y[q] = sweep(y[q], ramp(t[q], [(tm-1, 500), (tm-.05, 1700), (tm+.10, 9000), (tm+1.6, 9000)])); S["fx"] += y*0+fit(y[q], -20.5, w=.2).max()*0; S["fx"][q] += fit(y[q], -21.0, w=.2)
    # the driver behind the glass: one endless breath out, and the glass itself, rubbed by a wet finger until it sings with the engine
    br = lib.full("breath_mask").mean(1); j = int(np.argmax(uniform_filter1d(br**2, SR//3))); z = X.zbp(rd(br, j-.45*SR+np.arange(int(2.4*SR))*.38), 90, 1500); z = z*np.hanning(len(z)); add(S["air"], fit(decor(z, 12, 9, .5), -35), t0+6.1*BT)
    n2 = int(5.4*BT*SR); gl = lib.full("glass_tone").mean(1); z = rd(gl, 6*SR+np.arange(n2)*8*U/257.6); z2 = rd(lib.full("glass_tone2").mean(1), 4*SR+np.arange(n2)*24*U/843.5); e = ramp(np.arange(n2)/SR/BT, [(0, 0), (2.0, 1), (3.4, .8), (5.4, 0)]); z = decor(z/z.std()+.22*z2/z2.std(), 16, 10, .8)*e[:, None]; add(S["air"], fit(z, -37), t0+5.8*BT)
    # clay: dry powder runs over the car, near and in the middle, then out to both sides and away over the valley; under it one low swell
    n3 = int(7.2*BT*SR); B3 = np.arange(n3)/SR/BT+7.6; po = loopread(X.zbp(lib.full("bucket"), 180, 9000), n3, .45, .62, .5); st = loopread(X.zbp(lib.full("stonetrickle"), 500, 8000), n3, 5.8, .7); sg = decor(loopread(lib.full("sugar").mean(1)[int(.42*SR):int(1.9*SR)], n3, 0, .55, .4), 10, 11); u = lambda x: x/x.std(); dry = u(po)*.8+u(st)*.45+u(sg)*.5*np.interp(B3, [7.6, 9, 11], [1, .8, 0])[:, None]
    wid = np.interp(B3, [8, 10, 12], [.12, .5, 1.25])[:, None]; mid = dry.mean(1)[:, None]; dry = mid+(dry-mid)*wid; e = ramp(B3, [(7.6, 0), (8.1, .28), (9.2, .85), (10.2, 1), (11.5, .55), (14.2, 0), (14.8, 0)]); dry = sweep(dry*e[:, None], ramp(B3, [(7.6, 7000), (10, 4200), (12, 1700), (14.8, 600)])); far = conv(dry, W["valley"])[:n3]; far = far/far.std()*dry.std(); dry = dry*(1-.75*np.clip((B3-10)/3, 0, 1))[:, None]+far*(.9*np.clip((B3-9.5)/3, 0, 1))[:, None]; add(S["clay"], fit(dry, -25.0), t0+7.6*BT)
    th = lib.full("thunder")[:, :2]; lo = loopread(X.zbp(th, 30, 260), n3, 9.0, .9); lo = lo/np.sqrt(uniform_filter1d((lo**2).mean(1), int(.5*SR))+1e-9)[:, None]**.8; ad = X.zbp(rd(lib.full("airdrum")[:, :2], 8.6*SR+np.arange(n3)*.5), 60, 480); lo = u(lo)+.55*u(ad)*np.interp(B3, [8, 10, 12, 14], [0, 1, .7, 0])[:, None]; e = ramp(B3, [(7.6, 0), (9.0, .35), (10.8, 1), (12.4, .5), (14.6, 0), (14.8, 0)]); L_ = ramp(B3, [(7.6, .5), (10.5, .75), (14.8, 1)]); sw = np.sin(2*np.pi*.16*(B3-8)*BT)*.35; lo = lo*e[:, None]*np.stack([1+sw, 1-sw], 1); add(S["clay"], fit(lo, -20.5), t0+7.6*BT)
    ck = [X.ticks(lib.full(q).mean(1), 500, 8, 30, decay=4, snr=9) for q in ("pebbles", "soil_debris")]      # drops have turned to clay: the same sparse ticks, now dry and matt
    for j, (q, p, g) in enumerate([(10.25, -.5, .6), (10.75, .35, .9), (11.5, .7, .6), (12.0, -.3, .8), (12.75, .2, .6), (13.5, -.6, .5), (14.0, .4, .4)]): c = ck[j % 2]; z = X.zbp(np.r_[np.zeros(200), c[j % len(c)], np.zeros(400)], 350, 2600); add(S["air"], z/np.abs(z).max(), t0+q*BT, db(np.interp(q, [10, 12.7, 13.5, 14], [-14, -17, -20, -27]))*g**.6, p, True)
    S["freeze"] = M.limit(S["freeze"], -2.5); j = int(.012*SR); u = np.linspace(0, 1, j)[:, None]; S["freeze"][i0:i0+j] *= u; f0 = int(round(float(ft("S2", t0))*SR)); S["film"][i0:i0+j] += k.mix[f0:f0+j]*(1-u); return S      # the film's raw stems have peaks which its own limiter holds; so does this one
def outside34(k, t, q0, q1):
    """both cars from the drone, on reel times q0..q1 (S3 with the last beat of S2): straight above them at first, then round and down behind our car, which it nearly catches on the climb"""
    seg = slice(int(q0*SR), int(q1*SR)); tt = t[seg]; fpos = ft("S3", tt)*SR; W = k.rooms(); v, c = rd(k.v12(), fpos), rd(k.cup(), fpos); y = tt-T("S3"); n = (tt-T("S2"))*FPS+1; dv, dc, hi, bh = (np.interp(n, DRONE["n"], DRONE[q]) for q in ("v12", "cup", "high", "behind"))
    def spot(x, d, p, h=.4):      # direct sound and its reflection from the wet road; an exhaust points backwards, so from above it is duller and softer than from behind
        dl = 2*h*hi/d/343.*SR; i = np.arange(len(x)); x = x*bh+(1-bh)*X.bp(x, None, 2600)*db(-3.); z = x+.55*X.bp(rd(x, i-dl), None, 2600); return X.pan(z*17/d, p)
    a = spot(v, dv, -.10)+1.25*spot(c, dc, .16); a = a*db(np.interp(y, [-.48, 0, .9, 2.2], [5, 5, 3, 0]))[:, None];      # off the throttle they are much quieter; the release has to hit as hard as the climb that follows
    a = filt(a, fir([20, 60, 200, 600, 2000, 5000, 9000, 20000], [-8, 0, 1, 0, .5, -1, -5, -22])); wet = conv(a, W["forest"])[:len(a)]; wv = conv(a, W["valley"])[:len(a)]; rms = lambda x: np.sqrt((x**2).mean()); a = a+wet*(rms(a)/rms(wet)*db(-8.5))+wv*(rms(a)/rms(wv)*db(-13))
    vs = np.interp(ft("S3", tt), k.Q["t"], k.Q["v"])/66.; w = wet_out(k, len(tt), 331)*(vs**1.5*np.interp(y, [-.48, 0, 1.3, 2.9], [0, 1, .75, .9]))[:, None]; return tt, a, w
def shot3(k, S, t):
    lib, q0, q1 = k.lib, T("S3")-BT, END("S3"); tt, a, w = outside34(k, t, q0, q1+.0); y = tt-T("S3"); up = ramp(y, [(-.48, 0), (-.30, .10), (-.06, .55), (0, 1), (3.2, 1)])[:, None]; i = int(q0*SR); m = len(tt); fade = np.minimum(1, np.arange(m)[::-1]/(.012*SR))[:, None]; a = a*up*fade; w = w*up*fade; S["engines"][i:i+m] += fit(a, -14.6, .6, 3.3, q=85); S["water"][i:i+m] += fit(w, -20.0, .6, 1.6, q=80)
    # the valley draws breath before the first picture ...
    e = conv(edges(a[int(.48*SR):int(.80*SR)], .002, .1), k.rooms()["forest"]); e = e[:int(1.3*SR)][::-1]; e = e*ramp(np.arange(len(e))/SR, [(0, 0), (.7, .12), (1.24, 1), (1.3, .2)])[:, None]; add(S["freeze"], fit(e, -22, w=.2), T("S3")-len(e)/SR)
    # ... and air, water, earth and both cars start at once
    W = k.rooms(); g = lib.full("ir_forest").mean(1); j = lib.attack("ir_forest", 9.76, .12); bo = decor(X.zbp(g[int((j-.002)*SR):int((j+1.9)*SR)], 34, 420), 14, 12, .7); add(S["fx"], edges(bo/np.abs(bo).max(), .001, .8), T("S3"), db(-6.5)); h = lib.hit("car_drop", 1.136, .32, 30, 200, .85, .8); at(S["fx"], h, T("S3")+.004, db(-10))
    r = np.random.default_rng(33); z = WT.splash(lib, r, 9., 60.); add(S["water"], decor(z/np.abs(z).max(), 9, 13, .8), T("S3"), db(-11)); so = lib.full("soil_debris"); q = lib.attack("soil_debris", .904); z = X.zbp(so[int((q-.01)*SR):int((q+1.3)*SR)], 140, 9000); add(S["fx"], edges(z/np.abs(z).max(), .004, .7), T("S3")+.015, db(-13)); gd = X.zbp(lib.full("grit_drop")[:int(1.5*SR)], 900, 9000); add(S["fx"], edges(gd/np.abs(gd).max(), .004, .9), T("S3")+.05, db(-19))
    e = conv(a[-int(.5*SR):], W["forest"])[int(.5*SR):int(2.0*SR)]; add(S["engines"], fit(edges(e, .004, 1.1), -27), END("S3"))      # the valley keeps the last of it after the cut

# ---------------------------------------------------------------- S4: the laser scan
def shot4(k, S, t):
    """points of light: single grains of glass, ice and sugar, more and more of them, ever longer and softer, until they are no longer points but the air of a real forest. On picture 37 the finished world overtakes the camera from behind:
    from there the forest is whole, and what rushes past are the real trunks, posts and rails of that stretch: the film's own pass-by layer, read at the track position the flight shows"""
    lib, t0 = k.lib, T("S4"); n = int((END("S4")-t0)*SR); r = np.random.default_rng(44); W = k.rooms(); bf, bd = (FRONT4-1)/12, (DONE4-1)/12; B = np.arange(n)/SR/BT; tree = X.zbp(loopread(lib.full("treeline"), n+SR, 14.), 180, None); dew = X.zbp(loopread(lib.full("dew"), n+SR, 25.4), 700, None); wood = tree/tree.std()*.75+dew/dew.std()*.95
    y = np.zeros((n+SR, 2)); u = .0; hp = {f: X.bp(wood, f, None, 2) for f in (300, 800, 2000, 4000)}; tk = points(k)
    while u < n/SR-.05:
        b = u/BT; lam = 9*(1500/9)**min(1, b/(bf+.25)); g = float(db(r.normal(0, 4.5)))/lam**.42
        if r.random() < np.clip(1-(b-1.5)/2.1, .02, 1): z = tk[r.integers(len(tk))]; X.putw(y, rd(np.r_[z, np.zeros(8)], np.arange(0, len(z)-1, float(r.uniform(.8, 1.25)))), u, g*1.5, float(r.uniform(-1, 1)))
        else:
            L = int(np.interp(b, [1.2, 2.5, bf+.8], [.004, .022, .12])*SR*r.uniform(.6, 1.5)); f = min(hp, key=lambda q: abs(np.log(q/np.interp(b, [1.2, 2.5, bf+1.], [4500, 1800, 280])))); i = int(u*SR); z = hp[f][i:i+L]*np.hanning(L)[:, None]; p = float(r.uniform(-1, 1)); X.put(y, z*np.array([1-p*.8, 1+p*.8])*.55, u, g)
        u += float(r.exponential(1/lam))
    y = y[:n]; e = loud(y, .25); lev = lambda e: np.interp(np.arange(n), np.arange(len(e))*480, gaussian_filter1d(e, 12)); y = y*db(np.clip(ramp(B, [(0, -30), (2, -26), (bf, -22), (bf+2, -27), (8, -32)])-lev(e), -70, 30))[:, None]
    bed = wood[:n]/wood[:n].std()*ramp(B, [(0, 0), (bf-.15, 0), (bf+.7, 1), (8, 1)])[:, None]; bed = fit(bed, -26.0, 2.4, 3.8, q=50); s = FLY4[0]+FLY4[1]*np.arange(n)/SR; pos = np.interp(s, k.Q["s"], k.Q["t"])*SR; ps = X.zbp(rd(k.stem("passing"), pos), 160, None); pe = np.sqrt(uniform_filter1d((ps**2).mean(1), int(.018*SR))+1e-12); ps = ps*((pe/(uniform_filter1d(pe, int(.35*SR))+1e-9)).clip(.25, 1.9)**1.3)[:, None]; pl = loud(ps, .06); ps = ps*db(np.minimum(0, np.median(pl[int(1.6*100):])+7-np.interp(np.arange(n), np.arange(len(pl))*480, gaussian_filter1d(pl, 2))))[:, None];      # (that power: every trunk and post stands out from its neighbours)
    wi = X.zbp(rd(k.stem("wind", "wake_buffet"), pos), 110, None); up = ramp(B, [(0, 0), (bf-.35, 0), (bf+.45, 1), (8, 1)])[:, None]
    air = fit(ps*up, -21.0, 1.7, 3.8, q=60)+fit(wi*up, -30.0, 1.7, 3.8, q=60); m = int(1.5*SR); w = X.zbp(lib.full("slide21").mean(1), 110, 9000); j = int((lib.attack("slide21", 2.28)-.62)*SR); w = rd(w, j+np.arange(m)*.72)*np.hanning(m)**.8; wide = np.interp(np.arange(m)/m, [0, .45, 1], [1, .7, .15])[:, None]; w2 = decor(w, 16, 31, 1.); mid = w2.mean(1)[:, None]; w = mid+(w2-mid)*wide      # the front itself: air that comes from behind, round both ears, and runs away ahead
    z = y+bed+air; S["air"][int(t0*SR):int(t0*SR)+n] += edges(z, .002, .010); add(S["air"], fit(w, -19.5, w=.2), t0+bf*BT-.52*m/SR)
    for j in range(6):      # the scanner itself: a tick goes out, its echo comes back from the trees, sooner each time
        z, p = relay(k, j); q = t0+(j*.5)*BT; add(S["pulse"], z, q-p, db(-22), -.1); w = conv(X.bp(np.r_[z, np.zeros(200)], 1200), W["forest"])[:int(.7*SR)]; add(S["air"], w/np.abs(w).max(), q+.12-.014*j, db(-32), 0)
    dr = X.bp(k.deep(n, 6.), 28, 420)*ramp(B, [(0, 0), (.6, 1), (bf, .9), (bf+1.2, .15), (7.9, 0), (8, 0)])[:, None]; S["drone"][int(t0*SR):int(t0*SR)+n] += fit(dr, -30)
def points(k):
    """single grains of glass, ice and hail, each a few milliseconds long"""
    lib = k.lib; return X.ticks(lib.full("beads").mean(1), 2500, 14, 60, decay=16, snr=8)+X.ticks(lib.full("shards").mean(1), 2500, 40, 26, decay=5, snr=10)+X.ticks(lib.full("thinice").mean(1), 2200, 40, 20, decay=4, snr=10)+X.ticks(lib.full("hail_glass").mean(1), 2500, 40, 18, decay=3.5, snr=10)

# ---------------------------------------------------------------- S5: the helmet in a black studio
def shot5(k, S, t):
    """dry, close, exact, every sound on a picture of the helmet film. Pictures of the shot: 1 exploded wireframe | parts seat on 7 chin ring, 13 brow, 16 spoiler, 19 visor mount, 22 visor, 25 screws | a lamp is switched on 28, 31, 34 |
    a seam of light runs over the shell, front (right) to back (left), and leaves carbon 37, base colour 49, orange 55, gold, lettering and clear coat 61, finished 67 | 67 to 88 the finished helmet turns in its best light: nothing but one soft shimmer | camera dives in from 88 | close-up 97, the screw turns 103 and 106, flakes flash 112 and 116. No low beat in here"""
    lib = k.lib; o = T("S5"); q = lambda n: o+(n-1)/FPS; f = S["fx"]; hit = lib.hit; r = np.random.default_rng(55)
    def tick(n, key, tm, dur, g, p, hp=250, lp=None, rate=1., tail=.7): at(f, hit(key, tm, dur, hp, lp, rate, tail, .003), q(n), db(g), p)
    def slide(n, dur, g, p0, p1): z = X.zbp(lib.full("latch_alu").mean(1)[int(.045*SR):int((.045+dur)*SR)], 700, 9000); u = np.arange(len(z))/len(z); add(f, X.pan(z/np.abs(z).max()*u**1.4, np.interp(u, [0, 1], [p0, p1])), q(n)-dur, db(g))      # a part runs in its guide, then seats
    tick(1, "cam_lenscap", .42, .09, -8, -.05); slide(7, .12, -19, -.05, -.05); tick(7, "latch_alu", .455, .06, -9, -.05); tick(13, "carabiner", .24, .07, -11, .15); slide(16, .11, -21, -.8, -.5); tick(16, "latch_alu", .645, .10, -10, -.5); tick(19, "buckle", .63, .10, -10, .12); slide(22, .16, -17, .9, .3); tick(22, "helmet_on", 6.98, .13, -9.5, .28, 110); tick(22, "carabiner", .46, .07, -15, .3)
    tick(25, "thunk", .02, .28, -3.5, 0, 60); tick(25, "helmet_on", 8.22, .16, -9, .05, 90); tick(25.4, "buckle", 8.62, .10, -12, -.12)
    for j, (n, g, p) in enumerate(((28, -9, -.34), (31, -9, .32), (34, -7.5, -.05))): tick(n, "relay_loud", (9.72, 1.29)[j % 2], .13, g, p, 110, 9000, (1.06, .97, .88)[j], .75); tick(n, "latch_p4", (.385, .97)[j % 2], .09, g-7, p, 180, 5000)      # a studio lamp comes on: contactor and housing
    def seam(n0, n1, x, L, w=.1): m = min(len(x), int((n1-n0)/FPS*SR)); u = np.arange(m)/m; add(f, fit(X.pan(x[:m]*ramp(u, [(0, 0), (.16, 1), (.65, .8), (1, 0)]), np.interp(u, [0, 1], [.75, -.75])), L, w=w), q(n0))
    cut = lambda key, a, b, hp, lp, rate=1.: (lambda z: rd(np.r_[z, np.zeros(8)], np.arange(0, len(z)-1, rate)))(X.zbp(lib.full(key).mean(1), hp, lp)[int(a*SR):int(b*SR)])
    seam(17, 25, cut("sugar", .42, 1.9, 900, 7000, .8), -31); weave = cut("ratchet", 12.05, 13.5, 2200, 9500, 1.9); cloth = cut("suede", .30, 1.0, 500, 7000); m = min(len(weave), len(cloth)); seam(37, 47.5, weave[:m]/weave[:m].std()+.7*cloth[:m]/cloth[:m].std(), -23.5)      # carbon: a fingernail along the weave
    seam(49, 56.5, cut("aerosol", 6.70, 7.4, 1300, 10000), -23.5); sp = cut("aerosol", 7.0, 7.6, 2600, 12000); gl = cut("sugar", 1.42, 1.95, 4200, None); m = min(len(sp), len(gl)); seam(55, 62.5, sp[:m]/sp[:m].std()+1.1*gl[:m]/gl[:m].std(), -23.5)      # two coats of paint, the second with metal flakes in it
    bd = cut("beads", .28, 1.4, 2400, None, .8*1.025); seam(61, 68, bd, -24.0); tick(62, "latch_steel", .545, .75, -13, .15, 900, None, 48*U/1497.5, .8)      # gold on the visor
    for j in range(7): tick(62.4+j*.62, "cam_aperture", (.13, .25, .51, .02, .08, .165, .31)[j], .04, -20+(j % 2)*-2, .55-.18*j, 600)      # the lettering
    glow = lambda n, a: (lambda g1, g2: decor(g1/g1.std()+.5*g2/g2.std(), 14, 15, .9))(rd(lib.full("glass_tone2").mean(1), (4.2+a)*SR+np.arange(n)*24*U/843.5), rd(lib.full("glass_tone").mean(1), (9+a)*SR+np.arange(n)*12*U/257.6)); n = int(1.24*SR); tt = np.arange(n)/SR*FPS+37; sw = sum(np.exp(-.5*((tt-c)/2.6)**2) for c in (42, 52, 58, 64)); add(f, fit(glow(n, 0)*(ramp(tt, [(37, 0), (40, 1), (64, 1), (68, 0)])*(.3+.7*sw/sw.max()))[:, None], -33), q(37))      # the seam's own glow: wet glass, a little stronger with every coat
    n = int(1.30*SR); tt = np.arange(n)/SR*FPS+65; pr = glow(n, 2.)+.45*(lambda z: decor(z/z.std(), 16, 39, .9))(rd(lib.full("glass_tone").mean(1), 14*SR+np.arange(n)*16*U/257.6)); add(f, fit(pr*ramp(tt, [(65, 0), (74, 1), (80, .85), (97, 0)])[:, None], -25.5), q(65)); bd = X.zbp(lib.full("beads"), 2600, None); bd = rd(bd, 2.45*SR+np.arange(n)*.55*1.025); bd = bd/np.abs(bd).max(); add(f, bd*ramp(tt, [(65, 0), (70, 1), (90, .3), (97, 0)])[:, None], q(66), db(-22))      # finished: it turns in its best light, one soft shimmer on the engine's root, fifth and octave
    m = int(.62*SR); u = np.arange(m)/m; z = X.zbp(lib.full("rodwhoosh").mean(1), 45, 2600); j = int((lib.attack("rodwhoosh", .20)-.1)*SR); z = rd(z, max(3, j)+np.arange(m)*.5); z = decor(z*u**1.5*np.minimum(1, (1-u)/.10), 10, 33, .8); add(f, fit(z, -26, w=.2), q(97)-m/SR)      # the dive
    z, p = hit("boxlid", 8.59, 2.4, 150, None, 12*U/363., .85, .003); add(f, decor(z, 9, 16, .5), q(97)-p, db(-11)); tick(97, "cam_lenscap", .42, .08, -10, 0)
    for n, tm, g, p in ((103, 17.27, -8, -.12), (106, 17.80, -9, -.10)): tick(n-.4, "ratchet", tm, .115, g, p, 420, 9000, .82, .5); tick(n+1.4, "carabiner", 2.19, .06, g-6, p, 500)      # the big screw turns, twice
    bs = X.ticks(lib.full("beads").mean(1), 2600, 10, 420, decay=95, snr=8)
    for n, j, g, p in ((112, 1, -10.5, .35), (112.6, 4, -18, .5), (116, 2, -11.5, -.18), (116.5, 5, -19, -.35)): add(f, bs[j % len(bs)], q(n), db(g), p, True)      # flakes flash

# ---------------------------------------------------------------- S6: the gear change at one seventh of the speed
def shot6(k, S, t):
    """film time runs at 1/7. Reel pictures: fingers close on the paddle, the pull from 690, its stop 718 (clack), the engine hangs on its old revs, magnet and spring let the paddle go 740, the camera is at the rev counter from 742, and on 755 it flips to 5: a tick, and the revs drop. So the ear gets "four, clack, five". One low beat, on the cut, long before anything mechanical"""
    lib, t0, t1, Ts = k.lib, T("S6"), END("S6"), P(STOP6); n = int((t1-t0)*SR); i = int(t0*SR); tt = t[i:i+n]; pos = ft("S6", tt)*SR; hit = lib.hit; W = k.rooms(); f = S["fx"]; q = lambda x: Ts+(x+X.CLICK)*7; at_ = lambda n: Ts+(n-718)/FPS      # q(x): x seconds of film after the shift; at_(n): reel picture n
    # the engine: fourth gear, revs rising; at the clack the drive is cut and the note hangs; on FIVE6 the gear goes in and the revs drop to fifth (8206 -> 6851 rpm, three semitones). Two layers of the V12 on load: one seventh of its speed for the weight,
    # .42 for a note that even a small speaker can show falling
    t5 = at_(FIVE6); rv = np.interp(tt, [t0, Ts, t5-.03, t5-.01, t5+.10, t1], [8060, 8206, 8330, 8300, 6851, 6960]); rv = gaussian_filter1d(rv, .012*SR); cab = fir(M.CAB_F, M.CAB_D); lay = lambda s, a, q_, seed: decor(filt(rd(k.steady(s), a*SR+np.cumsum(rv/8098*q_)), cab), 10, seed, .7); low = X.bp(lay(61, 2., 1/7, 45), 32, None, 3); voi = X.bp(lay(62, 6., .42, 46), 60, 5200)
    gap = db(ramp(tt, [(t0, 0), (t5-.050, 0), (t5-.030, -16), (t5+.012, -16), (t5+.035, 3.5), (t5+.22, 0), (t1, 0)])); low = low*(gap*db(ramp(tt, [(t0, 0), (Ts-.10, 0), (Ts-.03, -9), (Ts+.02, -14), (Ts+.50, -8), (t5-.1, -3), (t5+.05, 1), (t1, 0)])))[:, None]; voi = voi*(gap*db(ramp(tt, [(t0, -30), (at_(690), -22), (Ts-.12, -5), (Ts-.03, -16), (Ts+.04, -30), (Ts+.45, -13), (at_(742), -7), (t5-.06, -1), (t5+.04, 1), (t1, 0)])))[:, None]
    ki = X.bp(rd(k.stem("shift_kick", "gearbox", "crackle_shifts"), ft("S6", tt-(t5-q(0)))*SR), 32, None, 3)*(tt > t5-.10)[:, None]; S["engines"][i:i+n] += edges(low/low[int(.3*SR):int(1.6*SR)].std()*db(-24.5)+fit(voi, -17.5, w=.2)+fit(ki, -25), .006, .006)
    z = X.zbp(lib.full("glove_creak"), 260, 7000); m = int((at_(690)-t0+.10)*SR); z = rd(z, .28*SR+np.arange(m)*.8); z = z*ramp(np.arange(m)/m, [(0, .5), (.3, 1), (.85, .9), (1, 0)])[:, None]; add(f, fit(z, -27), t0, 1); z = X.zbp(lib.full("suede"), 160, 5000); z = rd(z, .1*SR+np.arange(int(.7*SR))*.6); add(f, fit(edges(z, .15, .3), -30), t0+.10)      # glove leather
    for n_, tm, g, p in ((674, 1.03, -23, -.1), (679, 1.36, -25, 0), (684, 1.63, -22, .1), (690, 1.98, -19, .14)): at(f, hit("glove_creak", tm, .10, 180, 5200, .7), at_(n_), db(g), p)      # finger after finger
    at(f, hit("latch_p4", .385, .09, 140, 2600, .75), at_(690), db(-19), .14)      # the finger is on the metal
    m = int((Ts-at_(690))*SR); u = np.arange(m)/m; z = rd(X.zbp(lib.full("airdrum")[:, :2], 90, 2600), 2.3*SR+np.arange(m)*.42); z2 = rd(X.zbp(lib.full("creak_biker").mean(1), 200, 5000), 3.0*SR+np.arange(m)*.5); z = z/z.std()+.7*decor(z2/z2.std(), 8, 17, .6); add(f, fit(z*(ramp(u, [(0, 0), (.9, 1), (.965, .25), (1, 0)])**1.2)[:, None], -23.5), Ts-m/SR)      # the spring is drawn
    # the stop: one huge clack, every part of it a real piece of a real car
    y = new(); at(y, hit("paddle_rs4", 10.691, .11, 140, None, 1., .6, .003), Ts, .9); at(y, hit("paddle_rs4", 10.691, .12, 90, None, .42, .7, .003), Ts, .8, -.08); at(y, hit("lever_wrc", 16.092, .16, 120, None, .42, .8, .003), Ts, 1., .08); at(y, hit("lever_wrc", 10.671, .16, 100, 6000, .30, .8, .003), Ts+.004, .6, -.15); at(y, hit("blacksmith", .05, 1.6, 90, 6500, .75, .8, .002, True, True), Ts+.002, .42); at(y, hit("car_drop", 1.136, .30, 28, 220, .70, .85, .008), Ts+.003, .95)
    z = lib.full("tank")[:, :2]; z = X.zbp(rd(z, np.arange(int(3.2*SR))*3*U/92.7), 40, 900); z = z/np.abs(z).max(); add(y, edges(z*np.exp(-np.arange(len(z))/SR/.55)[:, None], .003, 1.4), Ts+.004, .60); j0, j1 = int((Ts-.05)*SR), int((Ts+3.2)*SR); w = conv(X.bp(y[j0:j1], 120, 3500), W["field"])[:j1-j0+SR]; y[j0:j0+len(w)] += w/np.abs(w).max()*.20; y = y/np.abs(y).max(); f += np.tanh(1.5*y)/np.tanh(1.5)*db(-1.5)
    at(f, hit("paddle_rs4", 7.595, .09, 140, None, .42, .7, .004), at_(740), db(-13), .12); at(f, hit("lever_wrc", 9.186, .07, 500, None, .6, .8, .004), at_(740)+.004, db(-18), .1); m = int((at_(751)-at_(740)-.02)*SR); u = np.arange(m)/m; z = decor(rd(X.zbp(lib.full("creak_biker").mean(1), 260, 6000), 6.2*SR+np.arange(m)*.7), 8, 34, .6); add(f, fit(z*(np.exp(-3*u)*np.minimum(1, u/.04))[:, None], -30), at_(740)+.02)      # the magnet lets go, the spring runs back
    at(f, hit("relay_bmw", 2.32, .05, 1300), t5, db(-10), .05); at(f, hit("cam_lenscap", .42, .06, 900, None, 1., .7, .003), t5, db(-14), .05); at(f, hit("lever_wrc", 14.144, .16, 80, 4200, .55, .8), t5+.006, db(-11), .08); at(f, hit("car_drop", 1.515, .3, 34, 260, .70, .85, .008), t5+.010, db(-12)); at(f, hit("amg_int", 7.581, .13, 60, None, .40, .75, .012), t5+.035, db(-13))      # 4 becomes 5: the display ticks, the gear is in, drive returns

# ---------------------------------------------------------------- S7: beside the Porsche's rear wheel, then back and round behind it
def shot7(k, S, t):
    """levels follow the camera's real distances (CAM7): wheel and exhaust fall back, our own car comes up from behind, the camera ends in the Porsche's wake; light through the trees = the film's pass-by layer; first dust on reel picture 840"""
    lib, t0, t1 = k.lib, T("S7"), END("S7"); n = int((t1-t0)*SR); i = int(t0*SR); tt = t[i:i+n]; fpos = ft("S7", tt); nn = pic("S7", tt); Q = k.Q; r = np.random.default_rng(77); W = k.rooms(); ip = lambda q: np.interp(fpos, Q["t"], Q[q]); cam = lambda q: np.interp(nn, CAM7["n"], CAM7[q]); E2 = lambda x, L, q=70: edges(fit(x, L, .3, 3.2, q=q), .002, .004)
    c = rd(k.cup(), fpos*SR)*(1.63/cam("exhaust"))**.8; c = filt(c, fir([20, 45, 90, 200, 500, 1500, 4000, 9000, 20000], [-9, 0, 2, 1, 0, 1, 1.5, -2, -14])); c = np.tanh(c*.42)/.42; p = np.interp(nn, [1, 60, 84], [.28, .10, 0]); c = decor(c, 7, 18, .30)*np.stack([1-p, 1+p], 1)
    dv = np.maximum(ip("dist")-cam("back")+1.0, 4); v = rd(k.v12(), (fpos-dv/343.)*SR)*11.5/dv*db(1.0*X.nz(n, 1.5, 6, 79)); v = decor(X.bp(v, 110, 6500), 12, 19, .7); a = c+v*db(-8.5); w = conv(a, W["forest"])[:n]; a = a+w*(a.std()/w.std()*db(-15)); S["engines"][i:i+n] += E2(a, -16.6)
    w = filt(wet_out(k, n, 771, 5.5), fir([20, 1500, 3000, 6000, 10000, 20000], [0, 0, -2.5, -4, -2, -4])); w = w*((ip("v")/66.)**1.5*(1+.22*X.nz(n, 3, 14, 80))*(1.1/cam("wheel"))**.45)[:, None]; sq = X.zbp(loopread(lib.full("water_squirts"), n, 3., .9), 300, 6500); sq = sq/sq.std()*(np.clip(1+.6*X.nz(n, 4, 22, 81), .1, 3)*np.interp(nn, [1, 26, 54, 84], [.75, .9, 1.25, 1.1]))[:, None]; S["water"][i:i+n] += E2(w, -17.2)+E2(sq, -19.0)      # the tyre an arm's length away, then its rooster tail around the camera
    tab = json.load(open(k.data+"/wetness.json"))
    for tp, (_, side, L) in zip(tab.get("t_porsche", []), tab["puddles"]):
        if tp is not None and ft("S7", t0) < tp < ft("S7", t1)-.05: z = WT.splash(lib, r, L, 62.); add(S["water"], decor(z/np.abs(z).max(), 8, 21, .7), t0+tp-ft("S7", t0), db(-9)*WT.weight(L))
    ps = X.zbp(rd(k.stem("passing"), fpos*SR), 220, None); x = lib.full("freeway_open"); x = X.zbp(loopread(x[:, [0, 2]], n, 9., .85), 26, 420); S["air"][i:i+n] += E2(ps, -21.5)+E2(x*(np.clip(1+.5*X.nz(n, 5, 13, 82), .2, 2.6)*np.interp(nn, [1, 40, 84], [.7, 1, 1.8]))[:, None], -21.5)
    du = int((t1-P(840))*SR); z = X.zbp(lib.full("bucket"), 260, 9000)[int(.6*SR):int(.6*SR)+du]; add(S["earth"], edges(fit(z*(np.arange(du)/du)[:, None]**.7, -21, w=.2), .05, .004), P(840)); ga = k.ev["lead_grass"][0]; g0 = t0+ga-float(ft("S7", t0)); m = int((t1-g0)*SR); z = X.zbp(lib.full("crushed_st").mean(1), 70, 11000)[int(8*SR):int(8*SR)+m]; gr = X.zbp(lib.full("grass_drag").mean(1), 300, None); gr = gr[int(.2*SR):int(.2*SR)+m]; z = z/z.std()+.6*gr/gr.std(); add(S["earth"], edges(fit(decor(z, 9, 22, .7), -15.0, w=.2), .04, .004), g0)      # first dust, then its wheels are on the grass

# ---------------------------------------------------------------- S8: the turf is torn, one eighth of the speed
def shot8(k, S, t):
    """data/reel_s8_hits.json from the simulation: slabs_let_go = a slab of turf tears loose, hits = a piece passes the lens (picture, side, size, distance), the last one meets it. That blow falls on the cut and goes on in S9"""
    lib, t0, t1 = k.lib, T("S8"), END("S8"); n = int((t1-t0)*SR); i = int(t0*SR); hit = lib.hit; r = np.random.default_rng(88); x = np.arange(n)/SR; B = x/BT; E_ = S["earth"]; J = json.load(open(k.data+"/reel_s8_hits.json")); q = lambda n: t0+(n-1)/FPS; before = {z: S[z][i:i+n].copy() for z in ("engines", "earth", "fx", "water")}
    pos = (float(ft("S8", t0))-.0642+np.cumsum(1/8+7/8*np.clip(1-x/.22, 0, 1)**2)/SR)*SR; en = rd(k.cup(), pos)+.6*rd(k.v12(), pos); en = X.bp(decor(X.bp(en, 28, 900), 14, 23, .8), 32, None, 3)*ramp(x, [(0, 1), (.16, 1), (.42, 0), (9, 0)])[:, None]; e2 = X.bp(decor(rd(k.full("cup"), pos), 14, 23, .8), 34, 320, 3)*ramp(x, [(0, 0), (.15, 0), (.5, 1), (9, 1)])[:, None]; fg = X.bp(rd(k.stem("lead_grass", "debris_on_car", "wet_road"), pos), 40, None, 2); S["engines"][i:i+n] += edges(fit(en, -18.5, w=.2)+fit(e2, -31)+fit(fg, -33, w=.2), .004, .006)      # time brakes from full speed to an eighth within a fifth of a second; after that only the firing of the flat six is left (its overrun pops, slowed down, sounded like explosions)
    def bed(key, start, rate, hp, lp, seed, even=.2): z = X.zbp(lib.full(key), hp, lp); z = z[:, :2] if z.shape[1] > 1 else decor(z[:, 0], 12, seed, .8); y = loopread(z, n, start, rate, .25); y = y/np.sqrt(uniform_filter1d((y**2).mean(1), SR//2)+1e-9)[:, None]**even; return y/y.std()
    # crushed earth, wet mud and a spade in soil at two thirds of their speed, with the dynamics they were recorded with: chosen by what a listening model calls "turf being torn up" and "dirt flying"
    # (cars skidding on dirt read as an explosion, single spade cuts in a row as galloping, evened-out beds as fire)
    tear = bed("crushed_st", 5., .64, 55, 12000, 24)+.80*bed("mudloop", .05, .75, 60, 12000, 27)+.80*bed("dig002", 26., .70, 60, 12000, 26)+.40*bed("carpet", 5.65, .62, 140, 12000, 25); tear = tear*(np.clip(1+.12*X.nz(n, 3, 11, 89), .4, 2)*ramp(B, [(0, .9), (.8, 1), (6.8, .95), (8, .9)]))[:, None]; E_[i:i+n] += edges(fit(tear, -18.0), .004, .006)
    RIP = (6.21, 2.35, 5.97, 6.65, 1.45, 2.62, 7.0, .91, 6.48, 2.18, 5.75); CUT = (26.2, 4.7, 13.97, 47.93, 8.61, 30.88, 21.24, 43.47, 18.15, 52.63, 32.2)
    for j, m in enumerate(J["slabs_let_go"]):      # fibres and roots give way, then the slab is out of the ground
        big = m == J["first_big_slab_lets_go"]; g = 1.4 if big else float(r.uniform(.42, .72)); rate = .52 if big else float(r.uniform(.62, .80)); p = float(np.clip(-.15+r.normal(0, .3), -.7, .5)); at(E_, hit("carpet", RIP[j % 11], .55, 110, 11000, rate, .7, .17, False), q(m), db(-8)*g, p, True); at(E_, hit("dig002", CUT[j % 11], .50, 70, 9000, rate*.95, .75, .02), q(m), db(-7.5)*g, p*.6, True); at(E_, hit("crushed_st", 12.+1.7*j, .45, 60, 5000, rate, .8, .05, False), q(m)+.02, db(-11)*g, p); at(E_, hit("car_drop", 1.515, .22, 34, 190, .62, .8, .008), q(m)+.01, db(-9 if big else -14)*g)
    for h in J["hits"]:      # a piece goes past: air beaten by a rough body, grass on its back, crumbs behind it
        if h.get("hits_lens"): continue
        mm = float(h["size_mm"]); g = float(np.clip((mm/280)**.42, .36, 1)*np.clip(130/h["distance_mm"], .7, 1.6)**.5); s = {"left": -1, "right": 1}.get(h["side"], 0); rate = float(np.interp(np.log(mm), np.log([25, 280]), [1.12, .52])*r.uniform(.94, 1.06)); w, p = hit("slide21", (2.28, 4.42, .62, 5.75)[int(r.integers(4))], .46, 90, 10000, rate, .7, .24, False); w2, p2 = hit("rodwhoosh", .20, .42, 45, 3000, rate*.7, .7, .16, False); d_ = max(0, int((p-p2)*SR)); m = max(len(w), d_+len(w2)); w = np.r_[w, np.zeros(m-len(w))]; w[d_:d_+len(w2)] += w2*.7*g; u = np.arange(m)/SR; mv = np.clip((u-p)/.10, -1, 1); at(E_, (X.pan(w/np.abs(w).max(), s*(.45+.5*mv)) if s else decor(w/np.abs(w).max(), 10, 35, .8), p), q(h["n"]), db(-9)*g)
        if mm > 100: at(E_, hit("grass_rustle", 10.6+3.1*(h["n"] % 7), .62, 700, 9000, .8, .8, .26, False), q(h["n"]), db(-13)*g, s*.7, True)
        at(E_, hit("soil_debris", (1.136, .904, 1.712)[int(r.integers(3))], .40, 160, 8000, .7, .8, .02), q(h["n"])+.03, db(-17)*g, s*.95, True)
    cr = X.zbp(lib.full("pebble_roll")[:, :2], 900, None); cr = loopread(cr, n, 4.3, .80, .3)+.8*loopread(X.zbp(lib.full("grit_drop"), 900, None), n, .2, .85, .3).mean(1)[:, None]; S["fx"][i:i+n] += edges(fit(cr, -30), .02, .006); w = bed("grass_rustle", 10., .5, 700, 8000, 28); E_[i:i+n] += edges(fit(w*np.clip(1+.6*X.nz(n, 2, 9, 90), .1, 3)[:, None], -29), .004, .006)      # crumbs and blades all the time
    dw = X.ticks(lib.full("drops_window").mean(1), 600, 14, 40, decay=8, snr=9); u = q(J["lens_smears_from"])
    while u < q(91): z = dw[r.integers(len(dw))]; add(S["water"], z, u, db(-19+r.normal(0, 3)), float(r.uniform(-.8, .8)), True); u += float(r.exponential(.13))      # the lens gets wet
    # the last clod: 99 mm away on picture 96, 72 mm nearer with every picture, so it meets the lens on the cut. It takes the light and the treble away first
    a = int((q(91)-t0)*SR); c0 = max(0, a-SR//2)
    for z, b0 in before.items(): y = S[z][i+c0:i+n]-b0[c0:]; d = sweep(y, ramp(np.arange(c0, n)/SR+t0, [(q(91), 16000), (q(93), 6000), (q(95), 1300), (t1, 420)])); w = np.clip((np.arange(c0, n)-a)/(.05*SR), 0, 1)[:, None]; S[z][i+c0:i+n] = b0[c0:]+y*(1-w)+d*w*db(ramp(np.arange(c0, n)/SR+t0, [(q(92), 0), (t1, -7)]))[:, None]
    m = int(.40*SR); u = np.arange(m)/m; z = rd(X.zbp(lib.full("rodwhoosh").mean(1), 40, 1800), (lib.attack("rodwhoosh", .20)-.02)*SR+np.arange(m)*.36); z = decor(z, 12, 36, .6)*(u**2.4*np.minimum(1, (1-u)/.03))[:, None]; tb = t1-.020; add(E_, fit(z, -15, w=.1), tb-m/SR); y = new()
    at(y, hit("car_drop", 1.136, .34, 28, 170, .55, .85, .008), tb, 1.); at(y, hit("mud_splat", .06, .6, 55, 7500, .46, .85, .004), tb+.004, .95); at(y, hit("splat_soft", .121, .2, 50, 1900, .42, .8), tb+.004, .7); at(y, hit("soil_debris", .904, .9, 110, 8000, .55, .85, .012), tb+.012, .55); at(y, hit("mudstep", .42, .55, 70, 5000, .60, .8, .05, False, True), tb+.05, .40)
    at(y, hit("car_drop", 1.515, .14, 60, 420, .80, .8, .006), t1+.012, .60); at(y, hit("soil_debris", 1.136, 1.0, 130, 9000, .62, .85, .01, True, True), t1+.016, .55); at(y, hit("water_blow", .085, .5, 150, 7000, .60, .8, .01), t1+.03, .25, -.25, True); gz = X.zbp(lib.full("grit_throw").mean(1), 600, 10000); add(y, decor(edges(gz/np.abs(gz).max(), .004, .3), 11, 37, .9), t1+.02, .30)      # the same blow goes on: earth falls apart over the wet road of the next shot
    S["fx"] += np.tanh(1.3*y/np.abs(y).max())/np.tanh(1.3)*db(-2.0)

# ---------------------------------------------------------------- S9: both cars from ahead, half speed
def shot9(k, S, t):
    """the camera runs low ahead of both cars and looks back, half speed. The blow from S8 falls apart into dust and small stones; the Porsche comes past on the left (nose about picture 30, rear wheel 40, gone 45) with its Doppler drop; behind it
    our V12 comes closer until the cut, intake and exhaust; its real downshift (film 12.355 s) falls on reel picture 993.8, just after it has taken over"""
    lib, t0, t1 = k.lib, T("S9"), END("S9"); n = int((t1-t0)*SR); i = int(t0*SR); tt = t[i:i+n]; nn = pic("S9", tt); fm = ft("S9", tt); r = np.random.default_rng(99); hit = lib.hit; W = k.rooms(); q = lambda m: t0+(m-1)/FPS
    s = PASS9["speed"]*(nn-PASS9["at"])/(2*FPS); d = np.sqrt(s*s+PASS9["near"]**2); sp = PASS9["pitch"]; pos = (float(ft("S9", q(PASS9["at"])))+(tt-q(PASS9["at"]))*sp-d/(343/1.5))*SR; c = rd(k.full("cup"), pos)*.85+rd(k.cup(), pos)*.6; bh = ramp(nn, [(1, 0), (35, 0), (45, 1), (60, 1)]); c = filt(c, fir([20, 60, 120, 260, 700, 1500, 4000, 8000, 20000], [-18, -9, -4, -1, 0, 2.5, 4, 2, -10])); c = (c*bh+X.bp(c, None, 2600)*(1-bh)*db(-2))*(PASS9["near"]/d)**.9; p = ramp(nn, [(1, -.08), (24, -.25), (34, -.60), (43, -.95), (60, -.80)]); c = X.pan(c, p)      # from ahead a 911 is dull; once it is past, its exhaust looks at us
    dn, sd = np.interp(nn, OURS9["n"], OURS9["nose"]), np.interp(nn, OURS9["n"], OURS9["side"]); sh = 12.355; ts = t0+(sh-float(ft("S9", t0)))*2; pos = (sh+(tt-ts)*sp-(dn-np.interp(ts, tt, dn))/343.)*SR; up = ramp(nn, [(1, .25), (34, .45), (47, 1), (60, 1)]);      # held to the picture at the downshift
    v = rd(k.v12(), pos)*(1+1.1*np.exp(-((tt-ts-.02)/.10)**2))+(rd(k.full("v12"), pos)*.40+rd(k.full("intake"), pos)*.50)*up; far = np.clip((dn-6)/8, 0, 1); v = (v*(1-far)+far*X.bp(v, None, 2400))*(5.2/dn)**1.15*db(ramp(nn, [(1, -5), (30, -6), (41, -6), (47, 0), (60, 0)])); v = filt(v, fir([20, 50, 100, 250, 700, 1500, 4000, 8000, 20000], [-12, -5, -1.5, 0, 0, 1.5, 2.5, 1, -10])); v = decor(v, 9, 29, .35)*np.stack([1-.7*sd, 1+.7*sd], 1)
    a = X.bp(fit(c, -13.6, w=.3)+fit(v, -14.2, w=.3), 36, None, 3); w = conv(a, W["forest"])[:n]; a = a+w*(a.std()/w.std()*db(-14)); S["engines"][i:i+n] += edges(a, .10, .006)
    x = X.zbp(lib.full("wet_ren14").mean(1), 140, None); y1 = X.pan(rd(x, (9.35+(tt-q(PASS9["at"]))*.62)*SR)*(PASS9["near"]/d)**.55, p); x = X.zbp(lib.full("wet_ren12").mean(1), 140, None); y2 = decor(rd(x, (10.15+(tt-t1-.06)*.62)*SR), 11, 38, .6)*(np.stack([1-.5*sd, 1+.5*sd], 1)*db(ramp(nn, [(1, -10), (38, -9), (50, -1), (60, 0)]))[:, None]); S["water"][i:i+n] += edges(fit(y1, -16.0, w=.3)+fit(y2, -18.5, w=.3), .08, .006)      # two real cars on a wet road: one passes with the Porsche, one comes on with us
    w, pk = hit("rodwhoosh", .20, .42, 36, 900, .40, .7, .16, False); add(S["air"], X.pan(w, np.interp(np.arange(len(w))/len(w), [0, .5, 1], [-.2, -.7, -.9])), q(PASS9["at"])-pk, db(-11)); wi = X.zbp(loopread(lib.full("freeway_open")[:, [0, 2]], n, 30., .55), 30, 600)*np.clip(1+.5*X.nz(n, 2.5, 7, 100), .2, 2.6)[:, None]; S["air"][i:i+n] += edges(fit(wi, -24.5), .10, .006)      # the air it pushes aside
    du = X.zbp(loopread(lib.full("soil_debris")[:int(2.1*SR), :2], n, .9, .72, .3), 700, None)*ramp(nn, [(1, 1), (12, .55), (40, .22), (60, .18)])[:, None]; S["earth"][i:i+n] += edges(fit(du, -23), .03, .006); tk = X.ticks(lib.full("grit_drop").mean(1), 900, 30, 34, decay=6, snr=10)+X.ticks(lib.full("pebbles").mean(1), 700, 30, 34, decay=6, snr=10); u = t0+.10
    while u < t1-.08: z = tk[r.integers(len(tk))]; add(S["fx"], rd(np.r_[z, np.zeros(8)], np.arange(0, len(z)-1, float(r.uniform(.55, .85)))), u, float(db(-19+r.normal(0, 3.5))), float(r.uniform(-.9, .9)), True); u += float(r.exponential(np.interp(u-t0, [0, .6, 2.4], [.05, .11, .20])))      # small stones rain on the tarmac

# ---------------------------------------------------------------- S10: four things in the cockpit, one small exact sound each
def shot10(k, S, t):
    """under all four: engine and road, muffled, as heard inside the helmet. start cover (stands still: one dry click) | lap timer: a tick, its lead swings | GoPro: one click, its screen refocuses | badge and stitching: a touch of metal, a glove along the seam"""
    lib = k.lib; f = S["fx"]; hit = lib.hit; db = lambda x: 10**((np.asarray(x)+5.)/20); c = [T("S10", 1.5*j) for j in range(4)]; n = int((END("S10")-c[0])*SR); i = int(c[0]*SR); j = int(1.92*SR); inn = k.stem("engine", "road", "wind", "body_shake", "gear_whine", "wet_road", "crackle_shifts")[j:j+n]; inn = filt(inn, fir([20, 50, 100, 200, 400, 800, 1300, 2200, 4000, 20000], [-16, -7, -3, -1, 0, -1, -6, -17, -34, -60])); inn = fit(inn, -22.5, .1, 2.7, q=50); lv = gaussian_filter1d(loud(inn, .30), 14); lv[:18] = lv[18]; inn = inn*10**(np.clip(-21.5-np.interp(np.arange(n), np.arange(len(lv))*480, lv), -8, 8)/20)[:, None]; S["engines"][i:i+n] += edges(inn, .006, .006)      # the film's engine and road (2.9 s of full load in fourth) as they get through a helmet, some 9 dB below S9 and full of middle, so that a phone plays it too
    at(f, hit("zivko", 2.72, .26, 130, None, 1., .7, .004), c[0]+.02, db(-8), -.05); at(f, hit("miata_glove", 7.24, .10, 220, 6000, 1., .7, .004), c[0]+.02, db(-15), -.10)
    at(f, hit("relay_bmw", 2.98, .05, 900), c[1]+.02, db(-13), .1)
    for u, p, g in ((.20, .50, -25), (.46, .35, -28)): at(f, hit("buckle", 14.9 if u < .3 else 15.57, .09, 350, 5000, .8, .7, .003), c[1]+u, db(g), p)
    at(f, hit("cam_lenscap", .19, .10, 260, None, 1., .7, .003), c[2]+.02, db(-11), .1)
    for j in range(3): at(f, hit("cam_aperture", (.02, .08, .125)[j], .035, 600), c[2]+.20+.06*j, db(-26), .15)
    z, p = hit("latch_steel", .545, .40, 900, None, 48*U/1497.5, .85, .003); add(f, z, c[3]+.02-p, db(-15), .05); z = X.zbp(lib.full("suede").mean(1)[int(.25*SR):int(.80*SR)], 260, 8000); add(f, X.pan(edges(z/np.abs(z).max(), .10, .22), np.linspace(-.35, .35, len(z))), c[3]+.09, db(-21))

# ---------------------------------------------------------------- S11: the film's camera again; every wipe opens the sound, then one breath, then the film
def shot11(k, S, t):
    """five layers of the same moment, each wiped in from left to right, so it enters the left ear first: 1 glowing wireframe and laser scan = the bare lines of the engine (its orders alone, no noise, no body) among points of light | 2 clay = only its weight |
    3 sunlight = more of the engine, first air | 4 the ungraded camera picture = what a small camera microphone hears | 5 the finished picture: one breath, the bass is held back, the V12 winds up | then the film itself (S12), same recording, same time line"""
    lib, t0, t1 = k.lib, T("S11"), END("S11"); n = int((t1-t0)*SR); i = int(t0*SR); j = int(round(float(ft("S11", t0))*SR)); s = slice(j, j+n); b = np.arange(n)/SR/BT; nn = np.arange(n)/SR*FPS+1; F = S["film"]; bw = [(m-1)/12 for m in WIPES11]
    def won(m):      # share of the picture (left ear, right ear) which the wipe around picture m has already changed
        u = np.clip((nn-m+HALF11)/(2*HALF11), 0, 1); u = u*u*(3-2*u); return np.stack([np.clip(u*1.7, 0, 1), np.clip(u*1.7-.7, 0, 1)], 1)
    G = [np.ones((n, 2))]+[won(m) for m in WIPES11]+[np.zeros((n, 2))]; W_ = [np.sin(.5*np.pi*G[a])*np.cos(.5*np.pi*G[a+1]) for a in range(5)]; sec = lambda a: (([0]+bw)[a]*BT+.2, (bw+[10])[a]*BT-.2)
    Q = k.Q; rpm = M.shuffle(dict(Q, rpm=M.shiver(Q, k.an, Q["rpm"], Q["s"], Q["shifts"]))); a0, a1 = j-SR//4, j+int(1.6*SR); ph = np.cumsum(rpm)[a0:a1]/60/SR; ex = k.stem("engine")[a0:a1]; li = np.zeros_like(ex); ii = np.arange(len(ex))
    for o, g in ((3, -9), (4.5, -5), (6, 0), (7.5, 0), (9, 2), (10.5, 3), (12, 5), (15, 7), (18, 9), (21, 11), (24, 13), (30, 15)):
        for c in (0, 1): z = C.demod(ex[:, c], ph, o, 9.); jj = np.arange(len(z))*48; li[:, c] += db(g)*2*np.real((np.interp(ii, jj, z.real)+1j*np.interp(ii, jj, z.imag))*np.exp(2j*np.pi*o*ph))
    wire = np.zeros((n, 2)); m = min(n, len(li)-SR//4); wire[:m] = li[SR//4:SR//4+m]; y = fit(wire, -22.0, *sec(0), q=60)*W_[0]
    r = np.random.default_rng(111); tk = points(k); pt = np.zeros((n+SR, 2)); u = 0.
    while u < (bw[0]+.4)*BT: z = tk[r.integers(len(tk))]; X.putw(pt, rd(np.r_[z, np.zeros(8)], np.arange(0, len(z)-1, float(r.uniform(.8, 1.25)))), u, float(db(r.normal(0, 4))), float(r.uniform(-1, 1))); u += float(r.exponential(1/70.))
    S["air"][i:i+n] += fit(pt[:n], -26.5)*W_[0]
    en = k.stem("engine", "shift_kick", "body_shake", "crackle_shifts", "gearbox")[s]; ar = k.stem("wind", "road", "wake_buffet", "passing", "paddle", "wet_road")[s]; mx = k.mix[s]; lo = X.bp(X.bp(k.stem("engine", "body_shake")[s], None, 270), None, 270); y += fit(lo, -18.5, *sec(1), q=50)*W_[1]; y += (fit(X.bp(en, None, 720), -17.5, *sec(2), q=60)+fit(X.bp(ar, None, 1800), -24., *sec(2), q=60))*W_[2]
    cam = filt(mx, fir([20, 120, 220, 500, 1000, 2000, 3500, 5500, 8000, 20000], [-40, -20, -7, -1, 1, 4, 3, -4, -18, -50])); cam = cam.mean(1)[:, None]*.85+cam*.15; cam = np.tanh(cam/cam.std()*.55); y += fit(cam, -16.0, *sec(3), q=60)*W_[3]
    b4 = bw[3]; y += sweep(mx, ramp(b, [(b4-.5, 90), (b4+.6, 260), (10, 420)]), "hp")*db(ramp(b, [(b4-.5, -3), (b4+.6, -5.5), (9.9, -2.5), (10, -2.5)]))[:, None]*W_[4]; F[i:i+n] += edges(y, .004, .0002)
    m = int((10-b4)*BT*SR); u = np.arange(m)/m; rate = 1/6*(6**u); st = rd(k.steady(61), 3*SR+np.cumsum(rate)); st = filt(st, fir(M.CAB_F, M.CAB_D)); add(S["engines"], edges(fit(decor(st, 10, 30, .7)*(u**1.6)[:, None], -17.5, w=.2), .05, .010), t1-m/SR)      # the engine winds up from the drone and arrives on the film's own note
    br = lib.full("gasp_owen").mean(1); br = X.zbp(br, 200, 7000); z = rd(np.r_[br, np.zeros(100)], np.arange(0, len(br)-1, .85)); add(S["fx"], fit(z, -25, w=.2), t0+(b4+.35)*BT)

# ---------------------------------------------------------------- the end: hard cut to black on the blip of the last downshift (film 15.575 s)
ECHO = ((.23, -5, 3600, -.5), (.47, -10, 2500, .6), (.78, -15, 1700, -.3), (1.12, -21, 1200, .4))      # what the valley gives back: seconds after the blip, dB, treble left (Hz), direction
def black(k, S, t):
    """the film stops dead, without a fade; in the black the valley gives back the blip four times, each time later, softer and duller, while the car itself, heard from outside, crackles away behind the trees.
    (Everything through an echo recorded from a shot reads as gunfire far away, whatever goes in: twelve versions were tried. So the repeats are spread by a short soft diffusion instead, and only a trace of the real forest is left)"""
    t1 = P(CUTS["BLACK"][0]); fc = float(ft("S12", t1)); W = k.rooms(); n = int(2.2*SR); u = np.arange(n)/SR; x = k.v12()[int((fc-.16)*SR):int((fc-.16)*SR)+n]; x = np.r_[edges(x, .004, .2), np.zeros(n-len(x))]; x = X.bp(x, 110, None)
    def smear(z, ms, seed): r = np.random.default_rng(seed); m = int(ms*48); h = r.standard_normal((m, 2))*np.exp(-np.arange(m)/(m/3.2))[:, None]*np.minimum(1, np.arange(m)/(.18*m))[:, None]; return conv(z, h/np.sqrt((h**2).sum(0)))
    y = np.zeros((n+2*SR, 2)); d = X.bp(x, None, 3800)*np.exp(-np.maximum(u-.16, 0)/.55); d = sweep(d, np.interp(u, [0, .3, 1.4], [4200, 2600, 900])); y[:n] += .5*smear(d, 55, 1)[:n]; m = int(.42*SR); b = x[:m]*np.clip((.42-u[:m])/.16, 0, 1)
    for j, (a, g, f, p) in enumerate(ECHO): z = smear(X.pan(X.bp(b, None, f), p), 70+60*j, 10+j); i = int(a*SR); e = min(len(z), len(y)-i); y[i:i+e] += z[:e]*db(g)
    w = X.pan(x*np.exp(-u/.3), .1); y[:n] += .12*sum(g*conv(w, W[q])[:n] for q, g in (("forest", 1.), ("valley", .9))); y = y[int(.16*SR):int(.16*SR)+n]; i = int(round(t1*SR)); S["engines"][i:i+n] += fit(y, -20.5, w=.2)*np.minimum(1, np.arange(n)/(.004*SR))[:, None]

# ---------------------------------------------------------------- the pulse: gear clicks, relay, pump, engine beats
def pulse(k, S, t):
    P = S["pulse"]; q = lambda s, b: T(s, b)
    def B_(s, bs, g, **a):
        for j, b in enumerate(bs): z, p = beat(k, j, **a); add(P, z, q(s, b), db(g[j] if hasattr(g, "__len__") else g))
    def R_(s, bs, g, p=.22):
        for j, b in enumerate(bs): at(P, relay(k, j), q(s, b), db(g-(0 if j % 2 == 0 else 3)), p*(-1)**j)
    def G_(s, bs, g, **a):
        for j, b in enumerate(bs): at(P, gear(k, j, **a), q(s, b), db(g), .12*(-1)**j)
    def U_(s, b0, b1, g, up=0.): n = int((b1-b0)*BT*SR); z = pump(k, n); add(P, edges(fit(z, g)*(np.linspace(db(up), 1, n)[:, None] if up else 1), .01, .02), q(s, b0))
    e = np.arange(0, 20, .5)
    B_("S2", (8, 10, 12), (-19, -16, -19), lp=260); B_("S3", (2, 4), -15, lp=500)
    B_("S4", (0, (FRONT4-1)/12, (DONE4-1)/12), (-15, -13, -19), lp=420)
    B_("S6", (0,), -17, lp=300, dec=.07)      # S5 has no low beat at all, S6 one on the cut, 1.9 s before the paddle stops: nothing may cover the mechanics
    B_("S7", range(7), [-9, -17, -12, -17, -11, -17, -12], lp=900); R_("S7", (.5, 1.5, 2.75, 3.5, 4.5, 5.5, 6.25, 6.5, 6.75), -19); G_("S7", (1, 3.5, 5), -8.5); U_("S7", 0, 7, -28)
    B_("S8", (0,), -13, lp=500, dec=.12)
    B_("S9", (2, 3), (-14, -15), lp=700); U_("S9", 0, 5, -28); R_("S9", (1.5, 2.5, 3.5, 4.5), -21)
    B_("S11", (0, 1.5, 2, 3.5, 4, 5.5, 6, 7, 7.5), [-13, -21, -10, -19, -9, -18, -8, -16, -14], lp=700); R_("S11", (.5, 1, 2.5, 3, 4.5, 5, 5.25, 6.25, 6.5, 6.75, 7.25, 7.75), -20); G_("S11", (0, 2, 4, 6), -9.5); G_("S11", (3, 5, 6.5, 7), -16); U_("S11", 0, 8, -25, -12)
    B_("S12", (0,), -9, lp=1200, dec=.2)

SHOTS = dict(S2=shot2, S3=shot3, S4=shot4, S5=shot5, S6=shot6, S7=shot7, S8=shot8, S9=shot9, S10=shot10, S11=shot11, BLACK=black, pulse=pulse); LAYERS = ("film", "freeze", "drone", "air", "clay", "water", "engines", "earth", "fx", "pulse")
def main():
    global N
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--work", required=True); H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); ap.add_argument("--film", default=H+"/audio/v6"); ap.add_argument("--data", default=H+"/data"); ap.add_argument("--cuts"); ap.add_argument("--only", default=""); ap.add_argument("--level", nargs="*", default=[]); ap.add_argument("--stems", action="store_true"); a = ap.parse_args()
    for q in a.level: x, v = q.split("="); LEV[x] = float(v)
    if a.cuts:      # {"CUTS": {"S1": [1, 141], ...}, "FILM": {...}, "SLOW": {...}, "STOP6": 718}: only what changed
        J = json.load(open(a.cuts)); CUTS.update({q: tuple(v) for q, v in J.get("CUTS", {}).items()}); FILM.update(J.get("FILM", {})); SLOW.update(J.get("SLOW", {})); globals().update(STOP6=J.get("STOP6", STOP6))
    N = int(round(END("BLACK")*SR)); t = np.arange(N+8*SR)/SR; k = Kit(a.work, a.film, a.data); S = {q: new() for q in LAYERS}
    for q, f in SHOTS.items():
        if not a.only or q in a.only.split(","): f(k, S, t); print(q, end=" ", flush=True)
    for s, e in (("S1", .010), ("S12", .0002)): i, j, m = int(round(T(s)*SR)), int(round(float(ft(s, T(s)))*SR)), int(round((END(s)-T(s))*SR)); x = k.mix[j:j+m]; S["film"][i:i+len(x)] += edges(x, e, .0015) if s == "S12" else x*np.minimum(1, np.arange(len(x))/(e*SR))[:, None]
    for q in S:
        if q in LEV: S[q] = S[q]*db(LEV[q])
    fo = np.clip((P(SILENT)-t)/.32, 0, 1)[:, None]**2      # the last of the echo
    for q in S: S[q] *= fo
    y = sum(S.values())[:N]; g = 0.; os.makedirs(a.out, exist_ok=True)
    for _ in range(5): m = M.limit(y*db(g)); g += -14.0-float(M.lufs(m))
    m = M.limit(y*db(g)); edge = np.minimum(1, np.arange(N)/(SR*.004))[:, None]; m = m*edge; sf.write(a.out+"/mix.wav", m, SR, subtype="PCM_24"); np.savez(a.cache if hasattr(a, "cache") else k.cache+"/layers.npz", **{q: (v[:N]*db(g)).astype("float32") for q, v in S.items()})
    tp = float(20*np.log10(np.abs(signal.resample_poly(m, 4, 1, axis=0)).max())); gr = 20*np.log10(np.maximum(np.abs(y*db(g)).max(1), 1e-9))-20*np.log10(np.maximum(np.abs(m).max(1), 1e-9)); L = loud(m); worst = [round(float(uniform_filter1d(np.where(np.abs(m).max(1) > .3, gr, 0), 480)[int(T(s)*SR):int(END(s)*SR)].max()), 1) for s in CUTS]
    if a.stems:
        os.makedirs(a.out+"/stems", exist_ok=True)
        for q, v in S.items(): sf.write(f"{a.out}/stems/stem_{q}.wav", (v[:N]*db(g)*.5*edge).astype("float32"), SR, subtype="PCM_24")
    rep = dict(duration=N/SR, pictures=round(N/SR*FPS), lufs=round(float(M.lufs(m)), 2), true_peak_db=round(tp, 2), gain_on_everything_db=round(g, 2), stem_scale=.5, limiter_db_per_shot=dict(zip(CUTS, worst)), shots={s: dict(first=CUTS[s][0], last=CUTS[s][1], start_s=round(T(s), 3), max=round(float(L[int(T(s)*100)+10:int(END(s)*100)-10].max()), 1), median=round(float(np.median(L[int(T(s)*100)+10:int(END(s)*100)-10])), 1)) for s in CUTS}); json.dump(rep, open(a.out+"/report.json", "w"), indent=1); print("\n", {q: rep[q] for q in ("lufs", "true_peak_db", "gain_on_everything_db", "limiter_db_per_shot")})
    for s in CUTS: i, j = int(T(s)*100)+15, int(END(s)*100)-15; print(f"  {s:4s} max {L[i:j].max():6.1f}  median {np.median(L[i:j]):6.1f}  min {L[i:j].min():6.1f}")
if __name__ == "__main__": main()
