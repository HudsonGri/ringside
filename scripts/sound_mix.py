"""Cockpit mix for the Fuchsroehre shot, driven only by telemetry.
usage: sound_mix.py telemetry.csv OUTDIR [--work WORKDIR] [--seed N]      (anim.npz, events.json, glass_hits.json, glass_hits_r2.json and wetness.json are read from beside the csv; WORKDIR holds src/ an/ geo/)
Writes 48 kHz / 24-bit stereo stems, premaster and mix.wav (same length as the telemetry). See notes/sound.md for sources and method."""
import sys, os, csv, json, argparse, numpy as np, soundfile as sf
from scipy import signal
from scipy.ndimage import gaussian_filter1d, uniform_filter1d, median_filter, maximum_filter1d
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sound_track as T, sound_engine as E, sound_cabin as C, sound_pass as PS, sound_fx as X, sound_wet as WT
SR = 48000; db = lambda x: 10**(np.asarray(x)/20); rdb = lambda x: 20*np.log10(np.sqrt(np.mean(np.asarray(x, float)**2))+1e-12)

# ---------------------------------------------------------------- telemetry
def telemetry(csvf, npz=None):
    r = list(csv.DictReader(open(csvf))); C = {k: np.array([float(q[k]) for q in r]) for k in r[0]}; dt = C["t"][1]-C["t"][0]; dur = len(r)*dt; n = int(round(dur*SR)); t = np.arange(n)/SR
    up = lambda k: np.interp(t, C["t"], C[k]); near = lambda k: C[k][np.clip(np.round(t/dt).astype(int), 0, len(r)-1)]
    Q = dict(t=t, n=n, v=up("speed_kmh")/3.6, rpm=up("rpm"), thr=up("throttle"), brk=up("brake"), steer=up("steer_deg"), ax=up("ax"), ay=up("ay"), az=up("az"), gear=near("gear"), s=up("s") if "s" in C else None,
             lrpm=up("lead_rpm"), lthr=up("lead_throttle") if "lead_throttle" in C else up("throttle"), lgear=near("lead_gear") if "lead_gear" in C else near("gear"), dist=up("lead_dist"))
    if npz and os.path.exists(npz):
        z = np.load(npz); zt = z["t"]; f = lambda k: np.interp(t, zt, z[k]); st = lambda k: z[k][np.clip(np.round(t/(zt[1]-zt[0])).astype(int), 0, len(zt)-1)]
        if abs(np.interp(C["t"], zt, z["ego_rpm"]) - C["rpm"]).mean() < 60:      # same run as the csv -> use the smooth 200 Hz curves
            Q.update(v=f("ego_v"), rpm=f("ego_rpm"), thr=f("ego_throttle"), brk=f("ego_brake"), steer=f("steer"), ax=f("ego_ax"), ay=f("ego_ay"), az=f("ego_az"), gear=st("ego_gear"), s=f("ego_s"), lrpm=f("lead_rpm"), lthr=f("lead_throttle"), lgear=st("lead_gear"), dist=f("dist"))
            if "vib" in z.files: Q["vib"] = np.interp(t, zt, np.sqrt((signal.detrend(z["vib"], axis=1)**2).mean(0)))
            for a, b in (("grass_f", "lead_grass_f"), ("grass_r", "lead_grass_r"), ("lead_yaw", "lead_slide_yaw"), ("lbrk", "lead_brake"), ("x", "ego_x"), ("y", "ego_y")):
                if b in z.files: Q[a] = f(b)
        else: print("WARNING: anim.npz does not match the csv, using 25 fps csv only")
    if "vib" not in Q: Q["vib"] = 1+.35*np.abs(X.nz(n, 3, 30, 99))
    Q["shifts"] = [(i/SR, int(Q["gear"][i]), int(Q["gear"][i+1])) for i in np.where(np.diff(Q["gear"]) != 0)[0]]; Q["lshifts"] = [(i/SR, int(Q["lgear"][i]), int(Q["lgear"][i+1])) for i in np.where(np.diff(Q["lgear"]) != 0)[0]]
    return Q

# ---------------------------------------------------------------- helpers
def smooth(x, up_ms, dn_ms):
    """one-pole follower with separate rise and fall times, run at 1 kHz"""
    y = x[::48].astype(float).copy(); a, b = np.exp(-1/up_ms), np.exp(-1/dn_ms); s = y[0]
    for i, q in enumerate(y): s = (a if q > s else b)*s + (1-(a if q > s else b))*q; y[i] = s
    return np.interp(np.arange(len(x)), np.arange(len(y))*48, y)
def win(t, a, b, r=.012): return np.clip((t-a)/r, 0, 1)*np.clip((b-t)/r, 0, 1)
def fir(f, d, taps=2047):
    g = np.linspace(0, SR/2, 4097); h = signal.firwin2(taps, g, db(np.interp(np.log2(np.maximum(g, 1)), np.log2(f), d)), fs=SR); return signal.minimum_phase(h, method="homomorphic", half=False)
def filt(x, h): return signal.fftconvolve(x, h, "full", axes=0)[:len(x)] if x.ndim == 1 else np.stack([filt(x[:, i], h) for i in range(x.shape[1])], 1)
def bp(x, a=None, b=None, o=2):
    s = signal.butter(o, (a, b) if a and b else (a or b), "bp" if a and b else ("hp" if a else "lp"), fs=SR, output="sos"); return signal.sosfilt(s, x, axis=0)
def pan(m, p):  # -1 left .. +1 right, constant power, small
    a = (p+1)*np.pi/4; return np.stack([m*np.cos(a)*np.sqrt(2), m*np.sin(a)*np.sqrt(2)], 1)

# exhaust microphone -> cockpit: (996 GT3 cabin order envelope on load) minus (Aventador exhaust-mic order envelope on load), both measured, 0 dB at 713 Hz.
# Below 1 kHz taken at 75 %; above it relaxed to about 40 % because this car is stripped, caged and has its intake behind the bulkhead.
CAB_F = [20, 60, 110, 140, 178, 224, 283, 356, 449, 566, 713, 898, 1131, 1425, 1796, 2263, 2851, 3592, 4525, 5702, 8000, 12000, 20000]
CAB_D = [-20, -3, 5.5, 7, 7, 5.5, 4, 3, 1.5, -2, 0, -.5, -2, -2.5, -2.5, -2.5, -2.5, -3, -3.5, -5, -9, -15, -26]
# ---------------------------------------------------------------- engine
def shiver(Q, an, rpm, s, shifts, k=.30):
    """put back the driveline wobble the same metre of road gave a real GT3. The raw estimate is 0.7-1.4 % rms at 4-12 Hz, but part of that is
    estimation noise: used in full it turns into audible vibrato, so 30 % is applied"""
    z = np.load(an+"/bed.npz"); s0 = z["s"]+np.arange(len(z["s"]))*1e-6; tau = np.interp(s, s0, z["s_t"]-float(z["t0"])); j = np.interp(tau*500, np.arange(len(z["jit"])), z["jit"]); w = np.ones(len(rpm))
    for ts, a, b in shifts: w *= 1-.85*win(Q["t"], ts-.09, ts+.09, .03)
    return rpm*(1+k*j*w)
AVT_ON = [(100, 118.55), (158, 177.85), (208, 225.4), (262.3, 270.4), (296.8, 302.85), (332, 341.85), (357.3, 363.1), (404, 417.4), (458, 469.4)]
AVT_OFF = [(119.2, 134), (178.55, 190.5), (226.15, 236.5), (271.0, 276.5), (303.6, 309), (342.5, 352), (363.75, 372.5), (418.2, 427.5), (470.4, 486)]
CUP_ON = [(11.9, 13.1), (13.55, 14.95), (15.35, 17.0), (17.45, 20.2), (51.6, 52.6), (53.0, 54.4), (54.8, 57.0), (57.4, 60.6), (78.9, 79.9), (80.3, 81.9), (113.2, 114.9), (115.2, 116.4), (116.8, 118.4), (179.6, 181.1), (181.5, 184.0), (184.4, 188.0), (204.5, 206.4), (206.8, 210.2), (210.6, 214.2)]
CUP_OFF = [(20.6, 22.7), (61.2, 64.7), (65.4, 66.6), (68.2, 69.7), (84.4, 86.0), (188.4, 191.0), (192.4, 193.6), (195.0, 196.3), (214.6, 216.6), (217.4, 218.6), (219.4, 220.9)]

def order_eq(x, rpm, gains, bw=8.0):
    """change the level of single engine orders in place: demodulate on crank phase, narrow low-pass, add back scaled"""
    ph = np.cumsum(rpm)/60/SR; D = 48; aa = signal.firwin(961, .45*SR/D, fs=SR); b = signal.firwin(201, bw, fs=SR/D); y = x.astype(float).copy(); i = np.arange(len(x))
    for k, g in gains.items():
        e = np.exp(-2j*np.pi*k*ph); z = signal.fftconvolve(x*e, aa, "same")[::D]; z = signal.fftconvolve(np.pad(z, 100, mode="reflect"), b, "same")[100:-100]; j = np.arange(len(z))*D
        y += (db(g)-1)*2*np.real((np.interp(i, j, z.real)+1j*np.interp(i, j, z.imag))*np.conj(e))
    return y
BAY = .35           # engine-bay layer re the exhaust layer on full load
OFF_DROP = 8.5      # dB, engine alone on overrun below full load in the cabin (17 dB at the exhaust flange; with crackle on top the lift ends up 4-6 dB down, as measured on an SVJ)
SURGE = 1.0      # drive coming back after an upshift: measured on 13 upshifts of a 997 Cup, the middle of the spectrum returns 3.5 dB above where it was (best 6), with 10 dB more bass
def load_curve(Q, thr, shifts, blip=.85, surge=0.):
    t = Q["t"]; L = smooth(thr, 32, 42); A = np.ones(len(t))
    for ts, a, b in shifts:
        if b > a: L = L*(1-.9*win(t, ts-.050, ts+.030)); A = A*(1-.50*win(t, ts-.048, ts+.028))*(1+.22*win(t, ts+.030, ts+.085, .015))*(1+surge*(t > ts+.024)*(.95*np.exp(-np.maximum(t-ts-.024, 0)/.17)+.28*np.exp(-np.maximum(t-ts-.024, 0)/.8)))
        else: L = np.maximum(L, blip*win(t, ts-.055, ts+.060, .018))
        if surge: q = np.maximum(t-ts-.028, 0); A = A*(1+surge*(.12 if b > a else .08)*(q > 0)*np.exp(-q/.11)*np.cos(2*np.pi*10.5*q))      # the driveline rocks once or twice
    return np.clip(L, 0, 1), A
def shuffle(Q):
    """the same rocking in the revs"""
    r = Q["rpm"].copy()
    for ts, a, b in Q["shifts"]: q = np.maximum(Q["t"]-ts-.028, 0); r *= 1+(.007 if b > a else .004)*np.exp(-q/.15)*np.sin(2*np.pi*10.5*q)
    return r
def engine(Q, src, an, seed, H):
    """exhaust recording + engine-bay recording, same crank phase, through the cabin pair; overrun from real coast-downs"""
    B1 = E.Bank("avt_on", src+"/avt_onboard.flac", an+"/avt_onboard_rpm.npz", AVT_ON, an); B0 = E.Bank("avt_off", src+"/avt_onboard.flac", an+"/avt_onboard_rpm.npz", AVT_OFF, an); B2 = E.Bank("tr_on", src+"/testarossa.flac", an+"/testarossa_rpm.npz", C.TR_ON, an)
    L, A = load_curve(Q, Q["thr"], Q["shifts"], surge=SURGE); a = (.5*np.pi*L**.75)[:, None]; full = Q["thr"] > .9; full = full if full.any() else Q["thr"] >= Q["thr"].max()*.9; rms = lambda x: np.sqrt((x[full]**2).mean()); h = fir(CAB_F, CAB_D); hb = fir([20, 60, 120, 250, 600, 1200, 2500, 4000, 7000, 12000, 20000], [-20, -4, 0, 1, 0, 0, -1.5, -4, -8, -16, -30])
    ex, g1 = C.calibrated(bp(B1.render(Q["rpm"], seed=seed), 45), Q["rpm"], H, full, lambda x: filt(x, h)); bay, g2 = C.calibrated(order_eq(bp(B2.render(Q["rpm"], seed=seed+10), 60), Q["rpm"], {1: -4, 2: -9, 2.5: -6, 5: -5}), Q["rpm"], H, full, lambda x: filt(x, hb)); on, g3 = C.rebalance(ex/rms(ex)+BAY*bay/rms(bay), Q["rpm"], full)
    def climb(x, slope):      # single cabin resonances must not make low revs louder than high ones: loudness (0.35 s) is steered to rise with rpm, fast detail is untouched
        e = np.sqrt(uniform_filter1d((x**2).mean(1), int(.35*SR)))+1e-9; c = slope*(uniform_filter1d(Q["rpm"], int(.2*SR))-7300)/1000-20*np.log10(e/np.median(e)); return x*db(gaussian_filter1d(np.clip(c[::48], -8, 8)*.85, 90).repeat(48)[:len(x)])[:, None]
    on = climb(on, 3.2); R = rms(on); on /= R; bay = climb(bay, 3.2); bay = bay/rms(bay)*BAY/np.sqrt(1+BAY**2)
    off = C.through(filt(order_eq(bp(B0.render(Q["rpm"], seed=seed+1), 70), Q["rpm"], {1.5: -4, 2: -9, 3: -2, 6: -2, 9: 3, 12: 4}), h), H); off = climb(off, 2.4); off *= db(-OFF_DROP)/np.sqrt((off**2).mean()); off = off+bay*db(-OFF_DROP-5.0)
    n = Q["n"]; v = Q["vib"]/np.median(Q["vib"]); fl = 1+np.clip(v, .6, 1.8)*.5*(.055*X.nz(n, 4, 12, 61)+.075*X.nz(n, 12, 30, 62)+.05*X.nz(n, 30, 60, 63))      # body shake moves panels and microphone: the flutter every onboard has
    return (on*np.sin(a)+off*np.cos(a))*(A*fl)[:, None], on, L, (g1, g2, g3)

# ---------------------------------------------------------------- crackle, shift bangs
class Pops:
    def __init__(s, f): z = np.load(f); s.d, s.o, s.src = z["data"], z["off"], z["src"]
    def get(s, rng, kinds):
        i = rng.choice(np.where(np.isin(s.src, kinds))[0]); x = s.d[s.o[i]:s.o[i+1]]; r = rng.uniform(.90, 1.12); return np.interp(np.arange(0, len(x)-1, r), np.arange(len(x)), x)*rng.choice((-1, 1))
def overrun(Q, thr, rpm, shifts):
    """0..1 crackle intensity: starts ~70 ms after a lift, fades over a couple of seconds, wakes again at each downshift"""
    t = Q["t"][::48]; th = thr[::48]; rp = rpm[::48]; I = np.zeros(len(t)); age = .6 if th[0] < .08 else 0.; e = 0.
    ds = [ts for ts, a, b in shifts if b < a]
    for i in range(len(t)):
        if th[i] < .08: age += .001
        else: age = 0.
        k = min(1, max(0, (age-.07)/.09))*(.42+.58*np.exp(-max(0, age-.16)/1.3)) if age > 0 else 0.
        for d in ds:
            if 0.03 < t[i]-d < .8 and th[i] < .08: k = max(k, .95*np.exp(-(t[i]-d-.03)/.45))
        I[i] = k*np.clip((rp[i]-2800)/3800, 0, 1.1)
    return I
def crackle(Q, I, P, rng, n, mid=-6.5, kinds=("viper", "amg", "avt")):
    y = np.zeros((n+SR, 2)); t = 0.0; ev = []
    while t < n/SR-.02:
        k = I[min(int(t*1000), len(I)-1)]
        if k < .03: t += .004; continue
        # measured on an SVJ: gaps 7 / 13 / 25 ms (p10/50/90); peaks -16 / -4.7 / +3.7 dB (p5/50/95) re on-load level
        t += float(np.clip(rng.lognormal(np.log(.013), .50), .004, .08))/max(k, .25)**.8; g = np.clip(rng.normal(mid, 6.3), -20, 4.5) + 9*np.log10(max(k, .05))
        big = g > mid+7.5; x = P.get(rng, ("avt", "amg") if big and "avt" in kinds else ("viper",)); i = int(t*SR)
        if i+len(x) < len(y): y[i:i+len(x)] += pan(x*db(g), rng.uniform(-.35, .35)); ev.append((t, g))
    return y[:n], ev

# ---------------------------------------------------------------- noise beds
def grains(x, pos, ratio, gain, n, rng, g=.10, jit=.012):
    """power-complementary overlap-add; pos(t)-> read position in s, ratio(t)-> playback rate, gain(t)"""
    N = int(g*SR); H = N//2; w = np.sin(np.pi*(np.arange(N)+.5)/N); y = np.zeros(n+2*N)
    for a in range(-H, n, H):
        c = min(max(a+H, 0), n-1); r = ratio[c]; p = pos[c]*SR + rng.uniform(-jit, jit)*SR + (np.arange(N)-H)*r; y[a+N:a+2*N] += E.cubic(x, np.clip(p, 2, len(x)-4))*w*gain[c]
    return y[N:N+n]
KERB_DB = 0.0      # --kerb: trim of the real kerb strike (lap time 58.2-58.95 s = track position ~4205-4225 m)
def road(Q, an, rng, kerb=None):
    z = np.load(an+"/bed.npz"); x = z["bed"].copy(); q = np.arange(len(x))/SR+float(z["t0"]); x *= (1+(db(KERB_DB)-1)*win(q, 58.15, 58.98, .08)).astype("float32"); st, s = z["s_t"]-float(z["t0"]), z["s"]; vg = np.maximum(np.gradient(gaussian_filter1d(s, 12), st), 15); s0 = s+np.arange(len(s))*1e-6
    S_ = Q["s"]
    if kerb:      # the recorded lap is placed to about +-40 m; where our wheel really rides the kerb, slide it those last few metres so that strike and picture agree
        e = uniform_filter1d(bp(x, 40, 400).astype(float)**2, int(.03*SR)); i = int((58.15-float(z["t0"]))*SR); j = int((58.98-float(z["t0"]))*SR); c = np.cumsum(e[i:j]); hit = (i+int(np.searchsorted(c, .5*c[-1])))/SR; sk = float(np.interp(np.mean(kerb), Q["t"], Q["s"])); off = float(np.interp(hit, st, s0))-sk
        if abs(off) < 40: S_ = Q["s"]+off*np.exp(-.5*((Q["s"]-sk)/22)**2); print("kerb strike moved by", round(off, 1), "m")
    tau = np.interp(S_, s0, st); vb = np.interp(tau, st, vg); q = Q["v"]/vb; ratio = np.clip(q, .7, 1.8)**.45; gain = np.clip(q, .6, 2.0)**1.5
    A, B = grains(x, tau, ratio, gain, Q["n"], rng), grains(x, tau, ratio, gain, Q["n"], np.random.default_rng(77)); lo = bp(A, None, 170, 3); y = np.stack([lo+bp(A, 170, None, 3), lo+bp(B, 170, None, 3)], 1)
    # load: compression and lateral g push the tyres harder into the texture
    F = 1 + .45*np.clip(smooth(Q["az"], 25, 60), -.4, 1.1) + .16*np.clip(np.abs(smooth(Q["ay"], 30, 60))-.5, 0, 1.5); hump = bp(y, None, 140, 2)*(np.clip(smooth(np.maximum(Q["az"], 0), 25, 90), 0, 1.1)*1.1)[:, None]
    y = y*F[:, None]+hump; return filt(y, fir([20, 120, 300, 600, 1200, 2500, 5000, 9000, 20000], [0, 0, .5, 2, 3.5, 4.5, 4.5, 1, -10])), tau+float(z["t0"])
def wind(Q, src, an, rng, lib):
    f = an+"/wind.npy"
    if not os.path.exists(f):
        import sound_bed as SB
        x, _ = T.load(src+"/ring_gt3_int.flac", t0=399, t1=416.5); x = x[:, 0]; z = np.load(an+"/ring_gt3_int_rpm.npz"); q = (z["t"] > 398.8) & (z["t"] < 416.7); ph, _ = T.refine(x, SR, z["t"][q]-399, z["rpm"][q], orders=(1.5, 3, 4.5, 6), bw=7.0); np.save(f, SB.remove_engine(x, SR, ph))
    x = np.load(f); n = Q["n"]; L = len(x)/SR; out = []
    for k in (0, 1): p = (1.0+3.1*k + (Q["t"]*.93) % (L-6.0)); out.append(grains(x, p, np.full(n, 1.0), (Q["v"]/66.0)**3, n, np.random.default_rng(31+k), g=.16, jit=.05))
    y = bp(np.stack(out, 1), 200, 9000, 2); u = Q["v"]/66.0;
    lo, hi = bp(y, None, 900, 2), bp(y, 900, None, 2); gust = db(1.2*X.nz(n, .4, 3, 8)+.9*X.nz(n, 3, 14, 9)); return (lo+hi*1.25*np.clip(u, .4, 1.4)[:, None]**1.3)*gust[:, None]      # roar grows with v^3, hiss faster still
def wake(Q, src, lib):
    """buffeting in the Porsche's wake: real air through open windows, chopped at 6-16 Hz (Strouhal rate of a car-sized body at this speed), growing as the gap closes"""
    x = lib.full("freeway_open"); x = x[:, [0, 2]] if x.shape[1] >= 3 else np.repeat(x[:, :1], 2, 1); x = X.zbp(x[int(8*SR):int(8*SR)+Q["n"]], 28, 900); x = x/x.std(0); W = np.clip((12.4-Q["dist"])/4.6, 0, 1)**1.4*(Q["v"]/62)**2; n = Q["n"]
    e = np.stack([np.clip(1+.50*X.nz(n, 6, 18, 80+k)+.18*X.nz(n, 1, 4, 84), .12, 2.8) for k in (0, 1)], 1); thud = X.zbp(x, None, 130); return (x*.7+thud*1.1)*e*W[:, None], W
def gearwhine(Q, an, seed):
    z = np.load(an+"/whine.npz"); x, f = z["x"], z["f"].astype(float); segs = []
    for a, b in ((3.4, 7.7), (18, 26), (32.6, 37.3), (40.2, 48.2), (61.4, 67.6), (72.2, 75.4)): i, j = int(a*SR), int(b*SR); u = signal.resample_poly(x[i:j]/np.sqrt(uniform_filter1d(x[i:j].astype(float)**2, SR)+1e-12), 2, 1).astype("float32"); segs.append(E.Seg(u, np.cumsum(f[i:j])/SR, f[i:j]*60, f"w{a}"))
    b = E.Bank.__new__(E.Bank); b.segs = segs; b.grid = np.arange(30000, 120000, 1000.); b.level = np.zeros(len(b.grid)); 
    for s in segs: s.trim = np.zeros(len(b.grid))
    y = b.render(19.3*Q["v"]*60, grain=.45, xf=.12, seed=seed); lo = np.abs(smooth(Q["thr"]-Q["brk"], 60, 90)); return y*(.35+.65*lo)*(Q["v"]/70)**1.2

# ---------------------------------------------------------------- small events
def rattles(Q, src, rng):
    n = Q["n"]; y = np.zeros((n+SR, 2)); bank = []
    for k in ("rattle_lock", "rattle_screws", "rattle_runner"):
        x, _ = T.load(f"{src}/{k}.flac"); x = bp(x.mean(1), 700, 9000); e = uniform_filter1d(np.abs(x), 960); q = np.where(e > np.percentile(e, 60))[0]; bank.append((x/np.percentile(np.abs(x), 99.5), q))
    j = np.abs(np.gradient(gaussian_filter1d(Q["az"], SR*.006))*SR); j = j/np.percentile(j, 97); vb = Q.get("vib"); vb = vb/np.percentile(vb, 97) if vb is not None else np.ones(n)*.4; D = np.clip(.55*j+.45*vb, 0, 1.6); D = maximum_filter1d(D, int(.02*SR)); t = 0.
    while t < n/SR-.3:
        t += rng.exponential(.055); i = int(t*SR)
        if i >= n: break
        if rng.random() > D[i]*.8: continue
        x, q = bank[rng.choice(3, p=(.4, .25, .35))]; L = int(rng.uniform(.03, .13)*SR); a = int(rng.choice(q)); g = x[a:a+L]
        if len(g) < L: continue
        y[i:i+L] += pan(g*np.hanning(2*L)[L//8:L//8+L]*D[i]**1.4*db(rng.normal(0, 4)), rng.uniform(-.7, .7))
    return y[:n], D
def stones(Q, src, rng):
    x, _ = T.load(src+"/pebbles.flac"); x = x[:, 0]; h = signal.sosfiltfilt(signal.butter(3, 1200, "hp", fs=SR, output="sos"), x); e = np.sqrt(uniform_filter1d(h.astype(float)**2, 48).clip(0))[::48]; r = 20*np.log10(e/(median_filter(e, 101)+1e-7)); pk, _ = signal.find_peaks(r, height=16, distance=25); o = pk[np.argsort(-r[pk])[:80]]; C = [h[int(p*48-60):int(p*48+900)] for p in o if 100 < p < len(e)-60]; C = [c/np.abs(c).max()*np.exp(-np.arange(len(c))/380) for c in C if len(c) == 960]
    n = Q["n"]; y = np.zeros((n+SR, 2)); lat = np.clip(np.abs(Q["ay"])-.6, 0, 1); rate = 1.3*(Q["v"]/60)**2*(1+2.2*lat); t = 0.; ev = []
    while True:
        t += rng.exponential(1/6.)
        if t > n/SR-.1: break
        i = int(t*SR)
        if rng.random() < rate[i]/6.:
            c = C[rng.integers(len(C))]; g = np.clip(rng.normal(-7, 6), -22, 3); glass = rng.random() < .18; c = c if glass else bp(c, 500, 3200); y[i:i+960] += pan(c*db(g), rng.uniform(-.2, .8) if glass else rng.uniform(-.8, .8)); ev.append(round(t, 2))
    return y[:n], ev
def scrub(Q, src, rng):
    x, _ = T.load(src+"/skid_wet.flac", t0=17.6, t1=20.8); x = bp(x.mean(1), 220, 6500); n = Q["n"]; m = len(x)-2; tri = lambda q: np.abs((q+m) % (2*m)-m); rd = np.cumsum(np.clip(.84+.16*Q["v"]/60, .7, 1.1)); y = np.stack([E.cubic(x.astype("float32"), np.clip(tri(rd+k*.9*SR), 2, m-3)) for k in (0, 1)], 1)      # read straight through, back and forth: cutting it into grains turned it into static
    slip = np.clip(np.hypot(Q["ay"], np.minimum(Q["ax"], 0)*.8)-1.05, 0, .7)/.7 + .5*np.clip(np.abs(Q["steer"])-13, 0, 8)/8; return y*smooth(slip, 70, 110)[:, None]**1.3
def wet(Q, src, rng):
    x, _ = T.load(src+"/wet_by.flac"); x = x.mean(1); e = uniform_filter1d(x.astype(float)**2, SR//2); c = int(e.argmax())/SR; n = Q["n"]; p = c + .9*np.sin(2*np.pi*Q["t"]/3.7); y = np.stack([grains(x, p, np.ones(n), np.ones(n), n, np.random.default_rng(21+k), g=.12, jit=.12) for k in (0, 1)], 1); return bp(y, 1400, 9000)*((Q["v"]/70)**2)[:, None]
# ---------------------------------------------------------------- lead car
GLASS_F, GLASS_D = [20, 80, 150, 300, 450, 800, 1300, 2200, 3500, 6000, 12000, 20000], [-30, -9, -3, 0, 2, 1, -1, -4, -8, -15, -30, -46]      # polycarbonate screen of a stripped car
def lead(Q, src, an, P, rng, seed, ev, lib):
    B1 = E.Bank("cup_on", src+"/cup997_onboard.flac", an+"/cup997_onboard_rpm.npz", CUP_ON, an, orders=(1.5, 3)); B0 = E.Bank("cup_off", src+"/cup997_onboard.flac", an+"/cup997_onboard_rpm.npz", CUP_OFF, an, orders=(1.5, 3)); L, A = load_curve(Q, Q["lthr"], Q["lshifts"]); dr, am, ld, on = X.grass_mod(Q, ev); Q["lrpm"] = Q["lrpm"]+dr; L = np.maximum(L, ld); a = .5*np.pi*L**.75
    y = (B1.render(Q["lrpm"], seed=seed)*np.sin(a)+B0.render(Q["lrpm"], seed=seed+1)*np.cos(a)*db(1))*A*am; I = overrun(Q, Q["lthr"], Q["lrpm"], Q["lshifts"]); c, ev = crackle(Q, I*.8, P, rng, Q["n"], mid=-7, kinds=("amg", "viper")); ref = np.sqrt(np.mean(y[Q["lthr"] > .9]**2)) if (Q["lthr"] > .9).any() else y.std(); y = y/ref + c.mean(1)*1.6
    # open air, then laminated glass: bass and presence survive, top does not. Wake turbulence makes it breathe.
    h = fir(GLASS_F, GLASS_D); y = filt(y, h)      # heard through the screen and then our cabin (added in main). Wandering reflections were tried here and removed: they turned a real recording into something that sounds synthetic
    far = np.clip((Q["dist"]-10.5)/7.0, 0, 1.2); y = y*(1-far)+far*filt(y, fir([20, 150, 400, 900, 1800, 3500, 7000, 20000], [0, 0, 0, -2, -6, -12, -20, -34]))      # farther ahead: more wake and air in between, less exhaust edge
    return y*db(1.2*X.nz(Q["n"], .5, 3, 91)+.6*X.nz(Q["n"], 3, 9, 92)), ev
def lead_distance(d):
    """level of the car ahead by distance: 1/r up to 10.5 m, falling a little faster beyond. 1.0 at 11.4 m, which keeps the slide where it was balanced"""
    d = np.maximum(d, 4); return 11.4/d*np.minimum(1, 10.5/d)**.5

# ---------------------------------------------------------------- master
def lufs(x):
    b1, a1 = [1.53512485958697, -2.69169618940638, 1.19839281085285], [1, -1.69065929318241, .73248077421585]; b2, a2 = [1., -2., 1.], [1, -1.99004745483398, .99007225036621]; y = signal.lfilter(b2, a2, signal.lfilter(b1, a1, x, axis=0), axis=0); N, H = int(.4*SR), int(.1*SR); p = np.array([(y[i:i+N]**2).mean(0).sum() for i in range(0, len(y)-N, H)]); l = -.691+10*np.log10(p+1e-12); q = p[l > -70]; g = -.691+10*np.log10(q.mean())-10; q = p[(l > -70) & (l > g)]; return -.691+10*np.log10(q.mean())
def compress(x, thr, ratio, att, rel, knee=6., look=.004):
    e = np.sqrt(uniform_filter1d((bp(x, 60)**2).mean(1), int(.006*SR)).clip(1e-12)); l = 20*np.log10(e); o = l-thr; gr = np.where(o < -knee/2, 0, np.where(o > knee/2, o*(1-1/ratio), (1-1/ratio)*(o+knee/2)**2/(2*knee))); g = smooth(gr, att*1000, rel*1000); d = int(look*SR); g = np.r_[g[d:], np.full(d, g[-1])]; return x*db(-g)[:, None], g
def limit(x, ceil=-1.1, rel=.055):
    """look-ahead true-peak limiter: 1 ms blocks, instant (looked-ahead) attack, exponential release"""
    n = len(x); u = np.abs(signal.resample_poly(x, 4, 1, axis=0)).max(1); B = 48; m = -(-n//B); p = np.pad(u, (0, m*B*4-len(u))).reshape(m, -1).max(1); g = np.minimum(1, db(ceil)/np.maximum(p, 1e-9)); g = -maximum_filter1d(-g, 5); a = np.exp(-1/(rel*1000)); o = g.copy(); s = 1.
    for i, q in enumerate(g): s = q if q < s else 1-(1-s)*a if 1-(1-s)*a < q else q; o[i] = s
    return x*np.interp(np.arange(n), np.arange(m)*B+B/2, o)[:, None]
TGT_F = [31, 50, 63, 80, 125, 160, 250, 400, 630, 800, 1000, 1600, 2500, 3200, 5000, 8000, 12500]
TGT_D = [-33, -19, -14, -12.5, -11.5, -11, -10.5, -10, -10, -10.5, -12, -15.5, -18.5, -20.5, -25, -31, -39]    # real GT3 cabin low end, camera-onboard mids, a little more presence than either
def third(x):
    f, p = signal.welch(x.mean(1), SR, nperseg=16384); c = 1000*2.0**(np.arange(-15, 12)/3); return c, np.array([10*np.log10(p[(f >= a/2**(1/6)) & (f < a*2**(1/6))].sum()+1e-15) for a in c])-10*np.log10(p[(f > 30) & (f < 16000)].sum())
EQ4 = [-1.2, -1.3, -.7, .2, .3, .3, .2, -.1, .3, 1.2, 1.5, 1.2, 1.2, 1.1, 1.0, .9, .4, -.1, -.3, -.1, 0., .1, .2, .2, .2, .5, .8]      # the tone correction of mix v4, frozen: water on the road may make the film brighter, but must not make the rest of it duller
def master(x, target=-14.0):
    x = bp(x, 28, None, 2); c, L = third(x); d = np.array(EQ4) if EQ4 else gaussian_filter1d(np.clip(np.interp(np.log2(c), np.log2(TGT_F), TGT_D)-L, -5, 5)*.5, 1.1); x = filt(x, fir(np.r_[20, c, 20000], np.r_[d[0], d, d[-1]-4])); x = x*db(-20-rdb(x)); x, g = compress(x, -18, 1.5, .015, .30); x = np.tanh(x*db(3.0)*.7)/.7
    for _ in range(3): x = limit(x*db(target-lufs(x)))
    return x, g, (c, d)

def rasp(Q, src, I, rng):
    """continuous overrun rasp of a race V10 (exhaust mic), high-passed: the bed the pops sit in"""
    x, _ = T.load(src+"/viper_race_exh.flac", t0=61.2, t1=68.6); x = bp(x[:, 0], 800, None, 3); n = Q["n"]; p = .4+(Q["t"]*.77) % 6.4; k = np.interp(np.arange(n)/48, np.arange(len(I)), I); return np.stack([grains(x, p, np.full(n, 1.18), k, n, np.random.default_rng(41+q), g=.12, jit=.05) for q in (0, 1)], 1)

def ride(S, name, events, band, target, lo=-9., hi=12.):
    """set each short event to the same prominence: its peak in `band` (8 ms) ends up `target` dB over the median of everything else around it"""
    rest = sum(v for q, v in S.items() if q != name); f = lambda x: uniform_filter1d((signal.sosfiltfilt(signal.butter(2, band, "bp", fs=SR, output="sos"), x, axis=0)**2).mean(1), int(.008*SR)); g = np.zeros(len(rest)); log = []
    for a, b, off in events:
        i, j = max(0, int((a-.2)*SR)), min(len(rest), int((b+.2)*SR)); u, v = int(a*SR)-i, int(b*SR)-i; now = 10*np.log10(f(S[name][i:j])[max(0, u):v].max()/np.median(f(rest[i:j])[max(0, u):v])); c = float(np.clip(target+off-now, lo, hi)); g[max(0, int((a-.012)*SR)):int((b+.10)*SR)] = c; log.append((round(a, 2), round(now, 1), round(c, 1)))
    S[name] = S[name]*db(gaussian_filter1d(g, .003*SR))[:, None]; return log
# level of every layer, dB re our engine on full load in the cabin (0 dB)
LV = dict(engine=0., crackle=-9.5, bangs=0., shifts=0., road=-6., wind=-9.5, wake=-10., passing=-3.5, body_thumps=1., body_bed=-13., scrape=-3., gear_whine=-27., rattles=-10., stones=-11., tyre_scrub=-5., bugs=9., glass_hits=-4., glass_hail=-2.5, glass_clods=7.5, glass_grit=5., glass_crumbs=0., wet_road=-9., wet_arches=-17., splashes=-9., spray_ahead=-13.5, spray_drops=-16.5, kick=0., dirt_bus=-3.5, dirt_hits=9., dirt_grit=-8., dirt_arches=4., dirt_crunch=2., dirt_late=-4., lead_porsche=-17., lead_close=3., lead_slide=11., lead_grass=-2.5, lead_catch=-14., breath=-1., driver_moves=-4., helmet=0., blip=3.5, dirt_second=-3.5, tail=3., opening=3., hold=1.2, damp=1., climb=-5., glass_late=3.5, after_paddle=0., after_gearbox=0., after_shift_kick=0., after_splashes=0., after_bugs=0.)
def dirt_bus(Q, S, hits, ev, lib, H, seed):
    """the Porsche's dirt on our car, levelled against everything already in S"""
    lay, singles, clog = X.barrage(Q, hits, ev, lib, np.random.default_rng(seed*100+25)); n = Q["n"]; t = Q["t"]; g = lambda k: db(LV[k]); ga, gb = ev["lead_grass"]; in_cab = lambda v: v+C.through(v, H)*.22; bed = sum(S.values()); m0 = (t > ga+.2) & (t < gb+.6); pw = lambda x: (x[m0]**2).mean()
    band = lambda x, a_, b_, w: uniform_filter1d((signal.sosfiltfilt(signal.butter(3, (a_, b_), "bp", fs=SR, output="sos"), x, axis=0)**2).mean(1), int(w*SR)).clip(1e-14); v = uniform_filter1d(band(bed, 1000, 6000, .008), SR//4)
    # single lumps: each peak (8 ms, 1-6 kHz) is brought to about dirt_hits dB over everything else, keeping 40 % of the natural differences
    hero = np.zeros((n+SR, 2)); over = []
    for u, z in singles: p_ = 10*np.log10(band(z, 1000, 6000, .008).max()/v[min(n-1, int(u*SR))]); c_ = (LV["dirt_hits"]-p_); over.append((u, z, c_))
    md = np.median([c_ for _, _, c_ in over]); got = []
    for u, z, c_ in over: k_ = md+.6*(c_-md); X.put(hero, z, u-.03, db(k_)); got.append(round(float(LV["dirt_hits"]-c_+k_), 1))
    hero = in_cab(hero[:n])
    # dense layers: set by how far they stand over the bed in their own band (median, dirt at its thickest)
    w0 = (t > ga+.3) & (t < gb+.2); wl = (t > gb+.95) & (t < gb+1.8); fill = 0
    for k_, a_, b_, w_ in (("grit", 2000, 8000, w0), ("arches", 200, 1000, w0), ("crunch", 300, 3000, w0), ("late", 1000, 8000, wl)): x = in_cab(lay[k_]); r_ = 10*np.log10(np.mean(band(x, a_, b_, .02)[w_])/np.mean(band(bed, a_, b_, .02)[w_])); fill = fill+x*db(LV["dirt_"+k_]-r_)
    bus = (hero+fill)*g("dirt_bus"); return bus, dict(heroes=clog, hero_db_over_bed=got, bus_minus_engine_db=round(float(10*np.log10(pw(bus)/pw(S["engine"]))), 1), hero_share_of_bus=round(float(pw(hero)/pw(hero+fill)), 2))
def glass_bus(Q, S, hits, rain, lib, H, seed, late=0.):
    """dirt landing on the windscreen, levelled against everything else including the barrage on the bodywork: it is the brighter, nearer part of it"""
    lay, log = X.glass(Q, hits, lib, np.random.default_rng(seed*100+24), rain); t = Q["t"]; k0 = min(h[0] for h in hits)+.14; bed = sum(S.values()); in_cab = lambda v: v+C.through(v, H)*.25; band = lambda x, a_, b_, w: uniform_filter1d((signal.sosfiltfilt(signal.butter(3, (a_, b_), "bp", fs=SR, output="sos"), x, axis=0)**2).mean(1), int(w*SR)).clip(1e-14); w0 = (t > k0) & (t < k0+.95); wl = (t > k0+1.25) & (t < k0+2.2); out = 0; got = {}
    for k, a_, b_, w_, peak in (("hail", 2500, 8000, w0, 0), ("grit", 2000, 8000, w0, 1), ("clods", 600, 4000, w0, 1), ("crumbs", 1500, 7000, wl, 0)):
        x = in_cab(lay[k]); e, r = band(x, a_, b_, .006 if peak else .02)[w_], band(bed, a_, b_, .02)[w_]; now = 10*np.log10((np.percentile(e, 97) if peak else e.mean())/r.mean()); got[k] = round(float(now), 1); out = out+x*db(LV["glass_"+k]-now)
    ts = next((u for u, g0, g1 in Q["shifts"] if g1 < g0 and k0+.7 < u < k0+1.5), None); dip = np.interp(t, [ts-.10, ts-.05, ts+.38, ts+.60], [0, 1, 1, 0]) if ts else np.zeros(len(t))      # and it steps back for the downshift that falls into it
    if late and ts: dip = dip-late/3.5*np.interp(t, [ts+.40, ts+.65], [0, 1])      # over a damp road the single crumbs need a little more to stay as clear as over a dry one
    return out*db(LV["glass_hits"]-3.5*dip)[:, None], dict(log, db_over_everything_before_trim=got)
CLIMB = 10.2      # s, the road starts to rise out of the dip
def after_dip(x, Q, ga, gb, off=0., dip=(9.7, 10.2)):
    """the road stays damp behind the dip, but the car is slower and the engine off the throttle: left alone the hiss would nearly vanish, and at one flat level it would cover the last crumbs and the last braking.
    So its level (2.5-8 kHz, running over .6 s, swells kept) is led: about 5 dB under the dip on the climb with the throttle open, lower under the dirt, the downshift and the last braking"""
    t = Q["t"]; end = len(t)/SR; ts = next((u for u, g0, g1 in Q["shifts"] if g1 < g0 and gb < u < gb+1.2), gb+.55); hold = db(np.interp(t, [ga+2.0, ga+2.6], [0, LV["hold"]]))[:, None]
    e = uniform_filter1d((bp(x*hold, 2500, 8000)**2).mean(1), int(.6*SR)).clip(1e-16); ref = (bp(x[int((dip[0]-.2)*SR):int(dip[1]*SR)], 2500, 8000)[int(.2*SR):]**2).mean(); L = 10*np.log10(e/ref)
    T = np.interp(t, [ga+.15, ga+.35, gb+.30, gb+.50, ts+.40, ts+.90, ts+1.35, end-2.1, end-1.4, end], [-8, -10, -10, -10, -9, -5.5, -5, -5, -6.5, -8])+LV["damp"]+off; w = np.interp(t, [CLIMB+.1, ga+.20], [0, 1]); y = x*db(gaussian_filter1d(w*np.clip(T-L, -12, 14), .08*SR))[:, None]
    lv = lambda a_, b_: round(float(10*np.log10((bp((y*hold)[int((a_-.2)*SR):int(b_*SR)], 2500, 8000)[int(.2*SR):]**2).mean()/ref)), 1); return y, {f"{a_:.1f}-{b_:.1f}": lv(a_, b_) for a_, b_ in ((10.4, 11.0), (11.3, 12.1), (12.3, 12.75), (12.75, 13.4), (13.6, 14.9), (15.0, 16.0), (16.0, 16.9), (11.0, 16.9))}
def picture_rides(Q, S, cr, bang, duck, ga, gb):
    """last level rides, made for the picture after the dirt has been levelled, so the first wave of dirt stays exactly as it was balanced:
    1. the first downshift after the grass must be heard. Our car stops ducking just before it, blip and bang come up by LV blip, the second wave of dirt goes down by LV dirt_second; road and air return only after the shift
    2. the last two seconds stay tense: engine, crackle, tyres and road up by LV tail from the moment the brakes go on"""
    t = Q["t"]; ip = lambda x, y: np.interp(t, x, y); up = lambda e: db(gaussian_filter1d(e, .0051*SR))[:, None]; old = duck[:, 0]; zero = np.zeros(len(t)); own = bed = old; ride = late = zero; end = len(t)/SR; tail = ip([end-2.1, end-1.9], [0, LV["tail"]])
    ts = next((u for u, g0, g1 in Q["shifts"] if g1 < g0 and gb+.45 < u < gb+1.2), None) if old.any() else None
    if ts: own = ip([ga+.10, ga+.24, gb+.30, gb+.43], [0, 1, 1, 0]); bed = ip([ga+.10, ga+.24, gb+.30, gb+.45, ts+.40, ts+.80], [0, 1, 1, .5, .5, 0]); ride = ip([ts-.075, ts-.045, ts+.38, ts+.80, ts+1.10, ts+1.25], [0, 1, 1, .6, .6, 0]); late = ip([ts-.13, ts-.03], [0, LV["dirt_second"]])
    S["crackle_shifts"] = cr*up(tail-8.0*own)+bang*up(tail+3.0*ride)
    for q, depth, e, more in (("engine", 2.5, own, tail+LV["blip"]*ride), ("gear_whine", 4.0, own, tail), ("tyre_scrub", 4.0, own, tail), ("road", 4.0, bed, tail), ("wind", 4.0, bed, zero), ("wake_buffet", 3.5, bed, zero), ("passing", 6.0, bed, zero), ("debris_on_car", 0., zero, late)):
        if q in S: S[q] = S[q]*up(more+depth*(old-e))
    return dict(shift=None if ts is None else round(float(ts), 3), blip_db=LV["blip"], second_dirt_wave_db=LV["dirt_second"], tail_from_s=round(end-2.1, 2), tail_db=LV["tail"])
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("csv"); ap.add_argument("out"); ap.add_argument("--work", default=os.environ.get("RING_SOUND_WORK", ".")); ap.add_argument("--seed", type=int, default=7); ap.add_argument("--kerb", type=float, default=0., help="dB trim of the kerb strike"); ap.add_argument("--level", nargs="*", default=[], help="layer=dB offsets, e.g. road=+2 breath=-3"); a = ap.parse_args(); global KERB_DB; KERB_DB = a.kerb
    for q in a.level: k, v = q.split("="); LV[k] += float(v)
    src, an, geo = a.work+"/src", a.work+"/an", a.work+"/geo"; os.makedirs(a.out, exist_ok=True); D = os.path.dirname(os.path.abspath(a.csv)); js = lambda f, z: json.load(open(D+"/"+f)) if os.path.exists(D+"/"+f) else z; ev = js("events.json", {}); hits = js("glass_hits.json", {"hits": []})["hits"]; r2 = js("glass_hits_r2.json", {"hits": []}); hits2 = r2["hits"] or hits
    Q = telemetry(a.csv, D+"/anim.npz"); n = Q["n"]; t = Q["t"]; g = lambda k: db(LV[k]); rng = lambda k: np.random.default_rng(a.seed*100+k); Q["rpm"] = shiver(Q, an, Q["rpm"], Q["s"], Q["shifts"]); Q["rpm"] = shuffle(Q); Q["lrpm"] = shiver(Q, an, Q["lrpm"], Q["s"]+Q["dist"], Q["lshifts"], .3); P = Pops(an+"/pops.npz"); lib = X.Lib(src); H = C.cabin_pair(); S = {}; rep = {}; ga, gb = ev.get("lead_grass") or (-9, -8); print("duration", n/SR, "shifts", [(round(float(q[0]), 3), q[1], q[2]) for q in Q["shifts"]], "glass hits", len(hits), "landings on the screen", len(hits2))
    duck = (np.interp(t, [ga+.10, ga+.24, gb+.30, gb+.52, gb+1.15, gb+1.75], [0, 1, 1, .75, .75, 0]) if hits and ga > 0 else np.zeros(n))[:, None]      # the dirt lands: our own car steps back 2-4 dB so that it can be heard
    ramp = lambda a_, b_, r0, r1: np.clip((t-a_)/r0+.5, 0, 1)*np.clip((b_-t)/r1+.5, 0, 1)
    eng, onref, L, og = engine(Q, src, an, a.seed, H); S["engine"] = eng*g("engine")*db(-2.5*duck); full = Q["thr"] > .9; full = full if full.any() else Q["thr"] >= Q["thr"].max()*.9; mono = lambda x: x.mean(1) if x.ndim == 2 else x
    # overrun crackle and shift bangs
    I = overrun(Q, Q["thr"], Q["rpm"], Q["shifts"]); cr, pops = crackle(Q, I, P, rng(1), n); ras = rasp(Q, src, I, rng(13)); cr = cr/np.sqrt((cr**2).mean())+ras/np.sqrt((ras**2).mean())*.75; cr = filt(cr, fir([20, 200, 380, 700, 1200, 2500, 5000, 9000, 20000], [-40, -20, -7, 0, 0, -2, -5, -12, -28])); cr = cr*.62+C.through(cr, H)*.62; hp = lambda x: bp(x, 700); lift = I[np.minimum(np.arange(n)//48, len(I)-1)] > .35; cr *= db(rdb(hp(onref)[full])+LV["crackle"]-rdb(hp(cr)[lift])) if lift.any() else 1
    bang = X.bangs(Q, lib, P, rng(2)); bang = (bang*.75+C.through(bang, H)*.50)*g("bangs"); S["crackle_shifts"] = cr*db(-8.0*duck)+bang; pc, gx, kx = X.shifts(Q, lib, rng(20)); room_ = lambda x: (x+C.through(x, H)*.25)*g("shifts"); S["paddle"], S["gearbox"], S["shift_kick"] = room_(pc), room_(gx), room_(kx)*g("kick")
    # air and road
    ro, lap = road(Q, an, rng(3), ev.get("kerb")); ro /= np.sqrt((ro**2).mean()); wi = wind(Q, src, an, rng(4), lib); wi /= np.sqrt((wi**2).mean()); wk, W = wake(Q, src, lib); S["road"] = ro*g("road")*db(-4.0*duck); S["wind"] = (wi*db(-1.5*W)[:, None])*g("wind")*db(-4.0*duck); S["wake_buffet"] = wk*g("wake")*db(-3.5*duck)
    out = bp(mono(ro)*.55+mono(wi)*.9, 300); out = out/np.sqrt(uniform_filter1d(out**2, SR//5)+1e-9)*(Q["v"]/66)**2.2; out = out+.12*bp(mono(eng), 400); dc = np.zeros(n)
    if os.path.exists(geo+"/track.npz") and "x" in Q: tr = np.load(geo+"/track.npz", allow_pickle=True); th = np.interp(Q["s"], tr["s"], tr["heading"]); dc = -(Q["x"]-np.interp(Q["s"], tr["s"], tr["x"]))*np.sin(th)+(Q["y"]-np.interp(Q["s"], tr["s"], tr["y"]))*np.cos(th)
    ps, plog, pcount = PS.render(out, Q["s"], dc, geo, gains=(.55, .8, 1.4, 2.3, 2.0)); ps = filt(ps, fir([20, 300, 700, 1500, 4000, 8000, 20000], [-30, -6, 0, 2, 1, -5, -24])); e = np.sqrt(uniform_filter1d((ps**2).sum(1), 480)); ps = ps/np.percentile(e, 99.5)*g("passing"); S["passing"] = np.stack([ps[:, 0]+.30*ps[:, 1], ps[:, 1]+.30*ps[:, 0]], 1)*db(-6.0*duck)
    # the car itself
    th, bed, tlog = X.thumps(Q, lib, rng(21)); S["body_shake"] = th*g("body_thumps")+bed/np.sqrt((bed**2).mean())*g("body_bed"); sc, slog = X.scrape(Q, lib, rng(22)); S["floor_scrape"] = (sc+C.through(sc, H)*.3)*g("scrape"); wh = gearwhine(Q, an, a.seed+5); wh = wh/wh.std(); S["gear_whine"] = C.through(wh, H)*db(-4.0*duck)*g("gear_whine")*db(3.5*np.cos(.5*np.pi*L)**2)[:, None]
    ra, _ = rattles(Q, src, rng(6)); S["rattles"] = ra/np.percentile(np.abs(ra), 99.8)*g("rattles"); st, sev = stones(Q, src, rng(7)); S["stones"] = (st+C.through(st, H)*.4)*g("stones"); sq = scrub(Q, src, rng(8)); chirp = 1+.35*X.nz(n, 5, 12, 55).clip(-2, 2); S["tyre_scrub"] = sq/max(1e-9, np.sqrt((sq**2).max()))*chirp[:, None]*g("tyre_scrub")*db(-4.0*duck);
    # what hits us
    bu, blog = X.bugs(Q, ev, lib, rng(23)); S["bugs"] = (bu+C.through(bu, H)*.35)*g("bugs");
    # the Porsche
    le, lev = lead(Q, src, an, P, rng(10), a.seed+11, ev, lib); le = le/np.sqrt((le[Q["lthr"] > .9]**2).mean())*lead_distance(Q["dist"]); near = np.interp(t, [ga-.18, ga+.02, ga+.22, ga+.36, gb+.50, gb+.90], [0, 1, 1, 0, 0, 0]) if ga > 0 else np.zeros(n); close = np.clip((14-Q["dist"])/3.5, 0, 1)*(1-near)*(1-duck[:, 0]); lg = g("lead_porsche")*db(LV["lead_slide"]*near-2.5*duck[:, 0]+LV["lead_close"]*close);      # reeling it in: it comes forward as the gap closes, and goes again when it pulls away; the slide itself is balanced separately
    S["lead_porsche"] = (pan(le, .20)*.85+C.through(le, H)*.45)*lg[:, None]; gn, sk = X.grass_noise(Q, ev, lib, rng(27))
    if ga > 0: gl = fir([20, 50, 110, 300, 1000, 2500, 5000, 9000, 20000], [-14, -3, 0, 0, 0, -2, -6, -13, -30]); m0 = (t > ga) & (t < gb); gn = filt(gn, gl); gn = gn/np.sqrt((gn[m0]**2).mean())*g("lead_grass")*db(np.interp(t, [ga+.17, ga+.29, gb-.09, gb-.04, gb+.07, gb+.14], [1.5, -9, -9, -1, -1, -9])); sk = filt(sk, gl); sk = sk/max(1e-9, np.sqrt(np.percentile(uniform_filter1d(sk**2, 4800), 99.8)))*g("lead_catch")*db(-4.0*duck[:, 0]); S["lead_grass"] = pan(gn, .30)*.85+C.through(gn, H)*.45+pan(sk, .22)
    # the driver
    br, mv, hv, bev = X.driver(Q, ev, lib, rng(28)); room = lambda x, w: x+C.through(x, H)*w; S["breath"] = room(br, .30)*g("breath"); S["driver_moves"] = room(mv, .30)*g("driver_moves"); S["helmet"] = room(hv, .30)*g("helmet")
    dirt = {}
    if hits and ga > 0: S["debris_on_car"], dirt = dirt_bus(Q, S, hits, ev, lib, H, a.seed)
    rides4 = picture_rides(Q, S, cr, bang, duck, ga, gb); first = next((u for u, _, _ in Q["shifts"]), 0.); op = np.interp(t, [first-.42, first-.12], [LV["opening"], 0]) if Q["thr"][:SR//2].min() > .9 else np.zeros(n); S["engine"] = S["engine"]*db(op)[:, None]      # the film opens flat out in a tall gear: lower revs, same punch
    # water on the road: after the dirt has been levelled, so that nothing that was balanced before moves
    W, Wl, PO, PL, wlog = WT.table(D+"/wetness.json", Q); near_ = lambda x: x+C.through(x, H)*.30; damp = ga > 0 and W[int((ga+.8)*SR):].mean() > .3      # damp: the road stays wet to the last frame
    if W.max() > .1: film = gaussian_filter1d(np.clip((W-.5)/.3, 0, 1), .05*SR)[:, None]; mid = bp(S["road"], 250, 1600); S["road"] = S["road"]+mid*(db(1.5-3.0*film)-1)      # a closed film takes the coarse grain out of the road noise; on merely damp or dry tarmac it stands out again
    glog = {}
    if hits2 and ga > 0: S["glass_hits"], glog = glass_bus(Q, S, hits2, r2.get("rain"), lib, H, a.seed, LV["glass_late"] if damp else 0.)      # levelled without the water, so the dirt is the same on a dry and on a damp road
    if W.max() > .1:
        if damp: W, Wl = WT.carried(W, Q, CLIMB), WT.carried(Wl, Q, CLIMB)
        wr = near_(WT.hiss(Q, W, lib))*g("wet_road")+near_(WT.arches(Q, W, lib))*g("wet_arches"); sp, wlog["splashes"] = WT.puddles(Q, PO, lib); S["splashes"] = near_(sp)*g("splashes"); ah, dr = WT.spray(Q, Wl, PL, lib); sa = near_(ah)*g("spray_ahead")+near_(dr)*g("spray_drops")
        if damp: wr, wlog["hiss_after_dip"] = after_dip(wr, Q, ga, gb); sa, _ = after_dip(sa, Q, ga, gb, -1.0)
        S["wet_road"], S["spray_ahead"] = wr, sa
    mic = fir([20, 60, 2500, 4500, 7000, 11000, 20000], [-6, 0, 0, -1.5, -5, -13, -30])      # the same slightly soft top for all foley, so that it sits in the cabin and not on top of it
    for q in ("paddle", "gearbox", "shift_kick", "bugs", "breath", "driver_moves", "helmet", "floor_scrape", "rattles", "stones", "passing", "tyre_scrub"):
        if q in S: S[q] = filt(S[q], mic)
    if "splashes" in S:      # long puddles are splashes, short ones only swells; in a row of them the middle ones step back, or they add up to one long roar over the engine
        tp = np.array([u for u, _, _ in PO]); ll = np.array([l for _, _, l in PO]); crowd = [int(((np.abs(tp-u) < .36) & (ll >= .6*l)).sum()-1) for u, _, l in PO]; rides_sp = ride(S, "splashes", [(u-.004, u+.11, float(np.interp(l, [1, 4, 8, 14], [-10., -6., -3., -.5]))-(1.8*min(2, c) if c else -2.)+(LV["climb"]-(2.5 if any(0 < ts-u < .4 for ts, _, _ in Q["shifts"]) else 0.) if u > CLIMB else 0.) if l < 12 or u > CLIMB else float(np.interp(l, [8, 14], [-3., -.5]))) for (u, _, l), c in zip(PO, crowd)], (1000, 6000), 0., -14., 10.)
    # gear changes: every part to a fixed prominence, so that each of them is heard as finger, metal, blow and drive, whatever the engine is doing
    SH = Q["shifts"]; rides = dict(gear=ride(S, "gearbox", [(ts-.026, ts+.050, 7. if g1 > g0 else 0.) for ts, g0, g1 in SH], (500, 3500), 1.0, -14., 18.), kick=ride(S, "shift_kick", [(ts+.004, ts+.090, 0. if g1 > g0 else 4.) for ts, g0, g1 in SH], (38, 120), 9.5, -12., 14.), bang=ride(S, "crackle_shifts", [(ts+.012, ts+.075, 0.) for ts, g0, g1 in SH if g1 > g0], (250, 3000), 3.5, -10., 12.),
                 paddle=ride(S, "paddle", [(ts-.052, ts-.015, 0. if g1 > g0 else -1.5) for ts, g0, g1 in SH], (2500, 7000), 9.0, hi=14.), letgo=ride(S, "paddle", [(ts+X.LETGO-.006, ts+X.LETGO+.030, 0.) for ts, _, _ in SH], (2500, 7000), 3.0, hi=14.), bugs=ride(S, "bugs", [(q-.004, q+.045, 0.) for q in ev.get("bug_hits", [])], (1500, 6000), 2.0))
    if ga > 0: rides["gasp"] = ride(S, "breath", [(q, q+.30, 0. if k_ == "gasp" else -1.5) for q, k_ in bev if k_ in ("gasp", "ex*")], (700, 6000), 2.0)
    for q in ("paddle", "gearbox", "shift_kick", "splashes", "bugs"):      # these were just set to a fixed prominence, so only a trim from here on moves them
        if q in S and LV["after_"+q]: S[q] = S[q]*db(LV["after_"+q])
    if W.max() > .1: hold = db(np.interp(t, [ga+2.0, ga+2.6] if ga > 0 else [0, 1], [0, LV["hold"]]))[:, None]; S = {q: x*hold for q, x in S.items()}      # water and dirt take loudness from a film held at -14 LUFS: the dry end gets it back
    pre = sum(S.values()); m, gr, eq = master(pre); edge = np.minimum(1, np.arange(n)/(SR*.004)); f8 = int(.08*SR); edge[-f8:] *= .5+.5*np.cos(np.pi*(np.arange(f8)+1)/f8); edge = edge[:, None];      # 4 ms in, clean 80 ms out
    k = .5/np.abs(pre).max()
    for q, x in S.items(): sf.write(f"{a.out}/stem_{q}.wav", (x*k*edge).astype("float32"), SR, subtype="PCM_24")
    sf.write(a.out+"/premaster.wav", pre*k*edge, SR, subtype="PCM_24"); sf.write(a.out+"/mix.wav", m*edge, SR, subtype="PCM_24"); c, Lm = third(m)
    rep = dict(duration=n/SR, lufs=round(float(lufs(m)), 2), true_peak_db=round(float(20*np.log10(np.abs(signal.resample_poly(m, 4, 1, axis=0)).max())), 2), stem_scale=float(k), stem_db_re_full_load={q: round(float(rdb(x)), 1) for q, x in S.items()}, max_gain_reduction_db=round(float(gr.max()), 1), levels=LV, fader_rides=rides, picture_rides=rides4, wet=dict(wlog, splash_rides=rides_sp if "splashes" in S else None), glass=glog, dirt=dirt, seed=a.seed, order_gains=[{str(k_): round(v, 1) for k_, v in q.items()} for q in og], pops=len(pops), passing=dict(objects=pcount, strongest=plog), thumps=tlog, scrapes=slog, bugs=blog, breaths=bev, stones=sev, lap_time_of_road_bed=[round(float(lap[0]), 2), round(float(lap[-1]), 2)], ltas={int(f): round(float(q), 1) for f, q in zip(c, Lm)}, master_eq={int(f): round(float(q), 1) for f, q in zip(*eq)}); json.dump(rep, open(a.out+"/report.json", "w"), indent=1); print(json.dumps({q: rep[q] for q in ("lufs", "true_peak_db", "max_gain_reduction_db", "stem_db_re_full_load", "thumps", "scrapes", "breaths", "ltas")}))
if __name__ == "__main__": main()
