"""RPM + crank-phase tracking of real engine recordings (four-stroke; orders are multiples of half the crank rate).
track(x, sr, orders, ...) -> t, rpm (every 5 ms). refine() locks on a strong order to get a phase good enough for cycle-synchronous grains."""
import numpy as np, soundfile as sf
from scipy import signal
from scipy.ndimage import uniform_filter1d, median_filter

def load(f, sr=48000, t0=None, t1=None):
    i = sf.info(f); a = 0 if t0 is None else int(t0*i.samplerate); b = i.frames if t1 is None else int(t1*i.samplerate)
    x, r = sf.read(f, start=a, stop=b, always_2d=True, dtype="float32")
    if r != sr:
        g = np.gcd(r, sr); x = signal.resample_poly(x, sr//g, r//g, axis=0).astype("float32")
    return x, sr

def track(x, sr, orders, weights=None, lo=900, hi=8800, step=10, hop=0.005, win=0.16, slope=6000.0, smooth_pen=1.0):
    """Viterbi over a harmonic-comb salience. x mono."""
    r = 12000; y = signal.resample_poly(x, r, sr) if sr != r else x
    y = signal.lfilter([1, -0.6], [1], y); n = int(win*r); nfft = 8192; H = int(hop*r)
    w = np.hanning(n); fr = np.arange(0, len(y)-n, H); cand = np.arange(lo, hi, step, dtype=float)
    F = np.empty((len(fr), nfft//2+1), "float32")
    for i, a in enumerate(fr): F[i] = np.abs(np.fft.rfft(y[a:a+n]*w, nfft))
    L = np.log(F + 1e-7); base = uniform_filter1d(L, 121, axis=1); L = np.clip(L - base, -1.0, 4.0)      # local prominence
    f = np.arange(nfft//2+1)*r/nfft; orders = np.asarray(orders, float); weights = np.ones(len(orders)) if weights is None else np.asarray(weights, float)
    sal = np.zeros((len(fr), len(cand)), "float32"); half = np.arange(0.5, max(orders)+.6, 0.5)
    def at(fq):  # interpolated prominence at frequencies fq (len cand)
        p = np.clip(fq*nfft/r, 0, nfft//2-2); k = p.astype(int); a = p-k; return L[:, k]*(1-a) + L[:, k+1]*a
    for o, wt in zip(orders, weights): sal += wt*at(cand/60*o)
    gap = np.zeros_like(sal)
    for o in half: gap += at(cand/60*(o+0.25))
    sal = sal/weights.sum() - 0.8*gap/len(half)
    # viterbi
    mx = max(1, int(np.ceil(slope*hop/step))); D = sal[0].copy(); B = np.zeros(sal.shape, "int16"); off = np.arange(-mx, mx+1); pen = smooth_pen*(np.abs(off)/mx)**2*0.35
    N = len(cand)
    for i in range(1, len(fr)):
        M = np.full((len(off), N), -1e9, "float32")
        for j, d in enumerate(off):
            if d < 0: M[j, -d:] = D[:N+d] - pen[j]
            elif d > 0: M[j, :N-d] = D[d:] - pen[j]
            else: M[j] = D
        b = M.argmax(0); D = M[b, np.arange(N)] + sal[i]; B[i] = off[b]
    p = int(D.argmax()); path = np.empty(len(fr), int)
    for i in range(len(fr)-1, -1, -1): path[i] = p; p = p + B[i, p]
    rpm = cand[path]; conf = sal[np.arange(len(fr)), path]
    return (fr + n/2)/r, rpm, conf

def refine(x, sr, t, rpm, orders=(3, 6), bw=9.0, iters=2):
    """Demodulate by the coarse phase, low-pass, unwrap the residual of the chosen orders -> fine crank phase (revolutions) at audio rate."""
    n = np.arange(len(x))/sr; f = np.interp(n, t, uniform_filter1d(rpm, 9))/60.0; ph = np.cumsum(f)/sr
    dec = sr//1000
    for it in range(iters):
        num = 0; den = 0
        for o in orders:
            z = signal.decimate((x*np.exp(-2j*np.pi*o*ph)), dec, ftype="fir", zero_phase=True) if dec <= 12 else signal.resample_poly(x*np.exp(-2j*np.pi*o*ph), 1, dec)
            b = signal.firwin(257, bw*(1.0 if it == 0 else .7), fs=1000); z = signal.filtfilt(b, [1], z)
            u = np.unwrap(np.angle(z))/(2*np.pi*o); a = np.abs(z)**2; du = np.gradient(u); num = num + du*a; den = den + a
        d = num/(den + 1e-12); d = np.clip(d, -2.0/1000, 2.0/1000); c = np.cumsum(d); ph = ph + np.interp(n, np.arange(len(c))*dec/sr, c)
    r = np.gradient(ph)*sr*60; return ph, r

def _job(a):
    x, sr, kw, t0 = a; t, r, c = track(x, sr, **kw); return t + t0, r, c

def track_long(x, sr, chunk=24.0, over=1.0, procs=6, **kw):
    """Chunked, parallel version of track() for long files; joins chunks in the middle of the overlap."""
    import multiprocessing as mp
    n = len(x); C, O = int(chunk*sr), int(over*sr); jobs = [(x[a:min(n, a+C+O)], sr, kw, a/sr) for a in range(0, max(1, n-O), C)]
    with mp.get_context("fork").Pool(procs) as p: res = p.map(_job, jobs, chunksize=1)
    T, R, K = [], [], []
    for i, (t, r, c) in enumerate(res):
        lo = -1 if i == 0 else i*chunk + over/2; hi = 1e9 if i == len(res)-1 else (i+1)*chunk + over/2; m = (t >= lo) & (t < hi); T.append(t[m]); R.append(r[m]); K.append(c[m])
    return np.concatenate(T), np.concatenate(R), np.concatenate(K)
