"""Cycle-synchronous resynthesis of an engine from real recordings.
Bank = real pulls (or coast-downs) with a crank-phase track. render() walks a target rpm curve, picks recorded stretches that were at that rpm,
warps each so its crank phase follows the target exactly, aligns every join by cross-correlation in the crank-angle domain, and cross-fades.
Nothing is synthesised: every sample is an interpolated sample of the recording."""
import numpy as np, os, sys, hashlib
from scipy import signal
from scipy.ndimage import uniform_filter1d, gaussian_filter1d, map_coordinates
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sound_track as T
SR = 48000; HI = 96000

def cubic(x, p):
    """4-point, 3rd-order Hermite read of x at fractional positions p."""
    i = np.clip(p.astype(np.int64), 1, len(x)-3); f = (p-i).astype("float32"); a, b, c, d = x[i-1], x[i], x[i+1], x[i+2]
    return b + 0.5*f*(c-a + f*(2*a-5*b+4*c-d + f*(3*(b-c)+d-a)))

class Seg:
    def __init__(s, x, ph, rpm, name): s.x, s.ph, s.rpm, s.name = x, ph, rpm, name; s.lo, s.hi = float(rpm.min()), float(rpm.max())
    def pos(s, phase): return np.interp(phase, s.ph, np.arange(len(s.ph)))*(HI//SR)     # phase stored at 48k, audio at 96k

class Bank:
    def __init__(b, name, wav, rpmfile, spans, cache, orders=(3, 6), rising=True, gain_ref=None):
        b.name, b.segs, b.rising = name, [], rising
        z = np.load(rpmfile); tr, rr = z["t"], z["rpm"]
        key = hashlib.md5((name + str(spans) + str(orders) + str(os.path.getmtime(rpmfile))).encode()).hexdigest()[:10]; cf = os.path.join(cache, f"bank_{name}_{key}.npz")
        have = np.load(cf) if os.path.exists(cf) else None; save = {}
        for k, (t0, t1) in enumerate(spans):
            x, _ = T.load(wav, sr=HI, t0=t0, t1=t1); x = x.mean(1); m = signal.resample_poly(x, SR, HI)
            if have is not None: ph = have[f"ph{k}"]
            else:
                q = (tr >= t0-.2) & (tr <= t1+.2); ph, _ = T.refine(m, SR, tr[q]-t0, rr[q], orders)
            save[f"ph{k}"] = ph; r = gaussian_filter1d(np.gradient(ph)*SR*60, SR*0.02); b.segs.append(Seg(x.astype("float32"), ph, r, f"{name}{k}"))
        if have is None: np.savez(cf, **save)
        # common loudness curve: every segment is trimmed to the median level of the bank at that rpm
        grid = np.arange(1500, 9000, 100.0); L = np.full((len(b.segs), len(grid)), np.nan)
        for j, s in enumerate(b.segs):
            e = np.sqrt(uniform_filter1d(signal.resample_poly(s.x, SR, HI).astype(float)**2, int(.12*SR))); 
            for i, g in enumerate(grid):
                q = np.abs(s.rpm[:len(e)]-g) < 60
                if q.sum() > 200: L[j, i] = 20*np.log10(np.median(e[q])+1e-9)
        with np.errstate(all="ignore"): md = np.nanmedian(L, 0)
        ok = np.isfinite(md); b.grid, b.level = grid, gaussian_filter1d(np.interp(grid, grid[ok], md[ok]), 2.0)
        for j, s in enumerate(b.segs):
            q = np.isfinite(L[j]); d = np.interp(grid, grid[q], (b.level-L[j])[q]); s.trim = np.clip(gaussian_filter1d(d, 2.0), -8, 8)
    def pick(b, r, used, rng, now):
        best = None
        for j, s in enumerate(b.segs):
            q = np.where(np.abs(s.rpm-r) < 90)[0]
            if len(q) == 0: c = int(np.abs(s.rpm-r).argmin()); q = np.array([c])
            for c in rng.choice(q, size=min(4, len(q)), replace=False):
                cost = 26*abs(np.log(r/s.rpm[c])) + 0.25*rng.random()
                for (jj, cc, tt) in used: 
                    if jj == j and abs(cc-c) < 0.30*SR: cost += 1.6*np.exp(-(now-tt)/2.5)
                edge = min(c, len(s.rpm)-c)/SR
                if edge < 0.25: cost += 0.6*(0.25-edge)/0.25
                if best is None or cost < best[0]: best = (cost, j, int(c))
        return best
    def render(b, rpm, grain=0.30, xf=0.075, seed=1, log=None):
        """rpm: target at 48k. Returns mono audio, level following the bank's own level-vs-rpm curve."""
        n = len(rpm); PH = np.cumsum(rpm)/60/SR; out = np.zeros(n+SR, "float32"); rng = np.random.default_rng(seed); used = []; i = 0; X = int(xf*SR); prev = None
        while i < n:
            L = int((grain*(0.75+0.5*rng.random()))*SR); L = max(L, 3*X); e = min(n, i+L+X); mid = min(n-1, i+(e-i)//2)
            cost, j, c = b.pick(rpm[mid], used, rng, i/SR); s = b.segs[j]; tgt = PH[i:e]-PH[i]; span = tgt[-1]
            p0 = s.ph[c] - (PH[mid]-PH[i]); p0 = min(max(p0, s.ph[0]+1.2), s.ph[-1]-span-1.2)
            if p0 < s.ph[0]: p0 = s.ph[0]
            if prev is not None and e-i > X:
                # align in crank angle: previous grain's tail vs this grain, lag within one full cycle (two revs)
                K = 256; ov = tgt[X-1]; a = np.linspace(0, ov, max(16, int(ov*K))); tail = np.interp(a, tgt[:X], prev[:X]); w = np.hanning(len(tail))
                lagp = np.arange(-K, K)/K; base = cubic(s.x, s.pos(p0 + np.arange(-K, K+len(a))/K)); 
                cc = signal.fftconvolve(base, (tail*w)[::-1], "valid")[:2*K]; en = np.sqrt(np.maximum(signal.fftconvolve(base**2, (w**2)[::-1], "valid")[:2*K], 1e-12)); q = cc/en; l = int(q.argmax()); d = 0.0
                if 0 < l < 2*K-1: y0, y1, y2 = q[l-1], q[l], q[l+1]; d = 0.5*(y0-y2)/(y0-2*y1+y2+1e-12)
                p0 += (l+d-K)/K; rho = float(q[l]/np.sqrt((tail**2*1.0).sum()+1e-12))
            else: rho = 0.0
            g = cubic(s.x, s.pos(p0+tgt)); srpm = np.interp(p0+tgt[::64], s.ph, s.rpm); tr = np.interp(np.arange(len(tgt)), np.arange(0, len(tgt), 64), np.interp(srpm, b.grid, s.trim) + np.interp(rpm[i:e:64], b.grid, b.level) - np.interp(srpm, b.grid, b.level)); g = g*10**(tr/20)
            if prev is None: out[i:e] = g
            else:
                f = np.linspace(0, 1, X); f = 0.5-0.5*np.cos(np.pi*f); r0 = np.clip(rho, 0, 1); nrm = np.sqrt(f**2+(1-f)**2+2*r0*f*(1-f)); m = min(X, e-i)
                out[i:i+m] = (prev[:m]*(1-f[:m]) + g[:m]*f[:m])/nrm[:m]; out[i+m:e] = g[m:]
            if log is not None: log.append((i/SR, s.name, round(float(s.rpm[c])), round(float(rpm[mid]/s.rpm[c]), 3), round(rho, 2)))
            used.append((j, c, i/SR)); used = used[-14:]; k = e-X
            if e >= n: break
            # keep the continuation of this grain for the next cross-fade
            prev = out[k:e].copy(); i = k
        return out[:n]
