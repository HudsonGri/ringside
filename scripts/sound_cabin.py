"""The V12 as heard from inside the car (v3).
Two real recordings run phase-locked on the telemetry rpm: the Aventador at its exhaust and a mid-mounted Ferrari flat twelve in its own engine bay (what comes through the bulkhead).
Order balance follows a real V12 recorded inside its cabin (Ferrari 275 GTB), brightened because this car is stripped. Both then pass a pair of dense, short cabin responses that
are common to both ears below ~250 Hz and independent above: measured in four real cabins, left and right are unrelated above 400 Hz and single orders waver by 3-5 dB as they sweep across the cabin's resonances."""
import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d
import sound_engine as E
SR = 48000; db = lambda x: 10**(np.asarray(x)/20)
#          order: level re the 6th inside our cabin on full load, dB (1.5 / 3 / 4.5 between the 275 GTB cabin and the exhaust mic; upper orders 5-6 dB stronger than road cars)
TARGET = {1.5: -1.5, 3: -1.0, 4.5: -5.5, 6: -2.5, 7.5: -9.0, 9: -7.5, 10.5: -11.0, 12: -10.5, 13.5: -14.0, 15: -13.5, 16.5: -17.0, 18: -16.5, 21: -20.0, 24: -22.0}
TR_ON = [(107.0, 115.6), (116.6, 127.2), (182.0, 190.0)]        # Testarossa engine bay, steady pulls at 5000-6930 rpm

def demod(x, ph, k, bw=8.0):
    D = 48; aa = signal.firwin(961, .45*SR/D, fs=SR); b = signal.firwin(201, bw, fs=SR/D); z = signal.fftconvolve(x*np.exp(-2j*np.pi*k*ph), aa, "same")[::D]; return signal.fftconvolve(np.pad(z, 100, mode="reflect"), b, "same")[100:-100]
def order_gain(x, rpm, gains, bw=8.0):
    """change single engine orders in place; the noise between them is untouched"""
    ph = np.cumsum(rpm)/60/SR; y = x.astype(float).copy(); i = np.arange(len(x))
    for k, g in gains.items(): z = demod(x, ph, k, bw); j = np.arange(len(z))*48; y += (db(g)-1)*2*np.real((np.interp(i, j, z.real)+1j*np.interp(i, j, z.imag))*np.exp(2j*np.pi*k*ph))
    return y
def order_levels(x, rpm, mask, orders):
    """median level of each order (dB) while mask is true; x mono or stereo (power mean of the ears)"""
    ph = np.cumsum(rpm)/60/SR; X = x[:, None] if x.ndim == 1 else x; m = mask[::48]; return {k: 10*np.log10(np.mean([np.mean(np.abs(demod(X[:, c].astype(float), ph, k))[:len(m)][m[:len(X)//48+1]]**2) for c in range(X.shape[1])])+1e-20) for k in orders}
def cabin_pair(seed=83, rt=((60, 220, .068), (220, 700, .046), (700, 2500, .034), (2500, 16000, .022)), common=250., rise=.0012):
    """dense diffuse cabin response for each ear: velvet-free gaussian field with band-wise decay (22-68 ms: assumed, not measured. Two to three times longer decays were tried and made a tagger hear a synthesizer), same for both ears below `common`"""
    rng = np.random.default_rng(seed); n = int(.26*SR); t = np.arange(n)/SR; W = [rng.standard_normal(n) for _ in range(3)]; out = []
    lo = signal.butter(4, common, "lp", fs=SR, output="sos"); hi = signal.butter(4, common, "hp", fs=SR, output="sos"); f0 = signal.sosfilt(lo, W[2])
    for ch in range(2):
        w = f0 + signal.sosfilt(hi, W[ch]); y = np.zeros(n)
        for a, b, r in rt: y += signal.sosfilt(signal.butter(2, (a, b), "bp", fs=SR, output="sos"), w)*10**(-3*t/r)*np.sqrt(.1/r)
        y *= 1-np.exp(-t/rise); out.append(y)
    H = np.stack(out, 1); H /= np.sqrt((H**2).sum(0).mean())
    # flatten the broad colour of the random draw (1/2 octave), keep the fine modal structure: colour is set later, on purpose
    f = np.fft.rfftfreq(2*n, 1/SR); S = np.fft.rfft(H, 2*n, axis=0); lf = np.log2(np.maximum(f, 20)); g = np.linspace(lf[0], lf[-1], 260); P = np.stack([np.interp(g, lf, np.abs(S[:, c])**2) for c in range(2)], 1).mean(1); P = np.interp(lf, g, gaussian_filter1d(P, 6)); h = np.fft.irfft(S/np.sqrt(np.maximum(P, P.max()*1e-5))[:, None], axis=0)[:n]; return h*np.exp(-np.maximum(t-.2, 0)/.01)[:, None]/np.sqrt((h**2).sum(0).mean())
def through(x, H): X = x[:, None]*np.ones((1, 2)) if x.ndim == 1 else x; return np.stack([signal.fftconvolve(X[:, c], H[:, c])[:len(X)] for c in range(2)], 1)
def calibrated(raw, rpm, H, full, tone, cap=6.):
    """raw -> tone filter -> cabin, with the order gains solved so that the result has the TARGET balance on full load. Everything is linear, so each order is filtered once and scaled"""
    ph = np.cumsum(rpm)/60/SR; i = np.arange(len(raw)); y = through(tone(raw), H); L = order_levels(y, rpm, full, TARGET); G = {k: TARGET[k]-L[k] for k in TARGET}; m = np.mean([G[1.5], G[3], G[6], G[9]]); G = {k: float(np.clip(v-m, -10., cap)) for k, v in G.items()}
    for k, g in G.items(): z = demod(raw, ph, k); j = np.arange(len(z))*48; y = y + (db(g)-1)*through(tone(2*np.real((np.interp(i, j, z.real)+1j*np.interp(i, j, z.imag))*np.exp(2j*np.pi*k*ph))), H)
    return y, G
def rebalance(x, rpm, full, lo=-10., hi=6.):
    """two phase-locked recordings do not keep their balance when added (the 3rd order adds up, the 6th partly cancels), so the sum is brought back to TARGET, both ears alike"""
    L = order_levels(x, rpm, full, TARGET); G = {k: TARGET[k]-L[k] for k in TARGET}; m = np.mean([G[1.5], G[3], G[6], G[9]]); G = {k: float(np.clip(v-m, lo, hi)) for k, v in G.items()}; return np.stack([order_gain(x[:, c], rpm, G) for c in range(x.shape[1])], 1), G
