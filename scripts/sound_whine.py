"""Isolate the straight-cut gear whine in the BMW Z4 GT3 intake recording: ridge-track it (it follows road speed, not engine orders) and band-pass along the ridge.
-> whine.npz: narrow-band audio, instantaneous frequency"""
import sys, os, numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d, median_filter, gaussian_filter1d
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sound_track as T
def ridge(x, sr, lo, hi, hop=.01, n=8192, jump=3, pen=.35):
    H = int(hop*sr); f, t, Z = signal.stft(x, sr, nperseg=n, noverlap=n-H, boundary=None, padded=False); L = 20*np.log10(np.abs(Z)+1e-9); L = L-median_filter(L, size=(61, 1)); q = (f >= lo) & (f <= hi); L = np.clip(L[q], -3, 25).T; f = f[q]
    D = L[0].copy(); B = np.zeros(L.shape, "int8"); o = np.arange(-jump, jump+1)
    for i in range(1, len(L)):
        M = np.full((len(o), len(f)), -1e9)
        for j, d in enumerate(o):
            if d < 0: M[j, -d:] = D[:d]-pen*d*d
            elif d > 0: M[j, :-d] = D[d:]-pen*d*d
            else: M[j] = D
        b = M.argmax(0); D = M[b, np.arange(len(f))]+L[i]; B[i] = o[b]
    p = int(D.argmax()); P = np.empty(len(L), int)
    for i in range(len(L)-1, -1, -1): P[i] = p; p += B[i, p]
    return t, f[P], L[np.arange(len(L)), P]
if __name__ == "__main__":
    src, an = sys.argv[1:3]; t0, t1 = 84, 170; x, sr = T.load(os.path.join(src, "z4gt3_intake.flac"), t0=t0, t1=t1); x = x[:, 0]
    t, f, c = ridge(x, sr, 780, 1750); ff = gaussian_filter1d(np.interp(np.arange(len(x))/sr, t, f), sr*.03); ph = np.cumsum(ff)/sr; e = np.exp(-2j*np.pi*ph)
    b = signal.firwin(4801, 22, fs=sr); z = signal.fftconvolve(x*e, b, "same"); y = 2*np.real(z*np.conj(e)); amp = np.abs(z)
    np.savez(os.path.join(an, "whine.npz"), x=y.astype("float32"), f=ff.astype("float32"), amp=amp.astype("float32"), sr=sr); print("ridge conf dB p10/50/90", np.percentile(c, [10, 50, 90]).round(1), "freq", f.min().round(), f.max().round(), "level dB", 20*np.log10(y.std()), "vs file", 20*np.log10(x.std()))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(20, 11)); F, Ti, Z = signal.stft(x, sr, nperseg=6144, noverlap=6144-1500)
    for a in ax: a.pcolormesh(Ti+t0, F, 20*np.log10(abs(Z)+1e-8), vmin=-85, vmax=-35, cmap="magma", shading="auto"); a.set_ylim(300, 2600)
    ax[1].plot(t+t0, f, "c-", lw=.8); plt.tight_layout(); plt.savefig(os.path.join(an, "whine.png"), dpi=55)
