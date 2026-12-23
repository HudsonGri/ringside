"""Road/wind/trim bed from the real Fuchsroehre: take the GT3 cabin recording of that stretch and remove its engine by order tracking
(complex demodulation of every half order on the refined crank phase, subtract the narrow-band coherent part). -> bed.npz (audio + track position)"""
import sys, os, numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d, gaussian_filter1d
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sound_track as T
def remove_engine(x, sr, ph, kmax=44, bw=5.0, step=0.5):
    dec = 48; b = signal.firwin(401, bw, fs=sr/dec); y = x.astype(float).copy(); aa = signal.firwin(961, 0.45*sr/dec, fs=sr); L = len(x)//dec
    for k in np.arange(0.5, kmax, step):
        e = np.exp(-2j*np.pi*k*ph); z = signal.fftconvolve(y*e, aa, "same")[::dec]; z = signal.fftconvolve(np.pad(z, 200, mode="reflect"), b, "same")[200:-200]
        c = np.interp(np.arange(len(x)), np.arange(len(z))*dec, z.real) + 1j*np.interp(np.arange(len(x)), np.arange(len(z))*dec, z.imag); y -= 2*np.real(c*np.conj(e))
    return y.astype("float32")
def build(src, an, out, t0=30.0, t1=72.0):
    x, sr = T.load(os.path.join(src, "ring_gt3_int.flac"), t0=t0, t1=t1); x = x[:, 0]; z = np.load(os.path.join(an, "ring_gt3_int_rpm.npz")); q = (z["t"] > t0-.2) & (z["t"] < t1+.2); r = z["rpm"][q].copy(); t = z["t"][q]
    # the tracker slipped to 2/3 of the true rpm between the 3-4 shift and 49.8 s: undo (continuity with the pull before and after)
    m = (t > 47.55) & (t < 49.75) & (r < 5600); r[m] *= 1.5
    ph, rf = T.refine(x, sr, t-t0, r, orders=(1.5, 3, 4.5, 6), bw=7.0); y = remove_engine(x, sr, ph); y = remove_engine(y, sr, ph, kmax=20, bw=3.0)
    l = np.load(os.path.join(an, "lapmatch.npz")); s = np.interp(t0+np.arange(0, t1-t0, .05), l["t"], l["s"]); s = gaussian_filter1d(s, 10)
    # how the driveline shivers over these bumps: relative rpm deviation from its own half-second trend, 500 Hz
    _, rj = T.refine(x, sr, t-t0, r, orders=(1.5, 3, 4.5, 6), bw=14.0); j = signal.decimate(signal.decimate(rj, 8, ftype="fir"), 12, ftype="fir"); j = (j-signal.savgol_filter(j, 301, 2))/signal.savgol_filter(j, 301, 2); j = signal.sosfiltfilt(signal.butter(2, 18, "lp", fs=500, output="sos"), j)
    np.savez(out, jit=np.clip(j, -.03, .03).astype("float32"), bed=y, raw=x, sr=sr, t0=t0, s_t=t0+np.arange(0, t1-t0, .05), s=np.maximum.accumulate(s), rpm=rf[::480]); return x, y, sr, ph, rf
if __name__ == "__main__":
    src, an, out = sys.argv[1:4]; x, y, sr, ph, rf = build(src, an, out); print("energy removed dB", round(10*np.log10(np.var(y)/np.var(x)), 2))
    for a, b in ((300, 500), (500, 900), (900, 2000)):
        so = signal.butter(4, (a, b), "bp", fs=sr, output="sos"); print(a, b, "Hz band change dB", round(10*np.log10(np.var(signal.sosfilt(so, y))/np.var(signal.sosfilt(so, x))), 2))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, figsize=(20, 14))
    for a, q in zip(ax, (x, y)):
        F, Ti, Z = signal.stft(q, sr, nperseg=6144, noverlap=6144-720); a.pcolormesh(Ti+30, F, 20*np.log10(abs(Z)+1e-8), vmin=-85, vmax=-30, cmap="magma", shading="auto"); a.set_ylim(0, 2500); a.set_xlim(30, 72)
    d = np.load(out); ax[2].plot(d["s_t"], d["s"]); ax[2].set_xlim(30, 72); ax[2].grid(); plt.tight_layout(); plt.savefig(os.path.join(an, "bed.png"), dpi=55)
    print("position: ", {int(a): int(np.interp(a, d["s_t"], d["s"])) for a in range(36, 70, 2)})
