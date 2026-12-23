"""Library of genuine exhaust pops / shift bangs cut from the licensed recordings. -> pops.npz (variable-length clips + meta)"""
import sys, os, numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d, median_filter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sound_track as T
def cut(m, sr, t, pre, post, hp):
    a, b = int((t-pre)*sr), int((t+post)*sr); y = m[a:b].astype(float).copy(); n = len(y); f = int(pre*sr); y[:f] *= np.linspace(0, 1, f)**2; k = int(n*0.55); y[-k:] *= 0.5+0.5*np.cos(np.pi*np.arange(k)/k); return (y/np.abs(y).max()).astype("float32")
def peaks(m, sr, hp, lo, hi, prom, dist):
    h = signal.sosfiltfilt(signal.butter(3, hp, "hp", fs=sr, output="sos"), m); e = np.sqrt(uniform_filter1d(h.astype(float)**2, 48).clip(0))[::48]; b = median_filter(e, 151)+1e-7; r = 20*np.log10(e/b); pk, _ = signal.find_peaks(r, height=prom, distance=dist); t = pk/1000; q = np.zeros(len(t), bool)
    for a, c in zip(lo, hi): q |= (t > a) & (t < c)
    return h, t[q], r[pk][q]
def build(src, out):
    P, src_ = [], []
    x, sr = T.load(os.path.join(src, "avt_onboard.flac")); h, _, _ = peaks(x[:, 0], sr, 250, [0], [1], 99, 5)
    for t in (34.02, 35.63, 44.77, 79.68, 141.16, 141.32, 141.53, 142.80, 145.26, 178.32, 188.14, 225.92, 237.02, 241.53, 241.68, 310.56, 363.49, 487.68, 487.97, 489.54): P.append(cut(h, sr, t, .003, .075, 250)); src_.append("avt")
    x, sr = T.load(os.path.join(src, "viper_race_exh.flac")); h, t, r = peaks(x[:, 0], sr, 500, [65.5, 125.5, 170.5, 213, 267], [71, 130, 175, 218.5, 272.5], 11, 14); o = np.argsort(-r)[:130]
    for i in o: P.append(cut(h, sr, t[i], .0015, .011, 500)); src_.append("viper")
    x, sr = T.load(os.path.join(src, "m570s_exh.flac")); h, t, r = peaks(x[:, 0], sr, 300, [23, 77], [38, 89.5], 10, 60); o = np.argsort(-r)[:12]
    for i in o: P.append(cut(h, sr, t[i], .003, .06, 300)); src_.append("570s")
    x, sr = T.load(os.path.join(src, "amg_int.flac")); h, t, r = peaks(x.mean(1), sr, 300, [16, 43, 58, 63.5], [23, 47, 61, 68], 9, 20); o = np.argsort(-r)[:30]
    for i in o: P.append(cut(h, sr, t[i], .003, .04, 300)); src_.append("amg")
    L = np.array([len(p) for p in P]); np.savez(out, data=np.concatenate(P), off=np.r_[0, np.cumsum(L)], src=np.array(src_)); return P, src_
if __name__ == "__main__":
    P, s = build(sys.argv[1], sys.argv[2]); from collections import Counter; print(Counter(s))
    # what the clips look like: centroid and decay
    for k in ("avt", "viper", "570s", "amg"):
        c = [];
        for p, q in zip(P, s):
            if q == k: S = np.abs(np.fft.rfft(p, 8192)); f = np.arange(4097)*48000/8192; c.append((S*f).sum()/S.sum())
        print(k, "centroid Hz median", round(np.median(c)))
