"""Everything between the downloads and the mix. usage: sound_prepare.py WORKDIR OSM_ALL.json   (needs WORKDIR/src from sound_fetch.py; writes WORKDIR/an)
rpm tracks -> lap position of the GT3 recording -> engine-free road bed -> pop library -> gear whine. Existing outputs are kept."""
import sys, os, subprocess, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import sound_track as T
W, osm = sys.argv[1:3]; S, A = W+"/src", W+"/an"; os.makedirs(A, exist_ok=True); run = lambda *a: subprocess.run([sys.executable, "-W", "ignore", *a], check=True)
JOBS = {"avt_onboard": dict(orders=[1.5, 3, 4.5, 6, 7.5, 9, 12], weights=[.6, 1.6, .8, 1.6, .6, 1, .8], lo=900., hi=8800.), "testarossa": dict(orders=[1.5, 3, 4.5, 6, 7.5, 9, 12], weights=[.7, 1.4, .7, 1.8, .6, .9, .9], lo=900., hi=8200.), "cup997_onboard": dict(orders=[1.5, 3, 4.5, 6, 7.5, 9], weights=[.6, 2, .6, 1.2, .5, .8], lo=900., hi=9000.), "ring_gt3_int": dict(orders=[1.5, 3, 4.5, 6, 7.5, 9], weights=[.6, 2, .6, 1.2, .4, .6], lo=2500., hi=8800., slope=9000.)}
if __name__ == "__main__":
    for k, kw in JOBS.items():
        f = f"{A}/{k}_rpm.npz"
        if os.path.exists(f): print("have", f); continue
        x, sr = T.load(f"{S}/{k}.flac"); t, r, c = T.track_long(x.mean(1), sr, **kw); np.savez(f, t=t, rpm=r, conf=c); print(k, "rpm", r.min(), r.max(), flush=True)
    if not os.path.exists(A+"/lapmatch.npz"): run(H+"/sound_lapmatch.py", osm, A+"/ring_gt3_int_rpm.npz", A+"/lapmatch.npz", A+"/lapmatch.png")
    if not os.path.exists(A+"/bed.npz"): run(H+"/sound_bed.py", S, A, A+"/bed.npz")
    if not os.path.exists(A+"/pops.npz"): run(H+"/sound_pops.py", S, A+"/pops.npz")
    if not os.path.exists(A+"/whine.npz"): run(H+"/sound_whine.py", S, A)
    print("ready")
