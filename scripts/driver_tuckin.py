"""Last corrections on a finished cache. 1. Shoulder caps and flanges stop to flicker: where a cap touches the pad of the restraint, the step that tucks it under the pad (driver_extras.tuck) switched on and off from
one frame to the next and parts of the cap sprang by up to 20 mm. Seen from the shoulder beneath them they may now only change slowly.
2. Single threads of the suit that show through at 4K are taken in: the sleeve goes 1.5 mm inwards under the rolled edge of the gauntlets, the cloth 1.2 mm deeper under the shoulder caps.
Both are hidden from the lens and fade out softly. python driver_tuckin.py v15 v16      DRV_Suit, DRV_Epaulette_* and DRV_Flange_* are new, every other cache is a hard link"""
import os
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path("out/driver_cache")
CUFF, CAP = .0015, .0012
_G = {}


def part(a):
    import driver_hand as HD
    from driver_rig import LT0
    lo, hi, src, dst = a
    A, B = np.memmap(src, "<f4", "r", 32, _G["shape"]), np.memmap(dst, "<f4", "r+", 32, _G["shape"])
    reg, S, F, L, cap, TR = (_G[k] for k in ("reg", "S", "F", "L", "cap", "TR"))
    hem = HD.cuff()[1]
    worst = 0.0
    for t in range(lo, hi):
        X = np.asarray(A[t]).astype(float)
        Y = X.copy()
        fn = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
        N = np.zeros_like(X)
        for k in range(3):
            for i in range(3):
                N[:, i] += np.bincount(F[:, k], fn[:, i], len(X))
        for _ in range(4):
            N = .4 * N + .6 * (L @ N)
        N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-15
        Y -= N * (CAP * cap)[:, None]
        for s, r in (("R", 2), ("L", 3)):
            e, w = TR["elb" + s][t].astype(float), TR["wri" + s][t].astype(float)
            a_ = (e - w) / np.linalg.norm(e - w)
            m = np.where((reg == r) & (S > LT0 - .17))[0]
            v, q, _, rr = HD.around(X[m], w, a_)
            k = np.clip((hem + .0070 - q) / .0055, 0, 1)        # full under the cuff and its rolled edge, gone 7 mm behind it
            Y[m] -= v / rr[:, None] * (CUFF * k * k * (3 - 2 * k))[:, None]
        B[t] = Y
        worst = max(worst, float(np.linalg.norm(Y - X, axis=1).max()))
    return worst


def calm(old, new, names=("Epaulette_R", "Epaulette_L", "Flange_R", "Flange_L"), window=13, sigma=2.5):
    import driver_ride as DR
    from driver_finish import lap
    from scipy.ndimage import gaussian_filter1d, median_filter
    from scipy.spatial import cKDTree
    g, z = np.load("driver/garment.npz"), np.load("driver/track.npz")
    T, ref = z["T"].astype(float), int(np.argmin(np.abs(z["steer"])))
    C = DR.cloth_weights(g, lap(g["F"], len(g["S"])))
    suit = np.memmap(old / "DRV_Suit.pc2", "<f4", "r", 32, (len(T), len(g["S"]), 3))
    tree = cKDTree(np.asarray(suit[ref]))
    for n in names:
        raw = (old / f"DRV_{n}.pc2").read_bytes()
        nv, _, _, ns = np.frombuffer(raw[16:32], "<i4")
        A = np.frombuffer(raw[32:], "<f4").reshape(ns, nv, 3).astype(float)
        d, k = tree.query(A[ref], k=8)
        w = 1 / (d + .004) ** 2
        c = (C[k] * (w / w.sum(1, keepdims=True))[..., None]).sum(1)
        R = DR.Ride(T, None, None, T[ref], C=c / c.sum(1, keepdims=True))
        r = np.array([R.inv(t, A[t]) for t in range(ns)])
        s = gaussian_filter1d(median_filter(r, size=(window, 1, 1), mode="nearest"), sigma, axis=0, mode="nearest")
        B = np.array([R.put(t, s[t]) for t in range(ns)])
        q = new / f"DRV_{n}.pc2.new"
        q.write_bytes(raw[:32] + B.astype("<f4").tobytes())
        os.replace(q, new / f"DRV_{n}.pc2")                     # a new file; the one of the old version stays as it is
        m = np.linalg.norm(B - A, axis=2) * 1000
        j = lambda X: np.linalg.norm(X[2:] - 2 * X[1:-1] + X[:-2], axis=2).max() * 1000
        print("calmed", n, "| moved mm: median %.2f, 99 %% %.2f, largest %.1f at frame %d | largest spring against the shoulder mm %.1f -> %.2f" % (np.median(m), np.percentile(m, 99), m.max(), np.unravel_index(m.argmax(), m.shape)[0] + 1, j(r), j(s)), flush=True)


def main():
    from driver_finish import lap
    old, new = ROOT / sys.argv[1], ROOT / sys.argv[2]
    new.mkdir(exist_ok=True)
    for f in old.glob("*.pc2"):
        g = new / f.name
        if g.exists():
            g.unlink()
        if f.name != "DRV_Suit.pc2":
            os.link(f, g)
    src, dst = old / "DRV_Suit.pc2", new / "DRV_Suit.pc2"
    dst.write_bytes(src.read_bytes())
    nv, _, _, ns = np.fromfile(src, "<i4", 4, offset=16)
    g, z = np.load("driver/garment.npz"), np.load("driver/track.npz")
    assert nv == len(g["S"]) and ns == len(z["steer"])
    _G.update(shape=(int(ns), int(nv), 3), reg=g["reg"], S=g["S"], F=g["F"], L=lap(g["F"], int(nv)), cap=np.load("driver/cap_mask.npy").astype(float), TR={k: z[k] for k in ("elbR", "elbL", "wriR", "wriL")})
    c = np.linspace(0, ns, 49).astype(int)
    with get_context("fork").Pool(12) as p:
        r = p.map(part, [(a, b, src, dst) for a, b in zip(c[:-1], c[1:])], chunksize=1)
    calm(old, new)
    print("taken in: largest move mm", round(max(r) * 1000, 2), "|", len(list(new.glob("*.pc2"))), "caches in", new)


if __name__ == "__main__":
    main()
