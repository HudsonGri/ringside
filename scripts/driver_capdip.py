"""When the shoulder bulges beside the restraint, the far front corner of the right cap rises over the ridge of the cap and the lens sees a small red flake there.
A smooth dent in space lowers suit, cap and flange together at that corner, so they keep their order and nothing new can cut through.
python driver_capdip.py VERSION     works on the finished caches, the originals stay beside them as *.pc2.orig"""
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation

POS = np.array([0.1686, -0.1171, 0.9280])                       # the hero lens, as solved from the reference
RC = Rotation.from_euler("xyz", [73.614, 1.685, 33.083], degrees=True).as_matrix()
A1, A3 = 0.0674129161576686, -9.66230022076014e-06
NR, NC = 46, 19                                                 # grid of the cap, outer face first
RAD = .027


def proj(P):
    d = (P - POS) @ RC
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    th, ph = np.arccos(np.clip(-d[..., 2], -1, 1)), np.arctan2(d[..., 1], d[..., 0])
    r = th / A1
    for _ in range(12):
        r = r - (A1 * r + A3 * r ** 3 - th) / (A1 + 3 * A3 * r ** 2)
    return np.stack([960 + r * np.cos(ph) * 1920 / 36, 409 - r * np.sin(ph) * 1920 / 36], -1)


def above(g):
    """how many pixels the far corner stands above the ridge line of the cap (outer face g)"""
    p = proj(g)
    f = p[42:46, 3:9].reshape(-1, 2)
    y = np.full((42, len(f)), 1e9)
    for r in range(28, 42):
        y[r] = np.interp(f[:, 0], p[r, :, 0], p[r, :, 1], left=1e9, right=1e9)
    y = y.min(0)
    return float(np.max(np.where(y < 1e8, y - f[:, 1], -99)))


def dent(P, c, a):
    r = np.linalg.norm(P - c, axis=-1)
    w = np.clip(1 - (r / RAD) ** 2, 0, 1) ** 2
    Q = P.copy()
    Q[..., 2] -= a * w
    return Q


def main():
    root = Path("out/driver_cache") / sys.argv[1]
    data, head = {}, {}
    for n in ("Suit", "Epaulette_R", "Flange_R"):
        p = root / f"DRV_{n}.pc2"
        o = p.with_suffix(".pc2.orig")
        if not o.exists():
            shutil.copy2(p, o)
        raw = np.fromfile(o, "u1")
        nv, _, _, ns = np.frombuffer(raw[16:32].tobytes(), "<i4")
        head[n], data[n] = raw[:32].tobytes(), raw[32:].view("<f4").reshape(ns, nv, 3).copy()
    T = len(data["Suit"])
    G = data["Epaulette_R"].reshape(T, 2, NR, NC, 3)[:, 0].astype(np.float64)
    C = gaussian_filter1d(G[:, 43:46, 3:7].mean((1, 2)), .8, axis=0)
    h = np.array([above(g) for g in G])
    need = np.zeros(T)
    for t in np.where(h > .4)[0]:
        lo = 0.0
        for a in np.arange(.0005, .0105, .0005):
            lo = a
            if above(dent(G[t], C[t], a)) < -.3:
                break
        need[t] = lo
    amp = np.maximum(gaussian_filter1d(maximum_filter1d(need, 7), 2.0), 0)
    amp[amp < 2e-4] = 0
    after = np.array([above(dent(G[t], C[t], amp[t])) if amp[t] else h[t] for t in range(T)])
    fr = np.where(amp > 0)[0]
    print("flake over the ridge before: frames", int((h > .4).sum()), "largest px", round(float(h.max()), 1), "| after: frames", int((after > .4).sum()), "largest px", round(float(after.max()), 1),
          "| dent up to mm", round(float(amp.max() * 1000), 1), "in", len(fr), "frames", (int(fr.min()) + 1, int(fr.max()) + 1) if len(fr) else "")
    for n, A in data.items():
        for t in fr:
            A[t] = dent(A[t].astype(np.float64), C[t], amp[t])
        p = root / f"DRV_{n}.pc2"
        q = p.with_suffix(".pc2.new")
        q.write_bytes(head[n] + A.astype("<f4").tobytes())
        os.replace(q, p)                                        # in one step, a running render reads either the old or the new file


if __name__ == "__main__":
    main()
