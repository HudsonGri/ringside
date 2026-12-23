"""Does the sleeve come through the cuff? python glove2_sleevecheck.py suit=out/driver_cache/v16/DRV_Suit.pc2 glove=out/driver_cache/v17 [step=5]  : suit points between 15 and 93 mm behind the wrist that lie outside the glove's outer skin"""
import numpy as np, sys, os, struct; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.expanduser("~/ring/r2py")); from scipy.spatial import cKDTree
a = dict(q.split("=", 1) for q in sys.argv[1:] if "=" in q); D = np.load(a.get("rest", "tmp/g2_rest.npz")); F = D["f"]; T = D["t"]
def pc2(p): h = open(p, "rb").read(32); n, st, sr, k = struct.unpack("<iffi", h[16:32]); return np.memmap(p, np.float32, "r", 32, (k, n, 3))
S = pc2(a["suit"]); bad = {}
for s in "RL":
    G = pc2(f"{a['glove']}/DRV_Glove_{s}.pc2"); f = F if s == "R" else F[:, ::-1]; o = []
    for k in range(0, S.shape[0], int(a.get("step", 5))):
        g = np.asarray(G[k], float); ring = lambda t0: g[np.abs(T - t0) < 2].mean(0); w0, w1 = ring(15), ring(93); ax = (w1 - w0)/np.linalg.norm(w1 - w0); q = np.asarray(S[k], float); u = (q - w0) @ ax; r = np.linalg.norm(q - w0 - u[:, None]*ax, axis=1); m = (u > 0) & (u < np.linalg.norm(w1 - w0)) & (r < .07); x = q[m]
        if not len(x): continue
        n = np.zeros_like(g); fn = np.cross(g[f[:, 1]] - g[f[:, 0]], g[f[:, 2]] - g[f[:, 0]]); [np.add.at(n, f[:, j], fn) for j in range(3)]; n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-15; gu = (g - w0) @ ax; rad = g - w0 - gu[:, None]*ax; rad /= np.linalg.norm(rad, axis=1, keepdims=True) + 1e-9; w = np.where((T > 8) & (T < 98) & ((n*rad).sum(1) > .3))[0]; dd, i = cKDTree(g[w]).query(x); h = ((x - g[w[i]])*n[w[i]]).sum(1)*1000; out = (h > .1) & (dd < .02); o.append((k + 1, int(out.sum()), round(float(h[out].max()), 2) if out.any() else 0.0, round(float(h.max()), 2)))
    b = [q for q in o if q[1]]; print(s, "frames tested", len(o), "with sleeve outside:", len(b), "worst", sorted(b, key=lambda q: -q[2])[:8], "| closest the sleeve comes to the outer skin, mm:", round(-max(q[3] for q in o), 2))
