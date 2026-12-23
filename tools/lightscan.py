"""One-frame faults per light group. lightscan.py EXRDIR OUT.npz [groups=day,fill,cabin,sun] [workers=3]
Every group is averaged over 64 x 41 px blocks; a block that jumps away from BOTH neighbours by more than its own usual frame-to-frame change is listed. Lamps that swap roles for a frame show here even where the finished picture hides them."""
import sys, os, re, glob, numpy as np, OpenEXR
from concurrent.futures import ProcessPoolExecutor
D, O = sys.argv[1:3]; k = dict(q.split("=", 1) for q in sys.argv[3:]); G = k.get("groups", "day,fill,cabin,sun").split(","); Y = np.array([.2126, .7152, .0722], np.float32)
def one(f):
    ch = {}
    with OpenEXR.File(f, separate_channels=False) as e:
        for p in e.parts:
            for n, c in p.channels.items():
                v = c.pixels
                if v.ndim == 3:
                    for g in G:
                        if n.endswith(g) or n.endswith(g + ".RGB"): ch[g] = np.asarray(v[..., :3], np.float32) @ Y
    out = []
    for g in G:
        q = ch[g]; H, W = q.shape; h, w = H//20, W//30; out.append(q[:h*20, :w*30].reshape(20, h, 30, w).mean((1, 3)))
    return np.stack(out)
if __name__ == "__main__":
    fs = sorted(glob.glob(D + "/f_*.exr")); n = [int(re.search(r"(\d+)\.exr$", f).group(1)) for f in fs]
    with ProcessPoolExecutor(int(k.get("workers", 3))) as ex: A = np.stack(list(ex.map(one, fs, chunksize=4)))
    np.savez(O, A=A, n=np.array(n), G=np.array(G)); print("frames", len(n), A.shape)
    for i, g in enumerate(G):
        a = A[:, i]; e = a.mean() * .25 + 1e-6; l = np.log2(a + e); d = l[1:-1] - .5*(l[:-2] + l[2:]); ok = (np.diff(n)[1:] == 1) & (np.diff(n)[:-1] == 1); u = np.median(np.abs(d), 0) * 1.5 + .05; z = np.abs(d)/u; s = np.where(ok, np.sort(np.where(np.abs(d) > .22, z, 0).reshape(len(d), -1), 1)[:, -12:].mean(1), 0)
        o = np.argsort(s)[::-1][:12]; print(g, [(n[j+1], round(float(s[j]), 1), int((np.abs(d[j]) > .22).sum())) for j in o if s[j] > 2.5])
