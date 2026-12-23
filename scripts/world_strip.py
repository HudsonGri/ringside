"""Cut LAZ + DOP20 along the OSM line into a straightened (s,d) strip. Saves geo/w_strip_pts.npz and strip images."""
import laspy, numpy as np, os, sys, rasterio
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.interpolate import interp1d
S1 = float(os.environ.get("W_S1", 4600)); SUF = os.environ.get("W_SUF", ""); G = os.path.expanduser("~/ring/geo"); OUT = os.path.expanduser("~/ring/renders/world"); os.makedirs(OUT, exist_ok=True)
OFF = np.array([352500.0, 5580800.0, 450.0])
d = np.load(G + "/ring_line.npz"); S, X, Y = d["S"], d["X"], d["Y"]
m = (S >= 3150) & (S <= S1); s0 = S[m]; x0 = X[m] - OFF[0]; y0 = Y[m] - OFF[1]
ss = np.arange(3150, S1, 0.5)
x = gaussian_filter1d(np.interp(ss, s0, x0), 8); y = gaussian_filter1d(np.interp(ss, s0, y0), 8)
tx, ty = np.gradient(x), np.gradient(y); n = np.hypot(tx, ty); tx /= n; ty /= n
np.savez(G + f"/w_ref_line{SUF}.npz", s=ss, x=x, y=y, tx=tx, ty=ty)
T = cKDTree(np.c_[x, y]); R = 45.0
box = (x.min() - R, x.max() + R, y.min() - R, y.max() + R)
acc = []
for t in ("352_5580", "352_5581"):
    with laspy.open(f"{G}/las_{t}.laz") as f:
        for c in f.chunk_iterator(5_000_000):
            px = np.asarray(c.x) - OFF[0]; py = np.asarray(c.y) - OFF[1]
            k = (px > box[0]) & (px < box[1]) & (py > box[2]) & (py < box[3])
            if not k.any(): continue
            px, py = px[k], py[k]; dist, idx = T.query(np.c_[px, py], distance_upper_bound=R, workers=-1); g = np.isfinite(dist)
            if not g.any(): continue
            px, py, idx = px[g], py[g], idx[g]; ax = px - x[idx]; ay = py - y[idx]
            along = ax * tx[idx] + ay * ty[idx]; dd = -(ax * ty[idx] - ay * tx[idx])      # +d = left of travel
            sel = np.flatnonzero(k)[g]
            acc.append(np.c_[px, py, np.asarray(c.z)[sel] - OFF[2], ss[idx] + along, dd, np.asarray(c.classification)[sel], np.asarray(c["Reflectance"])[sel], np.asarray(c["Amplitude"])[sel], np.asarray(c.return_number)[sel], np.asarray(c.number_of_returns)[sel]].astype(np.float32))
A = np.concatenate(acc); print("points", A.shape, "refl pct", np.percentile(A[:, 6], [1, 10, 50, 90, 99]))
np.savez(G + f"/w_strip_pts{SUF}.npz", A=A)
