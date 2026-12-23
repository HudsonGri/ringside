"""The seam between body and sleeve ran along the triangles and showed as a sawtooth where a dark panel meets the blue sleeve. The colour of the body is carried over it up to a smooth line, with a groove and a row of stitches.
python driver_seamline.py -> driver/tex_r5/suit_r5_color.png (8192, from out/fabric/navy_final)"""
import os

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial import cKDTree

G = np.load("driver/garment.npz")
S, P, R, F, X = G["S"].astype(float), (np.degrees(G["PH"]) + 180) % 360 - 180, G["reg"], G["F"], G["X"].astype(float)
UV = np.load("driver/garment_uv.npz")["UV"].reshape(-1, 3, 2).astype(float)
C = cv2.imread("out/fabric/navy_final/suit_color.png").astype(np.float32)
N = C.shape[0]
rf = R[F]
pix = lambda u: np.stack([u[..., 0] * N, (1 - u[..., 1]) * N], -1)
blur = cv2.GaussianBlur(C, (0, 0), 7)
out, done = C.copy(), 0
for r in (2, 3):
    st = np.where((rf == r).any(1) & (rf < 2).any(1))[0]        # faces across the seam: they carry the colour of the body
    body = np.where((rf < 2).all(1))[0]
    cs = X[F[st]].mean(1)
    body = body[cKDTree(cs).query(X[F[body]].mean(1), distance_upper_bound=.014)[0] < .014]      # clean faces of the body right beside it: their colour is taken
    c = pix(UV[body].mean(1)).astype(int).clip(0, N - 1)
    col = blur[c[:, 1], c[:, 0]]
    tree = cKDTree(X[F[body]].mean(1))
    e = F[st][rf[st] == r]
    g = np.arange(-180, 180, 3.0)
    top = np.full(len(g), np.nan)
    for i, a in enumerate(g):
        k = np.abs((P[e] - a + 180) % 360 - 180) < 5
        if k.any():
            top[i] = S[e][k].max()
    ok = np.isfinite(top)
    top = np.interp(g, g[ok], top[ok], period=360)
    line = gaussian_filter1d(maximum_filter1d(top, 3, mode="wrap"), 2.2, mode="wrap") + .0012
    f = np.where((rf == r).all(1))[0]
    lim = np.interp(P[F[f]], g, line, period=360)
    f = f[((S[F[f]] - lim).min(1) < .0050)]
    mixed = set(st.tolist())
    for i in np.r_[st, f]:
        a, b, d = pix(UV[i])
        x0, y0 = np.floor(np.minimum(np.minimum(a, b), d)).astype(int) - 1
        x1, y1 = np.ceil(np.maximum(np.maximum(a, b), d)).astype(int) + 1
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, N - 1), min(y1, N - 1)
        det = (b[0] - a[0]) * (d[1] - a[1]) - (d[0] - a[0]) * (b[1] - a[1])
        if abs(det) < 1e-6 or x1 <= x0 or y1 <= y0:
            continue
        xx, yy = np.meshgrid(np.arange(x0, x1 + 1) + .5, np.arange(y0, y1 + 1) + .5)
        w1 = ((xx - a[0]) * (d[1] - a[1]) - (d[0] - a[0]) * (yy - a[1])) / det
        w2 = ((b[0] - a[0]) * (yy - a[1]) - (xx - a[0]) * (b[1] - a[1])) / det
        w0 = 1 - w1 - w2
        k = (w0 > -.35) & (w1 > -.35) & (w2 > -.35)
        q = F[i]
        ph = P[q[0]] + (P[q] - P[q[0]] + 180) % 360 - 180
        s, p = w0 * S[q[0]] + w1 * S[q[1]] + w2 * S[q[2]], w0 * ph[0] + w1 * ph[1] + w2 * ph[2]
        z = s - np.interp((p + 180) % 360 - 180, g, line, period=360)      # metres past the line, along the sleeve
        if i in mixed:                                          # the triangles across the seam belong to the body altogether
            z = np.full_like(z, -.01)
        t = np.clip((.0005 - z) / .0010, 0, 1)
        t = (t * t * (3 - 2 * t))[..., None]
        _, j = tree.query(X[q].mean(0), k=4)
        cb = col[j].mean(0)
        o, m = C[y0:y1 + 1, x0:x1 + 1], blur[y0:y1 + 1, x0:x1 + 1]
        n = o * (1 - t) + cb * np.clip(o / np.maximum(m, 6), .7, 1.4) * t
        dark = np.linalg.norm(cb - m[k].mean(0)) > 14 if k.any() else False
        if dark:                                                # only where two colours meet
            n = n * (1 - .42 * np.exp(-(z / .0007) ** 2))[..., None]
            dash = (np.abs(((p * np.pi / 180 * .072 / .0031) % 1) - .5) < .31) & (np.abs(z - .0026) < .00032)
            n = np.where(dash[..., None], n * .45 + np.array([118, 100, 88]) * .55, n)
        out[y0:y1 + 1, x0:x1 + 1][k] = n[k]
        done += 1
    print("sleeve", r, "faces painted", len(f), "line S mm", (line.min() * 1000).round(1), (line.max() * 1000).round(1))
os.makedirs("driver/tex_r5", exist_ok=True)
cv2.imwrite("driver/tex_r5/suit_r5_color.png", np.clip(out + .5, 0, 255).astype(np.uint8))
print("SEAM written, pixels changed", int((np.abs(out - C).max(-1) > 1).sum()))
