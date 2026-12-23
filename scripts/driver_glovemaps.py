"""The fingers of the new gloves get their own part of the maps, at true size: knitted back, seams along both flanks and over the tip, silicone print on the gripping side. The rest of the hand keeps the film's print.
Before, the fingers cut across the flat drawing of the old glove and carried scraps of its red lines. python driver_glovemaps.py -> tmp/glove_r5.npz (new UVs), driver/tex_r5/glove{R,L}_r5_{color,height,mask}.png
Atlas 4608: lower left 3072 = the old atlas, strip on the right = index, middle, ring; strip on top = little finger, thumb."""
import os

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

R = os.path.expanduser("~/ring")
D, U, A = np.load(R + "/tmp/g2_rest.npz"), np.load(R + "/tmp/g2_uv.npz"), np.load(R + "/tmp/glove_atlas.npz")
V, F, W, bones, uv = D["v"], D["f"], D["W"], [str(b) for b in D["bones"]], U["uv"].astype(float)
S0, S, PX = 3072, 4608, 16.8                                    # px per mm on the fingers
FING = ["index", "middle", "ring", "little", "thumb"]
START = dict(index=16.0, middle=15.0, ring=15.0, little=13.0, thumb=10.0)      # mm from the knuckle where the finger map begins
nz = lambda q: q / (np.linalg.norm(q, axis=-1, keepdims=True) + 1e-12)
ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a + 1e-12), 0, 1))
wf = np.stack([W[:, [i for i, b in enumerate(bones) if b.startswith(f)]].sum(1) for f in FING], 1)
fid = np.where(wf.max(1) > .5, wf.argmax(1), -1)
al, an, rd = np.full(len(V), -99.0), np.zeros(len(V)), np.zeros(len(V))
LEN = []
for k, f in enumerate(FING):
    J, ax = D["J_" + f], nz(D["A_" + f])
    seg = np.diff(J, axis=0)
    L = np.linalg.norm(seg, axis=1)
    cum = np.r_[0, np.cumsum(L)]
    m = np.where(fid == k)[0]
    best, a_, g_, r_ = np.full(len(m), 9.0), np.zeros(len(m)), np.zeros(len(m)), np.zeros(len(m))
    for i in range(len(seg)):
        d = seg[i] / L[i]
        q = V[m] - J[i]
        t = q @ d
        e = q - t[:, None] * d
        n = np.linalg.norm(q - np.clip(t, 0, L[i])[:, None] * d, axis=1)
        s = nz(ax - (ax @ d) * d)
        u = np.cross(d, s)
        b = n < best
        best[b], a_[b], r_[b], g_[b] = n[b], (cum[i] + t)[b], np.linalg.norm(e, axis=1)[b], np.degrees(np.arctan2(e @ s, e @ u))[b]
    al[m], an[m], rd[m] = a_ * 1000, g_, r_ * 1000
    LEN.append(al[m].max())
    if f == "thumb":
        an[m] = (an[m] + 360) % 360 - 180
print("finger ends mm", dict(zip(FING, np.round(LEN, 1))))
# a face goes to the finger map when all its corners lie on the finger beyond the start
kf = fid[F]
ok = (kf == kf[:, :1]).all(1) & (kf[:, 0] >= 0)
st = np.array([START[f] for f in FING])
ok &= (al[F] > st[np.maximum(kf[:, 0], 0)][:, None]).all(1)
kf = np.where(ok, kf[:, 0], -1)
HALF = 36.0                                                     # half the width of an island in mm: +-180 degrees
new = uv * (S0 / S)
org = {}
y = 40.0
for k, f in enumerate(FING):
    h = (LEN[k] - START[f] + 6) * PX
    if k < 3:
        org[k] = ("right", S0 + 40 + HALF * PX, y)               # centre line x, start y (from the bottom)
        y += h + 30
x = 40.0
for k in (3, 4):
    org[k] = ("top", x, S0 + 40 + HALF * PX)
    x += (LEN[k] - START[FING[k]] + 6) * PX + 30
print("strips used px", round(y), "of", S, "|", round(x), "of", S0)
g3 = np.radians(an[F])
for k in range(5):
    m = kf == k
    a = an[F[m]]
    ref = np.degrees(np.angle(np.exp(1j * np.radians(a)).mean(1)))
    a = ref[:, None] + (a - ref[:, None] + 180) % 360 - 180      # one turn per face, no triangle runs back across the island
    w, t = a / 180 * HALF * PX, (al[F[m]] - START[FING[k]] + 3) * PX
    side, c, b = org[k]
    new[m] = np.stack([c + w, b + t], -1) / S if side == "right" else np.stack([c + t, b + w], -1) / S
over = (np.abs(new[kf >= 0]) > 1).any()
np.savez(R + "/tmp/glove_r5.npz", uv=new.astype(np.float32), kf=kf)
# ------- raster of the islands: way along, angle, and the place in the old atlas
AL, AN, OU, KF = np.zeros((S, S), np.float32), np.zeros((S, S), np.float32), np.zeros((S, S, 2), np.float32), np.full((S, S), -1, np.int8)
px = new * S
px[..., 1] = S - px[..., 1]
for i in np.where(kf >= 0)[0]:
    a, b, c = px[i]
    x0, y0 = np.maximum(np.floor(px[i].min(0)).astype(int) - 1, 0)
    x1, y1 = np.minimum(np.ceil(px[i].max(0)).astype(int) + 1, S - 1)
    det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
    if abs(det) < 1e-9 or x1 <= x0 or y1 <= y0:
        continue
    X, Y = np.meshgrid(np.arange(x0, x1 + 1) + .5, np.arange(y0, y1 + 1) + .5)
    w1 = ((X - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (Y - a[1])) / det
    w2 = ((b[0] - a[0]) * (Y - a[1]) - (X - a[0]) * (b[1] - a[1])) / det
    w0 = 1 - w1 - w2
    k = (w0 > -.15) & (w1 > -.15) & (w2 > -.15)
    if not k.any():
        continue
    B = np.stack([w0[k], w1[k], w2[k]], 1)
    yy, xx = np.where(k)
    q = F[i]
    ref = np.degrees(np.angle(np.exp(1j * np.radians(an[q])).mean()))
    AL[y0 + yy, x0 + xx] = B @ al[q]
    AN[y0 + yy, x0 + xx] = B @ (ref + (an[q] - ref + 180) % 360 - 180)
    OU[y0 + yy, x0 + xx] = B @ uv[i]
    KF[y0 + yy, x0 + xx] = kf[i]
on = KF >= 0
idx = distance_transform_edt(~on, return_distances=False, return_indices=True)
near = distance_transform_edt(~on) < 14                         # a margin round the islands
fill = lambda q: q[idx[0], idx[1]]
AL, AN, OU, KF = np.where(near, fill(AL), 0), np.where(near, fill(AN), 0), np.where(near[..., None], fill(OU), 0), np.where(near, fill(KF), -1)
on = KF >= 0
END = np.array(LEN)[np.maximum(KF, 0)]
ST = st[np.maximum(KF, 0)]
AN = (AN + 180) % 360 - 180
r_mm = 11.5 * (1 - .18 * ss(.55, 1.0, (AL - ST) / (END - ST)))
X = AN / 180 * np.pi * r_mm                                     # mm round the finger
rng = np.random.default_rng(2)
cloud = lambda s, sd: gaussian_filter(np.random.default_rng(sd).standard_normal((S // 4, S // 4)).astype(np.float32), s / 4)
big = cv2.resize(cloud(60, 1) / cloud(60, 1).std(), (S, S))
mid = cv2.resize(cloud(14, 2) / cloud(14, 2).std(), (S, S))
# palm side: the angle at which the print begins, a little wavy
palm = ss(94, 104, np.abs(AN))
tip = ss(END - 11, END - 4, AL)
# seams: along both flanks, meeting over the tip
line = np.minimum(np.abs(np.abs(AN) - 86) / 180 * np.pi * r_mm, 99)
over_tip = np.abs(AL - (END - 5.5)) + 99 * (np.abs(AN) > 92) * 0
seam = np.where(np.abs(AN) < 86, np.minimum(line, over_tip), line)
seam_on = ss(ST + 1.0, ST + 6, AL)
ridge = np.exp(-(seam / .75) ** 2) * seam_on
groove = np.exp(-((seam - 1.35) / .45) ** 2) * seam_on
along_seam = np.where(line <= over_tip, AL, X)
stitch = ((np.abs(((along_seam / 2.3) % 1) - .5) < .30) & (np.abs(seam - 1.9) < .22)) * seam_on
# knit of the back: fine ribs along the finger, small stitches; three tucks at every joint
rib = .5 + .5 * np.cos(2 * np.pi * X / 1.05)
loop = .5 + .5 * np.cos(2 * np.pi * (AL / .85 + .25 * np.sign(np.sin(2 * np.pi * X / 2.1))))
knit = .65 * rib + .35 * rib * loop
calm = ss(END - 4, END - 9, AL)                                 # towards the very tip the pattern fades: ribs and print would run together into a star there
knit = .5 + (knit - .5) * calm
big, mid = big * calm, mid * calm
# silicone: rounded hexagons, 4 mm apart, smaller towards the flanks, dense on the finger tip
P = 3.7
u, v = X / P, AL / (P * .866)
row = np.floor(v)
best = np.full((S, S), 9.0, np.float32)
for dr in (0, 1):
    rr = row + dr
    cu = np.floor(u - .5 * (rr % 2)) + .5 * (rr % 2)
    for dc in (0, 1):
        ex, ey = (u - cu - dc) * P, (v - rr) * P * .866
        h = np.maximum(np.abs(ey) * 1.1547 * .866 + np.abs(ex) * .5, np.abs(ex))      # hexagon distance
        best = np.minimum(best, h)
size = 1.42 * (.62 + .38 * ss(98, 140, np.abs(AN))) + .20 * tip
free = 1 - ss(.6, 2.2, 2.6 - np.minimum(np.abs(((AL - ST) / (END - ST)) - .36), np.abs(((AL - ST) / (END - ST)) - .68)) * (END - ST)) * (1 - tip)      # the bends stay free of print
pad = ss(.10, -.10, best - size) * palm * ss(ST + 3, ST + 7, AL) * np.clip(free, 0, 1)
pad = pad * ss(END - 2.5, END - 5.0, AL)
inner = ss(.10, -.10, best - size * .52) * pad
os.makedirs(R + "/driver/tex_r5", exist_ok=True)


def sample(im, border=cv2.BORDER_REPLICATE):
    x, y = (OU[..., 0] * S0 - .5).astype(np.float32), (S0 - OU[..., 1] * S0 - .5).astype(np.float32)
    return cv2.remap(im, x, y, cv2.INTER_CUBIC, borderMode=border)


for s in "RL":
    C0 = cv2.imread(f"{R}/out/fabric/navy_final/glove{s}_color.png")[..., ::-1].astype(np.float32) / 255
    H0 = cv2.imread(f"{R}/driver/tex/glove{s}_height.png", cv2.IMREAD_UNCHANGED).astype(np.float32)
    M0 = cv2.imread(f"{R}/driver/tex/glove{s}_mask.png")[..., ::-1].astype(np.float32) / 255
    H0 = (H0 if H0.ndim == 2 else H0[..., 0]) / (65535 if H0.max() > 255 else 255)
    # three dark gussets of the old drawing at the roots of the fingers read as a scribble on the back of the hand: plain cloth instead
    L_ = cv2.GaussianBlur(C0.mean(-1), (0, 0), 5)
    yg, xg = np.mgrid[:S0, :S0]
    gus = np.zeros((S0, S0), bool)
    for (xa, ya), (xb, yb) in (((588, 2320), (560, 2520)), ((795, 2300), (790, 2480)), ((1030, 2250), (1030, 2430))):
        t_ = np.clip(((xg - xa) * (xb - xa) + (yg - ya) * (yb - ya)) / ((xb - xa) ** 2 + (yb - ya) ** 2), 0, 1)
        gus |= (np.hypot(xg - xa - t_ * (xb - xa), yg - ya - t_ * (yb - ya)) < 75) & (L_ < .185)
    gus = cv2.dilate(gus.astype(np.uint8), np.ones((15, 15), np.uint8))
    print(s, "gusset pixels", int(gus.sum()))
    C0 = cv2.inpaint((np.clip(C0, 0, 1) * 255 + .5).astype(np.uint8), gus, 9, cv2.INPAINT_TELEA).astype(np.float32) / 255
    H0 = cv2.inpaint((np.clip(H0, 0, 1) * 65535).astype(np.uint16), gus, 9, cv2.INPAINT_TELEA).astype(np.float32) / 65535
    # scraps of white and red along the webs of the gripping side: dark cloth is laid over them (label and star on the cuff stay)
    yy = np.arange(S0)[:, None]
    w_ = (~A["dorsal"]) & (yy > 1000) & ((C0.mean(-1) > .42) | ((C0[..., 0] > C0[..., 2] + .15) & (C0[..., 0] > .30)))
    w_ = gaussian_filter(cv2.dilate(w_.astype(np.float32), np.ones((13, 13))), 2.5)[..., None]
    C0 = C0 * (1 - w_) + np.median(C0[(~A["dorsal"]) & (A["face"] >= 0) & (yy > 1300)], 0) * w_
    # the old map without red and white on the fingers: base colour of the cloth is laid over them
    fing_old = (A["finger"] >= 0)
    lum, sat = C0.mean(-1), C0.max(-1) - C0.min(-1)
    navy = np.median(C0[(sat > .10) & (C0[..., 2] > C0[..., 0] + .08) & fing_old], 0)
    print(s, "navy of the cloth", navy.round(3), "height level", round(float(np.median(H0)), 3), "mask", M0.reshape(-1, 3).mean(0).round(3))
    big_c = np.ones((S, S, 3), np.float32) * navy
    big_h, big_m = np.full((S, S), float(np.median(H0)), np.float32), np.zeros((S, S, 3), np.float32)
    big_c[S - S0:, :S0], big_h[S - S0:, :S0], big_m[S - S0:, :S0] = C0, H0, M0
    c = navy * (1 + .05 * big[..., None] + .05 * mid[..., None])
    c = c * (.80 + .27 * knit[..., None])
    dark = np.array([.150, .160, .195], np.float32)              # gripping side: dark cloth under the print
    c = c * (1 - palm[..., None]) + dark * (.86 + .20 * knit[..., None] + .04 * mid[..., None]) * palm[..., None]
    c = c * (1 - .30 * groove[..., None])
    c = c * (1 - ridge[..., None] * .35) + navy * .78 * ridge[..., None] * .35
    c = c * (1 - stitch[..., None]) + np.array([.52, .56, .66]) * stitch[..., None]
    sil = np.array([.275, .285, .315], np.float32) * (1 + .05 * big[..., None])
    c = c * (1 - pad[..., None]) + sil * pad[..., None]
    c = c * (1 - .22 * inner[..., None])
    worn = ss(.4, 1.6, big + .5 * mid)[..., None] * palm[..., None] * .16
    c = c * (1 - worn) + np.array([.42, .41, .40]) * worn
    h = .5 + .055 * (knit - .5) * (1 - pad) + .36 * ridge - .14 * groove + .10 * stitch + .24 * pad - .07 * inner + .012 * mid
    # joints: three shallow tucks across the back
    for q in (.36, .68):
        for dd, w in ((-2.6, .7), (0, 1.0), (2.6, .7)):
            z = AL - (ST + q * (END - ST)) - dd - .5 * big
            h = h - .10 * w * np.exp(-(z / .55) ** 2) * (1 - palm) * ss(84, 60, np.abs(AN))
            c = c * (1 - (.14 * w * np.exp(-(z / .6) ** 2) * (1 - palm) * ss(84, 60, np.abs(AN)))[..., None])
    # over the first millimetres the old map runs into the new one, without its red and white
    old = sample(C0)
    ob = ((old.max(-1) - old.min(-1) > .30) & (old[..., 0] > old[..., 2])) | (old.mean(-1) > .55)
    ob = gaussian_filter(ob.astype(np.float32), 6)[..., None].clip(0, .5) * 2
    t = ss(ST - .5, ST + 7, AL)[..., None]
    c = old * (1 - ob) * (1 - t) + c * (1 - (1 - ob) * (1 - t))
    h = sample(H0) * (1 - t[..., 0]) + (h - .5 + float(np.median(H0))) * t[..., 0]
    m = np.zeros((S, S, 3), np.float32)
    m[..., 1] = pad
    m = sample(M0) * (1 - t) * (1 - ob) + m * t
    big_c[on], big_h[on], big_m[on] = c[on], h[on], m[on]
    cv2.imwrite(f"{R}/driver/tex_r5/glove{s}_r5_color.png", (np.clip(big_c, 0, 1)[..., ::-1] * 255 + .5).astype(np.uint8))
    cv2.imwrite(f"{R}/driver/tex_r5/glove{s}_r5_height.png", (np.clip(big_h, 0, 1) * 65535 + .5).astype(np.uint16))
    cv2.imwrite(f"{R}/driver/tex_r5/glove{s}_r5_mask.png", (np.clip(big_m, 0, 1)[..., ::-1] * 255 + .5).astype(np.uint8))
    if s == "R":
        cv2.imwrite(R + "/renders/drv/_gm.png", cv2.resize((np.clip(np.concatenate([big_c, np.repeat(big_h[..., None], 3, 2)], 1), 0, 1)[..., ::-1] * 255).astype(np.uint8), None, fx=.21, fy=.21, interpolation=cv2.INTER_AREA))
print("GLOVE MAPS written")
