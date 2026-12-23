"""Rain on the road (revision 2). Rewrites the wetness channel of assets/world/baked/road_data.*.png and saves the same numbers for spray and sound -> geo/w_wet.npz, out/wetness.csv
Channel: 0-.80 = water film from none to closed, .80-1 = standing water. Full film in the forest valley, drying on the open climb (from s 4005, where our car is at 10.2 s), damp patches after s 4090.
Puddles sit in the two wheel ruts, along the low edge and in the real dips of the laser profile."""
import numpy as np, os, cv2, csv
from scipy.ndimage import gaussian_filter1d
from multiprocessing import Pool
R = os.path.expanduser("~/ring"); G = R + "/geo"; O = R + "/assets/world/baked"; g = dict(np.load(G + "/w_geo.npz")); S = g["S"]; S0, TL, NX, NY, WD = 3290., 140., 8192, 576, 9.2
def vn(x, y, sx, sy, seed, oct=4, gain=.5):
    out = 0; amp = 1; tot = 0
    for o in range(oct):
        r = np.random.default_rng(seed * 17 + o).random((512, 512)).astype(np.float32); u, v = ((x / sx + 40) * 2 ** o) % 511, ((y / sy + 60) * 2 ** o + 37.3 * o) % 511; i, j = u.astype(np.int32), v.astype(np.int32); a, b = u - i, v - j; a = a * a * (3 - 2 * a); b = b * b * (3 - 2 * b); i2, j2 = (i + 1) % 511, (j + 1) % 511
        out = out + amp * (r[j, i] * (1 - a) * (1 - b) + r[j, i2] * a * (1 - b) + r[j2, i] * (1 - a) * b + r[j2, i2] * a * b); tot += amp; amp *= gain
    return out / tot
ss = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
an = np.load(R + "/out/anim.npz"); T = an["t"]; path = {}
for c_ in ("ego", "lead"):
    ps = an[c_ + "_s"]; X, Y, TX, TY = [np.interp(ps, S, g[n]) for n in ("x", "y", "tx", "ty")]; off = (an[c_ + "_y"] - Y) * TX - (an[c_ + "_x"] - X) * TY; path[c_] = gaussian_filter1d(np.interp(S, ps, off, left=off[0], right=off[-1]), 20)
ENV = ([3290, 3420, 3560, 3700, 3850, 3985, 4000, 4060, 4110, 4157, 4690], [.88, .82, .88, .84, .92, .92, .89, .80, .71, .645, .64]); env = lambda s: np.interp(s, *ENV)      # revision 3: one take, one weather. The climb stays damp to the last frame, film .9 at 10.0 s down to .55 at 12.5 s
z = g["zf"]; dip = gaussian_filter1d(z, 14) - gaussian_filter1d(z, 3); dip = np.clip(dip / (np.percentile(np.abs(dip), 90) + 1e-6), -1, 1.5)      # real lows of the profile, 1 to 7 m long
# hand-placed standing water: (s, d, length, width), hugging the white lines and in the wheel ruts of the two cars, a few where the camera looks for them
r0 = np.random.default_rng(206); PU = [(3406., -3.05, 7.5, .95), (3503.5, -2.3, 8.5, 1.25), (3512., -3.2, 8., .85), (3650., -1.45, 9., 1.35), (3658., -3.05, 11., 1.3), (3728., -3.0, 7., .95), (3731., 3.1, 5.5, .8), (3854.5, -2.85, 7., 1.05), (3851., 3.1, 6., .85), (3910., -2.2, 6., 1.), (3961.5, -2.5, 9., 1.2), (3969., -3.3, 10., 1.0), (3962., 3.0, 6., .9), (4013., -3.25, 11., 1.0), (4003., 2.6, 8., .9), (3575., -3.2, 7., .85), (3620., 3.15, 6., .8), (3780., -3.1, 7., .9)]; s_ = 3312.
PU += [(4070., 2.9, 12., .75), (4086., .9, 9., .6), (4104., 3.2, 14., .75), (4126., 2.3, 10., .65), (4146., -3.2, 13., .8), (4163., 3.2, 12., .75), (4176., -1.9, 10., .75), (4192., -3.3, 14., .75), (4206., 3.2, 12., .75), (4219., -2.4, 10., .8), (4236., 3.3, 13., .75), (4250., -3.3, 12., .75), (4268., 3.1, 12., .75), (4284., -3.2, 13., .8), (4303., 2.9, 12., .75), (4326., 3.2, 12., .8), (4341., -2.9, 11., .75), (4356., 3.1, 13., .8), (4372., -2.2, 11., .75), (4388., 3.2, 14., .75), (4404., -3.1, 12., .75), (4425., 2.8, 13., .8), (4440., -2.4, 12., .75)]      # long ones along the lines and in the ruts of the climb
while s_ < 4030.:
    k_ = r0.choice(["R", "L", "rut", "rut"], p=[.34, .20, .23, .23]); c_ = .5 * (np.interp(s_, S, path["lead"]) + np.interp(s_, S, path["ego"])); d_ = dict(R=-r0.uniform(2.95, 3.4), L=r0.uniform(2.95, 3.4), rut=c_ + r0.choice([-.8, .8]) + r0.normal() * .12)[k_]
    if all(abs(s_ - p[0]) > 7 or abs(d_ - p[1]) > 1.5 for p in PU): PU.append((s_, float(d_), r0.uniform(3.2, 8.), r0.uniform(.42, .95) * (.75 if k_ == "rut" else 1.)))
    s_ += r0.uniform(8., 22.)
def standing(X, Y):      # soft, irregular outlines; 1 = open water
    o = np.zeros(np.broadcast(X, Y).shape, np.float32); e = 1.05 * (vn(X, Y, 3.4, .46, 141, 4, .58) - .5) + .30 * (vn(X, Y, .9, .14, 142, 3) - .5)
    for a, b, L_, w_ in PU:
        if a + L_ < X.min() or a - L_ > X.max(): continue
        o = np.maximum(o, 1 - np.sqrt(((X - a) / (.5 * L_)) ** 2 + ((Y - b) / (.5 * w_)) ** 2) + 1.5 * e)
    return ss(o, .02, .26)
DP = [(4098., 2.2, 16., 1.8, .62), (4121., -.6, 13., 1.5, .50), (4150., 2.5, 17., 1.6, .58), (4166., -2.5, 15., 1.5, .55), (4187., .5, 13., 1.7, .50), (4206., -2.3, 15., 1.7, .58), (4226., 1.6, 14., 1.6, .52), (4248., -1.0, 13., 1.6, .50), (4263., 2.6, 17., 1.5, .58), (4287., -2.4, 14., 1.6, .52), (4304., .9, 13., 1.9, .52), (4327., 2.4, 17., 1.8, .58), (4346., -.2, 13., 1.7, .48), (4366., 2.2, 16., 1.7, .55), (4392., -1.4, 15., 1.9, .52), (4418., 1.8, 16., 1.8, .52)]
def damp(X, Y):      # what is left on the open climb: dark, dull stains with soft borders, no mirror
    o = np.zeros(np.broadcast(X, Y).shape, np.float32); e = 1.1 * (vn(X, Y, 4.2, .62, 151, 5, .6) - .5) + .35 * (vn(X, Y, 1.1, .2, 152, 3) - .5)
    for a, b, L_, w_, k in DP:
        if a + L_ < X.min() or a - L_ > X.max(): continue
        o = np.maximum(o, k * ss(1 - np.sqrt(((X - a) / (.5 * L_)) ** 2 + ((Y - b) / (.5 * w_)) ** 2) + 1.4 * e, 0., .55))
    return o
def level(X, Y):      # -> film 0..1, puddle 0..1
    sx = X[0] if X.ndim == 2 else X; I = lambda v: np.interp(sx, S, v).astype(np.float32)[None] if X.ndim == 2 else np.interp(sx, S, v).astype(np.float32); hl, hr, bk = I(g["hl"]), I(g["hr"]), I(g["bank"]); E = env(sx).astype(np.float32); E = E[None] if X.ndim == 2 else E; q = [I(path[c]) for c in ("lead", "ego")]
    rut = np.clip(sum(w * (np.exp(-.5 * ((Y - p - o) / .21) ** 2)) for p, w in zip(q, (.9, .5)) for o in (-.78, .78)), 0, 1); eL, eR = hl + .23 - Y, Y + hr + .23; low = np.clip(.5 + bk / .05, 0, 1); edge = np.maximum(np.exp(-np.clip(eR, 0, 9) / .55) * low, np.exp(-np.clip(eL, 0, 9) / .55) * (1 - low))
    n1, n2, n3 = vn(X, Y, 38, 1.5, 121, 5, .55), vn(X, Y, 5.5, .55, 122, 5, .55), vn(X, Y, 1.3, .30, 123, 4)
    w = E * (1 + .16 * edge + .08 * rut) + (.62 * (n1 - .5) + .40 * (n2 - .5)) * (1.15 - .55 * E) + .16 * (n3 - .5) - .10 * (1 - np.clip(np.abs(Y) / 2.2, 0, 1)) * ss(vn(X, Y, 21, .9, 124, 3), .48, .66) - .56 * ss(X, 3936, 3950) * (1 - ss(X, 3988, 4004)) * np.exp(-.5 * ((Y - q[0] - .10 * np.sin(X / 5.1)) / .33) ** 2); w = w + ss(X, 4040, 4130) * (.06 * rut + .15 * edge - .035); film = ss(w, .26, 1.02)
    p = vn(X, Y, 7.5, .62, 131, 5, .56) + .115 * rut + .20 * edge + .055 * I(dip) + .10 * (vn(X, Y * 0, 34, 1, 132, 3) - .5) - .30 * (.9 - np.clip(E, 0, .9)); pud = np.maximum(ss(p, .765, .815) * ss(film, .55, .85), standing(X, Y)); return np.maximum(film, ss(pud, 0, .5)), pud
def tile(t):
    sx = S0 + TL * t + (np.arange(NX) + .5) * TL / NX; dy = -WD / 2 + (np.arange(NY) + .5) * WD / NY; X, Y = np.meshgrid(sx.astype(np.float32), dy.astype(np.float32)); film, pud = level(X, Y); w = np.where(pud > .02, .80 + .20 * pud, .80 * film); f = f"{O}/road_data.{1001 + t}.png"; B = cv2.imread(f, -1); B[..., 1] = (np.clip(w[::-1], 0, 1) * 255 + .5).astype(np.uint8); cv2.imwrite(f, B); return t, float(film.mean()), float((pud > .5).mean())
if __name__ == "__main__":
    with Pool(10) as P: [print("tile", 1001 + t, "film %.2f puddle %.1f%%" % (a, 100 * b)) for t, a, b in P.map(tile, range(10))]
    es, ls = an["ego_s"], an["lead_s"]; rows = {}
    def under(c, sf, al):      # film and puddle under the tyres of a car, all four wheels
        yw = an[c + "_yaw"]; o = []
        for la in (-.78, .78):
            x, y = an[c + "_x"] - np.sin(yw) * al + np.cos(yw) * la, an[c + "_y"] + np.cos(yw) * al + np.sin(yw) * la; s_ = sf + al; px, py, tx, ty = [np.interp(s_, S, g[n]) for n in ("x", "y", "tx", "ty")]; o.append(level(s_.astype(np.float32), ((y - py) * tx - (x - px) * ty).astype(np.float32)))
        return o
    L, E_ = under("lead", ls, -1.226), under("ego", es, -1.3); sm = lambda v, n=3: gaussian_filter1d(np.asarray(v, float), n); rows = dict(t=T, ego_film=sm(np.mean([q[0] for q in E_], 0)), ego_puddle=sm(np.max([q[1] for q in E_], 0)), lead_film=sm(np.mean([q[0] for q in L], 0)), lead_puddle_L=sm(L[0][1]), lead_puddle_R=sm(L[1][1]), env_ego=env(es), env_lead=env(ls), ego_s=es, lead_s=ls); np.savez(G + "/w_wet.npz", env_s=np.array(ENV[0], float), env_v=np.array(ENV[1]), **rows)
    with open(R + "/out/wetness.csv", "w") as f: w = csv.writer(f); w.writerow(["film_time_s", "frame", "ego_water_film_0to1", "ego_puddle_0to1", "porsche_water_film_0to1", "porsche_puddle_0to1"]); [w.writerow([f"{q / 25:.2f}", q + 1] + [f"{np.interp(q / 25, T, rows[k]):.2f}" for k in ("ego_film", "ego_puddle", "lead_film")] + [f"{max(np.interp(q / 25, T, rows['lead_puddle_L']), np.interp(q / 25, T, rows['lead_puddle_R'])):.2f}"]) for q in range(425)]
    print("time  s ego  s porsche | film ego porsche | share of time in puddles ego porsche")
    for a in np.arange(0, 17, 1.): m = (T >= a) & (T < a + 1); print("%4.0f-%-3.0f %5.0f %5.0f | %.2f %.2f | %3.0f%% %3.0f%%" % (a, a + 1, es[m][0], ls[m][0], rows["ego_film"][m].mean(), rows["lead_film"][m].mean(), 100 * (rows["ego_puddle"][m] > .3).mean(), 100 * (np.maximum(rows["lead_puddle_L"], rows["lead_puddle_R"])[m] > .3).mean()))
    for a in (10.2, 11.0, 11.2, 11.8): print("at %.1f s: ego s %.0f porsche s %.0f env %.2f %.2f" % (a, np.interp(a, T, es), np.interp(a, T, ls), env(np.interp(a, T, es)), env(np.interp(a, T, ls))))
