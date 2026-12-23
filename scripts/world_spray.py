"""Water mist peeling off the Porsche's tyres (revision 2): out/spray_r3/s_####.vdb, same frame and meta.json as out/spray, so assemble.py only needs the other folder name.
Each rear tyre throws what it has just driven through (geo/w_wet.npz: film and puddles under that very tyre); a puddle leaves a burst that travels back through the plume. Smaller, lower box than before: cheaper to trace and the car stays clear.
blender -b --factory-startup -P world_spray.py -- [part=0/1] [amt=1]"""
import numpy as np, os, sys, json
try: import openvdb as vdb
except ImportError: import pyopenvdb as vdb
a = dict(q.split("=", 1) for q in (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []) if "=" in q); AMT = float(a.get("amt", 1)); p0, pn = map(int, a.get("part", "0/1").split("/"))
R = os.path.expanduser("~/ring"); A = np.load(R + "/out/anim.npz"); w_ = np.load(R + "/geo/w_wet.npz"); t = A["t"]; NF = int(round(t[-1] * 25)); OD = R + "/" + a.get("dir", "out/spray_r3"); os.makedirs(OD, exist_ok=True)
vx = .08; lo = np.array([-2.08, -9.6, -.04]); hi = np.array([2.08, 1.6, 1.56]); N = np.ceil((hi - lo) / vx).astype(int); X, Y_, Z = np.meshgrid(*[(lo[j] + vx * (np.arange(N[j]) + .5)).astype(np.float32) for j in range(3)], indexing="ij"); P_ = (64, 256, 32)
def tile_noise(shape, beta, seed):
    r = np.random.default_rng(seed); k = np.sqrt(sum(np.square(g) for g in np.meshgrid(*[np.fft.fftfreq(n) * n / (n * vx) for n in shape], indexing="ij"))); k[0, 0, 0] = 1; f = np.fft.fftn(r.standard_normal(shape)) * np.exp(-(k * .13) ** 2) / np.maximum(k, .22) ** beta; f[0, 0, 0] = 0; o = np.fft.ifftn(f).real; return (o / o.std()).astype(np.float32)
n1, n2 = tile_noise(P_, 1.45, 1), tile_noise(P_, 1.05, 2)
def samp(n, dx, dy, dz): ix = (np.arange(N[0]) + int(round(dx / vx))) % P_[0]; iz = (np.arange(N[2]) + int(round(dz / vx))) % P_[2]; y = np.arange(N[1]) + dy / vx; y0 = np.floor(y).astype(int); w = (y - y0)[None, :, None].astype(np.float32); return n[np.ix_(ix, y0 % P_[1], iz)] * (1 - w) + n[np.ix_(ix, (y0 + 1) % P_[1], iz)] * w
cl = np.interp(t, [10.0, 12.5], [0., 1.]); fl_ = np.interp(w_["lead_film"], [.10, .35, .55, .95], [.0, .20, .33, .52]); wat = {s: fl_ + (1.05 - .55 * cl) * np.clip(w_["lead_puddle_" + s], 0, 1) for s in "LR"}; h_ = np.unwrap(np.arctan2(-np.gradient(A["lead_x"]), np.gradient(A["lead_y"]))); drift = np.tan(np.unwrap(A["lead_yaw"]) - h_); drift = np.convolve(np.pad(drift, 8, "edge"), np.ones(17) / 17, "valid")      # in the slide the mist trails along the path, not along the car      # what each tyre picks up
adv = np.concatenate([[0], np.cumsum(.62 * A["lead_v"][:-1] * np.diff(t))]); ss = lambda q_: (lambda u: u * u * (3 - 2 * u))(np.clip(q_, 0, 1))
if p0 == 0: json.dump(dict(lo=lo.tolist(), vx=vx, frames=NF), open(OD + "/meta.json", "w"))
pk = []
for f in range(p0, NF, pn):
    i = min(int(f * 8), len(t) - 1); v = float(A["lead_v"][i]); D = 0; slide = float(np.interp(abs(np.degrees(np.arctan(drift[i]))), [1., 4.], [0., 1.])); gr = dict(F=float(A["lead_grass_f"][i]), R=float(A["lead_grass_r"][i]))
    for yw, xw, k0 in ((-1.225, .80, 1.0), (1.225, .80, .30)):
        for s, sg in (("L", -1), ("R", 1)):
            d = np.maximum(yw - Y_, 0); on = 1 / (1 + np.exp(-(yw - .16 - Y_) / .07)); e = np.interp(t[i] - d[0, :, 0] / (.62 * max(v, 5)), t, wat[s]).astype(np.float32)[None, :, None]
            sx, sz, zc, xc = .12 + .070 * d, .085 + .24 * (1 - np.exp(-d / 1.9)), .06 + .34 * (1 - np.exp(-d / 1.7)), sg * (xw + .02 + .26 * (1 - np.exp(-d / 1.5))) - d * drift[i]; core = np.exp(-.5 * ((X - xc) / sx) ** 2 - .5 * ((Z - zc) / sz) ** 2) * (.13 * .085) / (sx * sz) * (1 + 1.1 * d) * (np.exp(-d / 1.9) + .16 * np.exp(-d / 6.)) * (1 + 1.5 * np.exp(-d / .45))
            D = D + (k0 if yw < 0 else k0 + .75 * slide) * (1 - (.9 * gr["R" if yw < 0 else "F"] if s == "R" else 0.)) * e * on * core      # wheels on the grass throw earth (FX), not water
    m = np.clip(.30 + .74 * samp(n1, .8 * np.sin(f * .05), adv[i], f * .02) + .36 * samp(n2, -f * .03, adv[i] * 1.18, f * .05), 0, 3.2) ** 1.4; D = D * m * (v / 62.) ** (2 - 1.0 * float(np.interp(t[i], [10.5, 12.5], [0, 1]))) * 26. * AMT * float(np.interp(t[i], [12.2, 14.], [1., 1.5])) * np.clip((Z + .02) / .05, 0, 1)
    dx, dy = A["ego_x"][i] - A["lead_x"][i], A["ego_y"][i] - A["lead_y"][i]; yl, ye = A["lead_yaw"][i], A["ego_yaw"][i]; c, s_ = np.cos(yl), np.sin(yl); ox, oy = dx * c + dy * s_, -dx * s_ + dy * c; c2, s2 = np.cos(ye - yl), np.sin(ye - yl); lx = (X - ox) * c2 + (Y_ - oy) * s2; ly = -(X - ox) * s2 + (Y_ - oy) * c2
    top = np.interp(ly, [-3, -1.2, .4, 1.3, 2.4], [1.0, 1.2, 1.18, .92, .60]); D = D * np.maximum.reduce([ss((Z - top - .02) / .25), ss((abs(lx) - 1.04) / .2), ss((ly - 2.45) / .45)]) * ss((Y_ - lo[1]) / 1.5) * ss((hi[2] - Z) / .3); D[D < .008] = 0; pk.append(float(D.max()))      # never inside our own car
    g = vdb.FloatGrid(); g.copyFromArray(D.astype(np.float32)); g.name = "density"; g.transform = vdb.createLinearTransform(vx); g.gridClass = vdb.GridClass.FOG_VOLUME; g.saveFloatAsHalf = True; vdb.write(f"{OD}/s_{f + 1:04d}.vdb", grids=[g])
print("SPRAY part", p0, "of", pn, "grid", N, "peak median %.2f max %.2f" % (np.median(pk), np.max(pk)))
