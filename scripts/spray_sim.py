"""Tyre mist trailing the Porsche on the damp road, in the lead car's own frame (so it is motion-blurred with it): out/spray/s_####.vdb (file number = Blender frame).
Run inside Blender for openvdb:  blender -b --factory-startup -P spray_sim.py -- [amt=1]"""
import numpy as np, os, sys, json
try: import openvdb as vdb
except ImportError: import pyopenvdb as vdb
a = dict(q.split("=", 1) for q in (sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else []) if "=" in q); AMT = float(a.get("amt", 1))
R = os.path.expanduser("~/ring"); A = np.load(R + "/out/anim.npz"); t = A["t"]; NF = int(round(t[-1]*25)); os.makedirs(R + "/out/spray", exist_ok=True); [os.remove(R + "/out/spray/" + f) for f in os.listdir(R + "/out/spray")]
vx = .10; lo = np.array([-2.7, -12.5, -.05]); hi = np.array([2.7, 1.9, 2.35]); N = np.ceil((hi - lo)/vx).astype(int); X, Y_, Z = np.meshgrid(*[lo[j] + vx*(np.arange(N[j]) + .5) for j in range(3)], indexing="ij")
P_ = (64, 256, 32)
def tile_noise(shape, beta, seed):                               # periodic fractal noise by spectral synthesis
    r = np.random.default_rng(seed); k = np.sqrt(sum(np.square(g) for g in np.meshgrid(*[np.fft.fftfreq(n)*n/ (n*vx) for n in shape], indexing="ij"))); k[0, 0, 0] = 1; f = np.fft.fftn(r.standard_normal(shape))*np.exp(-(k*.16)**2)/np.maximum(k, .22)**beta; f[0, 0, 0] = 0; o = np.fft.ifftn(f).real; return (o/o.std()).astype(np.float32)
n1, n2 = tile_noise(P_, 1.55, 1), tile_noise(P_, 1.25, 2)
def samp(n, dx, dy, dz):                                         # trilinear in y only (fast drift), nearest elsewhere
    ix = (np.arange(N[0]) + int(round(dx/vx))) % P_[0]; iz = (np.arange(N[2]) + int(round(dz/vx))) % P_[2]; y = np.arange(N[1]) + dy/vx; y0 = np.floor(y).astype(int); w = (y - y0)[None, :, None].astype(np.float32); return n[np.ix_(ix, y0 % P_[1], iz)]*(1 - w) + n[np.ix_(ix, (y0 + 1) % P_[1], iz)]*w
def shape(yw, xw, k):                                            # one wheel's plume: grows, lifts and drifts into the wake
    d = np.maximum(yw - Y_, 0); on = 1/(1 + np.exp(-(yw - .22 - Y_)/.09)); sx = .15 + .085*d; sz = .10 + .40*(1 - np.exp(-d/3.2)); zc = .06 + .52*(1 - np.exp(-d/3.6)); xc = xw*(1 + .16*(1 - np.exp(-d/2.5)) - .035*d)
    return k*on*np.exp(-.5*((X - xc)/sx)**2 - .5*((Z - zc)/sz)**2)*np.exp(-d/8.5)*(.15*.10)/(sx*sz)*(1 + d*.55)
B = sum(shape(yw, sg*xw, k) for yw, xw, k in ((-1.225, .80, 1.0), (1.225, .78, .38)) for sg in (1, -1)); B *= np.clip((Z + .02)/.06, 0, 1); B /= B.max()
rng = np.random.default_rng(4); q = np.arange(0, 1600, 1.0); wet = sum(w*np.interp(q, np.arange(0, 1700, c), rng.standard_normal(len(np.arange(0, 1700, c)))) for c, w in ((90, .6), (34, .5), (11, .3))); wet = 1/(1 + np.exp(-2.2*(wet/wet.std() - .1)))
adv = np.concatenate([[0], np.cumsum(.62*A["lead_v"][:-1]*np.diff(t))]); fl = open(R + "/out/spray/meta.json", "w"); json.dump(dict(lo=lo.tolist(), vx=vx, frames=NF), fl); fl.close(); peak = []
for f in range(NF):
    i = min(int(f*8), len(t) - 1); v = A["lead_v"][i]; W_ = .22 + .78*np.interp(A["lead_s"][i] - 3300, q, wet); m = np.clip(.46 + .62*samp(n1, .8*np.sin(f*.05), adv[i], f*.02) + .30*samp(n2, -f*.03, adv[i]*1.18, f*.05), 0, 3.2)**1.35
    D = B*m*W_*(v/62.0)**2*AMT*(1 - .85*float(max(A["lead_grass_f"][i], A["lead_grass_r"][i])))
    # keep it out of our own car: our hull in the Porsche's frame
    dx, dy = A["ego_x"][i] - A["lead_x"][i], A["ego_y"][i] - A["lead_y"][i]; yl, ye = A["lead_yaw"][i], A["ego_yaw"][i]; c, s = np.cos(yl), np.sin(yl); ox, oy = dx*c + dy*s, -dx*s + dy*c; c2, s2 = np.cos(ye - yl), np.sin(ye - yl); lx = (X - ox)*c2 + (Y_ - oy)*s2; ly = -(X - ox)*s2 + (Y_ - oy)*c2
    ss = lambda q_: (lambda u: u*u*(3 - 2*u))(np.clip(q_, 0, 1)); top = np.interp(ly, [-3, -1.2, .4, 1.3, 2.4], [1.0, 1.2, 1.18, .92, .60]); D *= np.maximum.reduce([ss((Z - top - .02)/.25), ss((abs(lx) - 1.04)/.2), ss((ly - 2.45)/.45)])
    D *= ss((Y_ - lo[1])/1.5); D[D < .006] = 0; peak.append(D.max()); g = vdb.FloatGrid(); g.copyFromArray(D.astype(np.float32)); g.name = "density"; g.transform = vdb.createLinearTransform(vx); g.gridClass = vdb.GridClass.FOG_VOLUME; g.saveFloatAsHalf = True; vdb.write(f"{R}/out/spray/s_{f+1:04d}.vdb", grids=[g])
print("SPRAY", NF, "grid", N, "peak median", float(np.median(peak)))
