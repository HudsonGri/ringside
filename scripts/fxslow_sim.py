"""Flight of everything the right rear wheel of the Porsche throws up, film frames 279 to 292 in eighths (one step = 1/200 s = one frame of the reel).
Everything starts in the contact patch or on the tread, falls, is braked by the real wind of fxslow_dust.py and bounces off ground and tail. Slabs fly as one body until they break into the pieces they were cut into.
python fxslow_sim.py [cam=1.36,-3.22,.27] -> tmp/fxs_flight.npz, tmp/fxs_bursts.npy (dust where slabs break)"""
import json
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation as Ro

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fxslow_cam as SC

R = os.path.expanduser("~/ring")
K = dict(q.split("=", 1) for q in sys.argv[1:] if "=" in q)
CAM = np.array([float(q) for q in K.get("cam", "1.36,-3.22,.27").split(",")])      # in the frame of the car (x right, y forward, z up from the road)
rng = np.random.default_rng(int(K.get("seed", 4)))
z, W, M = np.load(R + "/tmp/fxs_pose.npz"), np.load(R + "/tmp/fxs_wind.npz"), np.load(R + "/tmp/fxs_models.npz")
U = np.load(R + "/tmp/fxs_under.npz")
I0, FIRST, LAST, SUB = 80, -70, 106, 4
DT = 1 / 200 / SUB
root = z["root"].astype(float)
O = root[I0, :3, 3].copy()
vcar = np.gradient(root[:, :3, 3], 1 / 200, axis=0)
WHEEL, RAD = np.array([.766, -1.225, .364]), .345
ZG = .075


def pose(s):
    """rotation, position (relative to O) and speed of the car at step s"""
    i = np.clip(s + I0, 0, len(root) - 1.001)
    a = int(i)
    f = i - a
    q = root[a, :3, :3] * (1 - f) + root[a + 1, :3, :3] * f
    q = q / np.linalg.norm(q, axis=0)
    return q, root[a, :3, 3] * (1 - f) + root[a + 1, :3, 3] * f - O, vcar[a] * (1 - f) + vcar[a + 1] * f


names = [str(n) for n in M["names"]]
kind = lambda s: [i for i, n in enumerate(names) if n.startswith(s)]
size = np.array([np.abs(M[n + "|V"]).max() for n in names])
C = {k: [] for k in ("model", "scale", "birth", "p0", "v0", "w0", "rad", "rho", "cd", "parent", "slab", "off", "brk", "cls")}
CL = dict(slab=0, clod=1, crumb=2, grass=3, bead=4, thread=5, master=6)


def add(cls, n, **a):
    base = dict(model=0, scale=1.0, birth=0.0, p0=(0, 0, 0), v0=(0, 0, 0), w0=(0, 0, 0), rad=.01, rho=1500., cd=1.0, parent=-1, slab=-1, off=(0, 0, 0), brk=1e9)
    base.update(a)
    i0 = sum(len(q) for q in C["cls"])
    for k in C:
        v = np.full(n, CL[cls]) if k == "cls" else np.asarray(base[k])
        v = np.broadcast_to(v, (n,) + (v.shape[-1:] if k in ("p0", "v0", "w0", "off") else ())) if k != "cls" else v
        C[k].append(np.array(v))
    return i0


def logn(med, sg, n, lo, hi):
    return np.clip(med * np.exp(sg * rng.standard_normal(n)), lo, hi)


def patch(n, wide=.135):
    """where the tread leaves the ground"""
    return np.c_[WHEEL[0] + wide * rng.uniform(-1, 1, n), WHEEL[1] - rng.uniform(.10, .30, n), ZG - .02 + rng.uniform(0, .05, n)]


def aim(p, birth, tof, r):
    """speed (frame of the car) that leads past the lens at distance r"""
    n = len(p)
    a = rng.uniform(0, 2 * np.pi, n)
    t = CAM + np.c_[r * np.cos(a), np.zeros(n), np.abs(r * np.sin(a)) * np.where(rng.random(n) < .72, 1, -.45)]
    t[:, 2] = np.maximum(t[:, 2], ZG + .07)
    v = (t - p) / tof[:, None]
    v[:, 2] += .5 * 9.81 * tof
    return v


gust = lambda n, lo=FIRST, hi=LAST: lo + (hi - lo) * rng.random(n)
# ------- turf slabs
ns = 19
so = M["slab_off"]
tb = np.sort(np.linspace(-46, 92, ns) + rng.uniform(-3, 3, ns))
hero = np.arange(ns) % 3 != 1
ps = patch(ns, .06)
ps[:, 2] += .05
tof = rng.uniform(.135, .25, ns)
vs = np.where(hero[:, None], aim(ps, tb, tof, rng.uniform(.24, .55, ns)), np.c_[rng.normal(1.0, 1.6, ns), -logn(11, .35, ns, 6, 24), rng.uniform(1.6, 4.6, ns)])
ws = np.c_[rng.normal(9, 5, ns), rng.normal(0, 5, ns), rng.normal(0, 5, ns)]
brk = tb + rng.uniform(9, 24, ns)
mst = add("master", ns, birth=tb, p0=ps, v0=vs, w0=ws, rad=.05, rho=1500., scale=1.0)
frag = []
for i in range(ns):
    s = int(rng.integers(0, 3))
    a = so[so[:, 3] == s]
    k = len(a)
    b = brk[i] + rng.exponential(5.0, k) * (rng.random(k) < .75)
    idx = [names.index(f"slab{s}_{int(q)}") for q in a[:, 4]]
    j = add("slab", k, model=idx, birth=tb[i], p0=ps[i], v0=vs[i], w0=ws[i], rad=.04, rho=1450., slab=mst + i, off=a[:, :3], brk=b, scale=1.0)
    frag += [(j + q, b[q]) for q in range(k)]
# ------- clods
def solids(n, group, med, sg, lo, hi, hero_share, um, umax, upm):
    m = rng.choice(kind(group), n)
    L = logn(med, sg, n, lo, hi)
    b = gust(n)
    p = patch(n)
    front = rng.random(n) < .12
    v = np.c_[rng.normal(.5, 1.7, n), -logn(um, .50, n, 4.5, umax), logn(upm, .60, n, .4, 9)]
    h = rng.random(n) < hero_share
    v[h] = aim(p[h], b[h], rng.uniform(.09, .26, h.sum()), rng.uniform(.13, .50, h.sum()))
    p[front] = np.c_[rng.uniform(.98, 1.25, front.sum()), rng.uniform(-1.0, .2, front.sum()), rng.uniform(.1, .5, front.sum())]      # from the front wheel, along the flank
    v[front] = np.c_[rng.normal(.2, .8, front.sum()), -logn(17, .3, front.sum(), 9, 34), rng.normal(1.0, 1.4, front.sum())]
    return add("clod", n, model=m, scale=L / (2 * size[m]), birth=b, p0=p, v0=v, w0=rng.normal(0, 13, (n, 3)) + [6, 0, 0], rad=L / 2 * .8, rho=1600.), b


big, bb = solids(95, "clodL", .078, .22, .050, .115, .30, 11, 26, 2.4)
mid, bm = solids(330, "clodM", .036, .30, .018, .062, .20, 13, 34, 2.7)
sml, bs = solids(1900, "clodS", .013, .40, .006, .028, .12, 15, 42, 3.0)
tuf = kind("tuft")
n = 210
b_ = gust(n)
p_ = patch(n)
v_ = np.c_[rng.normal(.5, 1.6, n), -logn(12, .45, n, 5, 30), logn(2.8, .5, n, .6, 8)]
h_ = rng.random(n) < .25
v_[h_] = aim(p_[h_], b_[h_], rng.uniform(.12, .26, h_.sum()), rng.uniform(.12, .45, h_.sum()))
add("clod", n, model=rng.choice(tuf, n), scale=rng.uniform(.8, 1.5, n), birth=b_, p0=p_, v0=v_, w0=rng.normal(0, 15, (n, 3)), rad=.016, rho=900., cd=1.6)
# ------- crumbs: from the ground, from the walls of breaking slabs, and as a trail of every larger piece
def crumbs(n, **a):
    L = logn(.0031, .62, n, .0009, .011)
    m = rng.choice(kind("crumb"), n)
    d = dict(model=m, scale=L / (2 * size[m]), rad=L / 2, rho=1500., cd=1.1, w0=rng.normal(0, 34, (n, 3)))
    d.update(a)
    return add("crumb", n, **d)


n = 34000
b_ = gust(n)
b_ += 1.6 * np.sin(b_ * .9) + 1.1 * np.sin(b_ * .37 + 1)          # the tyre digs in gusts
crumbs(n, birth=b_, p0=patch(n), v0=np.c_[rng.normal(.4, 2.1, n), -logn(15, .62, n, 3, 50), logn(2.9, .75, n, .1, 12)])
bur = []
for j, b in frag:
    n = int(rng.uniform(70, 170))
    crumbs(n, birth=b + rng.exponential(1.2, n), parent=j, p0=rng.normal(0, .030, (n, 3)), v0=rng.normal(0, 1.05, (n, 3)))
    m_ = rng.choice(kind("clodS"), 5)
    add("clod", 5, model=m_, scale=logn(.011, .4, 5, .005, .022) / (2 * size[m_]), birth=b + rng.uniform(0, 2, 5), parent=j, p0=rng.normal(0, .026, (5, 3)), v0=rng.normal(0, 1.1, (5, 3)), w0=rng.normal(0, 22, (5, 3)), rad=.006)
    bur.append((j, b))
for i0, n0, each in ((big, 95, 55), (mid, 330, 16)):
    n = n0 * each
    par = np.repeat(np.arange(i0, i0 + n0), each)
    crumbs(n, birth=np.repeat(np.concatenate([bb, bm])[(0 if i0 == big else 95):][:n0], each) + rng.uniform(1, 46, n), parent=par, p0=rng.normal(0, .018 if i0 == big else .010, (n, 3)), v0=rng.normal(0, .55, (n, 3)))
# ------- torn blades and straws, carried by the wind
n = 5200
m_ = rng.choice(kind("blade"), n)
p_ = patch(n, .17)
add("grass", n, model=m_, scale=rng.uniform(.55, 1.25, n), birth=gust(n), p0=p_, v0=np.c_[rng.normal(.4, 2.4, n), -logn(13, .5, n, 3, 40), logn(3.4, .6, n, .4, 12)], w0=rng.normal(0, 38, (n, 3)), rad=.0011, rho=520., cd=1.1)
# ------- water: strands that leave the grooves of the tread, first as threads, then as strings of beads
nst, per = 1900, 24
ts = gust(nst, FIRST, LAST - 1)
ts += 1.3 * np.sin(ts * 1.1)
th = np.radians(np.clip(rng.gamma(3.0, 14, nst) + 12, 12, 112))
gx = rng.choice([-.105, -.040, .040, .105], nst) + rng.normal(0, .007, nst)
sp = logn(19, .42, nst, 7, 50)
dirn = np.c_[rng.normal(.02, .07, nst), -np.cos(th), np.sin(th)] + rng.normal(0, .035, (nst, 3))
p0 = WHEEL + np.c_[gx, -np.sin(th) * RAD, -np.cos(th) * RAD]
look = rng.random(nst) < .20                                     # squeezed out sideways between tyre and ground, past the lens
p0[look] = np.c_[WHEEL[0] + rng.uniform(.10, .175, look.sum()), WHEEL[1] - rng.uniform(.05, .32, look.sum()), ZG + rng.uniform(.0, .07, look.sum())]
to = CAM + np.c_[rng.normal(-.05, .42, look.sum()), np.zeros(look.sum()), rng.normal(.16, .30, look.sum())] - p0[look]
dirn[look] = to / np.linalg.norm(to, axis=1, keepdims=True) + [0, 0, .035]
u = np.tile(np.linspace(-.5, .5, per), (nst, 1)) + rng.normal(0, .012, (nst, per))
spread = rng.uniform(.03, .16, nst)
hold = np.clip(rng.gamma(2.2, 2.2, nst), .8, 11)                # steps until the thread has fallen into beads
r_ = logn(.00125, .52, nst * per, .0004, .0046)
bb_ = np.repeat(ts, per) + np.repeat(hold, per) * 1.0
v_b = np.repeat(dirn * sp[:, None], per, 0) * (1 + (u * spread[:, None]).ravel())[:, None]
m_ = rng.choice(kind("bead"), nst * per)
pre = np.repeat(hold, per) / 200                                # where the bead is when the thread breaks
add("bead", nst * per, model=m_, scale=r_, birth=bb_, p0=np.repeat(p0, per, 0) + v_b * pre[:, None] - [0, 0, 1] * (.5 * 9.81 * pre ** 2)[:, None], v0=v_b * np.exp(-.9 * pre)[:, None] + rng.normal(0, .10, (nst * per, 3)), rad=r_, rho=1000., cd=.55)
m_ = rng.choice(kind("thread"), nst)
thr = add("thread", nst, model=m_, scale=rng.uniform(1.1, 2.4, nst), birth=ts, p0=p0, v0=dirn * sp[:, None], rad=.0016, rho=1000., cd=.8, brk=ts + hold)
# ------- directed pieces for the first and the last pictures, with a random sequence of their own: everything above stays as it was
NO = sum(len(q) for q in C["cls"])
rq = np.random.default_rng(202)
HERO = []


def pass_at(cls, model, n, off, u, tof, scale=1.0, rad=.02, spin=8.0, hero=True, **a):
    """a piece that is at the lens + off (car frame) in picture n and comes along with the speed u (m/s, towards the lens)"""
    t = SC.pos(n) + np.asarray(off, float)
    p = np.array([rq.uniform(.72, .98), -1.60, ZG + .05])       # it leaves the ground behind the tyre, like everything else
    tof = (p[1] - t[1]) / u
    b = n + 7 - tof * 200
    Ra, Pa, Va = pose(b)                                        # solved on the road: the car turns and slows down while the piece is in the air
    Rb, Pb, _ = pose(n + 7)
    v = Ra.T @ (((Rb @ t + Pb) - (Ra @ p + Pa)) / tof + [0, 0, .5 * 9.81 * tof] - Va)
    i = add(cls, 1, model=model, scale=scale, birth=b, p0=p, v0=v, w0=rq.normal(0, spin, 3) + [spin * .5, 0, 0], rad=rad, cd=.0, **a)
    if hero:
        HERO.append(i)
    return i


def slab_at(s, n, off, u, tof, breaks):
    k = so[so[:, 3] == s]
    m = pass_at("master", 0, n, off, u, tof, spin=3.5, hero=False)
    q = {x: C[x][-1][0] for x in ("birth", "p0", "v0", "w0")}
    j = add("slab", len(k), model=[names.index(f"slab{s}_{int(x)}") for x in k[:, 4]], birth=q["birth"], p0=q["p0"], v0=q["v0"], w0=q["w0"], rad=.04, rho=1450., slab=m, off=k[:, :3], brk=breaks + rq.uniform(0, 9, len(k)), scale=1.0)
    for y in range(len(k)):
        n_ = 90
        L_ = np.clip(.0034 * np.exp(.6 * rq.standard_normal(n_)), .001, .011)
        m_ = rq.choice(kind("crumb"), n_)
        add("crumb", n_, model=m_, scale=L_ / (2 * size[m_]), rad=L_ / 2, cd=1.1, birth=breaks + rq.uniform(0, 12, n_), parent=j + y, p0=rq.normal(0, .03, (n_, 3)), v0=rq.normal(0, .9, (n_, 3)), w0=rq.normal(0, 34, (n_, 3)))
    return m


M2 = [slab_at(1, 8.5, (-.27, 0, .13), 9.5, .16, 9), slab_at(2, 5.0, (.24, 0, -.02), 12.5, .13, 2)]      # the shot opens with turf right in front of the lens
for n_, off_, u_, L_ in ((2.5, (-.10, 0, -.10), 11, .052), (4, (.12, 0, .13), 13, .040), (6, (-.17, 0, .02), 12, .060), (7.5, (.07, 0, -.09), 15, .034), (10, (.20, 0, .10), 11, .058), (3.2, (.02, 0, .15), 14, .026), (9, (-.06, 0, -.12), 13, .030)):
    g_ = kind("clodL") if L_ > .05 else kind("clodM")
    m_ = rq.choice(g_)
    pass_at("clod", m_, n_, off_, u_, .13, scale=L_ / (2 * size[m_]), rad=L_ * .4)
big_ = names.index("clodL3")                                    # and ends with one wet clod that takes the whole lens
BLOW_ = len(C["birth"])
BLOW = pass_at("clod", big_, 96.6, (.004, 0, .002), 13.5, .19, scale=.150 / (2 * size[big_]), rad=.055, spin=3.0)
for k_ in range(9):
    m_ = rq.choice(kind("clodM"))
    L_ = rq.uniform(.018, .042)
    a_ = rq.uniform(0, 6.28)
    pass_at("clod", m_, rq.uniform(87, 96), (.13 * np.cos(a_), 0, .10 * np.sin(a_) + .03), rq.uniform(11, 17), .16, scale=L_ / (2 * size[m_]), rad=L_ * .4)
n_ = 420
m_ = rq.choice(kind("crumb"), n_)
L_ = np.clip(.0036 * np.exp(.6 * rq.standard_normal(n_)), .001, .012)
add("crumb", n_, model=m_, scale=L_ / (2 * size[m_]), rad=L_ / 2, cd=.35, birth=[C["birth"][-1][0]] * n_ if False else np.full(n_, C["birth"][BLOW_][0] + 2), parent=BLOW, p0=rq.normal(0, .045, (n_, 3)), v0=rq.normal(0, .55, (n_, 3)), w0=rq.normal(0, 34, (n_, 3)))
A = {k: np.concatenate(v) for k, v in C.items()}
N = len(A["cls"])
HERO = np.array(HERO)


def noise(i, sg):
    """random numbers for the pieces i: the old ones get the numbers they always had"""
    o = np.empty((len(i), 3))
    k = i < NO
    o[k], o[~k] = rng.normal(0, sg, (int(k.sum()), 3)), rq.normal(0, sg, (int((~k).sum()), 3))
    return o
x, v, w = np.zeros((N, 3)), np.zeros((N, 3)), A["w0"].astype(float).copy()
cls, birth, par, rad, slab, brk_ = A["cls"], A["birth"], A["parent"], A["rad"], A["slab"], A["brk"]
Q = np.r_[Ro.random(NO, random_state=5).as_quat(), Ro.random(N - NO, random_state=6).as_quat()]
flat = np.where((cls == 0) | (cls == 6))[0]                     # slabs lie on the ground before they are torn out
Rs = {i: Ro.from_euler("zyx", [rng.uniform(0, 6.28), rng.normal(0, .15), rng.normal(.25, .15)]) for i in range(mst, mst + ns)}
for m_ in M2:
    Rs[m_] = Ro.from_euler("zyx", [rq.uniform(0, 6.28), rq.normal(0, .15), .25])
for i in flat:
    Q[i] = (Ro.from_matrix(pose(birth[i])[0]) * Rs[i if cls[i] == 6 else slab[i]]).as_quat()
kd = .375 * A["cd"] * 1.2 / A["rho"] / np.maximum(rad, 1e-5)
born, dead, hit = np.zeros(N, bool), np.zeros(N, bool), np.zeros(N, np.int8)
lo, h, V, f0 = W["lo"], float(W["h"]), W["v"].astype(np.float32), int(W["first"])
dims = np.array(V.shape[1:4])


def wind(p, s):
    g = (p - lo) / h
    i = np.floor(g).astype(int)
    ok = ((i >= 0) & (i < dims - 1)).all(1)
    o = np.tile(np.array([0, -44.0, 0]), (len(p), 1))
    j, f = i[ok], g[ok] - i[ok]
    T = V[int(np.clip(round(s) - f0, 0, len(V) - 1))]
    r = 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                k = (f[:, 0] if a else 1 - f[:, 0]) * (f[:, 1] if b else 1 - f[:, 1]) * (f[:, 2] if c else 1 - f[:, 2])
                r = r + k[:, None] * T[j[:, 0] + a, j[:, 1] + b, j[:, 2] + c]
    o[ok] = r
    return o


xs, ys, H = U["xs"], U["ys"], U["H"]
STEPS = np.arange(-1, LAST)
PO, QO, AL = np.zeros((len(STEPS), N, 3), np.float32), np.zeros((len(STEPS), N, 4), np.float32), np.zeros((len(STEPS), N), bool)
near = np.full(N, 9.0)
directed = np.zeros(N, bool)
directed[HERO] = True
directed[[m_ for m_ in M2]] = True
DIST = np.full((LAST + 1, N), 9.0, np.float32)
burst = []
QT = Ro.from_quat(Q)
last_q = np.full(N, float(FIRST))
for n in range((LAST - FIRST) * SUB):
    s = FIRST + n / SUB
    Rw, Pw, Vw = pose(s)
    new = np.where(~born & (birth <= s))[0]
    if len(new):
        c = par[new] < 0
        a, b = new[c], new[~c]
        x[a] = A["p0"][a] @ Rw.T + Pw
        v[a] = A["v0"][a] @ Rw.T + Vw
        x[b] = x[par[b]] + A["p0"][b]
        v[b] = v[par[b]] + A["v0"][b]
        dead[b] |= dead[par[b]] | ~born[par[b]]
        born[new] = True
    k = np.where(born & ~dead)[0]
    pl = (x[k] - Pw) @ Rw
    wl = wind(pl, s) @ Rw.T + Vw
    e = v[k] - wl
    v[k] = wl + e / (1 + kd[k] * np.linalg.norm(e, axis=1) * DT)[:, None]
    v[k, 2] -= 9.81 * DT
    x[k] += v[k] * DT
    pl = (x[k] - Pw) @ Rw
    vl = (v[k] - Vw) @ Rw
    # ground
    g = (pl[:, 2] < ZG + .7 * rad[k]) & (vl[:, 2] < 0) & (cls[k] != 5)
    if g.any():
        i = k[g]
        pl[g, 2] = ZG + .7 * rad[i]
        vl[g, 2] *= -.28
        vl[g, 1] += (-63 - vl[g, 1]) * .35
        w[i] += noise(i, 14)
        x[i], v[i] = pl[g] @ Rw.T + Pw, vl[g] @ Rw.T + Vw
        hit[i] += 1
        dead[i[(cls[i] == 4)]] = True
    # tail of the car from below and behind
    ix, iy = np.rint((pl[:, 0] - xs[0]) / .05).astype(int), np.rint((pl[:, 1] - ys[0]) / .05).astype(int)
    o = (ix >= 0) & (ix < len(xs)) & (iy >= 0) & (iy < len(ys))
    hh = np.full(len(k), 9.0)
    hh[o] = H[ix[o], iy[o]]
    r2 = np.hypot(pl[:, 1] - WHEEL[1], pl[:, 2] - WHEEL[2])
    g = (pl[:, 2] > hh - .5 * rad[k]) & (vl[:, 2] > -.5) & (r2 > RAD + .02) & (cls[k] < 4) & ~directed[k]
    if g.any():
        i = k[g]
        pl[g, 2] = hh[g] - .5 * rad[i]
        vl[g, 2] = -.22 * np.abs(vl[g, 2])
        vl[g, 1] *= .82
        w[i] = noise(i, 12)
        x[i], v[i] = pl[g] @ Rw.T + Pw, vl[g] @ Rw.T + Vw
    dead[k[(cls[k] >= 4) & (cls[k] < 6) & (pl[:, 2] > hh)]] = True
    dead[k[(pl[:, 1] < -4.7) | (np.abs(pl[:, 0] - .8) > 2.6)]] = True
    if n % SUB == 0:                                            # one step of the reel: turn, keep slabs together, note where everything is
        live = np.where(born & ~dead & (cls < 4) | (cls == 6) & born)[0]
        dq = (s - np.maximum(last_q[live], birth[live])) / 200
        Q[live] = (Ro.from_rotvec(w[live] * dq[:, None]) * Ro.from_quat(Q[live])).as_quat()
        last_q[live] = s
        for i in np.where((cls == 0) & born)[0]:
            m = slab[i]
            if s < brk_[i]:
                rs = Ro.from_quat(Q[m])
                r = rs.apply(A["off"][i])
                x[i], v[i], Q[i], w[i] = x[m] + r, v[m] + np.cross(w[m], r), Q[m], w[m]
            elif brk_[i] < 1e8:
                r = x[i] - x[m]
                g_ = rng if i < NO else rq
                v[i] += r / (np.linalg.norm(r) + 1e-6) * g_.uniform(.35, 1.9) + g_.normal(0, .35, 3)
                w[i] = w[m] + g_.normal(0, 5.5, 3)
                c = (x[i] - Pw) @ Rw
                if s >= -8:
                    burst.append((s, *c, g_.uniform(.06, .10), g_.uniform(.45, .8)))
                brk_[i] = 2e9
        t = int(round(s)) + 1
        pl = (x - Pw) @ Rw
        d = np.linalg.norm(pl - SC.pos(s - 7), axis=1)
        if s >= 0:
            DIST[int(round(s))] = d
        ex = np.where(cls == 0, .075, np.where(cls == 1, rad * 1.25, rad))
        near = np.where(born & ~dead & (s >= 0), np.minimum(near, d - ex), near)
        if 0 <= t < len(STEPS):
            PO[t], QO[t] = x, Q
            AL[t] = born & ~dead & (cls != 6) & ~((cls == 5) & (s > birth + (A["brk"] - birth)))
            u = ~born & (birth < s + 1.01) & (par < 0)          # one step before birth: already in place, for the shutter
            PO[t][u] = A["p0"][u] @ Rw.T + Pw
touch = ((near < .055) & (cls < 2)) | ((near < .030) & (cls >= 2)) | ((near < .20) & (cls == 3))      # nothing may touch the lens but what is meant to, and no single stalk may bar the picture
touch[HERO] = False
touch[(par >= 0) & np.isin(par, HERO)] = False
keep = AL.any(0) & ~touch
thq = cls == 5
d = A["v0"][thq] / np.linalg.norm(A["v0"][thq], axis=1, keepdims=True)
Rm = pose(40)[0]
QO[:, thq] = np.array([Ro.align_vectors([Rm @ q, Rm @ np.array([1.0, 0, 0])], [[0, 1, 0], [1, 0, 0]], weights=[1e3, 1])[0].as_quat() for q in d])
i = np.where(keep)[0]
np.savez(R + "/tmp/fxs_flight.npz", steps=STEPS, P=PO[:, i], Q=QO[:, i], alive=AL[:, i], cls=cls[i], model=A["model"][i], scale=A["scale"][i], w=w[i], birth=birth[i], q0=Q[i], names=np.array(names), O=O, cam=CAM)
np.save(R + "/tmp/fxs_bursts.npy", np.array(burst) if burst else np.zeros((0, 6)))
print("FLIGHT", {k: int((cls[i] == c).sum()) for k, c in CL.items()}, "in the picture at step 50:", int(AL[51, i].sum()), "bursts", len(burst))
q = near[i]
print("past the lens closer than 30 cm: slab pieces %d, clods and tufts %d, crumbs %d, blades %d, water %d | nearest slab %.2f clod %.2f m" % (*[int((q[cls[i] == c] < .30).sum()) for c in (0, 1, 2, 3, 4)], q[cls[i] == 0].min(), q[cls[i] == 1].min()))

# ------- for the sound: what passes the lens closest, and when the big slabs leave the ground (picture n, film frame = 280 + (n - 1)/8)
def side(n, i):
    f = SC.aim(n) - SC.pos(n)
    f /= np.linalg.norm(f)
    r_ = np.cross(f, [0, 0, 1])
    Rw, Pw, _ = pose(n + 7)
    d = (PO[int(round(n + 7)) + 1, i] - Pw) @ Rw - SC.pos(n)
    return float(d @ r_ / np.linalg.norm(r_)), float(d[2])


got, hits = [], []
D = DIST[8:104].copy()                                          # pictures 1 to 96
D[~AL[9:105]] = 9
best, at_ = D.min(0), D.argmin(0) + 1
for i in np.argsort(best - np.where(cls == 0, .06, np.where(cls == 1, rad, 0))):
    if not keep[i] or cls[i] > 1:
        continue
    n = int(at_[i])
    sz = float(size[A["model"][i]] * 2 * A["scale"][i] * 1000)
    if sz < 22 or any(abs(n - q) < 4 for q in got) and i != BLOW:
        continue
    x_, z_ = side(n, i)
    got.append(n)
    hits.append(dict(n=n, side="lens" if i == BLOW or best[i] < .10 else "left" if x_ < 0 else "right", size_mm=round(sz), kind="slab piece" if cls[i] == 0 else "clod", distance_mm=round(float(best[i]) * 1000), speed_m_s=round(float(np.linalg.norm((PO[n + 8, i] - pose(n + 7)[1]) - (PO[n + 7, i] - pose(n + 6)[1]))) * 200, 1), hits_lens=bool(i == BLOW)))
    if len(hits) >= 14:
        break
if not any(h["hits_lens"] for h in hits):
    hits.append(dict(n=96, side="lens", size_mm=150, kind="clod", distance_mm=0, speed_m_s=13.5, hits_lens=True))
off = sorted((round(float(birth[m]) - 7, 1), round(float(max(size[A["model"][j]] for j in np.where(slab == m)[0]) * 2000 * 1.6))) for m in np.where(cls == 6)[0] if keep[slab == m].any())
json.dump(dict(note="slow-motion dirt, reel shot S8: n = picture 1 to 96, film frame = 280 + (n - 1)/8, slowed down eight times", hits=sorted(hits, key=lambda h: h["n"]), first_big_slab_lets_go=next(int(np.ceil(b)) for b, _ in off if b >= 1), slabs_let_go=[int(np.ceil(b)) for b, _ in off if 1 <= b <= 96], lens_smears_from=60), open(R + "/tmp/reel_s8_hits.json", "w"), indent=1)
print("HITS", len(hits), "slabs let go at", [b for b, _ in off])
