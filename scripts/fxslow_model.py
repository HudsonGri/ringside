"""Shapes for the slow-motion dirt, all in metres at true size: clods of crumbly wet earth, turf slabs cut into the pieces they will break into, crumbs, torn blades, roots, water beads and threads.
python fxslow_model.py -> tmp/fxs_models.npz   (per model: V, F, material index per face, attributes fresh and rnd per point; for slabs also the offset of every piece)"""
import os
import time
from multiprocessing import get_context

import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

R = os.path.expanduser("~/ring")
SOIL, BLADE, ROOT = 0, 1, 2


def fbm(P, seed, cell, octaves=4, gain=.5):
    """value noise with smooth interpolation at the points P"""
    r = np.random.default_rng(seed)
    o, a, t = np.zeros(len(P)), 1.0, 0.0
    for k in range(octaves):
        q = P / cell + r.uniform(0, 50, 3)
        i = np.floor(q).astype(int)
        f = q - i
        f = f * f * (3 - 2 * f)
        T = r.standard_normal((32, 32, 32)).astype(np.float32)
        s = 0
        for x in (0, 1):
            for y in (0, 1):
                for z in (0, 1):
                    w = (f[:, 0] if x else 1 - f[:, 0]) * (f[:, 1] if y else 1 - f[:, 1]) * (f[:, 2] if z else 1 - f[:, 2])
                    s = s + w * T[(i[:, 0] + x) % 32, (i[:, 1] + y) % 32, (i[:, 2] + z) % 32]
        o += a * s
        t += a * a
        a *= gain
        cell *= .5
    return o / np.sqrt(t)


def crumbs(P, seed, cell, jitter=1.0):
    """soil aggregates: distance to the nearest and second nearest seed, in cells"""
    r = np.random.default_rng(seed)
    lo, hi = P.min(0) - 2 * cell, P.max(0) + 2 * cell
    n = np.ceil((hi - lo) / cell).astype(int)
    g = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1).reshape(-1, 3)
    S = lo + (g + .5 + .5 * jitter * r.uniform(-1, 1, g.shape)) * cell
    d, i = cKDTree(S).query(P, k=2)
    big = r.random(len(S))[i[:, 0]]
    return d[:, 0] / cell, d[:, 1] / cell, big


def earth(P, d, seed, cellL=.0068):
    """crumbly skin on the smooth distance d (m, negative inside), only worked out near the surface"""
    k = np.abs(d) < .010
    q = P[k]
    a, b, big = crumbs(q, seed, cellL)
    c, e, _ = crumbs(q, seed + 1, .0026)
    lump = .0024 * (.72 - a) * (.5 + 1.1 * big) - .0011 * np.exp(-((b - a) / .10) ** 2)      # round aggregates, dark clefts between them
    fine = .00085 * (.70 - c) - .00035 * np.exp(-((e - c) / .12) ** 2)
    rough = .0021 * fbm(q, seed + 2, .017, 5)
    d = d.copy()
    d[k] -= lump + fine + rough
    return d


def grid(lo, hi, vx):
    n = np.ceil((np.asarray(hi) - lo) / vx).astype(int) + 1
    ax = [lo[i] + vx * np.arange(n[i]) for i in range(3)]
    return np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3).astype(np.float64), n


def mesh(d, n, lo, vx):
    v, f, nn, _ = marching_cubes(d.reshape(n).astype(np.float32), 0.0, spacing=(vx,) * 3)
    f = f[:, ::-1]
    # only the largest part and crumbs worth keeping
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    m = len(v)
    k, lab = connected_components(coo_matrix((np.ones(len(f) * 2), (np.r_[f[:, 0], f[:, 1]], np.r_[f[:, 1], f[:, 2]])), shape=(m, m)), False)
    keep = np.bincount(lab) == np.bincount(lab).max()
    fm = keep[lab[f[:, 0]]]
    u, inv = np.unique(f[fm], return_inverse=True)
    v, f = v[u] + lo, inv.reshape(-1, 3)
    a = v[f]
    if np.einsum("ij,ij->i", a[:, 0], np.cross(a[:, 1], a[:, 2])).sum() < 0:
        f = f[:, ::-1]
    return v, f


def ribbon(root, d, up, L, w, bend, twist, seg=7, fold=.35):
    """a blade: V-shaped cross-section, bends over and thins out; returns V (3 per ring), F"""
    t = np.linspace(0, 1, seg + 1)
    d, up = d / np.linalg.norm(d), up / np.linalg.norm(up)
    s = np.cross(d, up)
    s /= np.linalg.norm(s) + 1e-9
    P, D = [np.asarray(root, float)], d.copy()
    for i in range(seg):
        D = D - bend[0] / seg * up + bend[1] / seg * s
        D /= np.linalg.norm(D)
        P.append(P[-1] + D * L / seg)
    P = np.array(P)
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    V = []
    for i in range(seg + 1):
        a = twist * t[i]
        s_ = s - (s @ T[i]) * T[i]
        s_ /= np.linalg.norm(s_) + 1e-9
        n_ = np.cross(s_, T[i])
        x, y = np.cos(a) * s_ + np.sin(a) * n_, -np.sin(a) * s_ + np.cos(a) * n_
        ww = w * (1 - t[i] ** 2.2) ** .6 * (.75 + .25 * np.sin(np.pi * min(1, t[i] * 1.6)))
        V += [P[i] - x * ww / 2 + y * ww * fold / 2, P[i], P[i] + x * ww / 2 + y * ww * fold / 2]
    F = []
    for i in range(seg):
        a, b = 3 * i, 3 * i + 3
        for k in (0, 1):
            F += [(a + k, a + k + 1, b + k + 1), (a + k, b + k + 1, b + k)]
    return np.array(V), np.array(F), np.repeat(t, 3)


def tube(P, r, k=4):
    """thin root along the points P"""
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    a = np.cross(T, [.3, .5, .81])
    a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-12
    b = np.cross(T, a)
    w = np.arange(k) * 2 * np.pi / k
    V = (P[:, None] + r[:, None, None] * (np.cos(w)[None, :, None] * a[:, None] + np.sin(w)[None, :, None] * b[:, None])).reshape(-1, 3)
    n = len(P)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(k), indexing="ij")
    q = np.stack([i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k, (i + 1) * k + j], -1).reshape(-1, 4)
    return V, np.r_[q[:, [0, 1, 2]], q[:, [0, 2, 3]]]


class Bag:
    def __init__(s):
        s.V, s.F, s.m, s.fresh, s.rnd, s.n = [], [], [], [], [], 0

    def add(s, V, F, m, fresh, rnd):
        s.V.append(V), s.F.append(F + s.n), s.m.append(np.full(len(F), m, np.int8))
        s.fresh.append(np.broadcast_to(fresh, len(V)).astype(np.float32)), s.rnd.append(np.broadcast_to(rnd, len(V)).astype(np.float32))
        s.n += len(V)

    def get(s):
        return {k: np.concatenate(getattr(s, k)) for k in ("V", "F", "m", "fresh", "rnd")}


def roots(bag, r, P, N, n, long, thick, sag=(0, 0, -1)):
    for i in r.choice(len(P), n):
        L = r.uniform(*long)
        k = 11
        d = N[i] + r.normal(0, .5, 3)
        q = [P[i] - N[i] * .002]
        for _ in range(k - 1):
            d = d / np.linalg.norm(d) + r.normal(0, .38, 3) + .10 * np.array(sag)
            q.append(q[-1] + d / np.linalg.norm(d) * L / (k - 1))
        rad = thick * r.lognormal(0, .45) * np.linspace(1, .35, k)
        v, f = tube(np.array(q), rad, 4)
        bag.add(v, f, ROOT, 0, r.random())


def blades(bag, r, P, N, n, long, wide, lean=.5, dead=.0):
    for i in r.choice(len(P), n):
        d = N[i] + r.normal(0, lean, 3)
        v, f, t = ribbon(P[i] - N[i] * .002, d, r.normal(size=3), r.uniform(*long), r.uniform(*wide), (r.uniform(-.2, 1.9), r.normal(0, .5)), r.normal(0, 1.2), 7)
        bag.add(v, f, BLADE, t, (.0 if r.random() < dead else .15 + .85 * r.random()))


def clod(a):
    name, seed, L, turf = a
    r = np.random.default_rng(seed)
    ax = L / 2 * np.array([1.0, r.uniform(.70, .95), r.uniform(.52, .80)])
    vx = max(.00048, L / 125)
    lo = -ax * 1.28 - .004
    P, n = grid(lo, -lo, vx)
    q = P + .10 * L * np.stack([fbm(P, seed + 40 + k, L * .55, 2) for k in range(3)], 1) * .5
    d = (np.linalg.norm(q / ax, axis=1) - 1) * ax.min()
    face = np.full(len(P), -9.0)
    for k in range(r.integers(5, 9)):                          # broken faces
        m = r.normal(size=3)
        m /= np.linalg.norm(m)
        s = q @ m - r.uniform(.50, .82) * np.linalg.norm(ax * m) + .0016 * fbm(P, seed + 60 + k, .012, 3)
        face = np.maximum(face, s)
    sm = .0035
    fr = d < face
    d = sm * np.logaddexp(d / sm, face / sm)
    d = earth(P, d, seed * 7 + 1)
    v, f = mesh(d, n, lo, vx)
    i = cKDTree(P[::3]).query(v)[1] * 3
    bag = Bag()
    bag.add(v, f, SOIL, gaussian(fr[i]), r.random())
    vn = normals(v, f)
    roots(bag, r, v, vn, int(L * 420), (.012, .05), .00022)
    if turf:
        top = np.where(vn[:, 2] > .55)[0]
        blades(bag, r, v[top], vn[top], int(L * 900), (.025, .075), (.0022, .0042), .45, .25)
    return name, bag.get()


gaussian = lambda q: q.astype(np.float32)


def normals(v, f):
    a = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.stack([sum(np.bincount(f[:, k], a[:, i], len(v)) for k in range(3)) for i in range(3)], 1)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-15)


def slab_piece(a):
    """piece k of slab s: the slab is one body of earth, cut along rough walls"""
    s, k, pieces = a
    r = np.random.default_rng(500 + s)
    size = np.array([(.30, .22, .050), (.24, .20, .058), (.19, .16, .045)][s])
    c = []
    while len(c) < pieces:
        p = r.uniform(-.5, .5, 2) * size[:2] * .92
        if all(np.linalg.norm(p - q) > size[0] * .22 for q in c):
            c.append(p)
    c = np.array(c)
    tilt = r.normal(0, .22, (pieces, 2))
    d2 = np.linalg.norm(c - c[k], axis=1)
    ext = min(np.sort(d2)[min(4, pieces - 1)], .13) * .95 + .012
    vx = .00075
    lo = np.array([max(c[k, 0] - ext, -size[0] / 2 - .012), max(c[k, 1] - ext, -size[1] / 2 - .012), -size[2] - .014])
    hi = np.array([min(c[k, 0] + ext, size[0] / 2 + .012), min(c[k, 1] + ext, size[1] / 2 + .012), .010])
    P, n = grid(lo, hi, vx)
    w = P[:, :2] + .012 * np.stack([fbm(P, 800 + s * 9 + j, .06, 3) for j in range(2)], 1)
    sx = np.abs(w) - size[:2] / 2 + .012
    out = np.linalg.norm(np.maximum(sx, 0), axis=1) + np.minimum(sx.max(1), 0) - .012      # rounded outline
    bottom = -(P[:, 2] + size[2] * (1 - .45 * np.clip(np.linalg.norm(w / size[:2], axis=1) * 2, 0, 1) ** 2) + .006 * fbm(P, 830 + s, .04, 4))
    top = P[:, 2] - .0035 * fbm(P, 840 + s, .02, 4)
    q = P[:, :2] - c[k] - P[:, 2:3] * tilt[k]
    wall = np.full(len(P), -9.0)
    for j in range(pieces):
        if j != k:
            m = c[j] - c[k]
            L = np.linalg.norm(m)
            wall = np.maximum(wall, (P[:, :2] - (c[j] + c[k]) / 2 - P[:, 2:3] * (tilt[k] + tilt[j]) / 2) @ (m / L) + .0004)
    wall = wall + .0045 * fbm(P, 860 + s, .03, 4)               # the same noise on both sides: the walls fit
    sm = .003
    body = sm * np.logaddexp(np.logaddexp(out / sm, bottom / sm), top / sm)
    fr = wall > body
    d = sm * np.logaddexp(body / sm, wall / sm)
    d = earth(P, d, 900 + s * 13)
    v, f = mesh(d, n, lo, vx)
    i = cKDTree(P[::3]).query(v)[1] * 3
    r = np.random.default_rng(7000 + 100 * s + k)
    bag = Bag()
    bag.add(v, f, SOIL, fr[i].astype(np.float32), r.random())
    vn = normals(v, f)
    up = np.where((vn[:, 2] > .5) & (v[:, 2] > -.012))[0]
    dn = np.where((vn[:, 2] < .1))[0]
    area = len(up) * vx * vx
    if len(up) > 50:
        blades(bag, r, v[up], vn[up], int(area * 1e4 * 2.6), (.030, .095), (.0022, .0044), .42, .12)
        blades(bag, r, v[up], vn[up], int(area * 1e4 * 1.1), (.02, .06), (.0012, .0026), 1.8, .95)      # dead thatch lying flat
    roots(bag, r, v[dn], vn[dn], int(len(dn) * vx * vx * 1e4 * .55) + 10, (.015, .075), .00024)
    g = v.mean(0)
    o = bag.get()
    o["V"] = o["V"] - g
    return f"slab{s}_{k}", o, g


def crumb(a):
    name, seed, L = a
    r = np.random.default_rng(seed)
    ax = L / 2 * np.array([1.0, r.uniform(.7, 1), r.uniform(.6, .95)])
    lo = -ax * 1.35
    P, n = grid(lo, -lo, L / 26)
    d = (np.linalg.norm(P / ax, axis=1) - 1) * ax.min()
    a_, b_, _ = crumbs(P, seed + 1, L * .30)
    d = d - L * (.13 * (.7 - a_) - .05 * np.exp(-((b_ - a_) / .12) ** 2)) - .05 * L * fbm(P, seed + 2, L * .4, 3)
    v, f = mesh(d, n, lo, L / 26)
    bag = Bag()
    bag.add(v, f, SOIL, r.random() * .6, r.random())
    return name, bag.get()


def drops():
    import trimesh
    out = []
    r = np.random.default_rng(3)
    s = trimesh.creation.icosphere(3, 1.0)
    for k in range(4):                                          # beads of radius 1, a little flattened or egg-shaped
        v = s.vertices.copy()
        e = r.normal(0, .07, 3)
        v = v * (1 + e) * (1 + .05 * r.normal() * v[:, 1:2])
        out.append((f"bead{k}", dict(V=v, F=s.faces, m=np.zeros(len(s.faces), np.int8), fresh=np.zeros(len(v)), rnd=np.zeros(len(v)))))
    for k in range(14):                                         # threads along +Y, length 1 = 60 mm, about to break into beads
        L = r.uniform(.35, 1.0) * .060
        n, m = 120, 14
        t = np.linspace(0, 1, n)
        r0 = r.uniform(.00045, .0012)
        waves = r.uniform(3, 8)
        g = r.uniform(.25, .75)
        rad = r0 * (1 + g * np.sin(2 * np.pi * waves * t + r.uniform(0, 6)) * (.4 + .6 * t)) * np.clip(np.sin(np.pi * np.clip(t, .004, .996)) * 9, 0, 1) ** .5
        rad += r0 * 1.5 * np.exp(-((t - .965) / .022) ** 2) + r0 * r.uniform(.3, 1.2) * np.exp(-((t - r.uniform(.2, .7)) / .03) ** 2)
        rad[[0, -1]] = 1e-6
        P = np.c_[.0022 * np.sin(2 * np.pi * (.7 * t + r.random())) * r.uniform(.2, 1.4), L * (t - .5), .0022 * np.sin(2 * np.pi * (.9 * t + r.random())) * r.uniform(.2, 1.4)]
        v, f = tube(P, rad, m)
        a = v[f]
        if np.einsum("ij,ij->i", a[:, 0], np.cross(a[:, 1], a[:, 2])).sum() < 0:
            f = f[:, ::-1]
        out.append((f"thread{k:02d}", dict(V=v, F=f, m=np.zeros(len(f), np.int8), fresh=np.zeros(len(v)), rnd=np.zeros(len(v)))))
    return out


def singles():
    """torn blades, dead straws, small tufts with their crown"""
    out = []
    r = np.random.default_rng(21)
    for k in range(9):
        bag = Bag()
        v, f, t = ribbon((0, -.03, 0), np.array([0, 1, 0]), np.array([0, 0, 1.0]), r.uniform(.04, .085), r.uniform(.0024, .0045), (r.uniform(-1.2, 1.6), r.normal(0, .6)), r.normal(0, 2.2), 12)
        bag.add(v, f, BLADE, t, 0.0 if k > 6 else .2 + .8 * r.random())
        out.append((f"blade{k}", bag.get()))
    for k in range(5):
        _, c = crumb((f"x", 300 + k, r.uniform(.010, .018)))
        bag = Bag()
        bag.add(c["V"], c["F"], SOIL, .5, r.random())
        n_ = normals(c["V"], c["F"])
        up = np.where(n_[:, 2] > .4)[0]
        blades(bag, r, c["V"][up], n_[up], 9 + 2 * k, (.03, .08), (.0022, .004), .35, .2)
        dn = np.where(n_[:, 2] < -.3)[0]
        roots(bag, r, c["V"][dn], n_[dn], 16, (.012, .04), .00020)
        out.append((f"tuft{k}", bag.get()))
    return out


if __name__ == "__main__":
    t0 = time.time()
    jobs = [("clodL%d" % k, 10 + k, .070 + .012 * k, k in (1, 3)) for k in range(4)] + [("clodM%d" % k, 30 + k, .034 + .005 * k, k in (2,)) for k in range(5)] + [("clodS%d" % k, 50 + k, .014 + .003 * k, False) for k in range(4)]
    PC = (8, 7, 5)
    with get_context("fork").Pool(12) as p:
        a = p.map_async(slab_piece, [(s, k, PC[s]) for s in range(3) for k in range(PC[s])], chunksize=1)
        b = p.map_async(clod, jobs, chunksize=1)
        c = p.map_async(crumb, [("crumb%d" % k, 70 + k, .004) for k in range(6)], chunksize=1)
        A, B, C = a.get(), b.get(), c.get()
    out, names, off = {}, [], {}
    for n, o, g in A:
        names.append(n)
        off[n] = g
        out.update({f"{n}|{k}": v for k, v in o.items()})
    for n, o in B + C + drops() + singles():
        names.append(n)
        out.update({f"{n}|{k}": v for k, v in o.items()})
    out = {k: (v.astype(np.float32) if v.dtype.kind == "f" else v.astype(np.int32) if v.dtype.itemsize > 1 else v) for k, v in out.items()}
    np.savez(R + "/tmp/fxs_models.npz", names=np.array(names), slab_off=np.array([np.r_[off[n], int(n[4]), int(n.split("_")[1])] for n in off]), **out)
    print("MODELS", len(names), "faces M", round(sum(len(out[n + "|F"]) for n in names) / 1e6, 2), {n: len(out[n + "|F"]) for n in names if n in ("slab0_0", "clodL3", "clodM2", "clodS0", "crumb0", "blade0", "tuft1", "thread00")}, "s", round(time.time() - t0, 1))
