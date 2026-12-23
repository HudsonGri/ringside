"""Clods, crumbs and turf pieces for the film's flying dirt, seen from half a metre in the reel: wet loam torn out of a verge. Worked out at true size and stored in the units of the old library (radius about 1; the instance scale
is the attribute size). python fx_lib_make.py -> out/fx_lib_reel.npz   (functions of fxslow_model.py; needs scipy and scikit-image)"""
import os
import sys
import time
from multiprocessing import get_context

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fxslow_model import BLADE, ROOT, SOIL, Bag, blades, fbm, grid, mesh, normals, roots
from scipy.spatial import cKDTree

R = os.path.expanduser("~/ring")
STONE = 3
UNIT = dict(clod=.034, crumb=.0042, tuft=.058)                  # metres of one unit: the median size of the film's pieces


def peds(P, seed, cell):
    """blocky soil aggregates: distance to the wall between two neighbours, size of the block (0..1), distance to its middle"""
    r = np.random.default_rng(seed)
    q = P + cell * .38 * np.stack([fbm(P, seed + 50 + k, cell * 1.6, 2) for k in range(3)], 1)
    lo, hi = q.min(0) - 2 * cell, q.max(0) + 2 * cell
    n = np.ceil((hi - lo) / cell).astype(int)
    g = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1).reshape(-1, 3)
    g = g[r.random(len(g)) < .72]                               # missing seeds make some blocks much larger than others
    S = lo + (g + .5 + .5 * r.uniform(-1, 1, g.shape)) * cell
    d, i = cKDTree(S).query(q, k=2, workers=1)
    return (d[:, 1] - d[:, 0]) / cell, r.random(len(S))[i[:, 0]], d[:, 0] / cell


def soil(P, d, seed, s=1.0, near=.0105):
    """broken loam on the smooth distance d: compact torn faces, places that fall apart into blocks of very different size, grain down to the voxel. s = size of the structure"""
    k = np.abs(d) < near * s
    q = P[k]
    loose = np.clip(.5 + .75 * fbm(q, seed + 1, .020 * s, 3), 0, 1)      # where the clod crumbles
    h = .0046 * s * fbm(q, seed + 2, .021 * s, 5, .56) + .0016 * s * np.abs(fbm(q, seed + 3, .0085 * s, 3))      # torn faces
    for j, (cell, amp) in enumerate(((.0125, .0036), (.0060, .0021), (.0029, .0011))):
        w, big, c = peds(q, seed + 10 * j + 4, cell * s)
        top = np.minimum(w / .42, 1)
        top = top * (2 - top)                                   # flat blocks with rounded shoulders and a cleft between them
        h += amp * s * (loose if j < 2 else .45 + .55 * loose) * (top * (.25 + 1.5 * big ** 2.2) - .55 * (w < .055))
    h += .00034 * s * fbm(q, seed + 40, .0016 * s, 2)
    d = d.copy()
    w = np.clip((near * s - np.abs(d[k])) / (.0025 * s), 0, 1)
    d[k] -= np.clip(h, -.0085 * s, .0085 * s) * w
    return d


def body(P, ax, seed, cuts=(6, 11)):
    """an angular lump: warped ellipsoid, one or two lumps grown onto it, broken along rough planes. Returns distance and where it was broken"""
    r = np.random.default_rng(seed)
    L = 2 * ax.max()
    q = P + .115 * L * np.stack([fbm(P, seed + 40 + k, L * .46, 3) for k in range(3)], 1)
    d = (np.linalg.norm(q / ax, axis=1) - 1) * ax.min()
    for k in range(r.integers(1, 3)):
        m = r.normal(size=3)
        m /= np.linalg.norm(m)
        c, a2 = m * ax * .72, ax * r.uniform(.34, .58, 3)
        e = (np.linalg.norm((q - c) / a2, axis=1) - 1) * a2.min()
        d = -.004 * np.logaddexp(-d / .004, -e / .004) if L > .02 else np.minimum(d, e)
    face = np.full(len(P), -9.0)
    for k in range(r.integers(*cuts)):
        m = r.normal(size=3)
        m /= np.linalg.norm(m)
        face = np.maximum(face, q @ m - r.uniform(.42, .80) * np.linalg.norm(ax * m) + .035 * L * fbm(P, seed + 60 + k, L * .22, 3))
    sm = .022 * L
    return sm * np.logaddexp(d / sm, face / sm), d < face


def lump(ax, seed, h, cuts=(6, 11)):
    """body() on a grid three times as coarse, brought to the fine grid; with room all round, so that nothing is cut off at the box"""
    from scipy.ndimage import map_coordinates
    half = ax * 1.30 + .62 * ax.max()
    Pc, nc = grid(-half, half + 3 * h, 3 * h)
    d, fr = body(Pc, ax, seed, cuts)
    n = np.ceil(2 * half / h).astype(int) + 1
    g = [np.arange(k) / 3 for k in n]
    c = np.stack(np.meshgrid(*g, indexing="ij")).reshape(3, -1)
    d = map_coordinates(d.reshape(nc), c, order=1)
    fr = map_coordinates(fr.reshape(nc).astype(np.float32), c, order=1) > .5
    P = (c.T * 3 * h) - half
    e = d.reshape(n)
    assert min(e[0].min(), e[-1].min(), e[:, 0].min(), e[:, -1].min(), e[:, :, 0].min(), e[:, :, -1].min()) > .002 * ax.max() / .034, (seed, "touches the box")
    return P, n, -half, d, fr


def pebble(r, a):
    import trimesh
    s = trimesh.creation.icosphere(3, 1.0)
    v = s.vertices * a * np.array([1, r.uniform(.65, .95), r.uniform(.45, .8)])
    return v + a * .12 * s.vertices * fbm(s.vertices, int(r.integers(1e6)), .9, 3)[:, None], s.faces


def grain(r, a):
    import trimesh
    s = trimesh.creation.icosphere(2, 1.0)
    return s.vertices * a * np.array([1, r.uniform(.6, 1), r.uniform(.5, .9)]) * (1 + .30 * fbm(s.vertices, int(r.integers(1e6)), .75, 3)[:, None]), s.faces


def stick(bag, r, v, vn, n, size, what, mat, sink):
    """small things that cling to the surface"""
    from scipy.spatial.transform import Rotation as Ro
    for i in r.choice(len(v), n):
        a = float(np.clip(r.lognormal(np.log(size), .45), size * .4, size * 2.6))
        w, f = what(r, a)
        bag.add(w @ Ro.random(random_state=int(r.integers(1e6))).as_matrix().T + v[i] + vn[i] * a * sink, f, mat, r.random() * .5, r.random())


def unit(o, u, mean):
    """to the units of the old library: centred, mean radius as before"""
    s = o["m"] == SOIL
    v = o["V"][np.unique(o["F"][s])]
    c = (v.min(0) + v.max(0)) / 2
    k = mean / np.linalg.norm(v - c, axis=1).mean()
    o["V"] = (o["V"] - c) * k
    return o


def clod(a):
    j, seed = a
    r = np.random.default_rng(seed)
    R0 = UNIT["clod"]
    ax = R0 * np.array([1.18, r.uniform(.78, 1.05), r.uniform(.55, .85)])
    h = .00080
    P, n, lo, d, fr = lump(ax, seed, h)
    d = soil(P, d, seed * 7 + 1)
    v, f = mesh(d, n, lo, h)
    i = cKDTree(P[::3]).query(v)[1] * 3
    bag = Bag()
    bag.add(v, f, SOIL, fr[i].astype(np.float32), r.random())
    vn = normals(v, f)
    stick(bag, r, v, vn, int(r.integers(70, 130)), .0011, grain, SOIL, .35)
    stick(bag, r, v, vn, int(r.integers(2, 7)), .0024, pebble, STONE, .15)
    roots(bag, r, v, vn, int(r.integers(26, 48)), (.012, .055), .00020)
    if j % 4 == 1:                                              # three of the twelve still carry their grass
        up = np.where(vn @ np.array([.2, .1, .97]) > .45)[0]
        blades(bag, r, v[up], vn[up], int(r.integers(55, 90)), (.022, .070), (.0018, .0036), .45, .2)
        blades(bag, r, v[up], vn[up], 40, (.015, .045), (.0010, .0022), 1.7, .95)
    return f"clod{j:02d}", unit(bag.get(), R0, .88)


def crumb(a):
    j, seed = a
    r = np.random.default_rng(seed)
    R0 = UNIT["crumb"]
    ax = R0 * np.array([1.15, r.uniform(.7, 1.0), r.uniform(.5, .9)])
    h = R0 / 12
    P, n, lo, d, fr = lump(ax, seed, h, (3, 7))
    d = soil(P, d, seed * 7 + 1, .17, .013)
    v, f = mesh(d, n, lo, h)
    bag = Bag()
    bag.add(v, f, SOIL, r.random() * .7, r.random())
    if j % 4 == 0:
        roots(bag, r, v, normals(v, f), 3, (.004, .011), .00010)
    return f"crumb{j}", unit(bag.get(), R0, .88)


def tuft(a):
    """a piece of the turf slabs in small: grass on top, thatch, a few centimetres of rooted soil below"""
    j, seed = a
    r = np.random.default_rng(seed)
    R0 = UNIT["tuft"]
    ax = R0 * np.array([1.12, r.uniform(.72, 1.0), r.uniform(.48, .66)])
    h = .00128
    P, n, lo, d, fr = lump(ax, seed, h, (4, 7))
    zt = ax[2] * r.uniform(.30, .45)
    top = P[:, 2] - zt - .0045 * fbm(P, seed + 90, .026, 4)      # the old surface of the meadow
    sm = .0025
    d = sm * np.logaddexp(d / sm, top / sm)
    d = soil(P, d, seed * 7 + 1, 1.25, .010)
    v, f = mesh(d, n, lo, h)
    i = cKDTree(P[::3]).query(v)[1] * 3
    bag = Bag()
    bag.add(v, f, SOIL, (fr[i] & (v[:, 2] < zt - .006)).astype(np.float32), r.random())
    vn = normals(v, f)
    up = np.where((vn[:, 2] > .40) & (v[:, 2] > zt - .010))[0]
    dn = np.where((vn[:, 2] < .15))[0]
    area = len(up) * h * h * 1e4                                # cm2
    blades(bag, r, v[up], vn[up], int(area * 3.4), (.022, .062), (.0019, .0038), .42, .14)
    blades(bag, r, v[up], vn[up], int(area * 1.8), (.014, .045), (.0011, .0024), 1.8, .95)
    roots(bag, r, v[dn], vn[dn], int(r.integers(55, 80)), (.014, .060), .00022)
    stick(bag, r, v, vn, 60, .0016, grain, SOIL, .35)
    stick(bag, r, v[dn], vn[dn], 4, .0030, pebble, STONE, .15)
    return f"tuft{j}", unit(bag.get(), R0, .80)


def job(a):
    return dict(clod=clod, crumb=crumb, tuft=tuft)[a[0]](a[1:])


if __name__ == "__main__":
    t0 = time.time()
    J = [("tuft", j, 410 + 7 * j) for j in range(6)] + [("clod", j, 510 + 3 * j) for j in range(12)] + [("crumb", j, 710 + j) for j in range(8)]
    with get_context("fork").Pool(16) as p:
        O = p.map(job, J, chunksize=1)
    out = {f"{n}|{k}": (v.astype(np.float32) if v.dtype.kind == "f" else v.astype(np.int32) if k == "F" else v.astype(np.int8)) for n, o in O for k, v in o.items()}
    np.savez(R + "/out/fx_lib_reel.npz", names=np.array([n for n, _ in O]), unit=np.array([UNIT[k] for k in ("clod", "crumb", "tuft")]), **out)
    for n, o in O:
        r_ = np.linalg.norm(o["V"], axis=1)
        print("%-7s verts %6d faces %6d | min %s max %s | radius mean %.2f max %.2f" % (n, len(o["V"]), len(o["F"]), o["V"].min(0).round(2).tolist(), o["V"].max(0).round(2).tolist(), r_.mean(), r_.max()))
    print("LIB", len(O), "models, M verts", round(sum(len(o["V"]) for _, o in O) / 1e6, 2), "s", round(time.time() - t0, 1))
