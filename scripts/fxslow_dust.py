"""Fine earth behind the right rear wheel as a real flow: incompressible air in the frame of the car (Warp, GPU), stirred by the turning tyre, the edge of the bumper and the ground that rushes past below.
One density volume per eighth of a film frame, 279 to 292. python fxslow_dust.py [h=.018] -> tmp/fxs_dust/d_XXX.npy + meta.json"""
import json
import os
import sys

import numpy as np
import warp as wp

R = os.path.expanduser("~/ring")
K = dict(q.split("=", 1) for q in sys.argv[1:] if "=" in q)
wp.init()
h = float(K.get("h", .018))
LO, HI = np.array([-.62, -5.10, .02]), np.array([2.10, -1.02, 1.86])
N = np.ceil((HI - LO) / h).astype(int)
nx, ny, nz = map(int, N)
SUB, WARM, STEPS, V = 2, 70, 105, 63.0
dt = 1 / 200 / SUB
dev = "cuda:0"
lo = wp.vec3(*LO)
print("grid", N, "voxels M", N.prod() / 1e6)


@wp.func
def samp3(a: wp.array3d(dtype=wp.vec3), p: wp.vec3, nx: int, ny: int, nz: int):
    x, y, z = wp.clamp(p[0], 0.0, float(nx) - 1.001), wp.clamp(p[1], 0.0, float(ny) - 1.001), wp.clamp(p[2], 0.0, float(nz) - 1.001)
    i, j, k = int(x), int(y), int(z)
    u, v, w = x - float(i), y - float(j), z - float(k)
    c0 = wp.lerp(wp.lerp(a[i, j, k], a[i + 1, j, k], u), wp.lerp(a[i, j + 1, k], a[i + 1, j + 1, k], u), v)
    c1 = wp.lerp(wp.lerp(a[i, j, k + 1], a[i + 1, j, k + 1], u), wp.lerp(a[i, j + 1, k + 1], a[i + 1, j + 1, k + 1], u), v)
    return wp.lerp(c0, c1, w)


@wp.func
def samp1(a: wp.array3d(dtype=float), p: wp.vec3, nx: int, ny: int, nz: int):
    x, y, z = wp.clamp(p[0], 0.0, float(nx) - 1.001), wp.clamp(p[1], 0.0, float(ny) - 1.001), wp.clamp(p[2], 0.0, float(nz) - 1.001)
    i, j, k = int(x), int(y), int(z)
    u, v, w = x - float(i), y - float(j), z - float(k)
    c0 = wp.lerp(wp.lerp(a[i, j, k], a[i + 1, j, k], u), wp.lerp(a[i, j + 1, k], a[i + 1, j + 1, k], u), v)
    c1 = wp.lerp(wp.lerp(a[i, j, k + 1], a[i + 1, j, k + 1], u), wp.lerp(a[i, j + 1, k + 1], a[i + 1, j + 1, k + 1], u), v)
    return wp.lerp(c0, c1, w)


@wp.func
def solid(p: wp.vec3):
    """velocity of what stands or turns in the air, w < 0: free air"""
    q = p - wp.vec3(0.766, -1.225, 0.364)
    r = wp.sqrt(q[1] * q[1] + q[2] * q[2])
    if r < 0.345 and wp.abs(q[0]) < 0.160:
        s = 63.0 / 0.345 * 0.55
        return wp.vec4(0.0, s * q[2], -s * q[1], 1.0)            # bottom runs backwards, the rear of the tyre upwards
    if wp.abs(p[0]) < 0.93 and p[1] > -2.12 and p[2] > 0.27 and not (r < 0.40 and wp.abs(q[0]) < 0.20):
        return wp.vec4(0.0, 0.0, 0.0, 1.0)
    if p[2] < 0.075:
        return wp.vec4(0.0, -63.0 * 0.42, 0.0, 1.0)
    return wp.vec4(0.0, 0.0, 0.0, -1.0)


@wp.kernel
def advect(v: wp.array3d(dtype=wp.vec3), o: wp.array3d(dtype=wp.vec3), d: wp.array3d(dtype=float), od: wp.array3d(dtype=float), s: float, nx: int, ny: int, nz: int):
    i, j, k = wp.tid()
    p = wp.vec3(float(i), float(j), float(k))
    m = p - 0.5 * s * v[i, j, k]
    q = p - s * samp3(v, m, nx, ny, nz)
    o[i, j, k] = samp3(v, q, nx, ny, nz)
    od[i, j, k] = samp1(d, q, nx, ny, nz) if q[1] < float(ny) - 1.0 else 0.0


@wp.kernel
def sharpen(d0: wp.array3d(dtype=float), d1: wp.array3d(dtype=float), v: wp.array3d(dtype=wp.vec3), o: wp.array3d(dtype=float), s: float, nx: int, ny: int, nz: int):
    """MacCormack correction: keeps the edges of the billows"""
    i, j, k = wp.tid()
    p = wp.vec3(float(i), float(j), float(k))
    m = p + 0.5 * s * v[i, j, k]
    f = p + s * samp3(v, m, nx, ny, nz)
    back = samp1(d1, f, nx, ny, nz)
    e = 0.5 * (d0[i, j, k] - back)
    m2 = p - 0.5 * s * v[i, j, k]
    q = p - s * samp3(v, m2, nx, ny, nz)
    a, b, c = wp.clamp(int(q[0]), 0, nx - 2), wp.clamp(int(q[1]), 0, ny - 2), wp.clamp(int(q[2]), 0, nz - 2)
    lo_ = float(1.0e9)
    hi_ = float(-1.0e9)
    for x in range(2):
        for y in range(2):
            for z in range(2):
                g = d0[a + x, b + y, c + z]
                lo_ = wp.min(lo_, g)
                hi_ = wp.max(hi_, g)
    o[i, j, k] = wp.clamp(d1[i, j, k] + e, lo_, hi_)


@wp.kernel
def curl(v: wp.array3d(dtype=wp.vec3), w: wp.array3d(dtype=wp.vec3), h: float, nx: int, ny: int, nz: int):
    i, j, k = wp.tid()
    a, b = wp.max(i - 1, 0), wp.min(i + 1, nx - 1)
    c, d = wp.max(j - 1, 0), wp.min(j + 1, ny - 1)
    e, f = wp.max(k - 1, 0), wp.min(k + 1, nz - 1)
    dx, dy, dz = (v[b, j, k] - v[a, j, k]), (v[i, d, k] - v[i, c, k]), (v[i, j, f] - v[i, j, e])
    w[i, j, k] = wp.vec3(dy[2] - dz[1], dz[0] - dx[2], dx[1] - dy[0]) / (2.0 * h)


@wp.kernel
def force(v: wp.array3d(dtype=wp.vec3), w: wp.array3d(dtype=wp.vec3), d: wp.array3d(dtype=float), lo: wp.vec3, h: float, dt: float, eps: float, cn: float, t: float, seed: int, puff: wp.array(dtype=wp.vec4), puffv: wp.array(dtype=wp.vec4), np_: int, nx: int, ny: int, nz: int):
    i, j, k = wp.tid()
    a, b = wp.max(i - 1, 0), wp.min(i + 1, nx - 1)
    c, e = wp.max(j - 1, 0), wp.min(j + 1, ny - 1)
    f, g = wp.max(k - 1, 0), wp.min(k + 1, nz - 1)
    n = wp.vec3(wp.length(w[b, j, k]) - wp.length(w[a, j, k]), wp.length(w[i, e, k]) - wp.length(w[i, c, k]), wp.length(w[i, j, g]) - wp.length(w[i, j, f]))
    n = n / (wp.length(n) + 1.0e-4)
    avg = (v[a, j, k] + v[b, j, k] + v[i, c, k] + v[i, e, k] + v[i, j, f] + v[i, j, g]) / 6.0
    u = wp.lerp(v[i, j, k], avg, 0.10) + dt * eps * h * wp.cross(n, w[i, j, k])      # the little smoothing takes out patterns of the grid
    p = lo + h * wp.vec3(float(i), float(j), float(k))
    rng = wp.rand_init(seed)
    q = p * 3.1 + wp.vec3(0.0, t * 9.0, t * 2.0)
    u = u + dt * cn * wp.curlnoise(rng, wp.vec4(q[0], q[1], q[2], t * 5.0))
    den = d[i, j, k]
    for m in range(np_):                                         # bursts of earth: a sphere of density with its own speed
        s = puff[m]
        r = wp.length(p - wp.vec3(s[0], s[1], s[2])) / s[3]
        if r < 1.0:
            x = 1.0 - r * r
            o = puffv[m]
            z = 0.62 + 0.75 * wp.noise(rng, p * 17.0 + wp.vec3(t * 31.0, 0.0, t * 23.0))
            den = wp.max(den, o[3] * x * wp.max(z, 0.0))
            u = wp.lerp(u, wp.vec3(o[0], o[1], o[2]), x * 0.85)
    d[i, j, k] = den * (1.0 - 0.30 * dt)
    c_ = solid(p)
    if c_[3] > 0.0:
        u = wp.vec3(c_[0], c_[1], c_[2])
        if p[2] > 0.076 or p[2] < 0.045:
            d[i, j, k] = 0.0
    # what the car leaves behind: still air drags beside and above it, a slow wake behind its tail
    sp = 12.0 + 34.0 * wp.max(wp.smoothstep(0.88, 1.30, wp.abs(p[0])), wp.smoothstep(1.15, 1.75, p[2])) + 9.0 * wp.smoothstep(-2.4, -4.8, p[1])
    base = wp.vec3(0.0, -sp, 0.0)
    if c_[3] < 0.0:
        u = u + (base - u) * dt * 3.5
        q_ = wp.length(u)
        if q_ > 66.0:
            u = u * (66.0 / q_)
    if j >= ny - 3:
        u = base
    v[i, j, k] = u


@wp.kernel
def diverg(v: wp.array3d(dtype=wp.vec3), o: wp.array3d(dtype=float), h: float, nx: int, ny: int, nz: int):
    i, j, k = wp.tid()
    a, b = wp.max(i - 1, 0), wp.min(i + 1, nx - 1)
    c, d = wp.max(j - 1, 0), wp.min(j + 1, ny - 1)
    e, f = wp.max(k - 1, 0), wp.min(k + 1, nz - 1)
    o[i, j, k] = (v[b, j, k][0] - v[a, j, k][0] + v[i, d, k][1] - v[i, c, k][1] + v[i, j, f][2] - v[i, j, e][2]) * 0.5 * h


@wp.kernel
def relax(p: wp.array3d(dtype=float), b: wp.array3d(dtype=float), odd: int, om: float, nx: int, ny: int, nz: int):
    """red-black over-relaxation, carries the pressure across the whole box in a few dozen sweeps"""
    i, j, k = wp.tid()
    if (i + j + k) % 2 != odd:
        return
    if j == 0:
        p[i, j, k] = 0.0
        return
    s = p[wp.max(i - 1, 0), j, k] + p[wp.min(i + 1, nx - 1), j, k] + p[i, j - 1, k] + p[i, wp.min(j + 1, ny - 1), k] + p[i, j, wp.max(k - 1, 0)] + p[i, j, wp.min(k + 1, nz - 1)]
    p[i, j, k] = (1.0 - om) * p[i, j, k] + om * (s - b[i, j, k]) / 6.0


@wp.kernel
def project(v: wp.array3d(dtype=wp.vec3), p: wp.array3d(dtype=float), h: float, nx: int, ny: int, nz: int):
    i, j, k = wp.tid()
    g = wp.vec3(p[wp.min(i + 1, nx - 1), j, k] - p[wp.max(i - 1, 0), j, k], p[i, wp.min(j + 1, ny - 1), k] - p[i, wp.max(j - 1, 0), k], p[i, j, wp.min(k + 1, nz - 1)] - p[i, j, wp.max(k - 1, 0)])
    v[i, j, k] = v[i, j, k] - g * (0.5 / h)


sh = (nx, ny, nz)
v, v2, w = (wp.zeros(sh, dtype=wp.vec3, device=dev) for _ in range(3))
d, d1, d2, p, b = (wp.zeros(sh, dtype=float, device=dev) for _ in range(5))
v.assign(np.broadcast_to(np.array([0, -14.0, 0], np.float32), sh + (3,)))
out = R + "/tmp/fxs_dust"
os.makedirs(out, exist_ok=True)
[os.remove(out + "/" + f) for f in os.listdir(out)]
rng = np.random.default_rng(11)
burst = np.load(R + "/tmp/fxs_bursts.npy") if os.path.exists(R + "/tmp/fxs_bursts.npy") else np.zeros((0, 6))      # step, x, y, z (car), radius, strength: where slabs break
NP = 14
walk = rng.normal(size=(NP, 7))
VS = max(1, round(.075 / h))
V_ = np.zeros((WARM + STEPS,) + tuple(len(range(1, k, VS)) for k in sh) + (3,), np.float16) if K.get("vel") == "1" else None
for r in range(-WARM, STEPS):
    for q in range(SUB):
        t = (r + q / SUB) / 200
        L, M = [], []
        for m in range(7):                                      # the contact patch and the rear of the tyre throw in gusts
            a, c = walk[m], walk[m + 7]
            g = max(0.0, .55 + .75 * np.sin(2 * np.pi * (9 + 3.5 * a[0]) * t + 6 * a[1]) + .45 * np.sin(2 * np.pi * (23 + 6 * c[0]) * t + 6 * c[1]))
            if g < .12:
                continue
            up = m > 4
            L.append((.766 + .13 * np.sin(2 * np.pi * (6 + a[2]) * t + a[3] * 6) + .03 * a[4], (-1.60 if up else -1.43) - .06 * abs(c[2]), (.20 if up else .11) + .03 * abs(c[3]), .085 + .05 * g))
            M.append((2.6 * np.sin(2 * np.pi * (11 + c[4]) * t + c[5] * 6) + .7 * a[5], -8.5 - 3.5 * abs(a[6]), (7.5 if up else 3.6) + 2.2 * c[6] * np.sin(40 * t + a[0]), min(1.0, .35 + .55 * g)))
        for e in burst:
            if e[0] <= r + q / SUB < e[0] + 3 and len(L) < 40:
                L.append((e[1], e[2] - (r + q / SUB - e[0]) * .05, e[3], e[4]))
                M.append((0, -9.0, 1.2, e[5]))
        L, M = np.array(L or [(0, 0, -9, .1)], np.float32), np.array(M or [(0, 0, 0, 0)], np.float32)
        s = dt / h
        wp.launch(advect, sh, [v, v2, d, d1, s, nx, ny, nz], device=dev)
        wp.launch(sharpen, sh, [d, d1, v, d2, s, nx, ny, nz], device=dev)
        v, v2, d, d2 = v2, v, d2, d
        wp.launch(curl, sh, [v, w, h, nx, ny, nz], device=dev)
        wp.launch(force, sh, [v, w, d, lo, h, dt, float(K.get("eps", .55)), float(K.get("cn", 60)), t + 3, 7, wp.array(L, dtype=wp.vec4, device=dev), wp.array(M, dtype=wp.vec4, device=dev), len(L), nx, ny, nz], device=dev)
        wp.launch(diverg, sh, [v, b, h, nx, ny, nz], device=dev)
        for _ in range(int(K.get("it", 40))):
            for o in (0, 1):
                wp.launch(relax, sh, [p, b, o, 1.86, nx, ny, nz], device=dev)
        wp.launch(project, sh, [v, p, h, nx, ny, nz], device=dev)
    if K.get("vel") == "1":                                     # the wind for the light pieces
        V_[r + WARM] = v.numpy()[1::VS, 1::VS, 1::VS]
    if r >= 0 and K.get("vol", "1") == "1":
        a = d.numpy()
        a[a < .004] = 0
        np.save(f"{out}/d_{r:03d}.npy", a.astype(np.float16))
    if r % 20 == 0:
        q = v.numpy()[::4, ::4, ::4]
        print("step", r, "fastest m/s", round(float(np.linalg.norm(q, axis=-1).max()), 1), "density max", round(float(d.numpy().max()), 2), "filled %", round(float((d.numpy() > .02).mean() * 100), 1), flush=True)
if V_ is not None:
    np.savez(R + "/tmp/fxs_wind.npz", v=V_, lo=LO + h, h=h * VS, first=-WARM)
json.dump(dict(lo=LO.tolist(), h=h, n=N.tolist(), steps=STEPS), open(out + "/meta.json", "w"))
print("DUST DONE")
