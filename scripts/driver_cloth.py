"""GPU garment solver for the driver's race suit (NVIDIA Warp, XPBD with small sub-steps).

Orthotropic strain constraints per triangle (warp / weft / shear, fabric is soft in shear and buckles in compression),
dihedral bending with a physical flexural rigidity, contact + friction against animated colliders, one-sided belts,
particle self collision. Units SI (m, kg, s, N). Used by driver_sim.py; no Blender dependency."""
import numpy as np
import warp as wp

wp.config.quiet = True
wp.init()


@wp.kernel
def k_predict(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), w: wp.array(dtype=float), acc: wp.vec3, dt: float, damp: float,
              vref: wp.vec3, xp: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    xp[i] = x[i]
    if w[i] > 0.0:
        vi = v[i] + acc * dt
        vi = vref + (vi - vref) * damp
        s = wp.length(vi)
        if s > 12.0:
            vi = vi * (12.0 / s)
        v[i] = vi
        x[i] = x[i] + vi * dt


@wp.func
def solve_axis(x0: wp.vec3, x1: wp.vec3, x2: wp.vec3, a: float, b: float, w0: float, w1: float, w2: float, k: float, comp: float, A: float, dt: float):
    f = (x1 - x0) * a + (x2 - x0) * b
    L = wp.length(f)
    if L < 1.0e-7:
        return wp.mat33(0.0)
    n = f / L
    C = L - 1.0
    g1 = n * a
    g2 = n * b
    g0 = -(g1 + g2)
    ws = w0 * wp.dot(g0, g0) + w1 * wp.dot(g1, g1) + w2 * wp.dot(g2, g2)
    kk = k
    if C < 0.0:
        kk = k * comp
    al = 1.0 / (kk * A * dt * dt)
    lam = -C / (ws + al)
    d0 = g0 * (w0 * lam)
    d1 = g1 * (w1 * lam)
    d2 = g2 * (w2 * lam)
    return wp.mat33(d0[0], d0[1], d0[2], d1[0], d1[1], d1[2], d2[0], d2[1], d2[2])


@wp.kernel
def k_tri(order: wp.array(dtype=int), off: int, tri: wp.array(dtype=wp.vec3i), Dinv: wp.array(dtype=wp.mat22), area: wp.array(dtype=float),
          K: wp.array(dtype=wp.vec3), comp: float, w: wp.array(dtype=float), dt: float, x: wp.array(dtype=wp.vec3)):
    t = order[off + wp.tid()]
    i = tri[t][0]
    j = tri[t][1]
    l = tri[t][2]
    w0 = w[i]
    w1 = w[j]
    w2 = w[l]
    D = Dinv[t]
    A = area[t]
    k = K[t]
    x0 = x[i]
    x1 = x[j]
    x2 = x[l]
    m = solve_axis(x0, x1, x2, D[0, 0], D[1, 0], w0, w1, w2, k[0], comp, A, dt)
    x0 = x0 + wp.vec3(m[0, 0], m[0, 1], m[0, 2])
    x1 = x1 + wp.vec3(m[1, 0], m[1, 1], m[1, 2])
    x2 = x2 + wp.vec3(m[2, 0], m[2, 1], m[2, 2])
    m = solve_axis(x0, x1, x2, D[0, 1], D[1, 1], w0, w1, w2, k[1], comp, A, dt)
    x0 = x0 + wp.vec3(m[0, 0], m[0, 1], m[0, 2])
    x1 = x1 + wp.vec3(m[1, 0], m[1, 1], m[1, 2])
    x2 = x2 + wp.vec3(m[2, 0], m[2, 1], m[2, 2])
    fu = (x1 - x0) * D[0, 0] + (x2 - x0) * D[1, 0]
    fv = (x1 - x0) * D[0, 1] + (x2 - x0) * D[1, 1]
    C = wp.dot(fu, fv)
    g1 = fv * D[0, 0] + fu * D[0, 1]
    g2 = fv * D[1, 0] + fu * D[1, 1]
    g0 = -(g1 + g2)
    ws = w0 * wp.dot(g0, g0) + w1 * wp.dot(g1, g1) + w2 * wp.dot(g2, g2)
    lam = -C / (ws + 1.0 / (k[2] * A * dt * dt))
    x[i] = x0 + g0 * (w0 * lam)
    x[j] = x1 + g1 * (w1 * lam)
    x[l] = x2 + g2 * (w2 * lam)


@wp.kernel
def k_hinge(order: wp.array(dtype=int), off: int, hin: wp.array(dtype=wp.vec4i), rest: wp.array(dtype=float), kb: wp.array(dtype=float),
            w: wp.array(dtype=float), dt: float, x: wp.array(dtype=wp.vec3)):
    h = order[off + wp.tid()]
    q = hin[h]
    x1 = x[q[0]]
    x2 = x[q[1]]
    x3 = x[q[2]]
    x4 = x[q[3]]
    e = x4 - x3
    L = wp.length(e)
    n1 = wp.cross(x1 - x3, x1 - x4)
    n2 = wp.cross(x2 - x4, x2 - x3)
    s1 = wp.dot(n1, n1)
    s2 = wp.dot(n2, n2)
    if L < 1.0e-7 or s1 < 1.0e-18 or s2 < 1.0e-18:
        return
    eh = e / L
    a = n1 / wp.sqrt(s1)
    b = n2 / wp.sqrt(s2)
    th = wp.atan2(wp.dot(wp.cross(a, b), eh), wp.dot(a, b))
    g1 = n1 * (L / s1)
    g2 = n2 * (L / s2)
    g3 = n1 * (wp.dot(x1 - x4, eh) / s1) + n2 * (wp.dot(x2 - x4, eh) / s2)
    g4 = n1 * (-wp.dot(x1 - x3, eh) / s1) + n2 * (-wp.dot(x2 - x3, eh) / s2)
    w1 = w[q[0]]
    w2 = w[q[1]]
    w3 = w[q[2]]
    w4 = w[q[3]]
    ws = w1 * wp.dot(g1, g1) + w2 * wp.dot(g2, g2) + w3 * wp.dot(g3, g3) + w4 * wp.dot(g4, g4)
    if ws < 1.0e-12:
        return
    C = th - rest[h]
    lam = C / (ws + 1.0 / (kb[h] * dt * dt))       # d(theta)/dx = -g (checked numerically in selftest)
    x[q[0]] = x1 + g1 * (w1 * lam)
    x[q[1]] = x2 + g2 * (w2 * lam)
    x[q[2]] = x3 + g3 * (w3 * lam)
    x[q[3]] = x4 + g4 * (w4 * lam)


@wp.kernel
def k_plastic(hin: wp.array(dtype=wp.vec4i), rest: wp.array(dtype=float), x: wp.array(dtype=wp.vec3), yld: float, creep: float, cap: float):
    # fabric memory: a hinge bent past its yield angle keeps part of the crease
    h = wp.tid()
    q = hin[h]
    x1 = x[q[0]]
    x2 = x[q[1]]
    x3 = x[q[2]]
    x4 = x[q[3]]
    e = wp.normalize(x4 - x3)
    a = wp.normalize(wp.cross(x1 - x3, x1 - x4))
    b = wp.normalize(wp.cross(x2 - x4, x2 - x3))
    th = wp.atan2(wp.dot(wp.cross(a, b), e), wp.dot(a, b))
    d = th - rest[h]
    if wp.abs(d) > yld:
        rest[h] = wp.clamp(rest[h] + creep * (d - wp.sign(d) * yld), -cap, cap)


@wp.kernel
def k_collide(mesh: wp.uint64, x: wp.array(dtype=wp.vec3), xp: wp.array(dtype=wp.vec3), w: wp.array(dtype=float), th: wp.array(dtype=float),
              mu: float, dt: float, maxd: float, mask: wp.array(dtype=float)):
    i = wp.tid()
    if w[i] == 0.0 or mask[i] < 0.5:
        return
    p = x[i]
    q = wp.mesh_query_point_sign_normal(mesh, p, maxd)
    if not q.result:
        return
    c = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
    d = p - c
    L = wp.length(d)
    n = wp.vec3(0.0, 0.0, 1.0)
    if L > 1.0e-7:
        n = d * (q.sign / L)
    else:
        n = wp.mesh_eval_face_normal(mesh, q.face)
    s = L * q.sign
    if s < th[i]:
        pen = wp.min(th[i] - s, 0.006)           # limited push per sub-step keeps deep contacts calm
        p = p + n * pen
        vb = wp.mesh_eval_velocity(mesh, q.face, q.u, q.v)
        dp = (p - xp[i]) - vb * dt
        dt_ = dp - n * wp.dot(dp, n)
        l = wp.length(dt_)
        if l > 1.0e-9:
            p = p - dt_ * wp.min(1.0, mu * pen / l)
        x[i] = p


@wp.kernel
def k_belt(mesh: wp.uint64, x: wp.array(dtype=wp.vec3), xp: wp.array(dtype=wp.vec3), w: wp.array(dtype=float), tb: float, reach: float, mu: float, dt: float, mask: wp.array(dtype=float)):
    # belts are open sheets whose face normals point AWAY from the body: cloth in their footprint must stay below them
    i = wp.tid()
    if w[i] == 0.0 or mask[i] < 0.5:
        return
    p = x[i]
    q = wp.mesh_query_point_no_sign(mesh, p, reach)
    if not q.result:
        return
    c = wp.mesh_eval_position(mesh, q.face, q.u, q.v)
    n = wp.mesh_eval_face_normal(mesh, q.face)
    d = p - c
    s = wp.dot(d, n)
    lat = wp.length(d - n * s)
    if lat < 0.0012 and s > -tb:
        pen = wp.min(s + tb, 0.004)
        p = p - n * pen
        vb = wp.mesh_eval_velocity(mesh, q.face, q.u, q.v)
        dp = (p - xp[i]) - vb * dt
        dt_ = dp - n * wp.dot(dp, n)
        l = wp.length(dt_)
        if l > 1.0e-9:
            p = p - dt_ * wp.min(1.0, mu * pen / l)
        x[i] = p


@wp.kernel
def k_self(grid: wp.uint64, x: wp.array(dtype=wp.vec3), xp: wp.array(dtype=wp.vec3), x0: wp.array(dtype=wp.vec3), w: wp.array(dtype=float), r: float, mu: float,
           dx: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    p = x[i]
    acc = wp.vec3(0.0, 0.0, 0.0)
    n = int(0)
    vi = p - xp[i]
    for j in wp.hash_grid_query(grid, p, r):
        if j == i:
            continue
        d = p - x[j]
        L = wp.length(d)
        if L < r and L > 1.0e-7:
            rr = wp.min(r, wp.length(x0[i] - x0[j]) * 0.95)
            if L < rr:
                ws = w[i] + w[j]
                if ws > 0.0:
                    nn = d / L
                    acc = acc + nn * ((rr - L) * w[i] / ws)
                    dv = (x[j] - xp[j]) - vi
                    acc = acc + (dv - nn * wp.dot(dv, nn)) * (mu * 0.5)
                    n += 1
    if n > 0:
        dx[i] = acc * (1.0 / wp.max(1.0, 0.5 * float(n)))
    else:
        dx[i] = wp.vec3(0.0, 0.0, 0.0)


@wp.kernel
def k_apply(x: wp.array(dtype=wp.vec3), dx: wp.array(dtype=wp.vec3), w: wp.array(dtype=float)):
    i = wp.tid()
    if w[i] > 0.0:
        d = dx[i]
        l = wp.length(d)
        if l > 0.003:
            d = d * (0.003 / l)
        x[i] = x[i] + d


@wp.kernel
def k_vel(x: wp.array(dtype=wp.vec3), xp: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), dt: float):
    i = wp.tid()
    v[i] = (x[i] - xp[i]) / dt


@wp.kernel
def k_pin(idx: wp.array(dtype=int), a: wp.array(dtype=wp.vec3), b: wp.array(dtype=wp.vec3), t: float, x: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    x[idx[i]] = a[i] * (1.0 - t) + b[i] * t


@wp.kernel
def k_soft(idx: wp.array(dtype=int), a: wp.array(dtype=wp.vec3), b: wp.array(dtype=wp.vec3), t: float, s: wp.array(dtype=float), x: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    g = a[i] * (1.0 - t) + b[i] * t
    x[idx[i]] = x[idx[i]] + (g - x[idx[i]]) * s[i]


@wp.kernel
def k_lerp(a: wp.array(dtype=wp.vec3), b: wp.array(dtype=wp.vec3), t: float, idt: float, p: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    p[i] = a[i] * (1.0 - t) + b[i] * t
    v[i] = (b[i] - a[i]) * idt


def color(cons, n):
    """greedy vertex-disjoint colouring; returns order, offsets"""
    m = len(cons)
    rng = np.random.default_rng(0)
    col = np.full(m, -1, np.int32)
    used = np.zeros((n,), np.uint64)
    perm = rng.permutation(m)
    c = cons[perm]
    ulist = used
    for a in range(m):
        q = c[a]
        u = 0
        for i in q:
            u |= int(ulist[i])
        k = 0
        while (u >> k) & 1:
            k += 1
        col[perm[a]] = k
        b = np.uint64(1 << k)
        for i in q:
            ulist[i] |= b
    nc = col.max() + 1
    order = np.argsort(col, kind="stable").astype(np.int32)
    off = np.searchsorted(col[order], np.arange(nc + 1)).astype(np.int32)
    return order, off


def hinges(F):
    E = {}
    out = []
    for t, (a, b, c) in enumerate(F):
        for i, j, k in ((a, b, c), (b, c, a), (c, a, b)):
            key = (min(i, j), max(i, j))
            if key in E:
                t2, k2, i2, j2 = E[key]
                # first triangle (i2,j2,k2) keeps edge direction i2->j2
                out.append((k2, k, i2, j2, t2, t))
            else:
                E[key] = (t, k, i, j)
    return np.array(out, np.int64)


class Collider:
    def __init__(self, V, F, dev, mask=None):
        if mask is not None:                             # per cloth vertex: 1 = collides
            self.mask = wp.array(np.asarray(mask, np.float32), dtype=float, device=dev)
        self.V = V                                       # callable frame -> (nv,3) or (T,nv,3) array
        self.F = F
        self.dev = dev
        p0 = self.at(0)
        self.p = wp.array(p0, dtype=wp.vec3, device=dev)
        self.v = wp.zeros(len(p0), dtype=wp.vec3, device=dev)
        self.mesh = wp.Mesh(points=self.p, velocities=self.v, indices=wp.array(F.astype(np.int32).ravel(), dtype=int, device=dev), support_winding_number=False)

    def at(self, f):
        V = self.V(f) if callable(self.V) else self.V[min(f, len(self.V) - 1)]
        return np.ascontiguousarray(V, np.float32)

    def load(self, f0, f1):
        self.a = wp.array(self.at(f0), dtype=wp.vec3, device=self.dev)
        self.b = wp.array(self.at(f1), dtype=wp.vec3, device=self.dev)

    def step(self, t, idt):
        wp.launch(k_lerp, len(self.p), [self.a, self.b, t, idt, self.p, self.v], device=self.dev)
        self.mesh.refit()


class Cloth:
    def __init__(self, V, F, X_rest=None, dirs=None, rho=0.46, ku=1400., kv=1100., ks=90., comp=0.25, bend=4.0e-5, stretch_u=None, stretch_v=None, kmul=None, bmul=None,
                 restang=None, thick=0.004, self_r=0.0045, mass_mul=None, device="cuda:0"):
        """V initial positions, F triangles, X_rest rest shape (default V), dirs per-triangle warp direction (3D, in rest shape).
        stretch_u/v: per-triangle rest scale along warp/weft (1.05 = 5 % extra fabric)."""
        self.dev = device
        X = V if X_rest is None else X_rest
        F = np.asarray(F, np.int32)
        n = len(V)
        a, b, c = X[F[:, 0]], X[F[:, 1]], X[F[:, 2]]
        nrm = np.cross(b - a, c - a)
        A2 = np.linalg.norm(nrm, axis=1)
        nrm /= A2[:, None]
        area = A2 / 2
        if dirs is None:
            dirs = np.tile([0, 0, 1.0], (len(F), 1))
        u = dirs - nrm * (dirs * nrm).sum(1, keepdims=True)
        lu = np.linalg.norm(u, axis=1)
        bad = lu < 1e-4
        u[bad] = (b - a)[bad]
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        v = np.cross(nrm, u)
        su = np.ones(len(F)) if stretch_u is None else stretch_u
        sv = np.ones(len(F)) if stretch_v is None else stretch_v
        D = np.zeros((len(F), 2, 2))
        D[:, 0, 0] = ((b - a) * u).sum(1) * su
        D[:, 1, 0] = ((b - a) * v).sum(1) * sv
        D[:, 0, 1] = ((c - a) * u).sum(1) * su
        D[:, 1, 1] = ((c - a) * v).sum(1) * sv
        Di = np.linalg.inv(D)
        area = np.abs(np.linalg.det(D)) / 2
        self.rest_area = area
        m = np.zeros(n)
        for k in range(3):
            np.add.at(m, F[:, k], area * rho / 3)
        if mass_mul is not None:
            m *= mass_mul
        self.mass = m
        K = np.tile([ku, kv, ks], (len(F), 1)).astype(np.float32)
        if kmul is not None:
            K *= kmul[:, None]
        H = hinges(F)
        L = np.linalg.norm(X[H[:, 2]] - X[H[:, 3]], axis=1)
        kb = bend * 3 * L ** 2 / (area[H[:, 4]] + area[H[:, 5]])
        if bmul is not None:
            kb *= np.maximum(bmul[H[:, 4]], bmul[H[:, 5]])
        rest = np.zeros(len(H)) if restang is None else restang(H, X)
        d = device
        self.n, self.F, self.H = n, F, H
        self.comp = comp
        self.x = wp.array(V.astype(np.float32), dtype=wp.vec3, device=d)
        self.xp = wp.clone(self.x)
        self.v = wp.zeros(n, dtype=wp.vec3, device=d)
        self.dx = wp.zeros(n, dtype=wp.vec3, device=d)
        self.x0 = wp.array(X.astype(np.float32), dtype=wp.vec3, device=d)
        self.w = wp.array((1.0 / m).astype(np.float32), dtype=float, device=d)
        self.tri = wp.array(F, dtype=wp.vec3i, device=d)
        # F[:,a] = sum_b (x_b-x0) * Dinv[b,a]
        self.Di = wp.array(Di.astype(np.float32), dtype=wp.mat22, device=d)
        self.A = wp.array(area.astype(np.float32), dtype=float, device=d)
        self.K = wp.array(K, dtype=wp.vec3, device=d)
        o, self.toff = color(F, n)
        self.tord = wp.array(o, dtype=int, device=d)
        self.hin = wp.array(H[:, :4].astype(np.int32), dtype=wp.vec4i, device=d)
        self.hrest = wp.array(rest.astype(np.float32), dtype=float, device=d)
        self.kb = wp.array(kb.astype(np.float32), dtype=float, device=d)
        o, self.hoff = color(H[:, :4], n)
        self.hord = wp.array(o, dtype=int, device=d)
        self.th = wp.array(np.full(n, thick, np.float32) if np.isscalar(thick) else thick.astype(np.float32), dtype=float, device=d)
        self.one = wp.array(np.ones(n, np.float32), dtype=float, device=d)
        self.r = self_r
        self.grid = wp.HashGrid(160, 160, 160, device=d)
        print("cloth: verts", n, "tris", len(F), "tri colours", len(self.toff) - 1, "hinge colours", len(self.hoff) - 1, "mass kg", round(m.sum(), 2), flush=True)

    def plastic(self, yld=0.12, creep=0.25, cap=1.2):
        wp.launch(k_plastic, len(self.H), [self.hin, self.hrest, self.x, yld, creep, cap], device=self.dev)

    def set_mass(self, idx):                              # kinematic vertices
        w = self.w.numpy()
        w[idx] = 0
        self.w = wp.array(w, dtype=float, device=self.dev)

    def frame(self, f0, f1, colliders=(), belts=(), nsub=30, fps=25., g=(0, 0, -9.81), damp=0.4, mu=0.35, mu_self=0.15, vref=(0, 0, 0), soft=None, self_every=1, iters=1):
        """advance one frame; colliders/belts are Collider objects sampled at frames f0->f1. damp: velocity kept lost per 1/25 s (0..1)."""
        d = self.dev
        T = 1.0 / fps
        dt = T / nsub
        dk = float((1.0 - damp) ** (1.0 / nsub))
        for c in list(colliders) + list(belts):
            c.load(f0, f1)
        sa = None
        if soft is not None:
            idx, a, b, s = soft
            sa = [wp.array(idx.astype(np.int32), dtype=int, device=d), wp.array(a.astype(np.float32), dtype=wp.vec3, device=d), wp.array(b.astype(np.float32), dtype=wp.vec3, device=d),
                  wp.array(s.astype(np.float32), dtype=float, device=d)]
        acc = wp.vec3(*[float(q) for q in g])
        vr = wp.vec3(*[float(q) for q in vref])
        for s in range(nsub):
            t = (s + 1) / nsub
            for c in list(colliders) + list(belts):
                c.step(t, 1.0 / T)
            wp.launch(k_predict, self.n, [self.x, self.v, self.w, acc, dt, dk, vr, self.xp], device=d)
            for _ in range(iters):
                for c in range(len(self.toff) - 1):
                    wp.launch(k_tri, int(self.toff[c + 1] - self.toff[c]), [self.tord, int(self.toff[c]), self.tri, self.Di, self.A, self.K, self.comp, self.w, dt, self.x], device=d)
                for c in range(len(self.hoff) - 1):
                    wp.launch(k_hinge, int(self.hoff[c + 1] - self.hoff[c]), [self.hord, int(self.hoff[c]), self.hin, self.hrest, self.kb, self.w, dt, self.x], device=d)
            if sa is not None:
                wp.launch(k_soft, len(sa[0]), [sa[0], sa[1], sa[2], t, sa[3], self.x], device=d)
            if self.r > 0 and s % self_every == 0:
                self.grid.build(self.x, self.r)
                wp.launch(k_self, self.n, [self.grid.id, self.x, self.xp, self.x0, self.w, self.r, mu_self, self.dx], device=d)
                wp.launch(k_apply, self.n, [self.x, self.dx, self.w], device=d)
            for c in belts:
                wp.launch(k_belt, self.n, [c.mesh.id, self.x, self.xp, self.w, 0.0015, 0.05, mu, dt, getattr(c, "mask", self.one)], device=d)
            for c in colliders:
                wp.launch(k_collide, self.n, [c.mesh.id, self.x, self.xp, self.w, self.th, mu, dt, 0.10, getattr(c, "mask", self.one)], device=d)
            wp.launch(k_vel, self.n, [self.x, self.xp, self.v, dt], device=d)
        return self.x.numpy()


def selftest(device="cuda:0"):
    """hinge gradient sign check + a drape on a sphere"""
    rng = np.random.default_rng(1)

    def th(X):
        x1, x2, x3, x4 = X
        e = x4 - x3
        n1 = np.cross(x1 - x3, x1 - x4)
        n2 = np.cross(x2 - x4, x2 - x3)
        a, b = n1 / np.linalg.norm(n1), n2 / np.linalg.norm(n2)
        eh = e / np.linalg.norm(e)
        return np.arctan2(np.dot(np.cross(a, b), eh), np.dot(a, b)), n1, n2, e

    X = np.array([[0, 1, .3], [0, -1, .2], [-1, 0, 0], [1, 0, 0]], float) + rng.normal(size=(4, 3)) * .1
    t0, n1, n2, e = th(X)
    L = np.linalg.norm(e)
    eh = e / L
    g = np.array([n1 * L / (n1 @ n1), n2 * L / (n2 @ n2), n1 * ((X[0] - X[3]) @ eh) / (n1 @ n1) + n2 * ((X[1] - X[3]) @ eh) / (n2 @ n2),
                  -n1 * ((X[0] - X[2]) @ eh) / (n1 @ n1) - n2 * ((X[1] - X[2]) @ eh) / (n2 @ n2)])
    num = np.zeros((4, 3))
    for i in range(4):
        for j in range(3):
            Y = X.copy()
            Y[i, j] += 1e-6
            num[i, j] = (th(Y)[0] - t0) / 1e-6
    r = (g * num).sum() / (np.linalg.norm(g) * np.linalg.norm(num))
    print("hinge gradient cosine (expect -1):", round(float(r), 5), "ratio", round(float(np.linalg.norm(num) / np.linalg.norm(g)), 5))
    return r


if __name__ == "__main__":
    selftest()
