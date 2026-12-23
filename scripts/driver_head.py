"""What shows between helmet and suit: the knitted hood with its folds, seam and hem, the fold-over collar of the suit with its tab and topstitching, the skin round the eyes, and the
cheek pads in the eye port. Topology is fixed once in the rest pose; every frame is a sparse matrix times the deformed body plus the folds (no GPU needed after the set-up)."""
import numpy as np
from scipy.sparse import coo_matrix, vstack, diags
from scipy.ndimage import map_coordinates
from driver_rig import SC
import driver_belts_mesh as BM

CY = .022                                                      # axis of the neck in the rest body
EDGE = np.array([[-180, 1.4555], [-150, 1.4551], [-120, 1.4499], [-90, 1.4390], [-60, 1.4291], [-30, 1.4234], [0, 1.4212], [30, 1.4234], [60, 1.4291], [90, 1.4390], [120, 1.4499],
                 [150, 1.4551], [180, 1.4555]])                # neck edge of the suit: height in the rest body over the angle (0 front, + right)
SLIM, HOOD, FWD = .0045, .0021, .011                           # neck slimmer under the collar; thickness of the hood; face nearer to the eye port


def sst(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


edge = lambda th: np.interp(th, EDGE[:, 0], EDGE[:, 1]) * SC
top = lambda th: .0205 - .0025 * np.cos(np.radians(th)) + .0008 * np.sin(np.radians(2 * th + 40)) + .0005 * np.sin(np.radians(5 * th))


def face(z):
    """share of the forward shift over the height z / SC: whole face up to the brows, not the neck, not the forehead (it would touch the inner shell)"""
    return sst(1.465, 1.525, z) * (1 - .92 * sst(1.584, 1.612, z))


def loop_sub(F, n):
    """one step of Loop subdivision: matrix and finer faces"""
    h = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    opp = np.concatenate([F[:, 2], F[:, 0], F[:, 1]])
    U, inv, cnt = np.unique(np.sort(h, 1), axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    ne, full = len(U), cnt == 2
    k = full[inv]
    w = np.where(full, .375, .5)
    E = coo_matrix((np.r_[w, w, np.full(k.sum(), .125)], (np.r_[np.arange(ne), np.arange(ne), inv[k]], np.r_[U[:, 0], U[:, 1], opp[k]])), shape=(ne, n))
    deg = np.bincount(U.ravel(), minlength=n).astype(float)
    rim = np.zeros(n, bool)
    rim[U[~full].ravel()] = True
    beta = np.where(deg == 3, 3 / 16, 3 / (8 * np.maximum(deg, 1)))
    i, j = np.r_[U[:, 0], U[:, 1]], np.r_[U[:, 1], U[:, 0]]
    a, b = ~rim[i], np.tile(~full, 2) & rim[i]
    V = coo_matrix((np.r_[beta[i[a]], np.full(b.sum(), .125), np.where(rim, .75, 1 - deg * beta)], (np.r_[i[a], i[b], np.arange(n)], np.r_[j[a], j[b], np.arange(n)])), shape=(n, n))
    M = vstack([V, E]).tocsr()
    M = (diags(1 / np.asarray(M.sum(1)).ravel()) @ M).tocsr()
    m = len(F)
    x, y, z = n + inv[:m], n + inv[m:2 * m], n + inv[2 * m:]
    return M, np.concatenate([np.c_[F[:, 0], x, z], np.c_[F[:, 1], y, x], np.c_[F[:, 2], z, y], np.c_[x, y, z]])


def clip(F, f, M):
    """part of the surface with f > 0, cut exactly along f = 0 -> matrix with the new points, faces, ordered rim"""
    s = f > 0
    k = s[F].sum(1)
    new, rows, out, rim = {}, [], [], {}

    def cut(a, b):
        if (a, b) not in new:
            new[a, b] = M.shape[0] + len(rows)
            rows.append((a, b, f[a] / (f[a] - f[b])))
        return new[a, b]
    for t in F[(k == 1) | (k == 2)]:
        ins = s[t]
        i = int(np.argmax(ins)) if ins.sum() == 1 else int(np.argmin(ins))
        a, b, c = t[i], t[(i + 1) % 3], t[(i + 2) % 3]
        if ins.sum() == 1:
            p, q = cut(a, b), cut(a, c)
            out.append((a, p, q))
            rim[p] = q
        else:
            p, q = cut(b, a), cut(c, a)
            out += [(p, b, c), (p, c, q)]
            rim[q] = p
    r = np.array(rows)
    n = np.arange(len(r))
    A = coo_matrix((np.r_[1 - r[:, 2], r[:, 2]], (np.r_[n, n], np.r_[r[:, 0], r[:, 1]].astype(int))), shape=(len(r), M.shape[0])).tocsr()
    loops, left = [], set(rim)
    while left:
        a = left.pop()
        q = [a]
        while rim.get(q[-1]) in left:
            q.append(rim[q[-1]])
            left.discard(q[-1])
        loops.append(q)
    return vstack([M, A @ M]).tocsr(), np.concatenate([F[k == 3], np.array(out)]), np.array(max(loops, key=len))


def stitch_faces(n, rings=5, sides=5):
    b = np.array([q for a in range(rings - 1) for c in range(sides) for i, j in [(a * sides + c, a * sides + (c + 1) % sides)] for q in ((i, j, i + sides), (j, j + sides, i + sides))])
    return (b[None] + (np.arange(n) * rings * sides)[:, None, None]).reshape(-1, 3)


def stitches(P, N, n, L=.0024, r=.00030, lift=.00012):
    """n stitches of thread along the line P with surface normals N"""
    q = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    ip = lambda A, x: np.stack([np.interp(x, q, A[:, i]) for i in range(3)], -1)
    un = lambda v: v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)
    u = (np.arange(n) + .5) / n * q[-1]
    c, m = ip(P, u), ip(N, u)
    t = un(ip(P, np.minimum(u + L / 2, q[-1])) - ip(P, np.maximum(u - L / 2, 0)))
    m = un(m - t * (m * t).sum(1, keepdims=True))
    b = np.cross(t, m)
    a, k, dip = np.array([-1, -.72, 0, .72, 1]) * L / 2, np.array([.2, .85, 1, .85, .2]) * r, lift + np.array([-.9, -.2, 0, -.2, -.9]) * r
    ph = np.arange(5) * 2 * np.pi / 5
    V = c[:, None, None] + t[:, None, None] * a[None, :, None, None] + m[:, None, None] * (dip[None, :, None, None] + k[None, :, None, None] * np.cos(ph)[None, None, :, None]) + b[:, None, None] * (k[None, :, None, None] * np.sin(ph)[None, None, :, None])
    return V.reshape(-1, 3), stitch_faces(n)


def crest(d, w):
    return 1 / np.cosh(d / w) ** 2 - .32 / np.cosh((d - 1.7 * w) / w) ** 2


class Head:
    NT, NH, H0, H1 = 144, 15, -.012, .023

    def __init__(s, E, restraint, st):
        import driver_sim as DS
        from driver_contact import Mesh
        from driver_belts import Ray
        V0, F0, _ = DS.load_body()
        V0 = V0.astype(float)
        ok = (V0[:, 2] > 1.375 * SC) & (np.abs(V0[:, 0]) < .118)
        f = F0[ok[F0].all(1)]
        s.hu, i = np.unique(f, return_inverse=True)
        from driver_finish import lap
        s.Lc = lap(i.reshape(-1, 3), len(s.hu))
        t_, h_ = s.polar(V0[s.hu])
        s.bw = (sst(112, 62, np.abs(t_)) * sst(.008, .020, h_) * sst(.118, .088, h_))[:, None]      # where the knit hangs free between chin and collar
        s.Fc = i.reshape(-1, 3)
        A, f = loop_sub(i.reshape(-1, 3), len(s.hu))
        B, f = loop_sub(f, A.shape[0])
        M = (B @ A).tocsr()
        R0 = V0[s.hu]
        R = M @ R0
        # ---- hood: one clean oval opening round both eyes
        eye = E.eyes()
        c = (eye["R"] + eye["L"]) / 2
        oval = lambda R: (np.hypot((R[:, 0] - c[0]) / .062, (R[:, 2] - c[2] + .002) / .0265), R[:, 1] > c[1] - .030)
        q, front = oval(R)
        M1, f1, rim = clip(f, np.where(front, q - 1, 1.0), M)
        R1 = M1 @ R0
        th, h = s.polar(R1)
        keep = (h > -.009) & ((h < .095) | (R1[:, 1] > .030))
        f1 = f1[keep[f1].all(1)]
        u, i = np.unique(np.r_[f1.ravel(), rim], return_inverse=True)
        s.f, s.rim = i[:f1.size].reshape(-1, 3), i[f1.size:]
        s.M, R1, th, h = M1[u], R1[u], th[u], h[u]
        s.slim = SLIM * sst(-.022, -.012, h) * sst(.060, .034, h)
        s.wf = face(R1[:, 2] / SC)
        s.neck = np.where(h < .050)[0]
        # soft folds of the knit where the neck bends: height over the neck edge, amplitude, width, centre angle, half span, tilt
        fold = np.zeros(len(h))
        dth = lambda a: (th - a + 180) % 360 - 180
        for h0, a, w, tc, sp, ti in ((.0255, .0022, .0030, 74, 80, .0030), (.0320, .0027, .0034, 112, 74, -.0040), (.0390, .0023, .0032, 58, 78, .0050), (.0465, .0027, .0038, 98, 84, -.0030), (.0560, .0024, .0040, 66, 84, .0040),
                                     (.0245, .0023, .0030, -80, 78, -.0030), (.0325, .0025, .0034, -108, 74, .0040), (.0400, .0024, .0033, -60, 80, -.0040), (.0480, .0026, .0038, -96, 84, .0020), (.0215, .0024, .0032, 8, 46, .0020),
                                     (.0285, .0026, .0036, -10, 52, -.0020), (.0290, .0020, .0036, 172, 60, .0030), (.0400, .0022, .0040, -176, 66, -.0030)):
            d = h - h0 - ti * np.sin(np.radians(dth(tc))) - .0011 * np.sin(np.radians(3.1 * th + 57 * h0 * 1000))
            fold += a * np.cos(np.pi / 2 * np.clip(np.abs(dth(tc)) / sp, 0, 1)) ** 1.2 * crest(d, 1.3 * w)
        fold *= .55
        r_ = np.random.default_rng(17)                         # gathered into the collar: single folds of different length and lean, no two at the same distance
        a0 = -134.0
        while a0 < 134:
            a0 += r_.uniform(7, 19)
            L, lean, a, w = r_.uniform(.018, .050), r_.uniform(-24, 24), r_.uniform(.0009, .0030), r_.uniform(.0026, .0050)
            t = (h - top(th) + .002) / L
            d = np.radians(dth(a0 + lean * np.clip(t, 0, 1.2) + 5 * np.sin(5 * t + a0))) * .060
            fold += a * np.clip(1 - np.clip(t, 0, 1), 0, 1) ** .7 * (t > -.4) * crest(d, w * (1 + .8 * np.clip(t, 0, 1)))
        for t0, h0, t1, h1, a, w in ((128, .054, 52, .024, .0024, .0046), (-124, .056, -50, .026, .0022, .0046), (150, .030, 96, .050, .0018, .0040)):      # pulled from the jaw towards the front of the collar
            r_ = .060
            p0, p1 = np.array([np.radians(t0) * r_, h0]), np.array([np.radians(t1) * r_, h1])
            e = (p1 - p0) / np.linalg.norm(p1 - p0)
            x, y = np.radians(th) * r_ - p0[0], h - p0[1]
            t = (x * e[0] + y * e[1]) / np.linalg.norm(p1 - p0)
            fold += a * np.sin(np.pi * np.clip(t, 0, 1)) ** .7 * crest(x * e[1] - y * e[0], w)
        T = top(th)                                            # the loose knit bunches and rolls over the edge of the collar
        roll = .0038 * sst(-.0010, .0050, h - T) * sst(.0170, .0070, h - T) * (1 + .40 * np.sin(np.radians(3 * th + 25)) + .25 * np.sin(np.radians(7 * th + 80)))
        s.fold = (np.maximum(1.75 * fold, -.0014) + roll) * sst(.010, .019, h) * sst(.085, .060, h)
        s.seam = np.zeros(len(h))
        for a in (98, -98):                                    # flatlock seam down each side of the neck
            s.seam += .00080 * sst(.0040, .0020, np.abs(np.radians(dth(a)) * .060)) * (h < .080)
        s.th, s.h = th, h
        near = lambda a, b: int((((dth(a)) * np.pi / 180 * .06) ** 2 + (h - b) ** 2).argmin())
        s.sect = np.arange(-180, 180, 45)
        s.pair = np.array([[near(a, .026), near(a, .060)] for a in s.sect])
        s.len0 = np.linalg.norm(R1[s.pair[:, 0]] - R1[s.pair[:, 1]], axis=1)
        s.sline = {a: [near(a, b) for b in np.linspace(.012, .056, 24)] for a in (98, -98)}
        # ---- skin round the eyes
        fs = f[(front & (q < 1.7))[f].all(1)]
        u, i = np.unique(fs, return_inverse=True)
        s.fs, s.Ms, s.wfs = i.reshape(-1, 3), M[u], face(R[u][:, 2] / SC)
        # ---- lattice on the neck that carries the collar
        tt, hh = np.linspace(-180, 180, s.NT, endpoint=False), np.linspace(s.H0, s.H1, s.NH)
        ray, m = Ray(R, f), Mesh(R, f, False)
        r = np.zeros((s.NT, s.NH))
        d = np.stack([np.sin(np.radians(tt)), np.cos(np.radians(tt)), 0 * tt], 1)
        for j, b in enumerate(hh):
            r[:, j] = ray(np.c_[np.zeros(s.NT), np.full(s.NT, CY), edge(tt) + b], d)
            if j:
                r[:, j] = np.clip(r[:, j], r[:, j - 1] - .003, r[:, j - 1] + .0022)
        P = np.stack([r * d[:, :1], CY + r * d[:, 1:2], edge(tt)[:, None] + hh[None]], -1).reshape(-1, 3)
        _, q, k = m.dist(P, .05)
        a, b, c = (R[f[k, i]] for i in range(3))
        v0, v1, v2 = b - a, c - a, q - a
        d00, d01, d11, d20, d21 = ((x * y).sum(1) for x, y in ((v0, v0), (v0, v1), (v1, v1), (v2, v0), (v2, v1)))
        g = d00 * d11 - d01 * d01 + 1e-18
        v, w = (d11 * d20 - d01 * d21) / g, (d00 * d21 - d01 * d20) / g
        n = np.arange(len(P))
        G = coo_matrix((np.r_[1 - v - w, v, w], (np.r_[n, n, n], np.r_[f[k, 0], f[k, 1], f[k, 2]])), shape=(len(P), M.shape[0])).tocsr()
        s.G = (G @ M).tocsr()
        # ---- cloth of the suit that disappears between the two layers of the collar
        g = np.load("driver/garment.npz")
        X, reg = g["X"].astype(float), g["reg"]
        t_, h_ = s.polar(X)
        s.sv = np.where((reg < 2) & (h_ > -.0135) & (np.abs(X[:, 0]) < .125) & (X[:, 2] / SC > 1.39))[0]
        s.st, s.sh = t_[s.sv], np.minimum(h_[s.sv], top(t_[s.sv]) - .005)
        s.sw = sst(-.0135, -.0050, h_[s.sv])[:, None]
        # ---- free radius inside the restraint, seen from the neck (restraint frame)
        s.sign = 1.0
        P, N = s.lattice(st["body"])
        s.sign = np.sign((N * (P - P.mean((0, 1)))).sum())
        Y = st["hans"]
        q = (P.reshape(-1, 3) - Y[:, 3]) @ Y[:, :3]
        s.cen, s.z0 = q[:, :2].mean(0), q[:, 2].min() - .02
        a, z = np.radians(np.arange(0, 360, 3)), s.z0 + np.arange(45) * .003
        A_, Z_ = np.meshgrid(a, z, indexing="ij")
        t = Ray(np.asarray(restraint[0], float), restraint[1])(np.c_[np.full(A_.size, s.cen[0]), np.full(A_.size, s.cen[1]), Z_.ravel()], np.c_[np.cos(A_.ravel()), np.sin(A_.ravel()), np.zeros(A_.size)])
        t = np.minimum(t, .13).reshape(A_.shape)
        t = np.minimum(np.minimum(t, np.roll(t, 1, 0)), np.roll(t, -1, 0))
        s.free = np.concatenate([t, t[:1]])
        print("hood", len(s.f), "faces, skin", len(s.fs), "rim", len(s.rim), "| free radius inside the restraint mm, min", round(float(s.free.min() * 1000), 1), "neck lattice radius max", round(float(np.linalg.norm(q[:, :2] - s.cen, axis=1).max() * 1000), 1), flush=True)

    @staticmethod
    def polar(R):
        th = np.degrees(np.arctan2(R[:, 0], R[:, 1] - CY))
        return th, R[:, 2] - edge(th)

    def fit(s, P, Y, gap):
        """nothing of hood or collar enters the restraint: points beyond its inner face are drawn in towards the neck"""
        q = (P.reshape(-1, 3) - Y[:, 3]) @ Y[:, :3]
        d = q[:, :2] - s.cen
        r = np.linalg.norm(d, axis=1) + 1e-9
        a = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 360
        z = (q[:, 2] - s.z0) / .003
        lim = map_coordinates(s.free, [a / 3, np.clip(z, 0, s.free.shape[1] - 1)], order=1) - gap
        k = np.where((z > 0) & (z < s.free.shape[1] - 1), np.minimum(lim / r, 1), 1)
        q[:, :2] = s.cen + d * k[:, None]
        return (q @ Y[:, :3].T + Y[:, 3]).reshape(P.shape)

    def lattice(s, body):
        P = (s.G @ body[s.hu].astype(float)).reshape(s.NT, s.NH, 3)
        for _ in range(6):
            P = .5 * P + .25 * (np.roll(P, 1, 0) + np.roll(P, -1, 0))
        P[:, 1:-1] = .5 * P[:, 1:-1] + .25 * (P[:, :-2] + P[:, 2:])
        N = np.cross(np.roll(P, -1, 0) - np.roll(P, 1, 0), np.gradient(P, axis=1)) * s.sign
        for _ in range(3):
            N = .5 * N + .25 * (np.roll(N, 1, 0) + np.roll(N, -1, 0))
        return P, N / np.linalg.norm(N, axis=2, keepdims=True)

    def at(s, PN, th, h, off):
        """points over the neck: angle, height over the neck edge, distance from the (slimmed) neck"""
        th, h, off = np.broadcast_arrays(np.asarray(th, float), h, off)
        i, j = ((th + 180) % 360) / 360 * s.NT, np.clip((h - s.H0) / (s.H1 - s.H0) * (s.NH - 1), 0, s.NH - 1)
        o = []
        for A in PN:
            A = np.concatenate([A, A[:1]])
            o.append(np.stack([map_coordinates(A[..., k], [i, j], order=1) for k in range(3)], -1))
        sl = SLIM * sst(-.022, -.012, h) * sst(.060, .034, h)
        return o[0] + o[1] * (off - sl)[..., None], o[1]

    def tuck(s, X, body):
        PN = s.lattice(body)
        q, _ = s.at(PN, s.st, s.sh, .0050)
        X = X.copy()
        X[s.sv] = X[s.sv] * (1 - s.sw) + q * s.sw
        return X

    def bridge(s, B):
        """the knit does not follow the throat into the corner under the jaw: it spans from the chin to the collar like a membrane"""
        from driver_extras import vnormals
        X = B.copy()
        for _ in range(70):
            X = X + s.bw * (s.Lc @ X - X)
        N = vnormals(B, s.Fc)
        X = B + N * np.maximum(((X - B) * N).sum(1, keepdims=True), 0)
        for _ in range(8):
            X = X + .8 * s.bw * (s.Lc @ X - X)
        return X

    def strap(s, K):
        """chin strap in the helmet frame, K = hood there: from both sides of the helmet into the corner between throat and jaw; double D-ring on the right, loose end hanging from it"""
        from driver_belts import Ray
        from driver_extras import tube
        from scipy.spatial import ConvexHull
        cor = K[(np.abs(s.th) < 10) & (s.h > .021) & (s.h < .031)].mean(0)[1:]      # where the throat turns into the underside of the jaw
        anc = np.array([.016, .135])
        d2 = np.r_[0, cor - anc] / np.linalg.norm(cor - anc)
        nr, x = np.cross([1.0, 0, 0], d2), np.array([1.0, 0, 0])
        o = np.r_[0, anc + .30 * (cor - anc)]
        psi = np.radians(np.linspace(-62, 242, 153))
        d = np.cos(psi)[:, None] * x + np.sin(psi)[:, None] * d2
        ray, G, rr = Ray(K, s.f), [], []
        for y in np.linspace(-.0095, .0095, 7):
            r = ray(np.tile(o + nr * y, (len(psi), 1)), d)
            ok = (r > .02) & (r < .14)
            r = np.interp(psi, psi[ok], r[ok])
            c = np.c_[r * np.cos(psi), r * np.sin(psi)]
            h = c[ConvexHull(c).vertices]                      # taut: it bridges every hollow
            f = np.roll(h, -1, 0) - h
            u = np.stack([np.cos(psi), np.sin(psi)], 1)
            k = u[:, :1] * f[None, :, 1] - u[:, 1:] * f[None, :, 0]
            t = (h[:, 0] * f[:, 1] - h[:, 1] * f[:, 0])[None] / np.where(np.abs(k) < 1e-12, 1e-12, k)
            p = u[:, None] * t[..., None] - h[None]
            v = (p * f[None]).sum(2) / (f * f).sum(1)[None]
            r = np.where((t > 0) & (v >= -1e-6) & (v <= 1 + 1e-6), t, 0).max(1)
            rr.append(r)
        r = np.array(rr)
        r = np.maximum(r, r.mean(0) - .001)                    # stiff webbing: hardly any twist over its width
        for _ in range(5):
            r[:, 1:-1] = .5 * r[:, 1:-1] + .25 * (r[:, :-2] + r[:, 2:])
        G = np.array([o + nr * y + d * (r[k] - .0016)[:, None] for k, y in enumerate(np.linspace(-.0095, .0095, 7))])      # pulled 1.6 mm into the knit
        s.sp = dict(o=o, nr=nr, d2=d2, psi=psi, r=r.mean(0) - .0016 - .0014)
        n = BM.normals(G)
        n *= np.sign((n * (G - o)).sum())
        out = {"Chinstrap": BM.solid_uv(G, .0021)}
        i = int(np.argmin(np.abs(G[3, :76, 2] - .064)))        # just below the rim of the helmet, on the side of the lens
        p, t, m = G[3, i], G[3, i + 2] - G[3, i - 2], n[3, i]
        t /= np.linalg.norm(t)
        b = np.cross(m, t)
        vs, fs = [], []
        for k in (0, 1):
            c, a = p + m * (.0030 + .0024 * k) + t * (.0050 * k), np.radians(16 + 12 * k)
            tt, mm = t * np.cos(a) + m * np.sin(a), m * np.cos(a) - t * np.sin(a)
            u = np.linspace(-np.pi / 2, np.pi / 2, 25)
            q = np.concatenate([np.c_[.0142 * np.sin(u), .0140 * np.cos(u)], np.c_[np.linspace(.0142, -.0142, 11)[1:], np.zeros(10)]])
            P = c + b * q[:, :1] + tt * q[:, 1:]
            v, f = tube(np.concatenate([P, P[1:3]]), .0015, 10, mm)
            fs.append(f + sum(map(len, vs)))
            vs.append(v)
        out["Chinstrap_ring"] = (np.concatenate(vs), np.concatenate(fs), None)
        w, e = np.linspace(0, 1, 16)[None, :, None], np.linspace(-.5, .5, 7)[:, None, None] * .0185
        dn = np.array([.10, -.20, -1.0]) - m * (np.array([.10, -.20, -1.0]) @ m) * .7
        dn /= np.linalg.norm(dn)
        g = p + m * (.0085 + .0060 * np.sin(np.pi * .75 * w)) + dn * (.027 * w - .004) + b * (e + .0045 * w ** 2)
        out["Chinstrap_end"] = BM.solid_uv(g, .0020)
        print("chin strap: corner of throat and jaw at y z", cor.round(3), "ring at", p.round(3), flush=True)
        return out

    def pinch(s, K):
        """the strap presses the knit in"""
        q = K - s.sp["o"]
        a, b, c = q[:, 0], q @ s.sp["d2"], q @ s.sp["nr"]
        r, ps = np.hypot(a, b) + 1e-9, np.arctan2(b, a)
        ps = np.where(ps < -np.pi / 2, ps + 2 * np.pi, ps)
        w = sst(.0290, .0125, np.abs(c)) * (s.h < .120)
        lim = np.interp(ps, s.sp["psi"], s.sp["r"]) + .25 * np.maximum(np.abs(c) - .0095, 0)
        k = np.where(r > lim, 1 - w * (1 - lim / r), 1)
        return s.sp["o"] + (a * k)[:, None] * [1.0, 0, 0] + (b * k)[:, None] * s.sp["d2"] + c[:, None] * s.sp["nr"]

    def __call__(s, st):
        from driver_extras import vnormals, tube
        B, Y = st["body"][s.hu].astype(float), st["hans"]
        fwd = st["helmet"][:, :3] @ np.array([0, FWD, 0])
        X = s.M @ s.bridge(B)
        N = vnormals(X, s.f)
        gain = np.clip(1 + 3.0 * (1 - np.linalg.norm(X[s.pair[:, 0]] - X[s.pair[:, 1]], axis=1) / s.len0), .75, 2.0)
        k = np.interp(s.th, np.r_[s.sect, 180], np.r_[gain, gain[0]])
        T = top(s.th)
        off = s.seam + s.fold * k
        off = np.where(s.h < T + .012, np.minimum(off, .0012 + .75 * np.maximum(s.h - T, 0)), off)      # the hem stays inside the collar
        V = X + N * (HOOD - s.slim + off)[:, None] + s.wf[:, None] * fwd
        H = st["helmet"]
        if not hasattr(s, "chin"):
            X0 = s.M @ B
            s.chin = s.strap((X0 + vnormals(X0, s.f) * HOOD + s.wf[:, None] * fwd - H[:, 3]) @ H[:, :3])
        V = s.pinch((V - H[:, 3]) @ H[:, :3]) @ H[:, :3].T + H[:, 3]
        V[s.neck] = s.fit(V[s.neck], Y, .0028)
        o = {"Balaclava": (V, s.f, None)}
        for k, (v, f, uv) in s.chin.items():
            o[k] = (v @ st["helmet"][:, :3].T + st["helmet"][:, 3], f, uv)
        P = V[s.rim]
        for _ in range(4):
            P = .5 * P + .25 * (np.roll(P, 1, 0) + np.roll(P, -1, 0))
        P = P[::2] + N[s.rim][::2] * .0005
        o["Hood_hem"] = (*tube(np.concatenate([P, P[:2]]), .0013, 8), None)
        Nv = vnormals(V, s.f)
        sv, sf = [], []
        for a, sg in ((98, 1), (98, -1), (-98, 1), (-98, -1)):
            p, n = V[s.sline[a]], Nv[s.sline[a]]
            for _ in range(2):
                p[1:-1] = .5 * p[1:-1] + .25 * (p[:-2] + p[2:])
            t = np.gradient(p, axis=0)
            b = np.cross(n, t)
            b /= np.linalg.norm(b, axis=1, keepdims=True)
            v, f = stitches(p + b * sg * .0016, n, 14, .0022, .00034, .0008)
            sf.append(f + sum(map(len, sv)))
            sv.append(v)
        Xs = s.Ms @ B
        o["Skin"] = (Xs + s.wfs[:, None] * fwd, s.fs, None)
        # ---- collar: a folded band, the outer layer flares a little over the neck edge of the suit
        PN = s.lattice(st["body"])
        th = np.linspace(-180, 180, s.NT + 1)[:, None]
        T = top(th)
        wob = .0005 * np.sin(np.radians(3 * th + 60)) + .0004 * np.sin(np.radians(7 * th))
        prof = [(-.0070 + 0 * T, .0031), (0 * T, .0031), (.5 * T, .0031), (T - .0022, .0031), (T - .0009, .0035), (T - .0002, .0042), (T, .0049), (T - .0002, .0056), (T - .0009, .0063), (T - .0022, .0067), (T - .0055, .0068), (.55 * T, .0067),
                (.25 * T, .0068), (0 * T, .0073), (-.0035 + 0 * T, .0080), (-.0062 + 0 * T, .0087)]
        hh, oo = np.concatenate([a for a, _ in prof], 1), np.array([b for _, b in prof])[None] + wob * (np.arange(len(prof)) > 5)[None]
        g, _ = s.at(PN, th, hh, oo)
        o["Collar"] = BM.solid_uv(s.fit(g, Y, .0013), .0009)
        rows = []
        for dn in (.0032, .0062):
            p, n = s.at(PN, th[:, 0], T[:, 0] - dn, .0068 + wob[:, 0] + .00045)
            rows.append(stitches(s.fit(p, Y, .0005), n, 126))
        p, n = s.at(PN, th[:, 0], -.0030 + 0 * th[:, 0], .0079 + wob[:, 0] + .00045)
        rows.append(stitches(s.fit(p, Y, .0005), n, 126))
        # ---- tab: closes from the left over the front to the right, rounded end, box of topstitching
        a = np.linspace(-34, 56, 60)[:, None]
        v = np.linspace(-1, 1, 11)[None]
        e = np.clip((56 - a) / 9.0, 0, 1)
        half = .0074 * np.sqrt(np.clip(1 - (1 - e) ** 2, .02, 1))
        g, n = s.at(PN, a, .47 * top(a) + v * half, .0068 + .0020 + .0006 * (1 - v ** 2))
        g = s.fit(g, Y, .0004)
        o["Collar_tab"] = BM.solid_uv(g, .0019)
        for w in (-.70, .70):
            p, m = s.at(PN, a[2:-6, 0], .47 * top(a[2:-6, 0]) + w * half[2:-6, 0], .0068 + .0020 + .0004 + .00095)
            rows.append(stitches(s.fit(p, Y, .0002), m, 26))
        sv, sf = [], []
        for x, f in rows:
            sf.append(f + sum(map(len, sv)))
            sv.append(x)
        o["Collar_stitch"] = (np.concatenate(sv), np.concatenate(sf), None)
        return o


def cheek(sg):
    """bolster between helmet shell and cheek, and the piping round its inner panel (helmet frame)"""
    a_, ri, ro = np.radians([36, 48, 60, 72, 84]), np.array([.112, .103, .092, .082, .0790]), np.array([.120, .1135, .108, .107, .107])

    def at(X, Y, Z):
        a = np.radians(67 + 19 * X)
        r = np.interp(a, a_, ri) * (1 - Y) / 2 + np.interp(a, a_, ro) * (1 + Y) / 2
        return np.stack([sg * r * np.sin(a), .02 + r * np.cos(a), .150 + .0365 * Z - .002 * X], -1)
    p = lambda c, e=2 / 4.2: np.sign(c) * np.abs(c) ** e
    nu, nv = 72, 37
    U, W = np.meshgrid(np.linspace(-np.pi, np.pi, nu, endpoint=False), np.linspace(-np.pi / 2, np.pi / 2, nv))
    V = at(p(np.cos(W)) * p(np.cos(U)), p(np.cos(W)) * p(np.sin(U)), p(np.sin(W))).reshape(-1, 3)
    F = np.array([q for i in range(nv - 1) for j in range(nu) for a, b in [(i * nu + j, i * nu + (j + 1) % nu)] for q in ((a, b, b + nu), (a, b + nu, a + nu))])
    c = V.mean(0)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    if (fn * (V[F].mean(1) - c)).sum() < 0:
        F = F[:, ::-1]
    f = np.linspace(-np.pi, np.pi, 121)
    from driver_extras import tube
    return (V, F, None), (*tube(at(p(np.cos(f)), -.25 + 0 * f, p(np.sin(f))), .0011, 8), None)
