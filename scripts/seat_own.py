"""Our own racing bucket seat, driver and passenger.
Everything is generated here: a carbon shell with a rolled edge, a suede cover pulled over that edge and sewn down under a leather strip, foam pads with seams (the driver's are moulded
to his body over the whole film, data/seat_fit.npz), belt slots with frames, floor brackets, lap belt ends.
Run on a finished scene:  blender -b SCENE.blend -P scripts/seat_own.py -- out=NEW.blend [fit=data/seat_fit.npz]
Car frame in metres: x right, y forward, z up. K = cross-sections from the front edge over the hip to the head: centre line of the shell (y, z), top of the side wall (y, z), half width at the floor, half width at the top, squareness."""
import bpy, bmesh, sys, os, math, time, numpy as np
from mathutils import Vector as V, Matrix
from mathutils.geometry import delaunay_2d_cdt
from mathutils.kdtree import KDTree
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import cockpit_geo as G
K = np.array([(.470, .187, .468, .209, .196, .206, 2.6), (.440, .180, .441, .245, .203, .216, 3.0), (.380, .171, .386, .285, .219, .224, 3.8), (.300, .1645, .312, .310, .2305, .2270, 4.4), (.220, .159, .244, .321, .2308, .2268, 4.6), (.150, .156, .186, .330, .2260, .2262, 4.6), (.100, .160, .146, .343, .2175, .2255, 4.6),
    (.062, .178, .116, .362, .212, .2250, 4.4), (.034, .212, .094, .388, .210, .2250, 4.2), (.010, .262, .074, .422, .208, .2245, 4.0), (-.014, .322, .054, .462, .206, .2240, 3.8), (-.056, .400, .032, .512, .204, .2280, 3.6), (-.098, .490, .012, .565, .200, .2410, 3.6), (-.130, .580, -.002, .618, .196, .258, 3.9),
    (-.157, .660, -.010, .668, .190, .272, 4.6), (-.180, .730, -.024, .721, .182, .268, 5.6), (-.195, .790, -.066, .785, .172, .212, 5.6), (-.203, .850, -.112, .848, .148, .154, 4.4), (-.207, .905, -.146, .905, .112, .102, 3.4), (-.209, .948, -.172, .950, .070, .060, 2.6)])
TH, COV, RHO = .0036, .0028, .0105
sm = lambda a, b, u: (lambda k: k*k*(3 - 2*k))(np.clip((u - a)/(b - a), 0, 1)); unit = lambda a: a/np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
def nspline(x, y):
    n = len(x); h = np.diff(x); A = np.eye(n); B = np.zeros_like(y)
    for i in range(1, n - 1): A[i, i-1:i+2] = h[i-1], 2*(h[i-1] + h[i]), h[i]; B[i] = 6*((y[i+1] - y[i])/h[i] - (y[i] - y[i-1])/h[i-1])
    M = np.linalg.solve(A, B)
    def f(q): i = np.clip(np.searchsorted(x, q) - 1, 0, n - 2); a, b, hh = ((x[i+1] - q)/h[i])[:, None], ((q - x[i])/h[i])[:, None], (h[i]**2)[:, None]; return a*y[i] + b*y[i+1] + ((a**3 - a)*M[i] + (b**3 - b)*M[i+1])*hh/6
    return f
class Shape:
    """the inside face of the shell on a fine grid; s = -1..1 across (1 = top of the side wall), t = 0..1 from the front edge to the head"""
    def __init__(o, K, nt=760, ns=240):
        c, e = K[:, :2], K[:, 2:4]; L = .6*np.linalg.norm(np.diff(c, axis=0), axis=1) + .4*np.linalg.norm(np.diff(e, axis=0), axis=1); x = np.r_[0, np.cumsum(L)]; o.len = x[-1]; T = np.linspace(0, 1, nt); Q = nspline(x/x[-1], K)(T); a = (1 - np.cos(np.linspace(0, np.pi, 480)))/2*np.pi/2; P = np.empty((nt, ns, 3)); o.half = np.empty(nt); S = np.linspace(0, 1, ns)
        for i, (cy, cz, ey, ez, W, We, p) in enumerate(Q):
            H = math.hypot(ey - cy, ez - cz); dy, dz = (ey - cy)/H, (ez - cz)/H; sx, m = np.sin(a)**(2/p), 1 - np.cos(a)**(2/p); X, m_ = W*sx + (We - W)*m**1.6, H*m; q = np.r_[0, np.cumsum(np.hypot(np.diff(X), np.diff(m_)))]; o.half[i] = q[-1]; X, m_ = np.interp(S*q[-1], q, X), np.interp(S*q[-1], q, m_); P[i] = np.stack([X, cy + dy*m_, cz + dz*m_], 1)
        o.P = np.concatenate([P[:, :0:-1]*[-1, 1, 1], P], 1); o.nt, o.nc = o.P.shape[:2]; o.normals()
    def normals(o):
        N = unit(np.cross(np.gradient(o.P, axis=1), np.gradient(o.P, axis=0))); c = o.nc//2; o.N = N if N[o.nt//4, c, 2] > 0 else -N
    def _w(o, s, t): a = np.clip((np.asarray(s, float) + 1)/2*(o.nc - 1), 0, o.nc - 1.0001); b = np.clip(np.asarray(t, float)*(o.nt - 1), 0, o.nt - 1.0001); i, j = a.astype(int), b.astype(int); return i, j, (a - i)[:, None], (b - j)[:, None]
    def at(o, s, t):
        i, j, u, v = o._w(s, t); g = lambda A: (A[j, i]*(1 - u) + A[j, i+1]*u)*(1 - v) + (A[j+1, i]*(1 - u) + A[j+1, i+1]*u)*v; return g(o.P), unit(g(o.N))
    def h(o, t): return np.interp(t, np.linspace(0, 1, o.nt), o.half)
    def locate(o, Q):
        """(s, t) of the surface points nearest to Q"""
        Q = np.atleast_2d(Q); F = o.P.reshape(-1, 3); out = []
        for q in Q:
            k = int(((F - q)**2).sum(1).argmin()); s, t = (k % o.nc)/(o.nc - 1)*2 - 1, (k//o.nc)/(o.nt - 1)
            for _ in range(3):
                p = o.at([s], [t])[0][0]; a = (o.at([min(1, s + .004)], [t])[0][0] - o.at([max(-1, s - .004)], [t])[0][0])/(min(1, s + .004) - max(-1, s - .004)); b = (o.at([s], [min(1, t + .003)])[0][0] - o.at([s], [max(0, t - .003)])[0][0])/(min(1, t + .003) - max(0, t - .003)); d = np.linalg.lstsq(np.stack([a, b], 1), q - p, rcond=None)[0]; s, t = float(np.clip(s + d[0], -1, 1)), float(np.clip(t + d[1], 0, 1))
            out.append((s, t))
        return np.array(out)
    def nudge(o, L):
        for p, dx, r in L: o.P[..., 0] += dx*np.exp(-((o.P - np.array(p))**2).sum(-1)/(2*r*r))
        o.normals()
    def pull(o, targets, normals, sig=.060, depth=TH):
        """bend the shell a little so that its outside passes through given points (bolts, lead clip)"""
        st = o.locate(targets); P, N = o.at(*st.T); d = ((targets - (P - N*depth))*-N).sum(1); A = np.exp(-((P[:, None] - P[None])**2).sum(-1)/(2*sig**2)) + np.eye(len(P))*.02; w = np.linalg.solve(A, d); D = sum(w_*np.exp(-((o.P - p)**2).sum(-1)/(2*sig**2)) for w_, p in zip(w, P)); o.P = o.P - o.N*D[..., None]; o.normals(); return d
def inside(P, poly):
    x, y = P[:, 0], P[:, 1]; c = np.zeros(len(P), bool); q = np.roll(poly, -1, 0)
    for (ax, ay), (bx, by) in zip(poly, q):
        m = (ay > y) != (by > y)
        if m.any(): c[m] ^= x[m] < (bx - ax)*(y[m] - ay)/(by - ay) + ax
    return c
def near(P, Q): kd = KDTree(len(Q)); [kd.insert(q, i) for i, q in enumerate(Q.tolist())]; kd.balance(); return np.array([kd.find(p)[2] for p in P.tolist()])
def resamp(st, sh, step, closed=True, n=0):
    q = np.r_[st, st[:1]] if closed else st; q = np.concatenate([np.linspace(a, b, 12, endpoint=False) for a, b in zip(q, q[1:])] + [q[-1:]]); P = sh.at(*q.T)[0]; d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; n = n or max(8, int(round(d[-1]/step))); g = np.linspace(0, d[-1], n + 1)[:-1 if closed else None]; return np.stack([np.interp(g, d, q[:, 0]), np.interp(g, d, q[:, 1])], 1)
def rim(sh, rs0=.34, rt0=.080, rs1=.60, rt1=.070, step=.0040):
    """outline of the shell: rounded corners at the front and at the head"""
    q = np.linspace(0, np.pi/2, 40); L = lambda a, b, n: np.linspace(a, b, n); s = np.r_[L(0, 1 - rs0, 30), 1 - rs0 + rs0*np.sin(q), np.ones(200), 1 - rs1 + rs1*np.cos(q), L(1 - rs1, 0, 20)]; t = np.r_[np.zeros(30), rt0*(1 - np.cos(q)), L(rt0, 1 - rt1, 200), 1 - rt1 + rt1*np.sin(q), np.ones(20)]; R = np.stack([s, t], 1); R = R[np.r_[True, np.abs(np.diff(R, axis=0)).sum(1) > 1e-9]]; return resamp(np.r_[R, (R*[-1, 1])[-2:0:-1]], sh, step)
def mesh_patch(sh, out, holes, step, extra=None):
    """triangles over the area inside out and outside holes -> (s, t) points, faces, [boundary index loops]"""
    sc_ = np.array([.36, sh.len]); rows = np.arange(step*.5, sh.len, step)/sh.len; pts = [np.stack([(np.arange(-n, n + 1) + (.5 if k % 2 else 0))/n, np.full(2*n + 1, t)], 1) for k, t in enumerate(rows) for n in [max(2, int(sh.h(t)/step))]]; g = np.concatenate(pts); g = g[np.abs(g[:, 0]) <= 1]; loops = [out] + list(holes); g = g[inside(g, out)]
    for h in holes: g = g[~inside(g, h)]
    B = np.concatenate(loops + ([extra] if extra is not None else [])); g = g[near(sh.at(*g.T)[0], sh.at(*B.T)[0]) > step*.55]; S = np.concatenate([B, g]); E, I, k = [], [], 0
    for L in loops: n = len(L); I.append(np.arange(k, k + n)); E += [(k + i, k + (i + 1) % n) for i in range(n)]; k += n
    v, _, f, ov, _, _ = delaunay_2d_cdt([V(p) for p in (S*sc_).tolist()], E, [], 0, 1e-8, True); back = np.array([o[0] if o else -1 for o in ov]); F = back[np.array([q for q in f if len(q) == 3])]; c = S[F].mean(1); m = inside(c, out)
    for h in holes: m &= ~inside(c, h)
    return S, F[m], I
def add(name, P, F, mats, col, root, fm=None, uv=None, nrm=None, smooth=True, angle=180, attr=None):
    me = bpy.data.meshes.new(name); F = np.asarray(F); me.vertices.add(len(P)); me.vertices.foreach_set("co", np.asarray(P, np.float32).ravel()); k = F.shape[1]; me.loops.add(F.size); me.loops.foreach_set("vertex_index", F.astype(np.int32).ravel()); me.polygons.add(len(F)); me.polygons.foreach_set("loop_start", np.arange(0, F.size, k, dtype=np.int32)); me.update(calc_edges=True); [me.materials.append(m) for m in mats]
    if fm is not None: me.polygons.foreach_set("material_index", np.asarray(fm, np.int32))
    for n, a in (uv or {}).items(): me.uv_layers.new(name=n).data.foreach_set("uv", np.asarray(a, np.float32)[F.ravel()].ravel())
    for n, a in (attr or {}).items(): me.attributes.new(n, "FLOAT", "POINT").data.foreach_set("value", np.asarray(a, np.float32))
    G.shade(me, angle) if smooth else None
    if nrm is not None: me.normals_split_custom_set_from_vertices(np.asarray(nrm, float).tolist())
    o = bpy.data.objects.new(name, me); col.objects.link(o); o.parent = root; return o
def strip(rings, closed=True):
    """quads between consecutive index rings"""
    F = []
    for a, b in zip(rings, rings[1:]): a2, b2 = (np.roll(a, -1), np.roll(b, -1)) if closed else (a[1:], b[1:]); a1, b1 = (a, b) if closed else (a[:-1], b[:-1]); F.append(np.stack([a1, a2, b2, b1], 1))
    return np.concatenate(F)
def sweep(P, N, prof, closed=True):
    """profile [(side, height)] along a line with normals -> points, quads, uv in metres"""
    P, N = np.asarray(P), np.asarray(N); T = unit(np.roll(P, -1, 0) - np.roll(P, 1, 0)) if closed else unit(np.gradient(P, axis=0)); N = unit(N - T*(N*T).sum(1, keepdims=True)); W = np.cross(N, T); q = np.array(prof); n, m = len(P), len(q); X = (P[:, None] + W[:, None]*q[None, :, :1] + N[:, None]*q[None, :, 1:]).reshape(-1, 3); I = np.arange(n*m).reshape(n, m); r = n if closed else n - 1; j = (np.arange(r) + 1) % n; F = np.concatenate([np.stack([I[:r, k], I[:r, (k + 1) % m], I[j, (k + 1) % m], I[j, k]], 1) for k in range(m)]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; return X, F, np.stack([np.tile(u, n), np.repeat(s, m)], 1)
def orient(o, away):
    """all faces look away from a point or line"""
    me = o.data; c = np.empty(len(me.polygons)*3); n = c.copy(); me.polygons.foreach_get("center", c); me.polygons.foreach_get("normal", n)
    if (n.reshape(-1, 3)*(c.reshape(-1, 3) - away)).sum() < 0: me.flip_normals()
def tube(P, r, n=10): return [(r*math.cos(a), r*math.sin(a)) for a in np.linspace(0, 2*math.pi, n + 1)[:-1]]
def stitches(P, N, name, mat, hole, col, root, L=.0044, gap=.0022, r=.00050, sink=.00005, closed=True, seed=3):
    """a row of machine stitches: a whole number of them, each a short raised thread that dives into two small holes"""
    R = np.random.default_rng(seed); P, N = np.asarray(P), np.asarray(N)
    if closed: P, N = np.r_[P, P[:1]], np.r_[N, N[:1]]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; n = max(1, int(round(s[-1]/(L + gap)))); k = s[-1]/n; a0 = (np.arange(n) + .5*gap/(L + gap) + R.uniform(-.03, .03, n))*k; at = lambda A, q: np.stack([np.interp(q, s, A[:, j]) for j in range(3)], 1); l = k*L/(L + gap); f = np.array([0, .14, .5, .86, 1.]); hgt = np.array([-.0005, .00010, .00032, .00010, -.0005]) - sink; X, H = [], []; C = at(P, (a0 + l/2)); NN = unit(at(N, a0 + l/2)); A = [at(P, a0 + l*q) + NN*h for q, h in zip(f, hgt)]; T = unit(A[4] - A[0]); W = np.cross(T, NN); an = np.linspace(0, 2*np.pi, 9)[:-1]
    ring = np.stack([A_[:, None] + r*(np.cos(an)[None, :, None]*NN[:, None] + np.sin(an)[None, :, None]*W[:, None]) for A_ in A], 1); I = np.arange(n*5*8).reshape(n, 5, 8); F = np.concatenate([np.stack([I[:, i, j], I[:, i, (j + 1) % 8], I[:, i+1, (j + 1) % 8], I[:, i+1, j]], -1).reshape(-1, 4) for i in range(4) for j in range(8)]); o = add(name, ring.reshape(-1, 3), F, [mat], col, root)
    an = np.linspace(0, 2*np.pi, 9)[:-1]; E = np.concatenate([at(P, a0), at(P, a0 + l)]); NE, TE = np.tile(NN, (2, 1)), np.tile(T, (2, 1)); WE = np.cross(TE, NE); D = (E[:, None] + NE[:, None]*.00010 + r*1.7*np.cos(an)[None, :, None]*TE[:, None] + r*1.35*np.sin(an)[None, :, None]*WE[:, None]).reshape(-1, 3); add(name + "_hole", D, np.arange(len(D)).reshape(-1, 8), [hole], col, root, smooth=False); return o
def capbolt(M, name, col, root, r=.0065, h=.0075, mats=None):
    """socket head screw on a washer, axis = local z, foot at z = 0"""
    a = G.lathe([(.0035, 0), (r*1.55, 0), (r*1.62, .0004), (r*1.62, .0014), (r*1.55, .0018), (.0035, .0018)], name + "_washer", col, mats[1], M, root, 40); b = G.lathe([(r, .0018), (r, h + .0018 - .0008), (r - .0008, h + .0018), (r*.56, h + .0018), (r*.52, h + .0012), (r*.52, h*.45), (0, h*.45)], name, col, mats[0], M, root, 40, knurl=(36, .00025, .0022, h)); return a, b
def frame(p, z, x): z = V(z).normalized(); x = V(x); x = (x - z*x.dot(z)).normalized(); y = z.cross(x); return Matrix(((x.x, y.x, z.x, p[0]), (x.y, y.y, z.y, p[1]), (x.z, y.z, z.z, p[2]), (0, 0, 0, 1)))
def text_mesh(s, font, space=1.18):
    c = bpy.data.curves.new("t", "FONT"); c.body = s; c.size = 1; c.align_x = "CENTER"; c.align_y = "BOTTOM_BASELINE"; c.resolution_u = 5; c.space_character = space
    if font: c.font = bpy.data.fonts.load(font, check_existing=True)
    o = bpy.data.objects.new("t", c); bpy.context.scene.collection.objects.link(o); bpy.context.view_layer.update(); me = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get())); bpy.data.objects.remove(o); bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.triangulate(bm, faces=bm.faces)
    for _ in range(4):
        E = [e for e in bm.edges if e.calc_length() > .10]
        if E: bmesh.ops.subdivide_edges(bm, edges=E, cuts=1); bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
    P = np.array([v.co[:2] for v in bm.verts]); bm.verts.index_update(); F = np.array([[v.index for v in f.verts] for f in bm.faces]); bm.free(); return P/P[:, 1].max(), F
class Seat:
    def __init__(o, name, X0, M, mats, col, root, floor, fit=None, pulls=None, carbon="ck_carbon_seat", font=None, log=print):
        """X0 = middle of the seat in the car, M = extra placement (Matrix), floor = z of the cabin floor under the seat at y"""
        o.name, o.m, o.col, o.root, o.fit, o.font, o.log, o.fl = name, mats, col, root, fit, font, log, floor; o.sh = Shape(K); o.carbon = mats[carbon]
        if pulls: o.sh.nudge(NUDGE); d = o.sh.pull(np.array([p for p, _ in pulls]) - [X0, 0, 0], np.array([n for _, n in pulls])); log("  shell bent by mm to meet bolts and clip:", (d*1000).round(1).tolist())
        o.T = (M or Matrix.Identity(4)) @ Matrix.Translation((X0, 0, 0)); o.made = []
    def put(o, ob):
        ob.data.transform(o.T); ob.data.update(); o.made.append(ob); return ob
    def A(o, suffix, *a, **k): return o.put(add(o.name + suffix, *a, o.col, o.root, **k)) if False else o.put(add(o.name + suffix, a[0], a[1], a[2], o.col, o.root, **k))
    # ------------------------------------------------------------------ slots
    def slot(o, c, ax, w, h, r):
        """rounded opening round the surface point nearest to c; ax = direction of its long side"""
        st = o.sh.locate(np.array(c)); p, n = (q[0] for q in o.sh.at(*st.T)); a = np.array(ax, float); a = unit(a - n*(a @ n)); b = np.cross(n, a); q = np.array(G.rrect(w, h, r, 6)); L = o.sh.locate(p + q[:, :1]*a + q[:, 1:]*b); return resamp(L, o.sh, .0024)
    def build(o):
        t0 = time.time(); sh = o.sh; m = o.m; X = np.array
        o.slots = [o.slot((sx*.096, -.198, .800), (1, 0, 0), .070, .040, .012) for sx in (-1, 1)] + [o.slot((sx*.206, .090, .283), (0, -.22, 1), .060, .026, .009) for sx in (-1, 1)] + [o.slot((0, .322, .165), (1, 0, 0), .092, .026, .010)]
        out = rim(sh); S, F, I = mesh_patch(sh, out, o.slots, .0048); P, N = sh.at(*S.T); c = P[F]; flip = (np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])*N[F].mean(1)).sum(1) < 0; F[flip] = F[flip][:, ::-1]
        l = S[:, 0]*sh.h(S[:, 1]); uv = np.stack([l, S[:, 1]*sh.len], 1); b = I[0]; Pb, Nb = P[b], N[b]; T = unit(np.roll(Pb, -2, 0) - np.roll(Pb, 2, 0)); O = unit(np.cross(T, Nb)); O = O if ((Pb - sh.at(*(out*[.94, 1]).T)[0])*O).sum() > 0 else -O; o.rimP, o.rimN, o.rimO, o.out = Pb, Nb, O, out
        k_ = sm(o.tz(y=.468), o.tz(y=.330), out[:, 1]); TT = np.radians(92 + 74*k_); rho = .0080 + (RHO - .0080)*k_; o.TT, o.rho = TT, rho      # at the front the edge only turns down: the floor is close
        lip = lambda f, off: (lambda th: (Pb + rho[:, None]*(np.sin(th)[:, None]*O - (1 - np.cos(th))[:, None]*Nb) + off*(np.cos(th)[:, None]*Nb + np.sin(th)[:, None]*O), np.cos(th)[:, None]*Nb + np.sin(th)[:, None]*O))(TT*f); o.lip = lip; fr = np.linspace(0, 1, 15)[1:]; n0 = len(P); nb = len(b); ub = uv[b]; du = unit(np.stack([np.sign(out[:, 0])*(np.abs(out[:, 0]) > .5), np.where(out[:, 1] > .97, 1., np.where(out[:, 1] < .03, -1., 0))], 1) + 1e-6)
        ring0 = [b] + [n0 + k*nb + np.arange(nb) for k in range(len(fr))]; R = [lip(f, 0) for f in fr]; uvs = np.concatenate([uv] + [ub + du*(rho*TT*f)[:, None] for f in fr])
        # outside face with a raised back panel, inside face, edges
        rib = .0032*sm(.118, .104, np.abs(l))*sm(.36, .40, P[:, 2])*sm(.715, .675, P[:, 2])*(P[:, 1] < .05); Po = np.concatenate([P - N*(TH + rib)[:, None]] + [lip(f, -TH)[0] for f in fr]); Pi = np.concatenate([P] + [r[0] for r in R]); NN = np.concatenate([N] + [r[1] for r in R]); q = strip(ring0); cq = Pi[q]; fl = (np.cross(cq[:, 1] - cq[:, 0], cq[:, 2] - cq[:, 0])*NN[q].mean(1)).sum(1) < 0; q[fl] = q[fl][:, ::-1]; tri = np.c_[F, F[:, :1]]; nv = len(Pi)
        def both(tri3, quads, PP, nn, suffix, mats, **k):      # one mesh of triangles and quads
            me_f = [tuple(r) for r in tri3.tolist()] + [tuple(r) for r in quads.tolist()]; me = bpy.data.meshes.new(o.name + suffix); me.from_pydata(PP.tolist(), [], me_f); [me.materials.append(x) for x in mats]; li = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", li)
            for n, a in k.get("uv", {}).items(): me.uv_layers.new(name=n).data.foreach_set("uv", np.asarray(a, np.float32)[li].ravel())
            for n, a in k.get("attr", {}).items(): me.attributes.new(n, "FLOAT", "POINT").data.foreach_set("value", np.asarray(a, np.float32))
            G.shade(me, 180); me.normals_split_custom_set_from_vertices(nn.tolist()) if nn is not None else None; ob = bpy.data.objects.new(o.name + suffix, me); o.col.objects.link(ob); ob.parent = o.root; return o.put(ob)
        edge = np.minimum(near(np.concatenate([P] + [r[0] for r in R]), lip(1.0, 0)[0]), .2)
        # normals of the outside: from the mesh itself, because of the panel
        Fo, qo = F[:, ::-1], q[:, ::-1]; nn = np.zeros_like(Po)
        for f_ in (Fo, qo): a_ = Po[f_]; g_ = np.cross(a_[:, 1] - a_[:, 0], a_[:, 2] - a_[:, 0]); [np.add.at(nn, f_[:, j], g_) for j in range(f_.shape[1])]
        nn = unit(nn); shell = both(Fo, qo, Po, nn, "", [o.carbon], uv={"weave": uvs, "UVMap": uvs}, attr={"edge": edge}); both(F, q, Pi, NN, "_inside", [o.carbon], uv={"weave": uvs, "UVMap": uvs}, attr={"edge": edge})
        Z, E = [], []; k = 0
        for a, e_ in [(Pi[ring0[-1]], Po[ring0[-1]])] + [(P[i], P[i] - N[i]*TH) for i in I[1:]]: n = len(a); Z += [a, e_]; j = np.arange(n); E.append(np.stack([k + j, k + (j + 1) % n, k + n + (j + 1) % n, k + n + j], 1)); k += 2*n
        o.A("_edges", np.concatenate(Z), np.concatenate(E), [o.carbon], uv={"weave": np.zeros((k, 2)), "UVMap": np.zeros((k, 2))}, attr={"edge": np.zeros(k)}, angle=30)
        # suede cover over the inside and round the edge
        fc = np.linspace(0, 1.03, 17)[1:]; Rc = [lip(f, COV) for f in fc]; end = lip(1.03, -TH*.4)[0]; Pc = np.concatenate([P + N*COV] + [r[0] for r in Rc] + [end]); Nc = np.concatenate([N] + [r[1] for r in Rc] + [Rc[-1][1]]); rc = [b] + [n0 + k*nb + np.arange(nb) for k in range(len(fc) + 1)]; qc = strip(rc); a_ = Pc[qc]; fl = (np.cross(a_[:, 1] - a_[:, 0], a_[:, 2] - a_[:, 0])*Nc[qc].mean(1)).sum(1) < 0; qc[fl] = qc[fl][:, ::-1]; both(F, qc, Pc, Nc, "_cover", [m["ck_suede"]])
        # leather strip over the end of the cover, sewn down
        fb = np.array([.50, .505, .53, .58, .66, .76, .86, .94, .985, 1.03, 1.05, 1.055]); hb = np.array([.0000, .0009, .0014, .0017, .0018, .0018, .0018, .0017, .0014, .0009, .0004, -.0030]) + COV; Rb = [lip(f, h) for f, h in zip(fb, hb)]; Pt = np.concatenate([r[0] for r in Rb]); rb = [k*nb + np.arange(nb) for k in range(len(fb))]; qb = strip(rb); a_ = Pt[qb]; nr = np.concatenate([r[1] for r in Rb]); fl = (np.cross(a_[:, 1] - a_[:, 0], a_[:, 2] - a_[:, 0])*nr[qb].mean(1)).sum(1) < 0; qb[fl] = qb[fl][:, ::-1]; s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Pb, axis=0), axis=1))]; o.A("_trim", Pt, qb, [m["ck_bind"]], uv={"UVMap": np.stack([np.repeat(fb*.03, nb), np.tile(s_, len(fb))], 1)}, angle=60)
        def row(f, h, nm, **k): p, n = lip(f, h); a = stitches(p, n, o.name + nm, m["ck_stitch_seat"], m["ck_void"], o.col, o.root, **k); o.put(a); o.put(bpy.data.objects[a.name + "_hole"])
        row(.90, COV + .0018, "_stitch", L=.0046, gap=.0022, r=.00054); row(.60, COV + .0018, "_stitch2", L=.0046, gap=.0022, r=.00054, seed=5)
        # frames round the slots
        pr = [(.0072, COV + .0001), (.0070, COV + .0016), (.0048, COV + .0030), (.0006, COV + .0034), (-.0012, COV + .0024), (-.0017, .0010), (-.0017, -TH - .0012), (-.0010, -TH - .0028), (.0030, -TH - .0032), (.0062, -TH - .0020), (.0066, -TH - .0001), (.0020, -TH + .0004), (.0020, COV - .0004)]
        for k, h in enumerate(o.slots):
            p, n = sh.at(*h.T); c = p.mean(0); W = np.cross(n, unit(np.roll(p, -1, 0) - np.roll(p, 1, 0))); sg = 1 if ((p - c)*W).sum() > 0 else -1; x, f, u = sweep(p, n, [(a*sg, z) for a, z in pr]); e = o.A(f"_slot{k + 1}", x, f, [m["ck_plastic_satin"]], uv={"UVMap": u}, angle=50); bm = bmesh.new(); bm.from_mesh(e.data); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(e.data); bm.free()
        o.pads(); o.log("  built in %.1f s" % (time.time() - t0)); return shell
    # ------------------------------------------------------------------ foam
    def tz(o, z=None, y=None): c = o.sh.P[:, o.sh.nc//2]; T = np.linspace(0, 1, o.sh.nt); return float(np.interp(z, c[o.sh.nt//3:, 2], T[o.sh.nt//3:])) if z is not None else float(np.interp(-y, -c[:o.sh.nt//2, 1], T[:o.sh.nt//2]))
    def pads(o):
        z, y, L = (lambda v: o.tz(z=v)*o.sh.len), (lambda v: o.tz(y=v)*o.sh.len), o.sh.len; hip = o.tz(z=.215)*L
        # name, across from-to, along from-to (metres on the shell), foam, limits of the moulding, channels along, corner radius
        D = [("_pad_thigh", -.160, .160, y(.463), y(.343), .030, (.016, .050), [], .034), ("_pad_base", -.162, .162, y(.301), y(.118), .040, (.018, .075), [.5], .034), ("_pad_hip", -.158, .158, z(.176), z(.332), .046, (.018, .100), [], .038), ("_pad_lumbar", -.162, .162, z(.341), z(.488), .034, (.016, .080), [.5], .034), ("_pad_back", -.160, .160, z(.497), z(.643), .034, (.016, .090), [.5], .034), ("_pad_upper", -.152, .152, z(.652), z(.752), .026, (.010, .090), [], .030), ("_pad_head", -.078, .078, z(.853), z(.934), .016, (.010, .024), [], .026)]
        for sg in (-1, 1): q = "R" if sg > 0 else "L"; f = lambda a, b, l: tuple(sorted((sg*a*sh_(l), sg*b*sh_(l)))); sh_ = lambda l: o.sh.h(l/L); D += [("_pad_side" + q, *f(.600, .945, (y(.405) + hip + .035)/2), y(.405), hip + .035, .012, (.004, .020), [], .030, "rim"), ("_pad_wing" + q, *f(.585, .935, (z(.598) + z(.762))/2), z(.598), z(.762), .013, (.004, .024), [.5], .034, "rim")]
        for d in D: o.pad(*d)
    def foam(o, S, base, lim):
        """thickness at (s, t): the driver's shape where it was measured, otherwise the plain foam"""
        if o.fit is None: return np.full(len(S), base)
        H, C = o.fit["H"], o.fit["C"]; a = np.clip((S[:, 0] + 1)/2*(H.shape[1] - 1), 0, H.shape[1] - 1.001); b = np.clip(S[:, 1]*(H.shape[0] - 1), 0, H.shape[0] - 1.001); i, j = a.astype(int), b.astype(int); u, v = a - i, b - j; g = lambda A: (A[j, i]*(1 - u) + A[j, i+1]*u)*(1 - v) + (A[j+1, i]*(1 - u) + A[j+1, i+1]*u)*v; w = np.clip(g(C), 0, 1); return np.clip(g(H)*w + base*(1 - w), *lim)
    def pad(o, suffix, a, b, l0, l1, base, lim, chan, rc, follow="", R=.017):
        sh, m, L = o.sh, o.m, o.sh.len; l0, l1 = sorted((l0, l1)); c = np.array([(a + b)/2, (l0 + l1)/2]); w, h = b - a, l1 - l0; ins = [0, .0012, .0032, .0062, .0100, .0135, .0160, .0178, .0196, .0225, .0270]; mid = min(w, h)/2; rings = [np.array(G.rrect(w - 2*d, h - 2*d, max(.004, rc - d), 8)) + c for d in ins if d < mid - .004]; st = lambda q: np.stack([q[:, 0]/sh.h(c[1]/L if follow else q[:, 1]/L), q[:, 1]/L], 1)
        r0 = resamp(st(rings[0]), sh, .0036); rs = [r0] + [resamp(st(q), sh, 0, n=len(r0)) for q in rings[1:]]; ex = rs[1:]
        for f in chan: yc = l0 + h*f; ex += [st(np.stack([np.linspace(a + .024, b - .024, int(w/.0045)), np.full(int(w/.0045), yc + d)], 1)) for d in (-.0050, -.0026, -.0012, 0, .0012, .0026, .0050)]
        S, F, I = mesh_patch(sh, rs[0], [], .0062, np.concatenate(ex)); P, N = sh.at(*S.T); q = P[F]; fl = (np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])*N[F].mean(1)).sum(1) < 0; F[fl] = F[fl][:, ::-1]; d = near(P, P[I[0]]); d[I[0]] = 0; k = np.clip(d/R, 0, 1); T = o.foam(S, base, lim); T = np.full(len(T), float(np.clip(np.percentile(T, 12), *lim))) if follow else T      # side pads keep one thickness: what the tightest spot allows
        ed = np.sqrt(np.clip(1 - (1 - k)**2, 0, 1)); ht = T*(.62*ed + .38*ed*sm(0, .030, d)) + .0022*(1 - np.exp(-d/.030)) - .0024*np.exp(-((d - .0178)/.0016)**2); ly = S[:, 1]*L
        for f in chan: ht -= .0042*np.exp(-((ly - l0 - h*f)/.0030)**2)*sm(.016, .030, d) + .0016*np.exp(-((ly - l0 - h*f)/.011)**2)*sm(.016, .035, d)
        Q = P + N*(COV + np.maximum(ht, .0002)*(d > 0))[:, None]; lx = S[:, 0]*sh.h(S[:, 1]); uv = np.stack([lx, ly], 1); fm = (d[F].min(1) > .0169).astype(int); e = o.A(suffix, Q, F, [m["ck_suede_dark"], m["ck_cloth_seat"]], fm=fm, uv={"weave": uv, "UVMap": uv}); nn = np.empty(len(Q)*3); e.data.vertex_normals.foreach_get("vector", nn)
        # piping at the foot, seam thread beside the groove
        p0, n0 = sh.at(*rs[0].T); x, f, u = sweep(p0, n0, [(q_[0], q_[1] + COV + .0011) for q_ in tube(None, .0017, 10)]); e2 = o.A(suffix + "_piping", x, f, [m["ck_piping"]], uv={"UVMap": u}); bm = bmesh.new(); bm.from_mesh(e2.data); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(e2.data); bm.free()
        if len(rings) > 9:
            kd = KDTree(len(Q)); [kd.insert(q_, i) for i, q_ in enumerate(P.tolist())]; kd.balance(); L9 = resamp(st(rings[9]), sh, .0040); ps = sh.at(*L9.T)[0]; idx = [[(i_, d_) for _, i_, d_ in kd.find_n(q_, 4)] for q_ in ps.tolist()]; w_ = np.array([[1/(d_ + 1e-5) for _, d_ in r] for r in idx]); w_ /= w_.sum(1, keepdims=True); ii = np.array([[i_ for i_, _ in r] for r in idx]); top = (Q[ii]*w_[..., None]).sum(1); nv = np.array(e.data.vertex_normals.foreach_get("vector", nn) or nn).reshape(-1, 3); ns = unit((nv[ii]*w_[..., None]).sum(1))
            for _ in range(6): top = (np.roll(top, 1, 0) + 2*top + np.roll(top, -1, 0))/4; ns = unit((np.roll(ns, 1, 0) + 2*ns + np.roll(ns, -1, 0)))
            s_ = stitches(top + ns*.0002, ns, o.name + suffix + "_seam", m["ck_stitch_seat"], m["ck_void"], o.col, o.root, L=.0042, gap=.0024, r=.00046, seed=len(Q)); o.put(s_); o.put(bpy.data.objects[s_.name + "_hole"])
        return e
    # ------------------------------------------------------------------ lettering, brackets
    def print(o, s, suffix, mat, S0, along, up, h, lift, outside=True, depth=0.0, rim=False):
        """lettering on the shell; S0 = (s, t) of its middle, along and up = directions in (metres across, metres along). rim: it keeps its distance to the edge and so follows its curve"""
        P, F = text_mesh(s, o.font); sh = o.sh; l0 = np.array([S0[0]*sh.h(S0[1]), S0[1]*sh.len]); q = l0 + P[:, :1]*h*np.array(along) + (P[:, 1:] - .5)*h*np.array(up)
        if rim: q[:, 0] += np.sign(S0[0])*(sh.h(q[:, 1]/sh.len) - sh.h(S0[1]))
        p, n = sh.at(q[:, 0]/sh.h(q[:, 1]/sh.len), q[:, 1]/sh.len); X = p - n*(TH + depth + lift) if outside else p + n*(COV + depth + lift); c = X[F]; g = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]); want = -n if outside else n; fl = (g*want[F].mean(1)).sum(1) < 0; F[fl] = F[fl][:, ::-1]; return o.A(suffix, X, F, [mat], smooth=False)
    def brackets(o, x=.2165):
        m = o.m; ys = np.array([.085, .400])
        for sg in (-1, 1):
            zf = lambda y: o.fl(y); poly = [(.060, zf(.060)), (.425, zf(.425)), (.420, .196), (.392, .226), (.345, .228), (.300, .206), (.205, .200), (.150, .228), (.105, .232), (.070, .205)]; holes = [((.245, .180), .0110), ((.200, .176), .0085), ((.290, .184), .0085), ((.335, .190), .0065)]; cu = bpy.data.curves.new("b", "CURVE"); cu.dimensions = "2D"; cu.fill_mode = "BOTH"; cu.extrude = .0016; cu.bevel_depth = .0005; cu.bevel_resolution = 2
            for pts in [G.round_poly(poly, .010, 6)] + [[(cy + r*math.cos(a), cz + r*math.sin(a)) for a in np.linspace(0, 2*math.pi, 29)[:-1]] for (cy, cz), r in holes]: sp = cu.splines.new("POLY"); sp.points.add(len(pts) - 1); [setattr(q, "co", (*p, 0, 1)) for q, p in zip(sp.points, pts)]; sp.use_cyclic_u = True
            t = bpy.data.objects.new("b", cu); bpy.context.scene.collection.objects.link(t); bpy.context.view_layer.update(); me = bpy.data.meshes.new_from_object(t.evaluated_get(bpy.context.evaluated_depsgraph_get())); bpy.data.objects.remove(t); me.transform(Matrix(((0, 0, 1, sg*x), (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 1)))); me.materials.clear(); me.materials.append(m["ck_anod_black"]); G.shade(me, 35); e = bpy.data.objects.new(o.name + "_bracket", me); o.col.objects.link(e); e.parent = o.root; o.put(e)
            a = math.atan2(zf(.40) - zf(.08), .32); e = G.box((.026, .350, .0032), o.name + "_bracket_foot", o.col, m["ck_anod_black"], Matrix.Translation((sg*(x - .0115), .2425, zf(.2425) + .0018)) @ Matrix.Rotation(a, 4, "X"), o.root, .0008, 2); o.put(e)
            for yb, zb in ((.366, .208), (.127, .212)):
                st_ = o.sh.locate(np.array((sg*(x - .01), yb, zb))); p_, n_ = (q[0] for q in o.sh.at(*st_.T)); g_ = np.linspace(.55, .95, 60)*sg; P_, N_ = o.sh.at(g_, np.full(60, st_[0][1])); F_ = o.sh.P[:, (o.sh.nc//2 + 4 if sg > 0 else 4):(o.sh.nc - 4 if sg > 0 else o.sh.nc//2 - 4)].reshape(-1, 3); k_ = np.argsort((F_[:, 1] - yb)**2 + (F_[:, 2] - zb)**2)[:6]; xs = abs(F_[k_, 0]).mean() + TH*.6; o.put(G.lathe([(0, 0), (.0095, 0), (.0100, .0005), (.0100, max(.001, x - .0018 - xs)), (0, max(.001, x - .0018 - xs))], o.name + "_spacer", o.col, m["ck_alu_brushed"], frame((sg*xs, yb, zb), (sg, 0, 0), (0, 1, 0)), o.root, 32))
            for yb, zb in ((.366, .208), (.127, .212)): [o.put(q) for q in capbolt(frame((sg*(x + .0018), yb, zb), (sg, 0, 0), (0, 1, 0)), o.name + "_mount", o.col, o.root, mats=(m["ck_bolt"], m["ck_zinc"]))]
            for yb in (.10, .385): [o.put(q) for q in capbolt(frame((sg*(x - .0135), yb, zf(yb) + .0034), (0, -math.sin(a), math.cos(a)), (0, 1, 0)), o.name + "_foot", o.col, o.root, r=.0060, h=.0060, mats=(m["ck_bolt"], m["ck_zinc"]))]
def lap_belts(X0, mats, col, root):
    """webbing from where the driver's lap belt ends, through the slot, down to an eye on the bracket"""
    out = []
    for sg in (-1, 1):
        A = [(sg*.2050, .0900, .2830, -4), (sg*.2160, .0855, .2808, 12), (sg*.2250, .0775, .2730, 40), (sg*.2275, .0695, .2560, 62), (sg*.2262, .0645, .2320, 72), (sg*.2228, .0605, .2060, 74)]; Q = np.array([q[:3] for q in A]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; f = nspline(s, np.c_[Q, [q[3] for q in A]]); R = f(np.linspace(0, s[-1], 44)); P, tw = R[:, :3] + [X0, 0, 0], np.radians(R[:, 3]); w = .0385*(1 - .30*sm(.75, 1.0, np.linspace(0, 1, 44))); T = unit(np.gradient(P, axis=0)); side = unit(np.cross(T, np.array([sg, 0, 0.])[None])); nn = unit(np.cross(side, T)); nn = nn if (nn[:, 0]*sg).sum() > 0 else -nn; a = np.linspace(-.5, .5, 9); th = .0011
        ring = np.concatenate([P[:, None] + side[:, None]*(a[None, :, None]*w[:, None, None]) + nn[:, None]*th*np.sqrt(np.clip(1 - (2*np.abs(a)[None, :, None])**10, 0, 1)), (P[:, None] + side[:, None]*(a[None, :, None]*w[:, None, None]) - nn[:, None]*th*np.sqrt(np.clip(1 - (2*np.abs(a)[None, :, None])**10, 0, 1)))[:, ::-1]], 1); n, k = ring.shape[:2]; I = np.arange(n*k).reshape(n, k); F = np.concatenate([np.stack([I[:-1, j], I[:-1, (j + 1) % k], I[1:, (j + 1) % k], I[1:, j]], 1) for j in range(k)]); l = np.linspace(0, s[-1], n); uu = np.r_[a + .5, (a + .5)[::-1]]*.0385; o = add("BELT_lap", ring.reshape(-1, 3), F, [mats["ck_webbing"]], col, root, uv={"UVMap": np.stack([np.tile(uu, n), np.repeat(l, k)], 1)}, angle=60); bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(o.data); bm.free(); out.append(o)
        out += [G.lathe([(.0052, -.0014), (.0165, -.0014), (.0172, -.0006), (.0172, .0006), (.0165, .0014), (.0052, .0014)], "BELT_eye_w", col, mats["ck_zinc"], frame((X0 + sg*.2212, .0600, .1990), (sg, 0, 0), (0, 1, 0)), root, 40), *capbolt(frame((X0 + sg*.2229, .0600, .1990), (sg, 0, 0), (0, 1, 0)), "BELT_eye", col, root, r=.0062, h=.0060, mats=(mats["ck_bolt"], mats["ck_zinc"]))]
    return out
def emb(seat, s, pad, mat, S0, along, up, h, suffix):
    """lettering sewn onto a pad: every point is dropped onto the foam"""
    from mathutils.bvhtree import BVHTree
    e = bpy.data.objects[seat.name + pad]; P_ = np.empty(len(e.data.vertices)*3); e.data.vertices.foreach_get("co", P_); inv = seat.T.inverted(); Vv = [inv @ V(p) for p in P_.reshape(-1, 3).tolist()]; t = BVHTree.FromPolygons(Vv, [tuple(p.vertices) for p in e.data.polygons]); P, F = text_mesh(s, seat.font); sh = seat.sh; l0 = np.array([S0[0]*sh.h(S0[1]), S0[1]*sh.len]); q = l0 + P[:, :1]*h*np.array(along) + (P[:, 1:] - .5)*h*np.array(up); p, n = sh.at(q[:, 0]/sh.h(q[:, 1]/sh.len), q[:, 1]/sh.len); X = []
    for a, b in zip(p.tolist(), n.tolist()): hit = t.ray_cast(V(a) + V(b)*.15, -V(b), .2); X.append((hit[0] if hit[0] else V(a) + V(b)*.03) + V(b)*.00035)
    X = np.array([x[:] for x in X]); c = X[F]; g = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]); fl = (g*n[F].mean(1)).sum(1) < 0; F[fl] = F[fl][:, ::-1]; return seat.A(suffix, X, F, [mat], smooth=False)
def reseat(o, shell, target, lift=.00035):
    """moves a thin label to another spot of a shell and lays it flat there"""
    from mathutils.bvhtree import BVHTree
    t = BVHTree.FromPolygons([v.co for v in shell.data.vertices], [tuple(p.vertices) for p in shell.data.polygons]); c = sum((v.co for v in o.data.vertices), V())/len(o.data.vertices); n = sum((p.normal*p.area for p in o.data.polygons), V()).normalized(); l, m, _, _ = t.find_nearest(V(target)); q = n.rotation_difference(m)
    for v in o.data.vertices: h = t.find_nearest(l + q @ (v.co - c)); v.co = h[0] + h[1]*lift
    o.data.update()
X0 = -.362; DRIVER_FLOOR = lambda y: .1412 + .0760*(y - .1)      # cabin floor under the driver
PULLS = [((-.1921, -.1622, .7975), (.925, -.315, .212)), ((-.1580, -.0943, .7208), (.923, -.385, -.021)), ((-.1810, -.1543, .7450), (.944, -.314, .105)), ((-.1772, -.1458, .7405), (.920, -.390, .020)), ((-.1734, -.1367, .7389), (.950, -.320, .040)), ((-.1693, -.1247, .7356), (.960, -.280, .040))]      # where the two shell bolts, the clip and the coil of the radio lead touch the shell
NUDGE = [((-.238, .050, .474), .0065, .060), ((.226, .280, .240), .0045, .045), ((.219, .041, .437), .0035, .040)]      # room for the door bar on the left, for the hip and the elbow on the right: point, metres sideways, reach
def passenger_matrix(k=.90): return Matrix.Translation((.3808, .300, .1745)) @ Matrix.Rotation(math.radians(-.6), 4, "X") @ Matrix.Scale(k, 4) @ Matrix.Translation((0, -.13, -.1433))
def apply(fit=None, font=None, k=.90, log=lambda *a: print("SEAT", *a, flush=True)):
    D = bpy.data; root, col = D.objects["EGO_ROOT"], D.collections["CK_SEATS"]; m = {x.name: x for x in D.materials}; gs = [c for c in D.collections if c is not col and "SEAT_DRIVER" in c.objects]; gb = [c for c in D.collections if c is not col and "BELT_lap" in c.objects]; old = [o for o in col.objects if o.name.startswith(("SEAT_DRIVER", "SEAT_PASSENGER", "BELT_lap", "BELT_eye"))]; log("taken out", len(old), "objects"); me = {o.data for o in old if o.data}; [D.objects.remove(o) for o in old]; [D.meshes.remove(q) for q in me if q.users == 0]; before = set(D.objects)
    F = np.load(fit) if fit else None; a = Seat("SEAT_DRIVER", X0, None, m, col, root, DRIVER_FLOOR, F, PULLS, "ck_carbon_seat", font, log); a.build(); a.brackets(); b = Seat("SEAT_PASSENGER", 0, passenger_matrix(k), m, col, root, DRIVER_FLOOR, None, None, "ck_carbon_seat_r", font, log); b.build(); b.brackets()
    t = lambda s, z: s.tz(z=z); a.print("HUDWARE", "_print", m["ck_print_cloth"], (1 - .0275/a.sh.h(t(a, .856)), t(a, .856)), (0, -1), (1, 0), .0115, .00025, rim=True); b.print("HUDWARE", "_print", m["ck_print_shell"], (-(1 - .0300/b.sh.h(t(b, .800))), t(b, .800)), (0, 1), (-1, 0), .0130, .00025, rim=True)
    for s in (a, b): s.print("HUDWARE", "_print_back", m["ck_print_shell"], (0, t(s, .565)), (1, 0), (0, 1), .024, .0003, depth=.0032); emb(s, "HUDWARE", "_pad_upper", m["ck_print_cloth"], (0, t(s, .702)), (-1, 0), (0, 1), .015, "_print_pad")
    if "STICKER_seat" in D.objects: reseat(D.objects["STICKER_seat"], D.objects["SEAT_DRIVER"], (-.1810, -.1290, .7760))
    belts = lap_belts(X0, m, col, root); new = [o for o in D.objects if o not in before]
    for o in new:
        for c in (gb if o in belts else gs):
            if o.name not in c.objects: c.objects.link(o)
    log("new", len(new), "objects,", sum(len(o.data.polygons) for o in new), "faces"); return a, b
if __name__ == "__main__":
    a_ = dict(q.split("=", 1) for q in sys.argv[sys.argv.index("--") + 1:]); rel = os.path.dirname(HERE); f_ = a_.get("fit", rel + "/data/seat_fit.npz"); fo = a_.get("font", rel + "/fonts/SairaCondensed-Bold.ttf"); apply(f_ if os.path.exists(f_) else None, fo if os.path.exists(fo) else None, float(a_.get("k", .90)))
    if a_.get("lettering", "1") == "1" and os.path.exists(HERE + "/dash_script.py"): import dash_script; dash_script.apply(rel + "/data/lamborghini_script.svg")
    if a_.get("note", "1") == "1": import release_note; release_note.apply()
    if "out" in a_: bpy.context.preferences.filepaths.save_version = 0; bpy.ops.wm.save_as_mainfile(filepath=a_["out"], compress=a_.get("z", "1") == "1", relative_remap=False); print("SEAT saved", a_["out"], os.path.getsize(a_["out"])//10**6, "MB")
