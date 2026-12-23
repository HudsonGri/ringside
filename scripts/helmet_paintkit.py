"""Vector painting directly on the helmet surface. Shapes are exact polygons in a projection plane; their distance is corrected to distance ALONG the surface,
so edges stay razor sharp and pinstripes keep their width everywhere. Units: kit units (1 u = 7.9 mm)."""
import numpy as np
from numba import njit, prange
from scipy.interpolate import PchipInterpolator, CubicSpline

@njit(parallel=True, fastmath=True, cache=True)
def _sdf(qx, qy, A, B):                                          # signed distance to closed polygon edges A->B (even-odd) + gradient direction
    n, m = len(qx), len(A); D = np.empty(n, np.float32); GX = np.empty(n, np.float32); GY = np.empty(n, np.float32)
    for i in prange(n):
        x, y = qx[i], qy[i]; best = 1e30; bx = 0.0; by = 0.0; ins = False
        for k in range(m):
            ax, ay, ex, ey = A[k, 0], A[k, 1], B[k, 0], B[k, 1]; dx, dy = ex-ax, ey-ay; t = ((x-ax)*dx + (y-ay)*dy)/(dx*dx + dy*dy + 1e-20); t = 0.0 if t < 0 else (1.0 if t > 1 else t)
            cx, cy = x - ax - t*dx, y - ay - t*dy; d = cx*cx + cy*cy
            if d < best: best = d; bx = cx; by = cy
            if (ay > y) != (ey > y) and x < (ex-ax)*(y-ay)/(ey-ay) + ax: ins = not ins
        r = best**.5; s = -1.0 if ins else 1.0; D[i] = s*r; GX[i] = s*bx/(r + 1e-9); GY[i] = s*by/(r + 1e-9)
    return D, GX, GY

def poly_edges(polys):
    A = np.concatenate([np.asarray(p, float) for p in polys]); B = np.concatenate([np.roll(np.asarray(p, float), -1, 0) for p in polys]); return A, B

class Surf:
    """P, N: per-texel position / normal, cm: texel size. ax = mirror |x| so both sides are painted by one drawing."""
    def __init__(s, P, N, cm, part): s.P, s.N, s.cm, s.part = P.astype(np.float32), N.astype(np.float32), cm.astype(np.float32), part; s.ax = np.abs(s.P[:, 0]); s.sx = np.sign(s.P[:, 0])
    def plane(s, kind):                                          # -> (u, v, normal components along u and v)
        P, N = s.P, s.N
        if kind == "side": return P[:, 1], P[:, 2], N[:, 1], N[:, 2]
        if kind == "back": return s.ax, P[:, 2], N[:, 0]*s.sx, N[:, 2]
        if kind == "top": return s.ax, P[:, 1], N[:, 0]*s.sx, N[:, 1]
        if kind == "backfull": return -P[:, 0], P[:, 2], -N[:, 0], N[:, 2]        # reads correctly from behind
        if kind == "frontfull": return P[:, 0], P[:, 2], N[:, 0], N[:, 2]
        if kind == "topfull": return -P[:, 0], -P[:, 1], -N[:, 0], -N[:, 1]       # seen from above, front of the helmet up
        raise KeyError(kind)
    def dist(s, kind, polys, where=None):                        # distance along the surface to a polygon drawn in that plane
        u, v, nu, nv = s.plane(kind); D = np.full(len(u), 50.0, np.float32); i = np.arange(len(u)) if where is None else np.flatnonzero(where); A, B = poly_edges(polys)
        d, gx, gy = _sdf(u[i].astype(np.float64), v[i].astype(np.float64), A, B); c = gx*nu[i] + gy*nv[i]; D[i] = d / np.sqrt(np.maximum(1 - c*c, .06)); return D
    def local(s, kind, polys, o, ang, size, where=None, mirror=False, shear=0.0):       # artwork placed by origin / angle / size; mirror = readable on both flanks
        u, v, nu, nv = s.plane(kind); f = -s.sx if mirror else np.ones(len(u), np.float32)      # right flank (x<0): reading direction is -y
        a = np.radians(ang); i = np.arange(len(u)) if where is None else np.flatnonzero(where)
        du, dv = (u[i] - o[0]), (v[i] - o[1])
        if mirror: du = np.where(s.P[i, 0] < 0, -du, du); nuu = np.where(s.P[i, 0] < 0, -nu[i], nu[i]); aa = np.where(s.P[i, 0] < 0, a, -a)
        else: nuu = nu[i]; aa = np.full(len(i), a)
        c, q = np.cos(aa), np.sin(aa); x, y = (du*c + dv*q)/size, (-du*q + dv*c)/size; nx, ny = nuu*c + nv[i]*q, -nuu*q + nv[i]*c
        A, B = poly_edges(polys); mg = 1.1/size; lo, hi = A.min(0) - mg, A.max(0) + mg; q = np.flatnonzero((x > lo[0]) & (x < hi[0]) & (y > lo[1]) & (y < hi[1])); D = np.full(len(u), 50.0, np.float32)
        d, gx, gy = _sdf(x[q].astype(np.float64), y[q].astype(np.float64), A, B); k = gx*nx[q] + gy*ny[q]; D[i[q]] = d*size / np.sqrt(np.maximum(1 - k*k, .06)); return D
    def cov(s, d, soft=0.0): return np.clip(.5 - d/(s.cm*1.15 + soft), 0, 1)     # anti-aliased coverage (soft = airbrush width)
    def band(s, d, a, b): return np.clip(s.cov(d - b) - s.cov(d - a), 0, 1)       # stripe between distances a < b outside the edge

def curve(pts, n=160, tens=None):                                # smooth curve through points (chord-length parametrised)
    p = np.asarray(pts, float); t = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T)**.5)]; c = CubicSpline(t, p, bc_type="natural"); return c(np.linspace(0, t[-1], n))
def stroke(pts, w, t0=.10, t1=.40, n=220):                       # a sign painter's line: swells, then runs out to a hair
    c = curve(pts, n); d = np.gradient(c, axis=0); m = np.c_[-d[:, 1], d[:, 0]]/np.hypot(*d.T)[:, None]; t = np.linspace(0, 1, n); q = (w/2*np.clip(np.minimum(t/t0, (1 - t)/t1), 0, 1)**.75 + .004)[:, None]; return [np.r_[c + m*q, (c - m*q)[::-1]]]
def rrect(w, h, r=.12, n=6):
    a = np.linspace(0, np.pi/2, n); q = np.c_[np.cos(a), np.sin(a)]*r; R = lambda t: np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]); return [np.concatenate([q @ R(k*np.pi/2).T + [sx*(w/2 - r), sy*(h/2 - r)] for k, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1)))])]
def between(lo, hi): return np.r_[np.asarray(lo), np.asarray(hi)[::-1]]
def fn(pts): p = np.array(sorted(pts)); return PchipInterpolator(p[:, 0], p[:, 1], extrapolate=True)

# ---------------------------------------------------------------- wordmark, redrawn as vectors (cap height 1, stem .30, bar .235, slant .44)
w, b, c = .295, .232, .15
GL = dict(
 G=(.98, [[(c, 1), (.98, 1), (.98-.06, 1-b), (w+.07, 1-b), (w, 1-b-.07), (w, b+.07), (w+.07, b), (.98-w, b), (.98-w, .56-b*.95), (.50, .56-b*.95), (.50, .56), (.98, .56), (.98, .11), (.98-.11, 0), (c, 0), (0, c), (0, 1-c)]]),
 R=(.98, [[(0, 0), (0, 1), (.98-c, 1), (.98, 1-c), (.98, .53), (.98-.13, .41), (.98-.02, .29), (.98-.02, 0), (.98-.02-w, 0), (.98-.02-w, .25), (.98-.02-w-.09, .345), (w, .345), (w, 0)], [(w, .345+b), (w, 1-b), (.98-w-.05, 1-b), (.98-w, 1-b-.05), (.98-w, .345+b+.05), (.98-w-.05, .345+b)]]),
 I=(w, [[(0, 0), (0, 1), (w, 1), (w, 0)]]),
 F=(.87, [[(0, 0), (0, 1), (.87, 1), (.87-.06, 1-b), (w, 1-b), (w, .615), (.76, .615), (.76-.06, .615-b), (w, .615-b), (w, 0)]]),
 T=(.93, [[(.05, 1), (.98, 1), (.98-.06, 1-b), (.93/2+w/2, 1-b), (.93/2+w/2, 0), (.93/2-w/2, 0), (.93/2-w/2, 1-b), (0, 1-b)]]),
 P=(.94, [[(0, 0), (0, 1), (.94-c, 1), (.94, 1-c), (.94, .34+c), (.94-c, .34), (w, .34), (w, 0)], [(w, .34+b), (w, 1-b), (.94-w-.05, 1-b), (.94-w, 1-b-.05), (.94-w, .34+b+.05), (.94-w-.05, .34+b)]]),
 **{"7": (.80, [[(0, 1), (.80, 1), (.80, .80), (.42, 0), (.09, 0), (.43, .768), (0, .768)]])},
 H=(.98, [[(0, 0), (0, 1), (w, 1), (w, .5+b/2), (.98-w, .5+b/2), (.98-w, 1), (.98, 1), (.98, 0), (.98-w, 0), (.98-w, .5-b/2), (w, .5-b/2), (w, 0)]]),
)
SEVEN = [[(0, 1), (.80, 1), (.80, .80), (.42, 0), (.05, 0), (.415, .765), (.215, .765), (.17, .665), (0, .665)]]
def rnd(polys, r=.018):                                          # soften corners the way cut vinyl masks do (outer + inner)
    from shapely.geometry import Polygon; import shapely.ops as so
    P = [Polygon(p).buffer(0) for p in polys]; out = []; used = [False]*len(P)
    for i, p in enumerate(P):
        for j, q in enumerate(P):
            if i != j and not used[j] and p.contains(q.representative_point()) and p.area > q.area: p = p.difference(q); used[j] = True
        P[i] = p
    for i, p in enumerate(P):
        if used[i]: continue
        g = p.buffer(-r, quad_segs=6).buffer(2*r, quad_segs=6).buffer(-r, quad_segs=6)
        for k in (g.geoms if hasattr(g, "geoms") else [g]): out += [np.array(k.exterior.coords)[:-1]] + [np.array(h.coords)[:-1] for h in k.interiors]
    return out
def word(t="GRIFFITH", gap=.135, slant=.44):                     # -> polygons centred on (0, 0), width
    out, x = [], 0.0
    for ch in t:
        W, P = GL[ch]; out += [np.array([(x + px + slant*py, py - .5) for px, py in p]) for p in P]; x += W + gap
    W = x - gap + slant; return rnd([p - [W/2, 0] for p in out]), W
def seven(slant=.30): return rnd([np.array([(px + slant*py - .55, py - .5) for px, py in p]) for p in SEVEN], .02)
# crown emblem, normalised to height 1
_g = np.array([(908, 458), (430, 458), (385, 465), (345, 482), (310, 507), (285, 540), (112, 806), (106, 826), (114, 842), (132, 848), (560, 848), (620, 844), (662, 832), (690, 808), (802, 628), (803, 620), (797, 614), (490, 614), (442, 690), (592, 690), (554, 750), (518, 767), (533, 745), (326, 745), (317, 739), (318, 728), (414, 562), (428, 549), (448, 545), (674, 545), (656, 576), (828, 548), (848, 541), (862, 526)], float)
EMBLEM = rnd([np.c_[(_g[:, 0] - 505)/390, -(_g[:, 1] - 653)/390]], .022)

@njit(parallel=True, fastmath=True, cache=True)
def value_noise(x, y, z, seed):
    o = np.empty(len(x), np.float32)
    def h(i, j, k): n = (i*374761393 + j*668265263 + k*2147483647 + seed*1274126177) & 0xffffffff; n = ((n ^ (n >> 13))*1274126177) & 0xffffffff; return ((n ^ (n >> 16)) & 0xffff)/65535.0
    for q in prange(len(x)):
        i, j, k = int(np.floor(x[q])), int(np.floor(y[q])), int(np.floor(z[q])); fx, fy, fz = x[q]-i, y[q]-j, z[q]-k; fx = fx*fx*(3-2*fx); fy = fy*fy*(3-2*fy); fz = fz*fz*(3-2*fz); s = 0.0
        for a in range(2):
            for bb in range(2):
                for cc in range(2): s += h(i+a, j+bb, k+cc)*(fx if a else 1-fx)*(fy if bb else 1-fy)*(fz if cc else 1-fz)
        o[q] = s
    return o
def noise(P, f, seed=1, oct=1):
    s, a, t = 0, 1.0, 0
    for o in range(oct): q = P.astype(np.float64)*f*2**o + 100; s = s + a*value_noise(q[:, 0], q[:, 1], q[:, 2], seed + o*17); t += a; a *= .5
    return s/t
def lin(*c): f = lambda x: x/12.92 if x <= .04045 else ((x + .055)/1.055)**2.4; return np.array([f(q/255) for q in c], np.float32)
def smooth(a, b, x): t = np.clip((x - a)/(b - a), 0, 1); return t*t*(3 - 2*t)
