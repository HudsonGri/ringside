"""Head restraint modelled after current FIA 8858-2010 devices (HANS III / Stand21 class, shapes read off product photos): one-piece carbon moulding with an open
horseshoe collar, two flat legs with a rounded rim, rubber friction inlays, wide soft pads, bolted tether guides. Implicit surfaces -> marching cubes, so every edge is truly rounded.
Frame: x right, y forward, z up, metres (same frame as the helmet kit's device, so helmet clips and tether length keep their relation).
python driver_hans.py -> driver/hans.npz"""
import sys
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

LY = np.array([-.125, -.10, -.08, -.06, -.04, -.02, .0, .02, .04, .06, .08, .10, .12, .14, .16, .18])
LZ = np.array([.0340, .0490, .0610, .0710, .0785, .0832, .0853, .0848, .0815, .0765, .0700, .0610, .0492, .0358, .0225, .0075])    # size M, moulded to this driver's shoulder line
RO = np.array([-.36, -.38, -.39, -.40, -.40, -.37, -.31, -.22, -.12, -.07, -.05, -.05, -.05, -.06, -.07, -.09])          # the legs twist: they slope outwards over the shoulder and lie flat on the chest
Y1 = .166                                                     # front end of the legs
TILT = np.radians(17)                                         # collar leans back
BASE = np.array([0, -.1120, .0400])                           # foot of the collar


_Z, _R = CubicSpline(LY, LZ), CubicSpline(LY, RO)


def zc(y):
    return _Z(np.clip(y, LY[0], LY[-1]))


def roll(y):
    return _R(np.clip(y, LY[0], LY[-1]))


def slope(y):
    return (zc(y + .004) - zc(y - .004)) / .008


_X = CubicSpline([-.13, -.10, -.02, .06, .12, .18], [.0940, .0960, .0968, .0942, .0908, .0862])


def xc(y):
    return _X(np.clip(y, -.13, .18))


def hw(y):
    """half width of a leg, rounded off at the front and flaring into the shoulder web at the back"""
    w = .0348 + .0040 * (.5 - .5 * np.tanh((y + .045) / .030)) - .0040 * (.5 + .5 * np.tanh((y - .090) / .040))
    q = np.clip((y - (Y1 - .030)) / .030, 0, 1)
    b = np.clip((-.066 - y) / .038, 0, 1)
    return w * np.sqrt(np.maximum(1 - q ** 2.6, 1e-6)) * np.sqrt(np.maximum(1 - b ** 3.0, 1e-6))


def rbox(dx, dz, hx, hz, r):
    """2D rounded box distance"""
    qx, qz = np.abs(dx) - (hx - r), np.abs(dz) - (hz - r)
    return np.hypot(np.maximum(qx, 0), np.maximum(qz, 0)) + np.minimum(np.maximum(qx, qz), 0) - r


def smin(a, b, k):
    h = np.clip(.5 + .5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def leg_uv(X, Y, Z):
    """across, above-the-floor and end distance of the leg at every grid point (right side, use |x|)"""
    s, r = slope(Y), roll(Y)
    u = np.abs(X) - xc(Y)
    return u, (Z - zc(Y) - r * u) / np.sqrt(1 + s * s + r * r), np.maximum(Y - Y1, -.104 - Y)


_YB = CubicSpline([0, .03, .06, .09, .125], [-.116, -.1125, -.101, -.080, -.058], bc_type=((1, 0.0), (2, 0.0)))
_ZB = CubicSpline([0, .03, .06, .09, .125], [.0350, .0365, .0490, .0610, .0590], bc_type=((1, 0.0), (1, 0.0)))
_TY = CubicSpline([0, .03, .06, .09, .125], [1.15, 1.06, .78, .38, .08], bc_type=((1, 0.0), (1, 0.0)))


def bowf(x):
    return .012 * (x / .06) ** 2                               # the collar wraps a little round the neck


def f_shell(X, Y, Z):
    u, h, e = leg_uv(X, Y, Z)
    w = hw(Y)
    rh = np.clip((Y + .096) / .030, 0, 1)
    rh = rh * rh * (3 - 2 * rh)                                # no lip at the back: there the shoulder belt runs off to the seat
    wing = np.clip((-.030 - Y) / .040, 0, 1) * (np.abs(X) > xc(Y)) * .0030        # the outer rear corner stands up and keeps the belt on
    plate = rbox(u, h, w, .0021, .0020)
    rim = rbox(np.abs(u) - (w - .0034), h - (.0026 * rh + .8 * wing), .0034, .0021 + .0017 * rh + wing, .0021)       # rounded lip along both sides
    leg = np.maximum(smin(plate, rim, .003), e)
    # collar plane coordinates
    cy, sy = np.cos(TILT), np.sin(TILT)
    dy, dz = Y - BASE[1], Z - BASE[2]
    v = dz * cy - dy * sy                                      # up the collar
    d = dy * cy + dz * sy - bowf(X)                            # out of plane, + = towards the neck
    ow = np.interp(v, [-.02, .02, .07, .135], [.064, .0585, .0550, .0500])
    iw = np.interp(v, [.02, .07, .12], [.0375, .0365, .0330])

    def rrect(hx, y0, y1, r):
        qx, qy = np.abs(X) - (hx - r), np.abs(v - (y0 + y1) / 2) - ((y1 - y0) / 2 - r)
        return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r

    outer = rrect(ow, -.034, .1420, .034)
    inner = rrect(iw, .0270, .1130, .022)
    ring = np.maximum(outer, -inner)
    skin = np.maximum(ring, np.abs(d) - .0021)
    lip = np.minimum(np.hypot(np.minimum(np.abs(outer + .0030) - .0008, 9), 0 * d), np.abs(inner - .0030) - .0008)
    lip = np.maximum(np.maximum(lip, 0) * 1.0 + np.minimum(lip, 0), np.abs(d + .0042) - .0048) - .0016                  # returned edges with a full radius: the section is a shallow channel
    lip = np.maximum(lip, ring - .0003)
    col = smin(skin, lip, .0040)
    # shoulder web: a swept band from the foot of the collar out to the legs, meeting them from below
    ax = np.abs(X)
    yb, zb, ty = _YB(np.minimum(ax, .125)), _ZB(np.minimum(ax, .125)), _TY(np.minimum(ax, .125))      # stands up behind the neck, lies flat where it meets the leg
    ny, nz = np.cos(ty), np.sin(ty)
    aa, bb = (Y - yb) * ny + (Z - zb) * nz, -(Y - yb) * nz + (Z - zb) * ny
    web = np.maximum(rbox(aa, bb, .0225, .0025, .0024), ax - (.086 + .02 * (Y + .11)))
    f = smin(col, web, .016)
    # nothing of the web rises above the floor of the leg: the belt's bed stays clean
    top = np.maximum(np.maximum(np.abs(u) - w, np.abs(h - .014) - .0119), np.abs(Y + .010) - .110)
    f = np.maximum(f, -top)
    return smin(f, leg, .0085)


def f_pad(X, Y, Z):
    """covered foam under each leg, wider than the leg and rolled at the edges"""
    u, h, _ = leg_uv(X, Y, Z)
    h = h + .0098
    q = np.clip((Y - (Y1 + .010 - .036)) / .036, 0, 1)
    b = np.clip((-.050 - Y) / .040, 0, 1)
    w = (.0432 + .0030 * np.exp(-((Y + .03) / .05) ** 2) - .0040 * (.5 + .5 * np.tanh((Y - .10) / .04))) * np.sqrt(np.maximum(1 - q ** 2.4, 1e-6)) * np.sqrt(np.maximum(1 - b ** 3, 1e-6))
    puff = .0004 * np.sin(Y * 210) * np.cos(u * 160)
    return np.maximum(rbox(u, h, w, .0072, .0068) + puff, np.maximum(Y - (Y1 + .010), -.088 - Y))


def f_grip(X, Y, Z):
    """moulded rubber inlay on the floor of the leg, where the shoulder belt lies"""
    u, h, _ = leg_uv(X, Y, Z)
    h = h - .0026
    q = np.clip((Y - (Y1 - .008 - .026)) / .026, 0, 1)
    b = np.clip((-.040 - Y) / .018, 0, 1)
    w = (hw(np.clip(Y, -.060, Y1 - .031)) - .0078) * np.sqrt(np.maximum(1 - q ** 2.4, 1e-6)) * np.sqrt(np.maximum(1 - b ** 2.6, 1e-6))
    return np.maximum(rbox(u, h, w, .0010, .0009), np.maximum(Y - (Y1 - .008), -.058 - Y))


def mesh(f, lo, hi, h, smooth=2, blur=0.0):
    g = [np.arange(a, b + h, h) for a, b in zip(lo, hi)]
    X, Y, Z = np.meshgrid(*[q.astype(np.float32) for q in g], indexing="ij")
    v = f(X, Y, Z).astype(np.float32)
    if blur:
        v = gaussian_filter(v, blur)                           # every edge gets a small honest radius
    V, F, _, _ = marching_cubes(v, 0.0, spacing=(h, h, h))
    V = V + np.array(lo)
    i = np.r_[F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]]
    j = np.r_[F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]]
    n = np.bincount(i, minlength=len(V))[:, None]
    for k in range(smooth * 2):                                # Taubin: no shrink
        L = np.stack([np.bincount(i, V[j, a], len(V)) for a in range(3)], 1) / n - V
        V = V + (.5 if k % 2 == 0 else -.52) * L
    vol = np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum()
    return V, F if vol > 0 else F[:, ::-1]


def reduce(V, F, n):
    try:
        import pymeshlab
    except ImportError:
        return V, F
    m = pymeshlab.MeshSet(verbose=False)
    m.add_mesh(pymeshlab.Mesh(V, F))
    if len(F) > n:
        m.meshing_decimation_quadric_edge_collapse(targetfacenum=n, preservenormal=True, preservetopology=True, qualitythr=.5)
    q = m.current_mesh()
    return q.vertex_matrix().copy(), q.face_matrix().copy()


def cframe():
    """collar frame: columns x, up the collar, out of the back"""
    cy, sy = np.cos(TILT), np.sin(TILT)
    return np.stack([[1.0, 0, 0], [0, -sy, cy], [0, -cy, -sy]], 1)


UPT = .0700                                                   # the tether crosses the collar at this height
IN, OUT_ = .0368, .0552                                       # inner and outer lip of the upright there


def back(x):
    """how far the crest of the lips stands out behind the collar plane at x"""
    return .0106 - bowf(np.asarray(x, float))


def guides():
    """anodised guide plates with two button-head bolts each on the back of the collar uprights; the tether slides under them"""
    Q = cframe()
    out = {}
    for s, sg in (("R", 1), ("L", -1)):
        x0 = .0460
        th = -sg * np.arctan((back(OUT_) - back(IN)) / (OUT_ - IN)) * -1
        A = np.array([[np.cos(th), 0, -np.sin(th)], [0, 1, 0], [np.sin(th), 0, np.cos(th)]])       # plate lies along the chord between the lips
        c = np.array([sg * x0, UPT, (back(IN) + back(OUT_)) / 2 + .0034])
        put = lambda v: (v @ A.T + c) @ Q.T + BASE
        plate = lambda X, Y, Z: np.maximum(rbox(X, np.maximum(np.abs(Y) - .0150, 0), .0064, .0062, .0060), np.abs(Z) - .0013)
        post = lambda X, Y, Z: np.minimum(np.maximum(np.hypot(X, Y - .0162) - .0040, np.abs(Z + .0044) - .0044), np.maximum(np.hypot(X, Y + .0162) - .0040, np.abs(Z + .0044) - .0044))
        f = lambda X, Y, Z: np.minimum(plate(X, Y, Z), post(X, Y, Z))
        V, F = mesh(f, (-.009, -.024, -.011), (.009, .024, .004), .0005, 1, .6)
        out[f"Hans_guide_{s}"] = reduce(put(V), F, 6000)
        Vs, Fs, k = [], [], 0
        a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        for dy in (.0162, -.0162):                             # button heads with a hex socket
            hexr = lambda t: .0016 / np.cos((t + np.pi / 6) % (np.pi / 3) - np.pi / 6)
            rows = [[(0.0, t, .0016) for t in a], [(hexr(t), t, .0016) for t in a], [(hexr(t), t, .0034) for t in a], [(.0021, t, .0036) for t in a], [(.0031, t, .0031) for t in a], [(.0038, t, .0020) for t in a], [(.0039, t, .0012) for t in a]]
            v = np.array([[r * np.cos(t), dy + r * np.sin(t), z] for row in rows for r, t, z in row])
            m = len(rows)
            f_ = [(i * 24 + j, i * 24 + (j + 1) % 24, (i + 1) * 24 + (j + 1) % 24) for i in range(m - 1) for j in range(24)] + [(i * 24 + j, (i + 1) * 24 + (j + 1) % 24, (i + 1) * 24 + j) for i in range(m - 1) for j in range(24)]
            Vs.append(put(v))
            Fs.append(np.array(f_)[:, ::-1] + k)
            k += len(v)
        out[f"Hans_bolts_{s}"] = (np.concatenate(Vs), np.concatenate(Fs))
    return out


def tether_path(n=41, th=.0014):
    """centre line of the sliding tether behind the collar (device frame), right to left, pulled taut over the lips; and the direction of its width"""
    Q = cframe()
    x = np.linspace(.0585, -.0585, n)
    o = np.where(np.abs(x) < IN, back(IN), np.where(np.abs(x) < OUT_, back(x), back(OUT_) - 1.15 * (np.abs(x) - OUT_)))
    P = np.stack([x, np.full(n, UPT), o + th / 2 + .0013], 1)
    return P @ Q.T + BASE, Q[:, 1]


def shell_uv(V, F):
    """metres on the laminate, per corner: the plies follow collar, web and legs like hand-laid cloth. On the legs the cloth runs on over the rounded edge and down the side without a break:
    a switch of the direction from one triangle to the next shows as a sawtooth in every highlight"""
    c = V[F].mean(1)
    cy, sy = np.cos(TILT), np.sin(TILT)
    v = (c[:, 2] - BASE[2]) * cy - (c[:, 1] - BASE[1]) * sy
    d = (c[:, 1] - BASE[1]) * cy + (c[:, 2] - BASE[2]) * sy - bowf(c[:, 0])
    col = (np.abs(d) < .013) & (v > .004) & (np.abs(c[:, 0]) < .080)
    leg = ~col & (np.abs(c[:, 0]) > .062) & (c[:, 1] > -.106)
    P = V[F]
    ys = np.linspace(-.14, .19, 400)
    arc = np.r_[0, np.cumsum(np.hypot(np.diff(ys), np.diff(zc(ys))))]
    N = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-15
    uv = np.empty((len(F), 3, 2))
    uv[..., 0] = P[..., 0]
    vv = (P[..., 2] - BASE[2]) * cy - (P[..., 1] - BASE[1]) * sy
    dd = (P[..., 1] - BASE[1]) * cy + (P[..., 2] - BASE[2]) * sy
    wall = np.abs(N @ np.array([0, cy, sy])) < .5              # returned edges of the collar: unrolled round the corner
    uv[..., 1] = np.where(col[:, None], vv, np.interp(P[..., 1], ys, arc))
    uv[..., 0] = np.where((col & wall)[:, None], P[..., 0] + dd * np.sign(P[..., 0]), uv[..., 0])
    # legs: height of the upper face along y and across the leg; what lies below it at the outer or inner edge is added to the way across
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    g = np.arange(-.14, .1901, .002)
    for sg in (1, -1):
        m = np.abs(V[:, 0]) > .055
        m &= np.sign(V[:, 0]) == sg
        k = np.clip(np.rint((V[m, 1] + .14) / .002).astype(int), 0, len(g) - 1)
        top, lo, hi = np.full(len(g), -9.0), np.full(len(g), 9.0), np.full(len(g), -9.0)
        np.maximum.at(top, k, V[m, 2])
        np.minimum.at(lo, k, np.abs(V[m, 0]))
        np.maximum.at(hi, k, np.abs(V[m, 0]))
        ok = top > -9
        sm = lambda q, f: gaussian_filter1d(f(np.interp(g, g[ok], q[ok]), 5), 3, mode="nearest")
        top, mid = sm(top, maximum_filter1d), gaussian_filter1d(np.interp(g, g[ok], (lo[ok] + hi[ok]) / 2), 6, mode="nearest")
        f = leg & (np.sign(c[:, 0]) == sg)
        y, x = P[f][..., 1], np.abs(P[f][..., 0])
        drop = np.maximum(np.interp(y, g, top) - P[f][..., 2], 0)
        out = np.tanh((x - np.interp(y, g, mid)) / .004)       # +1 beyond the middle of the leg, -1 on the inner half
        uv[f, :, 0] = sg * (x + out * drop)
    web = ~col & ~leg
    uv[..., 1] = np.where(web[:, None], P[..., 1] * .6 - P[..., 2] * 1.0, uv[..., 1])
    reg = np.where(col, 0, np.where(leg, 1, 2))
    return uv, reg


def reweave():
    """only the laminate coordinates of a finished driver/hans.npz again: python driver_hans.py weave"""
    d = dict(np.load("driver/hans.npz"))
    uv, reg = shell_uv(d["Hans_shell|V"], d["Hans_shell|F"])
    d.update(shell_uv=uv.astype(np.float32), shell_reg=reg)
    np.savez("driver/hans.npz", **d)
    print("shell weave laid again", uv.shape)


if __name__ == "__main__":
    if sys.argv[1:] == ["weave"]:
        reweave()
        sys.exit()
    out = {}
    H = float(sys.argv[1]) if len(sys.argv) > 1 else .0011
    V, F = mesh(f_shell, (-.150, -.205, -.004), (.150, .176, .172), H, 3, .9)
    print("shell raw", len(F))
    out["Hans_shell"] = reduce(V, F, 110000)
    for s, sg in (("R", 1), ("L", -1)):
        lo, hi = ((.03, -.10, -.020), (.155, .185, .100)) if sg > 0 else ((-.155, -.10, -.020), (-.03, .185, .100))
        out[f"Hans_pad_{s}"] = reduce(*mesh(f_pad, lo, hi, .0014, 3, .8), 20000)
        lo, hi = ((.03, -.08, .010), (.150, .165, .106)) if sg > 0 else ((-.150, -.08, .010), (-.03, .165, .106))
        out[f"Hans_grip_{s}"] = reduce(*mesh(f_grip, lo, hi, .0007, 2, .6), 14000)
    out.update(guides())
    P, up = tether_path()
    uv, reg = shell_uv(*out["Hans_shell"])
    np.savez("driver/hans.npz", names=np.array(list(out)), tether=P, tether_up=up, shell_uv=uv.astype(np.float32), shell_reg=reg, **{k + "|V": v[0] for k, v in out.items()}, **{k + "|F": v[1] for k, v in out.items()})
    for k, (V, F) in out.items():
        print(k, len(V), len(F), V.min(0).round(3), V.max(0).round(3))
