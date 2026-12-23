"""Tailor the race suit around the dress-pose body: smoothed offset surface -> cut openings -> isotropic remesh -> pattern regions, limb coordinates, seams.
python driver_garment.py body.npz weights.npz garment.npz [edge_mm]"""
import sys
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes
from driver_rig import J0 as J, B, BN, SC, rot, xf, skin, slim      # the pattern is drafted on the original arm length

RJ = {k: v * SC for k, v in J.items()}
ABD = 50.0                                                    # extra arm abduction of the dress pose, degrees


def dress(V, W):
    """standing pose with open arms; returns verts, bone transforms, joints"""
    T = {b: np.eye(4)[:3] for b in BN}
    Q = dict(RJ)
    for s, sg in (("R", 1), ("L", -1)):
        R = rot([0, 1, 0], np.radians(-sg * ABD))
        p = RJ[f"sho.{s}"]
        M = xf(R, p, p)
        for b in ("uparm", "loarm", "hand"):
            T[f"{b}.{s}"] = M
        for j in ("elb", "wri", "han"):
            Q[f"{j}.{s}"] = R @ (RJ[f"{j}.{s}"] - p) + p
    T = np.array([T[b] for b in BN])
    return skin(V, W, T), T, Q


def seg_param(P, a, b):
    d = b - a
    L = np.linalg.norm(d)
    u = d / L
    return (P - a) @ u, u, L


def polyline(P, pts):
    """closest point on polyline -> arc length s, distance, tangent"""
    best = np.full(len(P), 1e9)
    S = np.zeros(len(P))
    U = np.zeros_like(P)
    C = np.zeros_like(P)
    acc = 0
    for i, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
        t, u, L = seg_param(P, a, b)
        lo = -9 if i == 0 else 0
        hi = 9 if i == len(pts) - 2 else L
        t = np.clip(t, lo, hi)
        q = a + t[:, None] * u
        d = np.linalg.norm(P - q, axis=1)
        m = d < best
        best[m] = d[m]
        S[m] = acc + t[m]
        U[m] = u
        C[m] = q[m]
        acc += L
    return S, best, U, C


def sm(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def ease(P, Q):
    """offset of the suit from the body in metres"""
    z = P[:, 2] / SC
    e = np.full(len(P), 0.024)
    e = np.where(z < 1.02, 0.020, e)                          # hips
    e = e + 0.008 * sm(1.05, 1.12, z) * sm(1.28, 1.18, z)      # blouson fullness above the belt
    e = np.where(z < 0.80, 0.025 - 0.005 * sm(0.3, 0.1, z), e)
    e = e - 0.017 * sm(1.36, 1.43, z)                          # neck / collar
    for s in "LR":
        S, d, U, C = polyline(P, [Q[f"sho.{s}"], Q[f"elb.{s}"], Q[f"wri.{s}"]])
        La = np.linalg.norm(Q[f"elb.{s}"] - Q[f"sho.{s}"])
        Lt = La + np.linalg.norm(Q[f"wri.{s}"] - Q[f"elb.{s}"])
        es = 0.0205 - 0.002 * sm(La * 0.8, Lt, S) - 0.008 * sm(Lt - 0.05, Lt, S)
        w = sm(0.02, 0.09, S) * (d < 0.13)
        e = e * (1 - w) + es * w
    return e


def build(V, F, Q, h=0.007, sig=0.0115):
    # dense surface samples with normals
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(b - a, c - a)
    ar = np.linalg.norm(n, axis=1) / 2
    n = n / (2 * ar[:, None] + 1e-15)
    rng = np.random.default_rng(0)
    N = 420000
    t = rng.choice(len(F), N, p=ar / ar.sum())
    r1, r2 = np.sqrt(rng.random(N)), rng.random(N)
    S = a[t] * (1 - r1)[:, None] + b[t] * (r1 * (1 - r2))[:, None] + c[t] * (r1 * r2)[:, None]
    lo = np.array([-1.0, -0.30, -0.02]) * SC
    hi = np.array([1.0, 0.36, 1.62]) * SC
    dims = np.ceil((hi - lo) / h).astype(int)
    gx = [lo[i] + h * np.arange(dims[i]) for i in range(3)]
    G = np.stack(np.meshgrid(*gx, indexing="ij"), -1).reshape(-1, 3)
    tr = cKDTree(S)
    d, i = tr.query(G, distance_upper_bound=0.12, workers=8)
    far = ~np.isfinite(d)
    i = np.where(far, 0, i)
    # sign from the mean of a few neighbours' normals
    sg = np.sign(((G - S[i]) * n[t[i]]).sum(1))
    d = np.where(far, 0.12, d) * np.where(far, 1, sg)
    # deep interior points that are "far" are only inside the trunk core: flood by region growing is unnecessary at 12 cm
    phi = d - ease(G, Q)
    phi = gaussian_filter(phi.reshape(dims), sig / h)
    X, T, _, _ = marching_cubes(phi, 0.0, spacing=(h, h, h))
    X = X + lo
    T = T[:, ::-1] if np.sum(np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]) * (X[T].mean(1) - np.array([0, 0, 1.0]))) < 0 else T
    return X, T


def clip(X, G, f):
    """cut a triangle mesh along f = 0, keep f > 0"""
    X = X.copy()
    f = np.where(np.abs(f) < 1e-6, 1e-6, f)
    pos = f > 0
    k = pos[G].sum(1)
    out = [G[k == 3]]
    mid = {}
    newX = []

    def cut(a, b):
        key = (a, b) if a < b else (b, a)
        if key not in mid:
            t = f[a] / (f[a] - f[b])
            mid[key] = len(X) + len(newX)
            newX.append(X[a] + t * (X[b] - X[a]))
        return mid[key]

    for t in np.where((k == 1) | (k == 2))[0]:
        g = G[t]
        if k[t] == 1:
            i = int(np.argmax(pos[g]))
            a, b, c = g[i], g[(i + 1) % 3], g[(i + 2) % 3]
            out.append([[a, cut(a, b), cut(a, c)]])
        else:
            i = int(np.argmin(pos[g]))
            a, b, c = g[i], g[(i + 1) % 3], g[(i + 2) % 3]
            p, q = cut(b, a), cut(c, a)
            out.append([[b, c, q], [b, q, p]])
    G = np.concatenate([np.asarray(o, int).reshape(-1, 3) for o in out])
    X = np.r_[X, np.array(newX).reshape(-1, 3)]
    u, inv = np.unique(G, return_inverse=True)
    return X[u], inv.reshape(-1, 3)


def openings(X, Q):
    """signed fields, positive = keep"""
    f = []
    nk = RJ["neck"]
    nd = np.array([0, 0.30, 1.0])
    nd = nd / np.linalg.norm(nd)
    f.append(-((X - (nk + np.array([0, 0.02, 0.048]))) @ nd))
    for s in "LR":
        u = Q[f"wri.{s}"] - Q[f"elb.{s}"]
        u = u / np.linalg.norm(u)
        k = -((X - (Q[f"wri.{s}"] - u * 0.012)) @ u)
        f.append(np.where(np.linalg.norm(X - Q[f"wri.{s}"], axis=1) < 0.25, k, 1.0))
        k = X[:, 2] - 0.105 * SC
        f.append(k)
    return np.min(np.array(f), 0)


def tidy(G, tr):
    """merge stray islands of a region into whatever surrounds them (they would become separate pattern pieces)"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    E = np.sort(np.r_[G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]], 1)
    f = np.tile(np.arange(len(G)), 3)
    o = np.lexsort((E[:, 1], E[:, 0]))
    E, f = E[o], f[o]
    k = np.where((E[1:] == E[:-1]).all(1))[0]
    a, b = f[k], f[k + 1]
    tr = tr.copy()
    for _ in range(6):
        s = tr[a] == tr[b]
        n, lb = connected_components(coo_matrix((np.ones(s.sum()), (a[s], b[s])), shape=(len(G), len(G))), directed=False)
        sz = np.bincount(lb)
        main_ = {r: np.bincount(lb[tr == r]).argmax() for r in np.unique(tr)}
        stray = np.array([lb[i] != main_[tr[i]] for i in range(len(G))])
        if not stray.any():
            break
        for x, y in ((a, b), (b, a)):
            m = stray[x] & (tr[x] != tr[y])
            tr[x[m]] = tr[y[m]]
    print("stray faces left", int(stray.sum()))
    return tr


def main(body, weights, out, edge=6.0, fine=0.0):
    import pymeshlab
    d = np.load(body)
    W = np.load(weights)["W"].astype(float)
    V0 = slim(d["V"] * SC, W)
    F = d["F"]
    V, T, Q = dress(V0, W)
    X, G = build(V, F, Q)
    X, G = clip(X, G, openings(X, Q))
    ms = pymeshlab.MeshSet(verbose=False)
    ms.add_mesh(pymeshlab.Mesh(X, G))
    ms.meshing_remove_connected_component_by_face_number(mincomponentsize=5000)
    ms.meshing_remove_unreferenced_vertices()
    ms.apply_coord_laplacian_smoothing(stepsmoothnum=6, boundary=False)
    ms.meshing_isotropic_explicit_remeshing(iterations=12, targetlen=pymeshlab.PureValue(edge / 1000), featuredeg=60, checksurfdist=False)
    if fine:                                                  # the lens sees the right sleeve and shoulder at 0.5 mm/px: finer cloth there
        for cond in ("(x > 0.035) && (z > %.3f)" % (1.10 * SC), "(x < -0.36) && (z > %.3f)" % (1.05 * SC)):
            ms.compute_selection_by_condition_per_vertex(condselect=cond)
            ms.compute_selection_transfer_vertex_to_face(inclusive=True)
            ms.meshing_isotropic_explicit_remeshing(iterations=8, targetlen=pymeshlab.PureValue((fine if ">" in cond[:4] else fine * 1.35) / 1000), featuredeg=60, checksurfdist=False, selectedonly=True)
        ms.set_selection_none()
    ms.meshing_remove_duplicate_vertices()
    ms.meshing_repair_non_manifold_edges()
    ms.meshing_repair_non_manifold_vertices()
    m = ms.current_mesh()
    X, G = m.vertex_matrix().copy(), m.face_matrix().copy()
    L = np.linalg.norm(X[G[:, 0]] - X[G[:, 1]], axis=1)
    print("garment", len(X), len(G), "edge mm", (L.mean() * 1000).round(2), (L.min() * 1000).round(2), (L.max() * 1000).round(2))
    # outward orientation
    vol = np.einsum("ij,ij->i", X[G[:, 0]], np.cross(X[G[:, 1]], X[G[:, 2]])).sum()
    if vol < 0:
        G = G[:, ::-1]
    # --- pattern coordinates per vertex
    reg = np.zeros(len(X), int)                               # 0 torso front,1 torso back,2/3 sleeve R/L,4/5 leg R/L
    S = np.zeros(len(X))
    PH = np.zeros(len(X))
    arm = np.zeros(len(X))
    for s, sg, rid in (("R", 1, 2), ("L", -1, 3)):
        # armhole: slightly dropped set-in sleeve
        na = np.array([sg * 0.97, 0.0, -0.05])
        na /= np.linalg.norm(na)
        pa = RJ[f"sho.{s}"] + np.array([sg * 0.006, 0, 0]) * SC
        af = (X - pa) @ na
        near = np.linalg.norm(np.cross(X - Q[f"sho.{s}"], (Q[f"elb.{s}"] - Q[f"sho.{s}"]) / np.linalg.norm(Q[f"elb.{s}"] - Q[f"sho.{s}"])), axis=1) < 0.16
        m = (af > 0) & near & (X[:, 2] > 0.95 * SC)
        reg[m] = rid
        s_, dd, U, C = polyline(X, [Q[f"sho.{s}"], Q[f"elb.{s}"], Q[f"wri.{s}"]])
        # angle about the limb: 0 = outside/top of the arm, +90 = front (+Y), 180 = underarm
        e1 = np.array([sg * 1.0, 0, 0.55])
        e1 = e1 - U * (U @ e1)[:, None]
        e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
        e2 = np.array([0, 1.0, 0]) - U * U[:, 1:2]
        e2 -= e1 * (e1 * e2).sum(1, keepdims=True)
        e2 /= np.linalg.norm(e2, axis=1, keepdims=True)
        r = X - C
        ph = np.arctan2((r * e2).sum(1), (r * e1).sum(1))
        S[m], PH[m] = s_[m], ph[m]
        arm = np.where(near, np.where(np.abs(af) < np.abs(arm) + (arm == 0) * 9, af, arm), arm)
    leg = (reg == 0) & (X[:, 2] < 0.985 * SC)
    for s, sg, rid in (("R", 1, 4), ("L", -1, 5)):
        m = leg & (sg * X[:, 0] > 0)
        reg[m] = rid
        s_, dd, U, C = polyline(X, [Q[f"hip.{s}"], Q[f"kne.{s}"], Q[f"ank.{s}"]])
        r = X - C
        ph = np.arctan2(r[:, 1], sg * r[:, 0])                 # 0 = outside, +90 front, 180 inside
        S[m], PH[m] = s_[m], ph[m]
    t = reg == 0
    ph = np.arctan2(X[:, 1] + 0.012, X[:, 0])
    PH[t] = ph[t]
    S[t] = X[t, 2]
    reg[t & (X[:, 1] < -0.012 - 0.0 * X[:, 2])] = 1
    # warp direction per triangle: along the limb / vertical on the torso
    tr = np.round(np.median(reg[G], axis=1)).astype(int)
    tr = tidy(G, tr)
    D = np.tile([0, 0, 1.0], (len(G), 1))
    c = X[G].mean(1)
    for s, a, b in (("R", 2, 4), ("L", 3, 5)):
        _, _, U, _ = polyline(c, [Q[f"sho.{s}"], Q[f"elb.{s}"], Q[f"wri.{s}"]])
        D[tr == a] = U[tr == a]
        _, _, U, _ = polyline(c, [Q[f"hip.{s}"], Q[f"kne.{s}"], Q[f"ank.{s}"]])
        D[tr == b] = U[tr == b]
    np.savez(out, X=X, F=G, reg=reg, treg=tr, S=S, PH=PH, D=D, body=V, bodyF=F, dressT=T, **{"Q_" + k.replace(".", "_"): v for k, v in Q.items()})
    print("regions", np.bincount(tr))


if __name__ == "__main__":
    main(*sys.argv[1:4], *(float(a) for a in sys.argv[4:6]))
