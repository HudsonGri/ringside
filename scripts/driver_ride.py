"""How the suit rides on the driver: every point of the cloth seen from the bones beneath it.
D_b(t) = motion of bone b since the reference posture, M(t) = its blend with the (smoothed) weights of the skin under the cloth. X(t) = M(t) r(t): r is the cloth with the motion of the body
taken out, the only place where a stiff suit may change, and only slowly."""
import numpy as np
from scipy.ndimage import gaussian_filter1d

from driver_rig import BN


def cloth_weights(g, L, n=30):
    from driver_contact import Mesh
    W = np.load("driver_src/weights.npz")["W"].astype(float)
    V, F, X = g["body"].astype(float), g["bodyF"], g["X"].astype(float)
    d, q, k = Mesh(V, F, False).dist(X, .16)
    assert (k >= 0).all(), int((k < 0).sum())
    a, b, c = (V[F[k, j]] for j in range(3))
    u, v, w = b - a, c - a, q - a
    d00, d01, d11, d20, d21 = ((x * y).sum(1) for x, y in ((u, u), (u, v), (v, v), (w, u), (w, v)))
    e = d00 * d11 - d01 * d01 + 1e-18
    m, o = np.clip((d11 * d20 - d01 * d21) / e, 0, 1), np.clip((d00 * d21 - d01 * d20) / e, 0, 1)
    B = np.stack([np.clip(1 - m - o, 0, 1), m, o], 1)
    C = (W[F[k]] * B[..., None]).sum(1)
    r = g["reg"]
    ban = np.zeros((6, len(BN)), bool)                          # a sleeve hangs on its own arm, a trouser leg on its own leg
    for i, bn in enumerate(BN):
        root = bn.split(".")[0]
        if root in ("uparm", "loarm", "hand"):
            ban[[4, 5], i] = True
            ban[2 if bn.endswith("L") else 3, i] = True
        if root in ("thigh", "shin", "foot"):
            ban[[2, 3], i] = True
            ban[4 if bn.endswith("L") else 5, i] = True
        if root in ("neck", "head"):                           # the collar sits on the shoulders, not on the head
            ban[:, i] = True
    C[ban[r]] = 0
    for _ in range(n):
        C = .4 * C + .6 * (L @ C)
    C[ban[r]] = 0
    return C / C.sum(1, keepdims=True)


class Ride:
    def __init__(s, T, g, L, base, C=None):
        """T (frames, bones, 3, 4), base = the bones in the reference posture"""
        s.C = cloth_weights(g, L) if C is None else C
        R0, t0 = base[:, :, :3], base[:, :, 3]
        Ri = np.transpose(R0, (0, 2, 1))
        s.D = np.empty((len(T), len(BN), 3, 4))
        s.D[..., :3] = T[..., :3] @ Ri[None]
        s.D[..., 3] = T[..., 3] - np.einsum("tbij,bj->tbi", s.D[..., :3], t0)

    def M(s, t):
        return np.einsum("nb,bij->nij", s.C, s.D[t])

    def inv(s, t, X):
        """cloth of frame t -> its shape in the reference posture"""
        m = s.M(t)
        q = X - m[..., 3]
        return np.linalg.solve(m[..., :3], q[..., None])[..., 0]

    def put(s, t, r):
        m = s.M(t)
        return np.einsum("nij,nj->ni", m[..., :3], r) + m[..., 3]


_S = {}


def _part(a):
    lo, hi, what = a
    R, src, dst = _S["ride"], np.load(_S["src"], mmap_mode="r"), np.load(_S["dst"], mmap_mode="r+")
    for t in range(lo, hi):
        dst[t] = R.inv(t, src[t].astype(float)) if what == "inv" else R.put(t, src[t].astype(float))


def run(R, src, dst, what, n, procs=12):
    """all frames of one .npy file into another, in the frame of the bones (inv) or back into the car (put)"""
    from multiprocessing import get_context
    A = np.load(src, mmap_mode="r")
    np.lib.format.open_memmap(dst, "w+", np.float32, A.shape).flush()
    _S.update(ride=R, src=src, dst=dst)
    cut = np.linspace(0, n, 4 * procs + 1).astype(int)
    with get_context("fork").Pool(procs) as p:
        p.map(_part, [(a, b, what) for a, b in zip(cut[:-1], cut[1:]) if b > a], chunksize=1)


def posture_shape(r, steer, keep=.35, lim=.0025, sigma=9.0):
    """stiff cloth has one shape for every posture of the arms: r (frames, points, 3) becomes a smooth function of the slow steering angle; of the rest (cloth that hangs on or slips) only a small
    slow part is kept. Returns the new r and what was explained"""
    s = gaussian_filter1d(np.asarray(steer, float), 5.0, mode="nearest") / 25
    P = np.stack([np.ones_like(s), s, s ** 2, s ** 3], 1)
    q = gaussian_filter1d(r, 2.0, axis=0, mode="nearest")
    A = np.linalg.solve(P.T @ P + 1e-3 * len(s) * np.diag([0, .1, 1, 2]), P.T)
    for _ in range(3):                                          # frames in which the cloth jumps count less
        c = np.tensordot(A, q, (1, 0))
        fit = np.tensordot(P, c, (1, 0)).astype(np.float32)
        e = np.sqrt(np.mean(np.sum((q - fit) ** 2, 2), 1))
        w = 1 / (1 + (e / (1.5 * np.median(e))) ** 4)
        A = np.linalg.solve((P * w[:, None]).T @ P + 1e-3 * w.sum() * np.diag([0, .1, 1, 2]), (P * w[:, None]).T)
    d = gaussian_filter1d(r - fit, sigma, axis=0, mode="nearest") * keep
    m = np.linalg.norm(d, axis=2, keepdims=True) + 1e-9
    d *= lim * np.tanh(m / lim) / m
    return fit + d, (float(np.median(np.linalg.norm(r - fit, axis=2))) * 1000, float(np.percentile(np.linalg.norm(r - fit, axis=2)[::7, ::7], 95)) * 1000, w.min())


def slow(R, sigma):
    """frames x points x 3, low-pass with sigma frames"""
    return gaussian_filter1d(R, sigma, axis=0, mode="nearest")
