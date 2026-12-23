"""Signed distances on the GPU (warp) shared by the push-out pass (driver_bake) and the proof of clearances (driver_check).
Solid: closed parts, sign by generalised winding number. Rigid parts are queried in their own frame, deforming ones are refitted."""
import numpy as np
import warp as wp

wp.config.quiet = True
wp.init()
DEV = "cuda:0"


@wp.kernel
def k_wind(m: wp.uint64, p: wp.array(dtype=wp.vec3), rmax: float, d: wp.array(dtype=float), q: wp.array(dtype=wp.vec3), f: wp.array(dtype=int)):
    i = wp.tid()
    r = wp.mesh_query_point_sign_winding_number(m, p[i], rmax, 2.0, 0.5)
    d[i] = 9.0
    f[i] = -1
    if r.result:
        c = wp.mesh_eval_position(m, r.face, r.u, r.v)
        d[i] = wp.length(p[i] - c) * r.sign
        q[i] = c
        f[i] = r.face


@wp.kernel
def k_side(m: wp.uint64, p: wp.array(dtype=wp.vec3), rmax: float, d: wp.array(dtype=float), q: wp.array(dtype=wp.vec3), f: wp.array(dtype=int)):
    i = wp.tid()
    r = wp.mesh_query_point_sign_normal(m, p[i], rmax, 0.001)
    d[i] = 9.0
    f[i] = -1
    if r.result:
        c = wp.mesh_eval_position(m, r.face, r.u, r.v)
        d[i] = wp.length(p[i] - c) * r.sign
        q[i] = c
        f[i] = r.face


@wp.kernel
def k_seg(m: wp.uint64, a: wp.array(dtype=wp.vec3), b: wp.array(dtype=wp.vec3), t: wp.array(dtype=float)):
    i = wp.tid()
    e = b[i] - a[i]
    l = wp.length(e)
    t[i] = -1.0
    if l > 1.0e-7:
        r = wp.mesh_query_ray(m, a[i], e / l, l)
        if r.result:
            t[i] = r.t


def arr(x):
    return wp.array(np.ascontiguousarray(x, np.float32), dtype=wp.vec3, device=DEV)


class Mesh:
    """closed=True: inside/outside by winding number; False: by the side of the nearest face (sheets with a clear outside)"""

    def __init__(s, V, F, closed=True):
        s.F = np.asarray(F, np.int32)
        s.closed = closed
        s.p = arr(V)
        s.m = wp.Mesh(points=s.p, indices=wp.array(s.F.ravel(), dtype=int, device=DEV), support_winding_number=closed)

    def move(s, V):
        wp.copy(s.p, arr(V))
        s.m.refit()

    def dist(s, P, rmax=.05):
        """signed distance (- = inside / behind), nearest point, face; 9.0 beyond rmax"""
        n = len(P)
        d, q, f = wp.zeros(n, dtype=float, device=DEV), wp.zeros(n, dtype=wp.vec3, device=DEV), wp.zeros(n, dtype=int, device=DEV)
        wp.launch(k_wind if s.closed else k_side, n, [s.m.id, arr(P), rmax, d, q, f], device=DEV)
        return d.numpy(), q.numpy(), f.numpy()

    def cross(s, A, B):
        """segments A->B: distance from A to the first crossing, -1 = none"""
        t = wp.zeros(len(A), dtype=float, device=DEV)
        wp.launch(k_seg, len(A), [s.m.id, arr(A), arr(B), t], device=DEV)
        return t.numpy()


def edges(F):
    e = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1)
    return np.unique(e, axis=0)


def ap(M, V):
    return V @ M[:, :3].T + M[:, 3]


def inv(M, V):
    return (V - M[:, 3]) @ M[:, :3]
