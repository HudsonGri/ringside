"""Place the helmet on the head and the HANS yoke on the shoulders (rigid fit against the posed body). Shared by sim and assembly."""
import os
import numpy as np
from driver_rig import J, SC, rot, BN
import driver_pose as P

HE = np.array([0.0, 0.016, 1.405])                            # helmet kit origin in the head's rest frame (eye line in the visor opening)


def kit():
    d = np.load("driver/kit.npz")
    return {n: {k: d[f"{n}|{k}"] for k in "VFMN"} | {"UV": d[f"{n}|UV"]} for n in d["names"]}


def helmet_xf(T):
    """4x3 transform kit -> car for a pose T"""
    M = T[BN.index("head")]
    return np.c_[M[:, :3], M[:, :3] @ HE + M[:, 3]]


def ap(M, V):
    return V @ M[:, :3].T + M[:, 3]


HANS = tuple(np.load("driver/hans_fit.npy")) if os.path.exists("driver/hans_fit.npy") else (-8.0, 0.018, 0.728)   # tilt deg, y, z of the yoke in the base pose (driver_hansfit.py)


def hans_xf():
    return np.c_[rot([1, 0, 0], np.radians(HANS[0])), np.array([P.X0, HANS[1], HANS[2]])]


def device():
    """own HANS model (driver_hans.py): {name: (V, F)} in the device frame"""
    d = np.load("driver/hans.npz")
    return {str(n): (d[f"{n}|V"], d[f"{n}|F"]) for n in d["names"]}


def hans_mesh(K=None):
    """collider: shell, rubber inlays and pads, decimated"""
    import pymeshlab
    Vs, Fs, n = [], [], 0
    for k, (V, F) in device().items():
        if k.startswith(("Hans_shell", "Hans_pad", "Hans_grip")):
            m = pymeshlab.MeshSet(verbose=False)
            m.add_mesh(pymeshlab.Mesh(V, F))
            m.meshing_decimation_quadric_edge_collapse(targetfacenum={"s": 22000, "p": 5000, "g": 2500}[k[5]], preservenormal=True, preservetopology=True)
            q = m.current_mesh()
            Vs.append(q.vertex_matrix().copy())
            Fs.append(q.face_matrix().copy() + n)
            n += len(Vs[-1])
    return np.concatenate(Vs), np.concatenate(Fs)


def press(B, HV, HF, gap=0.0072):
    """flesh and padding give way under the yoke: move body verts to stay gap below it; returns displacement"""
    from driver_contact import Mesh
    M = Mesh(HV, HF, True)
    P0 = B.copy()
    m = np.abs(B - HV.mean(0)).max(1) < 0.30
    Q = B[m].copy()
    for _ in range(16):
        d, q, _f = M.dist(Q, .05)
        k = d < gap
        if not k.any():
            break
        g = (Q[k] - q[k]) * np.sign(d[k])[:, None]
        g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-9
        g[:, 2] = np.where(g[:, 2] > .3, -0.5, g[:, 2])       # flesh above the pads goes down, never up through the shell; beside the collar it just gives way
        g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-12
        Q[k] += g * np.clip(gap - d[k], 0, 0.006)[:, None]
    P0[m] = Q
    return P0 - B


def press_seat(B, SV, SF, gap=0.0065, reach=0.05):
    """soft tissue flattens against the shell: body verts closer than gap to the seat (or slightly through it) move back inside"""
    from driver_contact import Mesh
    M = Mesh(SV, SF, True)
    c = B[(B[:, 2] < 0.9)].mean(0)
    Q = B.copy()
    lo, hi = SV.min(0) - .02, SV.max(0) + .02
    m = ((B > lo) & (B < hi)).all(1)
    q = Q[m]
    for _ in range(25):
        d, p, _f = M.dist(q, .06)
        k = (d < gap) & (d > -reach)
        if not k.any():
            break
        g = (q[k] - p[k]) * np.sign(d[k])[:, None]
        g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-9
        s = np.sign((g * (c - q[k])).sum(1))                  # leave towards the body's inside, not through the shell
        g = g * s[:, None]
        step = np.where(s > 0, gap - d[k], np.abs(d[k]) + gap)
        q[k] += g * np.clip(step, 0, .006)[:, None]
    Q[m] = q
    return Q - B
