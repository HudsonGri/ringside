"""Driver skeleton: rest joints of the CC0 Blender Studio male body, heat weights (Blender), numpy skinning + IK. +Y forward, left = -X, metres."""
import numpy as np
SC = 1.02                                                   # 1.684 m base mesh -> 1.72 m driver (arm reach matches the reference framing)
J = {                                                        # rest joints in base-mesh metres (before SC); .R = +X
    "pelvis": (0, -0.005, 0.90), "spine": (0, -0.005, 1.02), "chest": (0, -0.025, 1.17), "neck": (0, -0.035, 1.405), "head": (0, 0.012, 1.50), "top": (0, 0.03, 1.68),
    "clav.R": (0.03, 0.0, 1.375), "sho.R": (0.185, -0.022, 1.335), "elb.R": (0.292, -0.012, 1.085), "wri.R": (0.372, 0.066, 0.868), "han.R": (0.405, 0.10, 0.785),
    "hip.R": (0.095, 0.0, 0.862), "kne.R": (0.143, -0.012, 0.462), "ank.R": (0.176, -0.066, 0.075), "toe.R": (0.215, 0.07, 0.015)}
for k in [k for k in J if k.endswith(".R")]:
    J[k[:-1] + "L"] = (-J[k][0], J[k][1], J[k][2])
J = {k: np.array(v, float) for k, v in J.items()}
J0 = {k: v.copy() for k, v in J.items()}                    # joints of the base mesh; the pattern coordinates (S along the arm) of suit and textures are measured on these
KA, KF = 0.945, 1.040                                       # upper arm 26.3 cm between joints (about 34 cm shoulder top to elbow tip), forearm 25.9 cm: what the seat allows with the elbow tucked in
NARROW = 0.012                                              # shoulders narrower by this much per side: they have to pass between the wings of the seat
for s in "RL":
    J[f"elb.{s}"] = J0[f"sho.{s}"] + KA * (J0[f"elb.{s}"] - J0[f"sho.{s}"])
    J[f"wri.{s}"] = J[f"elb.{s}"] + KF * (J0[f"wri.{s}"] - J0[f"elb.{s}"])
    J[f"han.{s}"] = J[f"wri.{s}"] + (J0[f"han.{s}"] - J0[f"wri.{s}"])
    for k in ("sho", "elb", "wri", "han"):
        J[f"{k}.{s}"][0] -= NARROW / SC * (1 if s == "R" else -1)
LA0 = float(np.linalg.norm(J0["elb.R"] - J0["sho.R"]) * SC)    # pattern coordinate of the elbow
LT0 = LA0 + float(np.linalg.norm(J0["wri.R"] - J0["elb.R"]) * SC)      # and of the wrist


def lengthen(V, S_, sho, elb, wri, w=1.0):
    """move points of an arm (joints sho, elb, wri of the original length, S_ = arc length along it) onto the longer arm"""
    u1, u2 = (elb - sho) / np.linalg.norm(elb - sho), (wri - elb) / np.linalg.norm(wri - elb)
    L1, L2 = np.linalg.norm(elb - sho), np.linalg.norm(wri - elb)
    d = np.clip(S_, 0, L1)[:, None] * (KA - 1) * u1 + np.clip(S_ - L1, 0, L2)[:, None] * (KF - 1) * u2
    return V + d * (w[:, None] if np.ndim(w) else w)
# bone: (head joint, tail joint, parent bone)
B = {"pelvis": ("pelvis", "spine", None), "spine": ("spine", "chest", "pelvis"), "chest": ("chest", "neck", "spine"), "neck": ("neck", "head", "chest"), "head": ("head", "top", "neck")}
for s in ("L", "R"):
    B.update({f"clav.{s}": (f"clav.{s}", f"sho.{s}", "chest"), f"uparm.{s}": (f"sho.{s}", f"elb.{s}", f"clav.{s}"), f"loarm.{s}": (f"elb.{s}", f"wri.{s}", f"uparm.{s}"),
              f"hand.{s}": (f"wri.{s}", f"han.{s}", f"loarm.{s}"), f"thigh.{s}": (f"hip.{s}", f"kne.{s}", "pelvis"), f"shin.{s}": (f"kne.{s}", f"ank.{s}", f"thigh.{s}"), f"foot.{s}": (f"ank.{s}", f"toe.{s}", f"shin.{s}")})
BN = list(B)


def slim(V, W, arm=(0.86, 0.92), leg=0.92, torso=(0.93, 0.94)):
    """lean racing driver from the athletic base mesh (V already scaled by SC, rest pose)"""
    V = V.copy()
    R = {k: v * SC for k, v in J0.items()}
    ix = {b: i for i, b in enumerate(BN)}

    def radial(V, a, b, k0, k1, m):
        u = (b - a) / np.linalg.norm(b - a)
        L = np.linalg.norm(b - a)
        t = np.clip((V - a) @ u, -0.5 * L, 1.5 * L)
        c = a + t[:, None] * u
        k = 1 - (1 - (k0 + (k1 - k0) * np.clip(t / L, 0, 1))) * m
        return c + (V - c) * k[:, None]

    tw = W[:, [ix[b] for b in ("pelvis", "spine", "chest", "clav.L", "clav.R")]].sum(1)
    c = np.array([0, -0.012])
    V[:, 0] = c[0] + (V[:, 0] - c[0]) * (1 - (1 - torso[0]) * tw)
    V[:, 1] = c[1] + (V[:, 1] - c[1]) * (1 - (1 - torso[1]) * tw)
    for s in "LR":
        V = radial(V, R[f"sho.{s}"], R[f"elb.{s}"], arm[0], arm[0] + .02, W[:, ix[f"uparm.{s}"]])
        V = radial(V, R[f"elb.{s}"], R[f"wri.{s}"], arm[0] + .02, arm[1], W[:, ix[f"loarm.{s}"]])
        V = radial(V, R[f"hip.{s}"], R[f"kne.{s}"], leg, leg, W[:, ix[f"thigh.{s}"]])
        V = radial(V, R[f"kne.{s}"], R[f"ank.{s}"], leg, leg, W[:, ix[f"shin.{s}"]])
    return V


def narrow(V, full):
    """shoulder girdle drawn in; full = points that move with the arms"""
    q = lambda a, b, x: np.clip((x - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((x - a) / (b - a), 0, 1))
    w = np.maximum(q(.085 * SC, .185 * SC, np.abs(V[:, 0])) * q(.98 * SC, 1.10 * SC, V[:, 2]), full)
    V = V.copy()
    V[:, 0] -= np.sign(V[:, 0]) * NARROW * w
    return V


def long_arms(V, W):
    """slimmed rest body with the original arms -> the driver's longer arms"""
    ix = {b: i for i, b in enumerate(BN)}
    V = V.copy()
    for s in "LR":
        a, b, c = (J0[f"{k}.{s}"] * SC for k in ("sho", "elb", "wri"))
        u1, u2 = (b - a) / np.linalg.norm(b - a), (c - b) / np.linalg.norm(c - b)
        L1 = np.linalg.norm(b - a)
        w = W[:, [ix[f"{k}.{s}"] for k in ("uparm", "loarm", "hand")]].sum(1)
        m = w > 1e-4
        t1, t2 = (V[m] - a) @ u1, (V[m] - b) @ u2
        S_ = np.where((t2 > 0) & (t1 > .8 * L1), L1 + t2, np.clip(t1, 0, L1))
        V[m] = lengthen(V[m], S_, a, b, c, w[m])
    wa = W[:, [ix[f"{k}.{s}"] for k in ("uparm", "loarm", "hand") for s in "LR"]].sum(1)
    return narrow(V, np.clip(wa * 1.2, 0, 1))


def rot(axis, a):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def align(a, b):
    """shortest rotation taking direction a to b"""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    c = np.cross(a, b)
    s = np.linalg.norm(c)
    d = a @ b
    if s < 1e-9:
        return np.eye(3) if d > 0 else rot(np.cross(a, [1, 0, 0]) + 1e-6, np.pi)
    return rot(c, np.arctan2(s, d))


def skin(V, W, T):
    """V (n,3) rest, W (n,b) weights, T (b,3,4) rest->posed"""
    out = np.zeros_like(V)
    for b in range(T.shape[0]):
        w = W[:, b]
        m = w > 1e-4
        out[m] += w[m, None] * (V[m] @ T[b, :, :3].T + T[b, :, 3])
    return out


def xf(R, p0, p1):
    """rotate by R about rest point p0, land it on p1"""
    return np.c_[R, p1 - R @ p0]


if __name__ == "__main__":                                   # blender -b -P driver_rig.py -- male.npz weights.npz
    import bpy, sys
    a = sys.argv[sys.argv.index("--") + 1:]
    d = np.load(a[0])
    V, F = d["V"], d["F"]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    me = bpy.data.meshes.new("b")
    me.from_pydata(V.tolist(), [], F.tolist())
    o = bpy.data.objects.new("b", me)
    bpy.context.scene.collection.objects.link(o)
    ar = bpy.data.armatures.new("a")
    ao = bpy.data.objects.new("a", ar)
    bpy.context.scene.collection.objects.link(ao)
    bpy.context.view_layer.objects.active = ao
    bpy.ops.object.mode_set(mode="EDIT")
    for n, (h, t, p) in B.items():
        e = ar.edit_bones.new(n)
        e.head, e.tail = J[h], J[t]
    for n, (h, t, p) in B.items():
        if p:
            ar.edit_bones[n].parent = ar.edit_bones[p]
    bpy.ops.object.mode_set(mode="OBJECT")
    o.select_set(True)
    ao.select_set(True)
    bpy.context.view_layer.objects.active = ao
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    W = np.zeros((len(V), len(BN)))
    gi = {g.index: BN.index(g.name) for g in o.vertex_groups}
    for v in me.vertices:
        for g in v.groups:
            W[v.index, gi[g.group]] = g.weight
    s = W.sum(1)
    print("WEIGHTS zero rows", (s < 1e-6).sum(), "of", len(V))
    # any failed vertex: nearest weighted neighbour
    bad = np.where(s < 1e-6)[0]
    good = np.where(s >= 1e-6)[0]
    for i in bad:
        W[i] = W[good[np.argmin(((V[good] - V[i]) ** 2).sum(1))]]
    W /= W.sum(1, keepdims=True)
    np.savez(a[1], W=W.astype(np.float32), names=np.array(BN))
    print("WEIGHTS ok", {n: int((W[:, i] > .5).sum()) for i, n in enumerate(BN)})
