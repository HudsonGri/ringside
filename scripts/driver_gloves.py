"""New gloves on a finished bake: only DRV_Glove_R and DRV_Glove_L are computed again, every other cache is a hard link to the old one.
python driver_gloves.py v11 v12          then  blender -b out/driver_v11.blend -P driver_gloves.py -- v11 v12   (points the caches of the blend at the new folder)
With SMOOTH_GLOVES=1 the gloves come out as they were up to v11."""
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.path.expanduser("~/ring/out/driver_cache"))


def posed(HD, TR, fingers, i):
    return {s: X + TR["shake"][i] for s, X in HD.fists(float(TR["steer"][i]), {s: TR["elb" + s][i] - TR["shake"][i] for s in "RL"}, fingers[i]).items()}


def fit(HD, TR, fingers, old):
    """share of the relief every point may keep so that it does not sink deeper into the wheel than the smooth glove did -> driver/glove_fit.npz"""
    from driver_contact import Mesh
    from driver_rig import rot
    p = Path("driver/glove_fit.npz")
    if p.exists():
        p.unlink()
    HD._D.clear()
    h = HD.load()
    co = np.load("driver/collide.npz")
    wheel = Mesh(co["wheel_V"].astype(float), co["wheel_F"], True)
    n = len(TR["steer"])
    was = {s: np.memmap(ROOT / old / f"DRV_Glove_{s}.pc2", "<f4", "r", 32, (n, len(h[s + "_v"]), 3)) for s in "RL"}
    keep = {s: np.ones(len(h[s + "_v"])) for s in "RL"}
    for i in range(0, n, 5):
        G = posed(HD, TR, fingers, i)
        Rw = rot(HD.M[:, 2], np.radians(float(TR["steer"][i])))
        for s in "RL":
            X0 = np.asarray(was[s][i]).astype(float)
            m = np.where(np.linalg.norm(G[s] - X0, axis=1) > 1e-4)[0]
            d0, d1 = (wheel.dist((q[m] - HD.C) @ Rw + HD.C, .03)[0] for q in (X0, G[s]))
            keep[s][m[(d1 < .0002) & (d1 < d0 - .0001)]] = 0
    out = {}
    for s in "RL":
        f = h[s + "_f"]
        e = np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]
        k = keep[s]
        for r in range(9):                                      # fades in over nine rows of points, about 12 mm
            q = k.copy()
            np.minimum.at(q, e[:, 0], k[e[:, 1]] + .11)
            np.minimum.at(q, e[:, 1], k[e[:, 0]] + .11)
            k = np.minimum(k, q)
        out[s] = k * k * (3 - 2 * k)
        print("relief taken back", s, "fully at", int((keep[s] == 0).sum()), "partly at", int(((k > 0) & (k < 1)).sum()), "points", flush=True)
    np.savez(p, **out)
    HD._D.clear()


def bake(old, new):
    import driver_act
    import driver_hand as HD
    z = np.load("driver/track.npz")
    TR = {k: z[k] for k in ("steer", "elbR", "elbL", "shake")}
    fingers = driver_act.act()["fingers"]
    if not os.environ.get("SMOOTH_GLOVES"):
        fit(HD, TR, fingers, old)
    a, b = ROOT / old, ROOT / new
    b.mkdir(exist_ok=True)
    for f in a.glob("*.pc2"):
        g = b / f.name
        if g.exists():
            g.unlink()
        if not f.name.startswith("DRV_Glove_"):
            os.link(f, g)
    out = {}
    for i in range(len(TR["steer"])):
        G = posed(HD, TR, fingers, i)
        for s in "RL":
            out.setdefault(s, np.empty((len(TR["steer"]), len(G[s]), 3), "<f4"))[i] = G[s]
    for s in "RL":
        f = a / f"DRV_Glove_{s}.pc2"
        head = f.read_bytes()[:32]
        nv, _, _, ns = np.frombuffer(head, "<i4", 4, 16)
        assert (ns, nv) == out[s].shape[:2] and np.isfinite(out[s]).all()
        was = np.fromfile(f, "<f4", offset=32).reshape(ns, nv, 3)
        d = np.linalg.norm(out[s] - was, axis=2) * 1000
        (b / f.name).write_bytes(head + out[s].tobytes())
        print("Glove", s, "against", old, "largest difference mm", round(float(d.max()), 4), "points moved over 0.01 mm", int((d.max(0) > .01).sum()), "of", nv, flush=True)
    np.savez("driver/gloves_first.npz", R=out["R"][0], L=out["L"][0])


def blend(old, new):
    import bpy
    first = np.load(os.path.expanduser("~/ring/driver/gloves_first.npz"))
    n = 0
    for o in bpy.data.objects:
        for m in o.modifiers:
            if m.type == "MESH_CACHE":
                assert f"/{old}/" in m.filepath.replace("\\", "/"), m.filepath
                m.filepath = m.filepath.replace(f"/{old}/", f"/{new}/")
                n += 1
        if o.name in ("DRV_Glove_R", "DRV_Glove_L"):
            o.data.vertices.foreach_set("co", first[o.name[-1]].astype(np.float32).ravel())
            o.data.update()
    bpy.ops.wm.save_as_mainfile(filepath=os.path.expanduser(f"~/ring/out/driver_{new}.blend"), compress=False)
    print("SAVED", new, "caches repointed", n)


if __name__ == "__main__":
    if "bpy" in sys.modules or "blender" in Path(sys.executable).name.lower() or "--" in sys.argv:
        blend(*sys.argv[sys.argv.index("--") + 1:][:2])
    else:
        bake(*sys.argv[1:3])
