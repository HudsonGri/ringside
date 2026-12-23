"""assemble.py, ext=1: puts the outside of our own race car (out/ego_ext.blend, collection EGO_EXT) into the scene. Hides the cockpit file's plain body meshes, hangs everything on EGO, keeps the four wheels on the road while the body heaves, pitches and rolls, steers and spins them, keys the lamps."""
import bpy, json, math, numpy as np
def Rx(a): c, s, o, i = np.cos(a), np.sin(a), 0*a, 0*a + 1; return np.stack([np.stack([i, o, o], -1), np.stack([o, c, -s], -1), np.stack([o, s, c], -1)], -2)
def Ry(a): c, s, o, i = np.cos(a), np.sin(a), 0*a, 0*a + 1; return np.stack([np.stack([c, o, s], -1), np.stack([o, i, o], -1), np.stack([-s, o, c], -1)], -2)
def Rz(a): c, s, o, i = np.cos(a), np.sin(a), 0*a, 0*a + 1; return np.stack([np.stack([c, -s, o], -1), np.stack([s, c, o], -1), np.stack([o, o, i], -1)], -2)
def attach(col, ego, A, key, sc, SUB, ratio=12.0):
    D = bpy.data; mine = set(col.all_objects); E = {k[4:]: np.asarray(v, float) for k, v in A.items() if k.startswith("ego_")}; W = json.loads(col["wheels"]); hid = 0
    for n in json.loads(col["hides"]) + ["Emblem_Emblem_0"]:         # (the maker's badge on the nose stood as a blank white shield on the stripe)
        o = D.objects.get(n)
        if o and o not in mine: o.hide_render = True; o.hide_viewport = True; hid += 1
    for o in mine:
        if o.parent is None: o.parent = ego
    Tb, Rb = np.stack([E["x"], E["y"], E["z"] + E["heave"]], -1), Rz(E["yaw"]) @ Rx(E["grade"] - E["pitch"]) @ Ry(E["bank"] + E["roll"])          # the body, as assemble.py poses EGO
    Tw, Rw = np.stack([E["x"], E["y"], E["wz"]], -1), Rz(E["yaw"]) @ Rx(E["wgrade"]) @ Ry(E["wbank"])                                              # the road under the wheels
    ir = Rb.transpose(0, 2, 1); sg = math.copysign(1., float(np.corrcoef(np.asarray(A["steer"], float), E["k"])[0, 1])); st = sg*np.radians(np.asarray(A["steer"], float))/ratio; reff = (A["ego_s"][-1] - A["ego_s"][0])/(E["spin"][-1] - E["spin"][0]); tr = []
    for k, w in W.items():
        hub, wh = D.objects["EGO_HUB_" + k], D.objects["EGO_WHEEL_" + k]; hub.rotation_mode = wh.rotation_mode = "XYZ"; p = np.array([w["x"], w["y"], w["z"]]); q = np.einsum("nij,nj->ni", ir, Tw + np.einsum("nij,j->ni", Rw, p) - Tb); [key(hub, "location", i, q[:, i]) for i in range(3)]; tr.append((k, round(1000*float((q[:, 2] - w["z"]).min())), round(1000*float((q[:, 2] - w["z"]).max()))))
        key(hub, "rotation_euler", 1, w["camber"] + E["wbank"] - E["bank"] - E["roll"]); key(wh, "rotation_euler", 0, -E["spin"]*float(reff)/w["R"])
        if k[0] == "F": key(hub, "rotation_euler", 2, st)
    for n, st_ in (("LL_LEAD", "INCLUDE"), ("LL_NOT_LEAD", "EXCLUDE")):          # as on the Porsche: the wide soft sun gives its light, its mirror image drops to a fifth (else roof and rear deck turn into white sheets)
        c = D.collections.get(n)
        if c and col.name not in c.children: c.children.link(col); [setattr(q.light_linking, "link_state", st_) for q, k in zip(c.collection_children, c.children) if k == col]
    vl = sc.view_layers[0]; vl["ego_tail"] = 1.0; vl["ego_head"] = 1.0; vl["ego_brake"] = 0.0; vl["ego_rain"] = 1.0; t = np.asarray(A["t"], float)
    key(sc, 'view_layers["%s"]["ego_brake"]' % vl.name, 0, np.clip((E["brake"] - .05)/.06, 0, 1), SUB); key(sc, 'view_layers["%s"]["ego_rain"]' % vl.name, 0, (((t*4.0 + .42) % 1.0) < .5).astype(float), SUB)
    print("EGO_EXT", len(mine), "objects,", hid, "body meshes of the cockpit hidden, wheel travel in the body mm", tr, "steer deg", round(math.degrees(st.min()), 2), round(math.degrees(st.max()), 2), "sign", sg, "rolling radius", round(float(reff), 4))
