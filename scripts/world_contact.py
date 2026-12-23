# executed inside world_build.py: CONTACT_SHADOW, the soft dark ground under the Porsche. A sheet 7 mm above road, kerb and turf that only multiplies what is seen through it.
# It carries its own animation (film frame = 1 + 25 t, from out/anim.npz), so nothing has to be keyed or parented; motion blur works because the sheet moves with the car.
from mathutils.bvhtree import BVHTree
from mathutils import Vector
an_ = np.load(R + "/out/anim.npz"); t_ = an_["t"]; FPS = float(an_["fps"]); NF_ = int(round(t_[-1] * FPS)); KF = np.arange(0, NF_ + 3); tt_ = (KF - 1) / FPS
def lead(k): v = an_["lead_" + k]; o_ = np.interp(tt_, t_, v); a_, b_ = tt_ < t_[0], tt_ > t_[-1]; o_[a_] = v[0] + (tt_[a_] - t_[0]) * (v[8] - v[0]) / (t_[8] - t_[0]); o_[b_] = v[-1] + (tt_[b_] - t_[-1]) * (v[-1] - v[-9]) / (t_[-1] - t_[-9]); return o_
vs, fs, n0 = [], [], 0
for a_ in (g["road"], g["edgeL"], g["edgeR"], g["vergeL"][:, :13], g["vergeR"][:, :13], z_["pr"]): f_ = grid(a_); vs.append(a_.reshape(-1, 3)); fs.append(f_ + n0); n0 += a_.shape[0] * a_.shape[1]
B_ = BVHTree.FromPolygons(np.concatenate(vs).astype(float).tolist(), np.concatenate(fs).tolist()); xs, ys = np.linspace(-1.70, 1.70, 27), np.linspace(-3.30, 3.05, 45); CX, CY = np.meshgrid(xs, ys); cx, cy = CX.ravel(), CY.ravel(); lx_, ly_, lz_, yw_ = lead("x"), lead("y"), lead("wz"), lead("yaw"); co_ = []; miss = 0; dn_ = Vector((0, 0, -1))
for i in range(len(KF)):
    x_ = lx_[i] - math.sin(yw_[i]) * cy + math.cos(yw_[i]) * cx; y_ = ly_[i] + math.cos(yw_[i]) * cy + math.sin(yw_[i]) * cx; zt_ = np.empty(len(cx))
    for j in range(len(cx)):
        h_ = B_.ray_cast(Vector((x_[j], y_[j], lz_[i] + 1.5)), dn_, 4.)[0]
        if h_ is None: miss += 1; zt_[j] = lz_[i]
        else: zt_[j] = h_.z
    co_.append(np.c_[x_, y_, zt_ + .007].astype(np.float32))
k = N("W_contact"); X_, Y_ = k.attr("cx").outputs["Fac"], k.attr("cy").outputs["Fac"]; ax_ = k.math("ABSOLUTE", X_); ay_ = k.math("ABSOLUTE", Y_); RC = .22; qx, qy = k.math("SUBTRACT", ax_, .92 - RC), k.math("SUBTRACT", ay_, 2.24 - RC); mx0 = lambda v: k.math("MAXIMUM", v, 0.); ln_ = k.math("SQRT", k.math("ADD", k.math("POWER", mx0(qx), 2.), k.math("POWER", mx0(qy), 2.))); d_ = k.math("SUBTRACT", k.math("ADD", ln_, k.math("MINIMUM", k.math("MAXIMUM", qx, qy), 0.)), RC)      # distance to the car's outline
bd_ = k.math("POWER", k.rng(d_, .48, -.30, 0., 1., True), 1.2); sq = lambda v: k.math("MULTIPLY", v, v); ty_ = k.math("EXPONENT", k.math("MULTIPLY", -1., k.math("ADD", sq(k.math("DIVIDE", k.math("SUBTRACT", ax_, .77), .20)), sq(k.math("DIVIDE", k.math("SUBTRACT", ay_, 1.225), .27)))))
lane = k.math("MULTIPLY", k.math("EXPONENT", k.math("MULTIPLY", -1., sq(k.math("DIVIDE", k.math("SUBTRACT", ax_, .80), .26)))), k.rng(Y_, -1.45, -1.95, 0., 1., True))      # right behind the rear tyres the swept road is not darkened: the light tracks begin at the rubber
c_ = k.math("MULTIPLY", k.math("SUBTRACT", 1., k.math("MULTIPLY", k.math("MULTIPLY", bd_, .52), k.math("SUBTRACT", 1., k.math("MULTIPLY", lane, .85)))), k.math("SUBTRACT", 1., k.math("MULTIPLY", ty_, .55))); tr_ = k.n("BsdfTransparent"); cc = k.n("CombineColor"); [k.l(c_, cc.inputs[i]) for i in range(3)]; k.l(cc.outputs[0], tr_.inputs[0]); k.done(tr_.outputs[0])
cso = mesh("CONTACT_SHADOW", co_[0], grid(co_[0].reshape(len(ys), len(xs), 3)), k.m, True, W, [("cx", "FLOAT", cx), ("cy", "FLOAT", cy)]); cso.visible_shadow = cso.visible_diffuse = cso.visible_volume_scatter = False
for i, a_ in enumerate(co_): kb = cso.shape_key_add(name="f%04d" % KF[i], from_mix=False); kb.interpolation = "KEY_LINEAR"; kb.data.foreach_set("co", a_.ravel())
sk_ = cso.data.shape_keys; sk_.use_relative = False
for f_, v_ in ((int(KF[0]), 0.), (int(KF[-1]), 10. * (len(KF) - 1))): sk_.eval_time = v_; sk_.keyframe_insert("eval_time", frame=f_)
ac_ = sk_.animation_data.action
for fc in (ac_.fcurves if hasattr(ac_, "fcurves") else [q_ for l_ in ac_.layers for s_ in l_.strips for cb in s_.channelbags for q_ in cb.fcurves]):
    for kp in fc.keyframe_points: kp.interpolation = "LINEAR"
bad = 0.
for f_ in (1, 165, 290, NF_): sc.frame_set(f_); ev = cso.evaluated_get(bpy.context.evaluated_depsgraph_get()).data; w_ = np.empty(len(ev.vertices) * 3, np.float32); ev.vertices.foreach_get("co", w_); bad = max(bad, float(np.abs(w_.reshape(-1, 3) - co_[f_]).max()))
sc.frame_set(1); assert bad < .002, bad; print("contact sheet: %d frames, %d verts, rays missed %d, playback error %.4f m" % (len(KF), len(cx), miss, bad))
