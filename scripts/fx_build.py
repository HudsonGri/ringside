"""tmp/fx.npz + tmp/dust -> out/fx.blend (collection FX) + out/dust/*.vdb . Geometry nodes evaluate the closed-form paths, so sub-frame motion blur is exact."""
import bpy, os, sys, json, math, numpy as np, random
from mathutils import Vector, noise, Matrix
R = os.path.expanduser("~/ring"); bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; D = dict(np.load(R + "/tmp/fx.npz")); random.seed(3); rng = np.random.default_rng(3)
col = bpy.data.collections.new("FX"); sc.collection.children.link(col); lib = bpy.data.collections.new("FX_LIB"); col.children.link(lib)
def mat(name, c, r, trans=0.0, spec=.5, var=.35, coat=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; b = nt.nodes["Principled BSDF"]; N, K = nt.nodes.new, nt.links.new; oi = N("ShaderNodeObjectInfo"); hs = N("ShaderNodeHueSaturation"); hs.inputs["Color"].default_value = (*c, 1); mr = N("ShaderNodeMapRange"); mr.inputs[3].default_value = 1 - var; mr.inputs[4].default_value = 1 + var; K(oi.outputs["Random"], mr.inputs[0]); K(mr.outputs[0], hs.inputs["Value"]); tn = N("ShaderNodeTexNoise"); tn.inputs["Scale"].default_value = 60; mx = N("ShaderNodeMix"); mx.data_type = "RGBA"; mx.blend_type = "MULTIPLY"; mx.inputs[0].default_value = .55; K(hs.outputs[0], mx.inputs[6]); K(tn.outputs["Color"], mx.inputs[7]); K(mx.outputs[2], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = r; b.inputs["Specular IOR Level"].default_value = spec; b.inputs["Coat Weight"].default_value = coat; b.inputs["Coat Roughness"].default_value = .25
    if trans: b.inputs["Transmission Weight"].default_value = 0; t_ = N("ShaderNodeBsdfTranslucent"); ms = N("ShaderNodeMixShader"); ms.inputs[0].default_value = trans; K(mx.outputs[2], t_.inputs[0]); K(b.outputs[0], ms.inputs[1]); K(t_.outputs[0], ms.inputs[2]); K(ms.outputs[0], nt.nodes["Material Output"].inputs[0])
    return m
soil = mat("FX_SOIL", (.085, .055, .036), .62, coat=.35); grass = mat("FX_GRASS", (.12, .15, .035), .5, .35); leafm = mat("FX_LEAF", (.34, .155, .055), .48, .30, var=.5)
def lump(name, sub, rough, seed):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=sub, radius=1); o = bpy.context.object; o.name = name; s = Vector((seed*7.1, seed*3.3, 0)); sq = Vector((random.uniform(.75, 1.25), random.uniform(.7, 1.1), random.uniform(.55, .95)))
    for v in o.data.vertices: n = v.co.normalized(); d = 1 + rough*noise.noise(n*1.6 + s) + rough*.55*noise.noise(n*4.2 + s) + rough*.25*noise.noise(n*10 + s); v.co = Vector((n.x*sq.x, n.y*sq.y, n.z*sq.z))*d
    for p in o.data.polygons: p.use_smooth = sub > 2
    o.data.materials.append(soil); return o
def blade(name, bend, n=5, w=.045):
    V, F = [], []
    for i in range(n+1): u = i/n; x = bend*u*u; z = u*math.sqrt(max(.2, 1 - bend*bend*.5)); q = w*(1 - u)**.7; V += [(x, -q, z - .5), (x, q, z - .5)]
    F = [(2*i, 2*i+1, 2*i+3, 2*i+2) for i in range(n)]; me = bpy.data.meshes.new(name); me.from_pydata(V, [], F); me.materials.append(grass); o = bpy.data.objects.new(name, me); sc.collection.objects.link(o); return o
def leaf(name, curl, seed):
    n = 9; V = [(0, 0, 0)]; F = []; random.seed(seed)
    out = [(math.sin(math.pi*i/n)**.75*.31*(1 + .05*math.sin(i*9)), i/n - .5) for i in range(n+1)]; V = []
    for x, y in out: V += [(-x, y, curl*x*x*2.6 + .10*curl*math.sin(y*5)), (0, y, .10*curl*math.sin(y*5)), (x, y, curl*x*x*2.2 + .10*curl*math.sin(y*5) + .05*curl)]
    for i in range(n): a = 3*i; F += [(a, a+1, a+4, a+3), (a+1, a+2, a+5, a+4)]
    V += [(-.008, -.5, 0), (.008, -.5, 0), (.006, -.72, .03), (-.006, -.72, .03)]; b = len(V) - 4; F.append((b, b+1, b+2, b+3)); me = bpy.data.meshes.new(name); me.from_pydata(V, [], F); me.materials.append(leafm); [setattr(p, "use_smooth", True) for p in me.polygons]; o = bpy.data.objects.new(name, me); sc.collection.objects.link(o); return o
def tuft(name, seed):
    base = lump(name, 2, .5, seed); random.seed(seed); bl = []
    for i in range(26): q = blade("tb", random.uniform(-.5, .5), 4, .03); q.matrix_world = Matrix.Translation((random.uniform(-.55, .55), random.uniform(-.55, .55), .75)) @ Matrix.Rotation(random.uniform(0, 6.28), 4, "Z") @ Matrix.Rotation(random.uniform(-.6, .6), 4, "X") @ Matrix.Scale(random.uniform(.8, 1.7), 4); bl.append(q)
    bpy.ops.object.select_all(action="DESELECT"); [q.select_set(True) for q in bl + [base]]; bpy.context.view_layer.objects.active = base; bpy.ops.object.join(); return base
sets = {0: [lump(f"clod{i}", 4, .75, i+1) for i in range(5)], 1: [lump(f"crumb{i}", 2, .55, i+11) for i in range(4)], 2: [blade(f"blade{i}", b_) for i, b_ in enumerate((-.7, -.3, .25, .6))], 3: [tuft(f"tuft{i}", i+31) for i in range(3)], 4: [leaf(f"leaf{i}", c, i) for i, c in enumerate((.9, -.6, .35, 1.4))]}
subs = {}
for k, os_ in sets.items():
    c = bpy.data.collections.new(f"FX_LIB_{k}"); lib.children.link(c); subs[k] = c
    for o in os_: [q.objects.unlink(o) for q in list(o.users_collection)]; c.objects.link(o)
def group(k):
    g = bpy.data.node_groups.new(f"FX_GN_{k}", "GeometryNodeTree"); g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry"); g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry"); N, K = g.nodes.new, g.links.new; gi, go = N("NodeGroupInput"), N("NodeGroupOutput")
    def at(n, ty): a = N("GeometryNodeInputNamedAttribute"); a.data_type = ty; a.inputs["Name"].default_value = n; return next(o for o in a.outputs if o.enabled and o.name == "Attribute")
    def M(op, a, b=None, cl=False):
        n = N("ShaderNodeMath"); n.operation = op; n.use_clamp = cl
        for i, v in enumerate((a, b)):
            if v is None: continue
            if isinstance(v, (int, float)): n.inputs[i].default_value = v
            else: K(v, n.inputs[i])
        return n.outputs[0]
    def V(op, a, b=None, s=None):
        n = N("ShaderNodeVectorMath"); n.operation = op
        for i, v in enumerate((a, b)):
            if v is None: continue
            if isinstance(v, tuple): n.inputs[i].default_value = v
            else: K(v, n.inputs[i])
        if s is not None: K(s, n.inputs["Scale"]) if not isinstance(s, (int, float)) else setattr(n.inputs["Scale"], "default_value", s)
        return n.outputs["Vector"]
    T = M("SUBTRACT", N("GeometryNodeInputSceneTime").outputs["Seconds"], 1/25); t0, t1, tk, kk = at("t0", "FLOAT"), at("t1", "FLOAT"), at("tk", "FLOAT"), at("k", "FLOAT"); u = M("MINIMUM", M("MAXIMUM", M("SUBTRACT", T, t0), 0.0), M("SUBTRACT", t1, t0))
    cg = N("ShaderNodeCombineXYZ"); K(M("DIVIDE", -9.81, kk), cg.inputs[2]); vi = V("ADD", at("w", "FLOAT_VECTOR"), cg.outputs[0]); e = M("DIVIDE", M("SUBTRACT", 1.0, M("EXPONENT", M("MULTIPLY", M("MULTIPLY", kk, u), -1.0))), kk); off = V("ADD", V("SCALE", vi, s=u), V("SCALE", V("SUBTRACT", at("v0", "FLOAT_VECTOR"), vi), s=e))
    sp = N("GeometryNodeSetPosition"); K(gi.outputs[0], sp.inputs["Geometry"]); K(off, sp.inputs["Offset"]); mp = N("GeometryNodeMeshToPoints"); K(sp.outputs[0], mp.inputs["Mesh"]); ci = N("GeometryNodeCollectionInfo"); ci.inputs["Collection"].default_value = subs[k]; ci.inputs["Separate Children"].default_value = True; ci.inputs["Reset Children"].default_value = True
    ip = N("GeometryNodeInstanceOnPoints"); K(mp.outputs[0], ip.inputs["Points"]); K(ci.outputs[0], ip.inputs["Instance"]); ip.inputs["Pick Instance"].default_value = True; rv = N("FunctionNodeRandomValue"); rv.data_type = "INT"; [setattr(i, "default_value", v) for i, v in zip([q for q in rv.inputs if q.enabled and q.name in ("Min", "Max")], (0, len(sets[k]) - 1))]; K(next(o for o in rv.outputs if o.enabled), ip.inputs["Instance Index"])
    er = N("FunctionNodeEulerToRotation"); K(V("ADD", at("rot", "FLOAT_VECTOR"), V("SCALE", at("spin", "FLOAT_VECTOR"), s=u)), er.inputs[0]); K(er.outputs[0], ip.inputs["Rotation"]); K(at("size", "FLOAT"), ip.inputs["Scale"])
    # points that are not in play this frame are removed, not scaled to zero (66k degenerate instances cost more than the forest). The test uses the whole frame, so the count is constant inside one shutter
    Tc = M("DIVIDE", M("SUBTRACT", M("ROUND", N("GeometryNodeInputSceneTime").outputs["Frame"]), 1.0), 25.0); alive = M("LESS_THAN", M("SUBTRACT", Tc, .5/25), tk) if k == 4 else M("MULTIPLY", M("GREATER_THAN", M("ADD", Tc, .5/25), t0), M("LESS_THAN", M("SUBTRACT", Tc, .5/25), tk))
    if k != 4: alive = M("MULTIPLY", alive, M("LESS_THAN", M("SUBTRACT", Tc, 5.0), t1))
    dg_ = N("GeometryNodeDeleteGeometry"); dg_.domain = "POINT"; K(mp.outputs[0], dg_.inputs["Geometry"]); K(M("LESS_THAN", alive, .5), dg_.inputs["Selection"]); K(dg_.outputs[0], ip.inputs["Points"]); K(ip.outputs[0], go.inputs[0]); return g
# nothing in the air may grow into an unreadable dark shard: cap the apparent size (about 9 px radius) by how close a piece ever comes to our lens
A_ = np.load(R + "/out/anim.npz"); ta = A_["t"]; ya = A_["ego_yaw"]; Cx = np.stack([A_["ego_x"] + .169*np.cos(ya) + .117*np.sin(ya), A_["ego_y"] + .169*np.sin(ya) - .117*np.cos(ya), A_["ego_z"] + A_["ego_heave"] + .93], 1); DM = np.full(len(D["t0"]), 1e3)
te_ = np.minimum(D["t1"], np.where(D["tk"] > 1e5, D["t1"], D["tk"])); vi_ = D["w"] + np.array([0, 0, -9.81])/D["k"][:, None]
for f_ in np.linspace(0, 1, 70):
    u_ = np.maximum(te_ - D["t0"], 0)*f_; p_ = D["p0"] + vi_*u_[:, None] + (D["v0"] - vi_)*((1 - np.exp(-D["k"]*u_))/D["k"])[:, None]; T_ = np.clip(D["t0"] + u_, ta[0], ta[-1]); c_ = np.stack([np.interp(T_, ta, Cx[:, i]) for i in range(3)], 1); DM = np.minimum(DM, np.linalg.norm(p_ - c_, axis=1))
# leaves in the Porsche's wake may not fly through our cabin: they end where they would meet our body
lv = np.where(D["kind"] == 4)[0]; gone = 0; hd_ = A_["ego_yaw"]; gr_ = A_["ego_grade"]; E3 = np.stack([A_["ego_x"], A_["ego_y"], A_["ego_z"] + A_["ego_heave"]], 1)
for f_ in np.linspace(0, 1, 260)[::-1]:                       # last sample first, so the earliest hit wins
    T_ = D["t0"][lv] + f_*(np.minimum(D["t1"][lv] + 6, ta[-1]) - D["t0"][lv]); u_ = np.clip(T_ - D["t0"][lv], 0, D["t1"][lv] - D["t0"][lv]); k_ = D["k"][lv]; p_ = D["p0"][lv] + vi_[lv]*u_[:, None] + (D["v0"][lv] - vi_[lv])*((1 - np.exp(-k_*u_))/k_)[:, None]
    c_ = np.stack([np.interp(T_, ta, E3[:, i]) for i in range(3)], 1); y_ = np.interp(T_, ta, hd_); q_ = p_ - c_; lx = q_[:, 0]*np.cos(y_) + q_[:, 1]*np.sin(y_); ly = -q_[:, 0]*np.sin(y_) + q_[:, 1]*np.cos(y_); lz = q_[:, 2] - ly*np.tan(np.interp(T_, ta, gr_)); inn = (abs(lx) < 1.06) & (ly > -2.5) & (ly < 2.5) & (lz > .10) & (lz < 1.22) & (T_ > ta[0]); D["tk"][lv[inn]] = np.minimum(D["tk"][lv[inn]], T_[inn] - .03)
print("LEAVES stopped at our car", int((D["tk"][lv] < 1e5).sum()), "of", len(lv))
cap = np.isin(D["kind"], (0, 3)) & (D["size"]*np.where(D["kind"] == 0, 1.9, 1.5) > .0085*DM); D["size"] = np.where(cap, .0085*DM/np.where(D["kind"] == 0, 1.9, 1.5), D["size"]).astype(np.float32); print("CAPPED", int(cap.sum()), "pieces near the lens")
for k in sets:
    q = D["kind"] == k; n = int(q.sum()); me = bpy.data.meshes.new(f"FX_PTS_{k}"); me.vertices.add(n); me.vertices.foreach_set("co", D["p0"][q].ravel())
    for a in ("v0", "w", "spin", "rot"): me.attributes.new(a, "FLOAT_VECTOR", "POINT").data.foreach_set("vector", D[a][q].ravel())
    for a in ("k", "t0", "t1", "tk", "size"): me.attributes.new(a, "FLOAT", "POINT").data.foreach_set("value", D[a][q]*({0: 1.9, 3: 1.5}.get(k, 1.0) if a == "size" else 1.0))      # drawn larger than simulated: at 17 m a true clod is under a pixel; flight and hits on our glass stay as they were
    o = bpy.data.objects.new(f"FX_{k}", me); col.objects.link(o); md = o.modifiers.new("fly", "NODES"); md.node_group = group(k); print("FX", k, n)
bpy.context.view_layer.update()
try: import openvdb as vdb
except ImportError: import pyopenvdb as vdb
j = json.load(open(R + "/tmp/dust/meta.json")); os.makedirs(R + "/out/dust", exist_ok=True); KEEP = "keepdust" in sys.argv                                # leave the volume files alone while another process is rendering from them
if not KEEP: [os.remove(R + "/out/dust/" + f) for f in os.listdir(R + "/out/dust")]
for f in range(j["F0"], j["F1"] + 1) if not KEEP else ():
    d = np.load(f"{R}/tmp/dust/d_{f:04d}.npy").astype(np.float32)*(j["scale_f"][f - j["F0"]] if "scale_f" in j else j.get("scale", 1.0)); d = 1.6*(1 - np.exp(-d/1.6)); d[d < .003] = 0; g = vdb.FloatGrid(); g.copyFromArray(d); g.name = "density"; g.transform = vdb.createLinearTransform(j["vx"]); g.gridClass = vdb.GridClass.FOG_VOLUME; vdb.write(f"{R}/out/dust/d_{f+1:04d}.vdb", grids=[g])      # file number = Blender frame
v = bpy.data.volumes.new("FX_DUST"); v.filepath = f"{R}/out/dust/d_{j['F0']+1:04d}.vdb"; bpy.context.preferences.filepaths.use_relative_paths = False; v.is_sequence = True; v.frame_start = j["F0"] + 1; v.frame_duration = j["F1"] - j["F0"] + 1; v.frame_offset = j["F0"];                                   # Blender looks up scene_frame - frame_start + 1 + offset
v.name = "FX_DUST"; v.sequence_mode = "CLIP"
dm = bpy.data.materials.new("FX_DUST"); dm.use_nodes = True; nt = dm.node_tree; nt.nodes.clear(); o = nt.nodes.new("ShaderNodeOutputMaterial"); pv = nt.nodes.new("ShaderNodeVolumePrincipled"); pv.inputs["Color"].default_value = (.70, .56, .42, 1); pv.inputs["Density"].default_value = 1.7; pv.inputs["Anisotropy"].default_value = .45; nt.links.new(pv.outputs[0], o.inputs["Volume"]); v.materials.append(dm)
vi = nt.nodes.new("ShaderNodeVolumeInfo"); cr = nt.nodes.new("ShaderNodeValToRGB"); cr.color_ramp.elements[0].position = .02; cr.color_ramp.elements[0].color = (.86, .73, .56, 1); cr.color_ramp.elements[1].position = .32; cr.color_ramp.elements[1].color = (.55, .40, .27, 1); nt.links.new(vi.outputs["Density"], cr.inputs[0]); nt.links.new(cr.outputs[0], pv.inputs["Color"])
tc = nt.nodes.new("ShaderNodeTexCoord"); q_ = nt.nodes.new("ShaderNodeTexNoise"); q_.inputs["Scale"].default_value = 2.6; q_.inputs["Detail"].default_value = 6.0; q_.inputs["Roughness"].default_value = .64; q_.inputs["Distortion"].default_value = .9; nt.links.new(tc.outputs["Object"], q_.inputs["Vector"]); mr = nt.nodes.new("ShaderNodeMapRange"); mr.interpolation_type = "SMOOTHSTEP"; mr.inputs[1].default_value = .47; mr.inputs[2].default_value = .66; mr.inputs[3].default_value = .03; mr.inputs[4].default_value = 8.5; nt.links.new(q_.outputs[0], mr.inputs[0]); nt.links.new(mr.outputs[0], pv.inputs["Density"]); v.render.space = "WORLD"; v.render.step_size = .07      # knots and holes finer than the 15 cm grid: earth in the air, not fog
      # thin veil pale, dense earth dark
vo = bpy.data.objects.new("FX_DUST", v); col.objects.link(vo); vo.location = [q + j["vx"]/2 for q in j["lo"]]
for c in sc.view_layers[0].layer_collection.children["FX"].children: c.exclude = False
for c in lib.children:                                            # templates wait underground; hiding the collection also hid every instance from the render
    for o in c.objects: o.location = (0, 0, -900)
bpy.ops.wm.save_as_mainfile(filepath=R + "/out/fx.blend"); print("FX SAVED")
