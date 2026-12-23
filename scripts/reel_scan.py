"""S4 pass A: laser points of light in the dark. blender -b --factory-startup -P reel_scan.py -> scenes/reel_scan.blend (96 frames, camera REEL_SCAN, 3840x1636)
Points only: no lights, black world, no denoiser needed. The finished world is pass B (reel_scan_world.py); film = A + B in linear light (reel_scan_comp.py)."""
import bpy, numpy as np, os, sys
sys.path.insert(0, os.path.expanduser("~/ring/scripts")); import reel_front as F, lib_ring as L
R = F.R; bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; L.gpu(96); cam = F.make_camera(sc); z = np.load(R + "/geo/reel_scan_pts.npz"); P, k, c = z["p"], z["k"], z["c"]; n = len(P)
me = bpy.data.meshes.new("SCAN"); me.vertices.add(n); me.vertices.foreach_set("co", P.ravel()); a = me.attributes.new("kind", "INT8", "POINT"); a.data.foreach_set("value", k.astype(np.int32)); a = me.attributes.new("col", "BYTE_COLOR", "POINT"); a.data.foreach_set("color_srgb", c.astype(np.float32).ravel()); ob = bpy.data.objects.new("SCAN", me); sc.collection.objects.link(ob)
# ---- material: pure emission, never a light source
m = bpy.data.materials.new("SCAN_LIGHT"); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); N, K = nt.nodes.new, nt.links.new; fr = N("ShaderNodeGroup"); fr.node_tree = F.front_group(); at = N("ShaderNodeAttribute"); at.attribute_name = "col"; cd = N("ShaderNodeCameraData")
def mt(op, a, b=0., c=0.):
    x = N("ShaderNodeMath"); x.operation = op
    for i, v in enumerate((a, b, c)): K(v, x.inputs[i]) if hasattr(v, "node") else setattr(x.inputs[i], "default_value", v)
    return x.outputs[0]
fade = mt("EXPONENT", mt("DIVIDE", cd.outputs["View Distance"], -300.)); st = mt("MULTIPLY", mt("MULTIPLY", at.outputs["Alpha"], mt("ADD", .06, fade)), mt("ADD", 1., mt("MULTIPLY", mt("POWER", fr.outputs["BAND"], 1.6), 9.))); pi = N("ShaderNodePointInfo"); kd = N("ShaderNodeAttribute"); kd.attribute_name = "kind"; Q = fr.outputs["Q"]
def ss(v, a, b): x = N("ShaderNodeMapRange"); x.interpolation_type = "SMOOTHSTEP"; K(v, x.inputs[0]); x.inputs[1].default_value, x.inputs[2].default_value = a, b; return x.outputs[0]
line = mt("MULTIPLY", mt("GREATER_THAN", kd.outputs["Fac"], 1.5), mt("LESS_THAN", kd.outputs["Fac"], 3.5)); run = mt("MULTIPLY", mt("MULTIPLY", ss(Q, -16., 1.), mt("SUBTRACT", 1., ss(Q, 5., 22.))), line)                    # light that runs along rails and road edges with the front
top = mt("MULTIPLY", mt("GREATER_THAN", kd.outputs["Fac"], 3.5), mt("GREATER_THAN", at.outputs["Alpha"], .38)); spark = mt("MULTIPLY", mt("MULTIPLY", top, mt("GREATER_THAN", pi.outputs["Random"], .80)), mt("MULTIPLY", mt("SUBTRACT", 1., ss(mt("DIVIDE", Q, mt("ADD", .25, pi.outputs["Random"])), 10., 430.)), ss(cd.outputs["View Distance"], 70., 150.)))      # one in five of the tree tops goes on sparkling behind the front
keep = mt("MAXIMUM", mt("SUBTRACT", 1., fr.outputs["W"]), mt("MULTIPLY", spark, 1.9)); st = mt("ADD", mt("MULTIPLY", mt("MULTIPLY", st, keep), .42), mt("MULTIPLY", run, 2.2)); em = N("ShaderNodeEmission"); K(at.outputs["Color"], em.inputs[0]); K(st, em.inputs[1]); o = N("ShaderNodeOutputMaterial"); K(em.outputs[0], o.inputs[0]); m.cycles.emission_sampling = "NONE"; me.materials.append(m)
# ---- vertices -> points; never smaller than a radius of 1.1 pixels (lines 1.5) at 3840, so nothing shimmers
t = bpy.data.node_groups.new("SCAN_POINTS", "GeometryNodeTree"); t.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry"); t.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry"); G, J = t.nodes.new, t.links.new; gi, go = G("NodeGroupInput"), G("NodeGroupOutput"); mp = G("GeometryNodeMeshToPoints"); J(gi.outputs[0], mp.inputs["Mesh"]); oi = G("GeometryNodeObjectInfo"); oi.inputs["Object"].default_value = cam; ps = G("GeometryNodeInputPosition"); vd = G("ShaderNodeVectorMath"); vd.operation = "DISTANCE"; J(ps.outputs[0], vd.inputs[0]); J(oi.outputs["Location"], vd.inputs[1]); na = G("GeometryNodeInputNamedAttribute"); na.data_type = "INT"; na.inputs["Name"].default_value = "kind"
def gm(op, a, b=0.):
    x = G("ShaderNodeMath"); x.operation = op
    for i, v in enumerate((a, b)): J(v, x.inputs[i]) if hasattr(v, "node") else setattr(x.inputs[i], "default_value", v)
    return x.outputs[0]
sw = G("GeometryNodeIndexSwitch"); sw.data_type = "FLOAT"; [sw.index_switch_items.new() for _ in range(3)]; J(na.outputs["Attribute"], sw.inputs["Index"])
for i, r in enumerate((.012, .014, .026, .017, .015)): sw.inputs[i + 1].default_value = r
pw = G("GeometryNodeIndexSwitch"); pw.data_type = "FLOAT"; [pw.index_switch_items.new() for _ in range(3)]; J(na.outputs["Attribute"], pw.inputs["Index"])
for i, r in enumerate((1.1, 1.1, 1.55, 1.4, 1.1)): pw.inputs[i + 1].default_value = r
px = gm("MULTIPLY", gm("MULTIPLY", vd.outputs["Value"], 36. / 3840 / F.LENS), pw.outputs[0]); J(gm("MAXIMUM", sw.outputs[0], px), mp.inputs["Radius"]); sm = G("GeometryNodeSetMaterial"); sm.inputs["Material"].default_value = m; J(mp.outputs[0], sm.inputs[0]); J(sm.outputs[0], go.inputs[0]); md = ob.modifiers.new("points", "NODES"); md.node_group = t; ob.cycles.use_deform_motion = False
w = bpy.data.worlds.new("DARK"); w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (0, 0, 0, 1); sc.world = w; cy = sc.cycles; cy.samples = 96; cy.use_denoising = False; cy.max_bounces = 0; cy.use_adaptive_sampling = False; sc.render.use_motion_blur = True; sc.render.motion_blur_shutter = F.SHUTTER; sc.render.film_transparent = False; sc.view_settings.view_transform = "Standard"
bpy.ops.wm.save_as_mainfile(filepath=R + "/scenes/reel_scan.blend", compress=True); print("SCAN SCENE %.1f M points, %.0f MB" % (n / 1e6, os.path.getsize(R + "/scenes/reel_scan.blend") / 1e6))
