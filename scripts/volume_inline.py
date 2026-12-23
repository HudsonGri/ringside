"""Keeps mist and dust inside the .blend. Blender can pack a .vdb, but then never reads it: it only looks for the file on disk.
So the density goes into a hidden set of points, and a small node group turns it back into the same volume, voxel for voxel.
blender -b SCENE.blend -P volume_inline.py -- out=NEW.blend [viewport=0: only in final renders]"""
import bpy, os, sys, tempfile, numpy as np
def inline(o, viewport=True, log=print):
    import openvdb as vdb
    v = o.data; f = tempfile.mktemp(suffix=".vdb"); d = v.packed_file.data if v.packed_file else open(bpy.path.abspath(v.filepath), "rb").read(); open(f, "wb").write(d)
    names = [g.name for g in vdb.readAllGridMetadata(f)]; g = vdb.read(f, "density"); os.remove(f); lo, hi = (np.array(q) for q in g.evalActiveVoxelBoundingBox()); lo -= 1; hi += 1; n = hi - lo + 1; a = np.zeros(tuple(n), np.float32); g.copyToArray(a, ijk=tuple(int(q) for q in lo))
    p0, p1 = (np.array(g.transform.indexToWorld(tuple(int(c) for c in q))) for q in (lo, hi)); s = (p1 - p0)/(n - 1); t = np.array(g.transform.indexToWorld((1, 0, 0))) - np.array(g.transform.indexToWorld((0, 0, 0))); assert abs(t[1]) + abs(t[2]) < 1e-9, "turned grid"
    me = bpy.data.meshes.new(o.name + "_density"); me.vertices.add(a.size); me.attributes.new("d", "FLOAT", "POINT").data.foreach_set("value", a.ravel()); po = bpy.data.objects.new(o.name + "_density", me)
    N = bpy.data.node_groups.new(o.name + "_volume", "GeometryNodeTree"); N.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry"); N.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry"); nn, L = N.nodes, N.links
    oi = nn.new("GeometryNodeObjectInfo"); oi.inputs["Object"].default_value = po; pos = nn.new("GeometryNodeInputPosition"); sub = nn.new("ShaderNodeVectorMath"); sub.operation = "SUBTRACT"; sub.inputs[1].default_value = p0; div = nn.new("ShaderNodeVectorMath"); div.operation = "DIVIDE"; div.inputs[1].default_value = s; sep = nn.new("ShaderNodeSeparateXYZ"); L.new(pos.outputs[0], sub.inputs[0]); L.new(sub.outputs[0], div.inputs[0]); L.new(div.outputs[0], sep.inputs[0])
    def num(sock):
        q = nn.new("FunctionNodeFloatToInt"); q.rounding_mode = "ROUND"; L.new(sock, q.inputs[0]); return q.outputs[0]
    def imath(op, x, y):
        q = nn.new("FunctionNodeIntegerMath"); q.operation = op; L.new(x, q.inputs[0])
        if isinstance(y, int): q.inputs[1].default_value = y
        else: L.new(y, q.inputs[1])
        return q.outputs[0]
    ix, iy, iz = (num(sep.outputs[k]) for k in range(3)); k = imath("ADD", imath("MULTIPLY", imath("ADD", imath("MULTIPLY", ix, int(n[1])), iy), int(n[2])), iz)
    na = nn.new("GeometryNodeInputNamedAttribute"); na.data_type = "FLOAT"; na.inputs["Name"].default_value = "d"; si = nn.new("GeometryNodeSampleIndex"); si.data_type = "FLOAT"; si.domain = "POINT"; L.new(oi.outputs["Geometry"], si.inputs["Geometry"]); L.new(na.outputs["Attribute"], si.inputs["Value"]); L.new(k, si.inputs["Index"])
    vc = nn.new("GeometryNodeVolumeCube"); L.new(si.outputs["Value"], vc.inputs["Density"]); vc.inputs["Min"].default_value = p0; vc.inputs["Max"].default_value = p1
    for q, m in zip("XYZ", n): vc.inputs["Resolution " + q].default_value = int(m)
    sm = nn.new("GeometryNodeSetMaterial"); sm.inputs["Material"].default_value = v.materials[0]; L.new(vc.outputs["Volume"], sm.inputs["Geometry"]); out = nn.new("NodeGroupOutput"); L.new(sm.outputs["Geometry"], out.inputs[0])
    w = bpy.data.volumes.new(v.name + "_kept"); w.materials.append(v.materials[0])
    for k_ in ("density", "interpolation_method", "wireframe_type", "wireframe_detail"):
        try: setattr(w.display, k_, getattr(v.display, k_))
        except Exception: pass
    r = {q.identifier: getattr(v.render, q.identifier) for q in v.render.bl_rna.properties if not q.is_readonly}; o.data = w; bpy.data.volumes.remove(v); M = o.modifiers.new("kept inside", "NODES"); M.node_group = N; M.show_viewport = viewport
    log("VI", o.name, "grids", names, "voxels", n.tolist(), "size m", np.round(s, 3).tolist(), "sum", round(float(a.sum()), 3), "volume settings", r, "object", o.hide_viewport, o.hide_render, o.display_type)
def apply(viewport=True):
    for o in [o for o in bpy.data.objects if o.type == "VOLUME" and o.data.filepath]: inline(o, viewport)
if __name__ == "__main__":
    a = dict(q.split("=", 1) for q in sys.argv[sys.argv.index("--") + 1:]); apply(a.get("viewport", "1") == "1"); d = bpy.context.evaluated_depsgraph_get()
    if a.get("viewport", "1") == "1":
        for o in bpy.data.objects:
            if o.type == "VOLUME": e = o.evaluated_get(d); print("VI check", o.name, [(g.name, g.is_loaded) for g in e.data.grids], [round(q, 3) for q in e.dimensions])
    bpy.context.preferences.filepaths.save_version = 0; bpy.ops.wm.save_as_mainfile(filepath=a["out"], compress=True, relative_remap=False); print("VI saved", os.path.getsize(a["out"])//10**6, "MB")
