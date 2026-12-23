"""One wave turns the finished scene to clay and back. install() puts a node group into every material; plane(t0, dir, pos, ...) keys it. Clay = the same light on one grey material; alpha, glass and shapes stay."""
import bpy
from mathutils import Vector
GREY = (.165, .162, .158, 1); GLOW = (1.0, .42, .12, 1)
def group():
    g = bpy.data.node_groups.get("REEL_CLAY")
    if g: return g
    g = bpy.data.node_groups.new("REEL_CLAY", "ShaderNodeTree"); g.interface.new_socket("Fac", in_out="OUTPUT", socket_type="NodeSocketFloat"); g.interface.new_socket("Edge", in_out="OUTPUT", socket_type="NodeSocketFloat"); N, L = g.nodes.new, g.links.new; o = N("NodeGroupOutput"); ge = N("ShaderNodeNewGeometry")
    def val(n, v): q = N("ShaderNodeValue"); q.name = q.label = n; q.outputs[0].default_value = v; return q.outputs[0]
    def m(op, a, b=None, c=None):
        q = N("ShaderNodeMath"); q.operation = op
        for i, s in enumerate((a, b, c)):
            if s is None: continue
            if isinstance(s, (int, float)): q.inputs[i].default_value = s
            else: L(s, q.inputs[i])
        return q.outputs[0]
    c = N("ShaderNodeCombineXYZ"); [L(val("C" + k, 0), c.inputs[i]) for i, k in enumerate("XYZ")]; d = N("ShaderNodeVectorMath"); d.operation = "DISTANCE"; L(ge.outputs["Position"], d.inputs[0]); L(c.outputs[0], d.inputs[1])
    ns = N("ShaderNodeTexNoise"); ns.inputs["Scale"].default_value = .6; ns.inputs["Detail"].default_value = 3; L(ge.outputs["Position"], ns.inputs["Vector"]); r = m("ADD", d.outputs["Value"], m("MULTIPLY", m("SUBTRACT", ns.outputs[0], .5), val("ROUGH", 1.2)))          # distance from the centre of the wave, a little uneven
    a = m("SUBTRACT", val("R_ON", -100), r); b = m("SUBTRACT", val("R_OFF", -100), r); w = val("WIDTH", .35)
    on = N("ShaderNodeClamp"); L(m("DIVIDE", a, w), on.inputs[0]); of = N("ShaderNodeClamp"); L(m("DIVIDE", b, w), of.inputs[0]); L(m("MULTIPLY", on.outputs[0], m("SUBTRACT", 1.0, of.outputs[0])), o.inputs[0])
    e1 = m("SUBTRACT", 1.0, m("ABSOLUTE", m("SUBTRACT", m("DIVIDE", a, w), .5))); e2 = m("SUBTRACT", 1.0, m("ABSOLUTE", m("SUBTRACT", m("DIVIDE", b, w), .5))); mx = m("MAXIMUM", m("MAXIMUM", e1, e2), 0.0); L(m("POWER", mx, 3.0), o.inputs[1]); return g
def install(edge=.35):
    g = group(); n = 0
    for mt in bpy.data.materials:
        if not mt.use_nodes or mt.library or mt.name in ("REEL_CLAY_M",): continue
        nt = mt.node_tree; P = [q for q in nt.nodes if q.type in ("BSDF_PRINCIPLED", "BSDF_DIFFUSE", "BSDF_GLOSSY", "EMISSION", "PRINCIPLED_VOLUME")]
        if not P: continue
        gn = nt.nodes.new("ShaderNodeGroup"); gn.node_tree = g; f = gn.outputs[0]; n += 1
        def mixin(s, col=None, v=None):
            if col is not None:
                x = nt.nodes.new("ShaderNodeMix"); x.data_type = "RGBA"; nt.links.new(f, x.inputs[0])
                if s.is_linked: nt.links.new(s.links[0].from_socket, x.inputs[6])
                else: x.inputs[6].default_value = s.default_value
                x.inputs[7].default_value = col; nt.links.new(x.outputs[2], s)
            else:
                x = nt.nodes.new("ShaderNodeMix"); x.data_type = "FLOAT"; nt.links.new(f, x.inputs[0])
                if s.is_linked: nt.links.new(s.links[0].from_socket, x.inputs[2])
                else: x.inputs[2].default_value = s.default_value
                x.inputs[3].default_value = v; nt.links.new(x.outputs[0], s)
        for q in P:
            if q.type == "BSDF_PRINCIPLED":
                tr = q.inputs["Transmission Weight"]
                if tr.is_linked or tr.default_value > .5: continue          # glass stays glass
                mixin(q.inputs["Base Color"], col=GREY); mixin(q.inputs["Roughness"], v=.62); mixin(q.inputs["Metallic"], v=0.0)
                for k, v in (("Coat Weight", 0.0), ("Emission Strength", 0.0), ("Subsurface Weight", 0.0), ("Sheen Weight", 0.0), ("Specular IOR Level", .35)):
                    s = q.inputs[k]
                    if s.is_linked or abs(s.default_value - v) > 1e-4: mixin(s, v=v)
                if edge:                                          # the front itself: a thin line of light
                    s = q.inputs["Emission Strength"]; ad = nt.nodes.new("ShaderNodeMath"); ad.operation = "MULTIPLY_ADD"; ad.inputs[1].default_value = edge; nt.links.new(gn.outputs[1], ad.inputs[0])
                    if s.is_linked: nt.links.new(s.links[0].from_socket, ad.inputs[2])
                    else: ad.inputs[2].default_value = s.default_value
                    nt.links.new(ad.outputs[0], s); s = q.inputs["Emission Color"]; x = nt.nodes.new("ShaderNodeMix"); x.data_type = "RGBA"; mu = nt.nodes.new("ShaderNodeMath"); mu.operation = "MULTIPLY"; mu.use_clamp = True; mu.inputs[1].default_value = 6.0; nt.links.new(gn.outputs[1], mu.inputs[0]); nt.links.new(mu.outputs[0], x.inputs[0])
                    if s.is_linked: nt.links.new(s.links[0].from_socket, x.inputs[6])
                    else: x.inputs[6].default_value = s.default_value
                    x.inputs[7].default_value = GLOW; nt.links.new(x.outputs[2], s)
            elif q.type == "BSDF_DIFFUSE": mixin(q.inputs["Color"], col=GREY)
            elif q.type == "BSDF_GLOSSY": mixin(q.inputs["Color"], col=(.03, .03, .03, 1)); mixin(q.inputs["Roughness"], v=.6)
            elif q.type == "EMISSION": mixin(q.inputs["Strength"], v=0.0)
            elif q.type == "PRINCIPLED_VOLUME": mixin(q.inputs["Color"], col=(.55, .54, .53, 1))
    print("REEL_CLAY in", n, "materials"); return n
def node(k): return group().nodes[k].outputs[0]
def key(k, pts):
    s = node(k)
    for f, v in pts: s.default_value = v; s.keyframe_insert("default_value", frame=f)
