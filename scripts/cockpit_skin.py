# executed in cockpit_build.py's namespace (stage 3, last): the dirt that stays on the windscreen after the Porsche. cockpit_dirttex.py paints the maps into cockpit_wip/tex first
import sys as _sys; _sys.path.insert(0, _SD); import cockpit_glass as GLS_
o_ = GLS_.dirt(); print("NOTE DET dirt skin", bool(o_), o_ and (len(o_.data.vertices), "vertices in", [c.name for c in o_.users_collection]))
# the inside mirror is a flat glass, as in the car: bulged 1.1 mm (0.45 m radius up, 4.6 m across) it squashed the helmet to half its height
g_ = bpy.data.objects["MIRROR_GLASS"]; z_ = min(v.co.z for v in g_.data.vertices) + .0003
for v in g_.data.vertices: v.co.z = z_
g_.data.update(); print("NOTE DET mirror glass flat,", len(g_.data.vertices), "vertices")
