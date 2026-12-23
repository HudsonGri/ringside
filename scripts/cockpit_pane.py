# executed in cockpit_build.py's namespace (stage 3d): the windscreen's outside, as it was before the shot
import cockpit_glass as GLS
w_ = bpy.data.objects["GLASS_WINDSCREEN"]; planar_uv(w_, (0, 1)); GL_ = GLS.Glass(w_); print("NOTE GLASS dried marks", len(GLS.dried(GL_, M.splat, C_GLASS)))
keep_ = bpy.data.objects["GLASS_WINDSCREEN"]; keep_["splat_ready"] = 1
