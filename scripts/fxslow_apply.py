"""Slow-motion dirt into a complete film scene, for the shot behind the Porsche's right rear wheel (reel S8).
blender -b scenes/R5.blend -P scripts/fxslow_apply.py -P scripts/reel_test.py -- frame=285.125 ...      or, from another script, import it
Picture r of the shot (1 to 96) = film frame 280 + (r - 1)/8; the dirt exists from 279 to 292. The film's own flying dirt (FX_0 to FX_3, FX_DUST) is hidden, its leaves (FX_4) stay."""
import os

import bpy

R = os.path.expanduser("~/ring")


def film_frame(r):
    return 280 + (r - 1) / 8


def install(leaves=True):
    if "FXSLOW" not in bpy.data.collections:
        with bpy.data.libraries.load(R + "/out/fx_slow.blend") as (s, d):
            d.collections = ["FXSLOW"]
        bpy.context.scene.collection.children.link(bpy.data.collections["FXSLOW"])
        for o in bpy.data.objects:                              # full paths, whatever the append made of them
            for m in o.modifiers:
                if o.name.startswith("FXS_") and m.type == "MESH_CACHE":
                    m.filepath = R + "/out/fxs_cache/" + os.path.basename(m.filepath)
        for v in bpy.data.volumes:
            if v.name.startswith("FXS_DUST"):
                v.filepath = R + "/out/fxs_dust/" + os.path.basename(v.filepath)
    for o in bpy.data.objects:
        if o.name in ("FX_0", "FX_1", "FX_2", "FX_3", "FX_DUST") or (o.name == "FX_4" and not leaves):
            o.hide_render = True
    print("FXSLOW in place, film dirt hidden")


install()
