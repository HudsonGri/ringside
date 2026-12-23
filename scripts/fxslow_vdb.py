"""Density volumes of fxslow_dust.py as VDB files. blender -b --factory-startup -P fxslow_vdb.py -> out/fxs_dust/d_XXX.vdb"""
import json
import os

import numpy as np
import openvdb as vdb

R = os.path.expanduser("~/ring")
j = json.load(open(R + "/tmp/fxs_dust/meta.json"))
os.makedirs(R + "/out/fxs_dust", exist_ok=True)
n = 0
for s in range(j["steps"]):
    p = f"{R}/out/fxs_dust/d_{s:03d}.vdb"
    g = vdb.FloatGrid()
    g.copyFromArray(np.load(f"{R}/tmp/fxs_dust/d_{s:03d}.npy").astype(np.float32), tolerance=.004)
    g.name, g.transform, g.gridClass, g.saveFloatAsHalf = "density", vdb.createLinearTransform(j["h"]), vdb.GridClass.FOG_VOLUME, True
    vdb.write(p, grids=[g])
    n += os.path.getsize(p)
json.dump(j, open(R + "/out/fxs_dust/meta.json", "w"))
print("VDB", j["steps"], "files, MB", round(n / 1e6))
