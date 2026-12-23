"""contact sheet of skies x headings. blender -b scenes/shot.blend -P sky_test.py -- frame out names rots"""
import bpy, sys, os, math
sys.path.insert(0, os.path.expanduser("~/ring/scripts")); import lib_ring as L
f, out, names, rots = sys.argv[sys.argv.index("--")+1:][:4]; sc = bpy.context.scene; L.gpu(96); sc.render.resolution_x, sc.render.resolution_y = 768, 328
import numpy as np
n = sc.world.node_tree.nodes; env = next(q for q in n if q.type == "TEX_ENVIRONMENT"); mp = next(q for q in n if q.type == "MAPPING"); bg = next(q for q in n if q.type == "BACKGROUND")
sc.frame_set(int(f)); im = sc.render.image_settings; im.file_format = "OPEN_EXR"; im.color_depth = "16"
for h in names.split(","):
    img = bpy.data.images.load(f"{L.R}/assets/hdri/{h}_4k.exr"); env.image = img; w, hh = img.size; px = np.empty(w*hh*4, np.float32); img.pixels.foreach_get(px); px = px.reshape(hh, w, 4)[..., :3]; up = px[hh//2:]
    e = np.sin((np.arange(up.shape[0]) + .5)/up.shape[0]*np.pi/2); wt = np.cos((np.arange(up.shape[0]) + .5)/up.shape[0]*np.pi/2)*e; irr = float((up.mean((1, 2))*wt).sum()/wt.sum()); col = up.mean((0, 1)); low = up[up.shape[0]//30:up.shape[0]//6].mean((0, 2)); k = int(np.argmax(np.convolve(np.r_[low, low], np.ones(w//12)/(w//12), "same")[w//2:w//2+w]) + w//2) % w
    print("SKY", h, "irr", round(irr, 3), "rgb", (col/col.mean()).round(2), "brightest low sky at azimuth", round(360*k/w - 180, 0), "ratio", round(float(np.convolve(np.r_[low, low], np.ones(w//12)/(w//12), "same")[w//2:w//2+w].max()/low.mean()), 2))
    bg.inputs[1].default_value = .75/irr                          # equal ground illuminance for every candidate
    for r in rots.split(","):
        mp.inputs["Rotation"].default_value[2] = math.radians(float(r)); sc.render.filepath = f"{out}/{h}_{r}.exr"; bpy.ops.render.render(write_still=True)
