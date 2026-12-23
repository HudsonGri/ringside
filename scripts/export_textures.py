"""Writes every picture packed in a scene to a folder, once each. blender -b SCENE.blend -P export_textures.py -- OUTDIR"""
import bpy, os, sys, hashlib, re
O = sys.argv[-1]; os.makedirs(O, exist_ok=True); seen, R = {}, []
PH = ("asphalt_", "forest_leaves", "leafy_grass", "grass_ground", "dry_decay", "winter_leaves", "brown_mud", "gravel_road", "kloppenheim")
for i in sorted(bpy.data.images, key=lambda q: q.name):
    P = list(i.packed_files) or ([i.packed_file] if i.packed_file else [])
    for p in P:
        d = (p.packed_file if hasattr(p, "packed_file") else p).data; h = hashlib.md5(d).hexdigest()
        if h in seen: continue
        b = os.path.basename((getattr(p, "filepath", "") or i.filepath or i.name).replace("\\", "/")) or i.name
        if not os.path.splitext(b)[1]: b += {b"\x89PNG": ".png", b"\xff\xd8\xff\xe0": ".jpg", b"v/1\x01": ".exr"}.get(d[:4], ".png")
        if "<" in b: b = i.name
        if i.name.startswith(PH) or i.name.startswith("signs_"): b = i.name
        while os.path.exists(f"{O}/{b}"): b = os.path.splitext(b)[0] + "_" + os.path.splitext(b)[1]
        open(f"{O}/{b}", "wb").write(d); seen[h] = b; R.append(b)
print("TEX", len(R), "files")
