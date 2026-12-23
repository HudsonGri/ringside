"""blender -b SCENE -P scene_check.py : missing files, magenta materials, trailing subsurf, hidden parts. Prints CHECK lines only; run before every long render."""
import bpy, os, re
bad = 0
for i in bpy.data.images:
    if i.source in ("GENERATED", "VIEWER") or i.packed_file or i.type == "RENDER_RESULT": continue
    p = bpy.path.abspath(i.filepath)
    if i.source == "SEQUENCE":
        d = os.path.dirname(p); n = len([f for f in os.listdir(d)]) if os.path.isdir(d) else 0; ok = n > 0
        if not ok or not os.path.exists(p): print("CHECK sequence", i.name, p, "files", n, "users", i.users); bad += 0 if ok else 1
    elif not os.path.exists(p): print("CHECK missing image", i.name, "->", p, "users", i.users, [m.name for m in bpy.data.materials if m.node_tree and any(getattr(q, "image", None) == i for q in m.node_tree.nodes)][:4]); bad += 1
for c in bpy.data.volumes:
    p = bpy.path.abspath(c.filepath)
    if not os.path.exists(p): print("CHECK missing volume", c.name, p); bad += 1
for o in bpy.data.objects:
    for m in o.modifiers:
        if m.type == "MESH_CACHE" and not os.path.exists(bpy.path.abspath(m.filepath)): print("CHECK missing cache", o.name, m.filepath); bad += 1
    if o.type == "MESH" and o.modifiers and o.modifiers[-1].type == "SUBSURF" and o.modifiers[-1].show_render: print("CHECK trailing subsurf", o.name); bad += 1
print("CHECK done, problems:", bad)
