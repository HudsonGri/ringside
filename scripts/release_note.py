"""Last step before a scene file is given away: short READ ME inside, plain relative picture names. blender -b SCENE.blend -P release_note.py -- out=NEW.blend kind=one|light|full"""
import bpy, os, re
CRED = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "CREDITS.md"); CAM = "Cameras are in the collection VIEWS. CAM_HERO is the film camera."
HEAD = dict(one=f"Ringside\n\nBlender 5.2 or newer.\n{CAM}\nSlow? Untick WORLD in the list at the top right.", light=f"Ringside, light version\n\nBlender 5.2 or newer. Plants and flying earth are simplified.\n{CAM}\nSpace plays the scene.", full=f"Ringside, full version\n\nBlender 5.2 or newer. Keep the folder data next to this file.\n{CAM}")
def apply(kind="one", log=print):
    D = bpy.data; t = D.texts.get("READ ME") or D.texts.new("READ ME"); c = open(CRED, encoding="utf8").read(); c = re.sub(r"\[([^\]]+)\]\((http[^)]+)\)", r"\1, \2,", c).replace("**", "").replace("# ", "", 1); t.clear(); t.write(HEAD[kind] + "\n\n" + c); t.cursor_set(0); n = 0
    for i in D.images:
        if i.source in ("FILE", "TILED") and i.filepath and (i.packed_file or len(i.packed_files)):
            b = os.path.basename(i.filepath.replace("\\", "/")); i.filepath_raw = "//textures/" + b; n += 1
            for p in i.packed_files:
                try: p.filepath = "//textures/" + os.path.basename(p.filepath.replace("\\", "/"))
                except Exception: pass
    D.orphans_purge(do_recursive=True); log("NOTE", kind, "pictures renamed:", n)
if __name__ == "__main__":
    import sys
    a = dict(q.split("=", 1) for q in sys.argv[sys.argv.index("--") + 1:]); apply(a.get("kind", "one")); bpy.context.preferences.filepaths.save_version = 0; bpy.ops.wm.save_as_mainfile(filepath=a["out"], compress=True, relative_remap=False); print("NOTE saved", os.path.basename(a["out"]), os.path.getsize(a["out"])//10**6, "MB")
