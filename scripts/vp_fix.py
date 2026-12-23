"""Small things that only matter for looking at a scene in the viewport."""
import bpy, numpy as np
def cards():                                                        # light cards and shadow planes: invisible in Solid view, unchanged when rendered
    k = 0
    for o in bpy.data.objects:
        if o.type == "MESH" and (not o.visible_camera or o.name.startswith(("CONTACT_SHADOW",))):
            k += 1
            for m in o.data.materials:
                if m: m.diffuse_color = (.5, .5, .5, 0.0)
    for v in bpy.data.volumes: v.display.density = .06; v.display.wireframe_type = "NONE"
    print("FIX cards", k, "volumes", len(bpy.data.volumes), flush=True)
def gloves(k=.85):                                                  # the graphite that the grade gave the gloves in the reel, now in their colour map
    s = lambda x, a, b: np.clip((x - a)/(b - a), 0, 1)**2*(3 - 2*np.clip((x - a)/(b - a), 0, 1))
    for im in bpy.data.images:
        if not (im.name.startswith("glove") and "color" in im.name) or im.get("graphite"): continue
        w, h = im.size; p = np.empty(w*h*4, np.float32); im.pixels.foreach_get(p); p = p.reshape(-1, 4); c = p[:, :3]; L = np.where(c <= .04045, c/12.92, ((c + .055)/1.055)**2.4)
        r, g, b = (np.maximum(L[:, i], 1e-5) for i in range(3)); q = b/r; m = np.maximum(s(q, 1.06, 1.24)*(1 - s(q, 2.3, 3.2)), s(r/g, .88, 1.02)*s(b/g, 1.08, 1.25))*(1 - s(r/g, 1.08, 1.22))*k; Y = L @ np.array([.2126, .7152, .0722], np.float32); t = np.stack([Y*.86, Y, Y*1.24], -1)*.60; L = L*(1 - m[:, None]) + t*m[:, None]
        p[:, :3] = np.where(L <= .0031308, L*12.92, 1.055*np.maximum(L, 1e-9)**(1/2.4) - .055); im.pixels.foreach_set(p.ravel()); im.update(); im["graphite"] = 1
        try: im.pack()
        except Exception as e: print("FIX pack", im.name, e)
        print("FIX glove", im.name, w, h, "share", round(float((m > .1).mean()), 3), flush=True)
