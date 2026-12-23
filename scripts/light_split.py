"""light_split.py EXR OUT.jpg : every light group of one frame on its own, same exposure"""
import sys, os, re, cv2, numpy as np; sys.path.insert(0, os.path.expanduser("~/ring/scripts")); import grade as G, OpenEXR
f, out = sys.argv[1:3]; ch = {}
with OpenEXR.File(f, separate_channels=False) as e:
    for part in e.parts:
        for k, c in part.channels.items(): ch[k] = np.asarray(c.pixels, np.float32)
print([ (k, v.shape) for k, v in ch.items()]); o = []
for k, v in ch.items():
    if v.ndim != 3 or not re.search(r"Combined|^RGBA?$", k): continue
    c = v[..., :3]*2**3.3; d = (G.oetf(G.curve(c, .01))[..., ::-1]*255).clip(0, 255).astype(np.uint8); d = cv2.resize(d, (640, 273), interpolation=cv2.INTER_AREA); cv2.putText(d, k[-28:], (6, 18), 0, .5, (0, 255, 255), 1); o.append(d)
while len(o) % 3: o.append(np.zeros_like(o[0]))
cv2.imwrite(out, np.vstack([np.hstack(o[i:i+3]) for i in range(0, len(o), 3)]), [1, 91])
