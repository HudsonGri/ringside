"""Quick look at the density volumes without a renderer: light from above, seen from the lens side and from the right. python fxslow_peek.py out.png steps"""
import json, os, sys
import numpy as np
from PIL import Image
R = os.path.expanduser("~/ring"); j = json.load(open(R + "/tmp/fxs_dust/meta.json")); h = j["h"]; L = []
for s in [int(q) for q in sys.argv[2].split(",")]:
    d = np.load(R + "/tmp/fxs_dust/d_%03d.npy" % s).astype(np.float32); k = 30 * h
    li = np.exp(-np.cumsum(d[:, :, ::-1], 2)[:, :, ::-1] * k * .55)
    row = []
    for ax, flip in ((1, False), (0, True)):
        q = d if ax == 1 else d[::-1]; l_ = li if ax == 1 else li[::-1]; t = np.exp(-np.cumsum(q, ax) * k); w = np.concatenate([np.ones_like(np.take(t, [0], ax)), np.take(t, range(t.shape[ax] - 1), ax)], ax) * (1 - np.exp(-q * k)); im = (w * (.10 + .95 * l_)).sum(ax); row.append(im.T[::-1])
    w0 = np.concatenate([np.pad(r, ((0, 0), (0, 4))) for r in row], 1); L.append(w0)
o = np.concatenate(L, 0); Image.fromarray((np.clip(o, 0, 1) ** .6 * 255).astype(np.uint8)).resize((o.shape[1] * 2, o.shape[0] * 2)).save(sys.argv[1])
