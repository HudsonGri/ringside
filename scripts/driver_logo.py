"""word and star of the maker's mark as alpha masks for the painter. The SVG is "Alpinestars logo.svg" from Wikimedia Commons (public domain text logo, still a trademark).
python driver_logo.py logo.svg driver_src/logo      (needs cairosvg, scipy, pillow)"""
import os, sys
import numpy as np
from PIL import Image
from scipy.ndimage import label, binary_fill_holes
Image.MAX_IMAGE_PIXELS = None
src, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
if src.endswith(".svg"):
    import cairosvg
    cairosvg.svg2png(url=src, write_to=out + "/logo_big.png", output_width=6000, background_color="white")
    src = out + "/logo_big.png"
ink = 1 - np.asarray(Image.open(src).convert("L")).astype(np.float32) / 255
m = ink > .35
lb, n = label(m, structure=np.ones((3, 3)))
first = lb[:, : int(m.shape[1] * .12)]                         # the star is the biggest piece at the left end
st = np.bincount(first[first > 0]).argmax()
cx = np.array([0] + [np.mean(np.where((lb == i).any(0))[0]) for i in range(1, n + 1)]) / m.shape[1]
isstar = np.array([False] + [(i == st) or cx[i] < .27 for i in range(1, n + 1)])
for nm, a in (("star", np.where(lb == st, ink, 0)), ("word", np.where(~isstar[lb] & (lb > 0), ink, 0))):
    r, c = np.where(a > .3)
    a = np.pad(a[r.min(): r.max() + 1, c.min(): c.max() + 1], 24)
    for k, q in ((nm, a), (nm + "_fill", binary_fill_holes(a > .5).astype(np.float32))):
        im = Image.fromarray((q * 255).astype(np.uint8))
        im.resize((1800, round(1800 * im.height / im.width)), Image.LANCZOS).save(f"{out}/{k}.png")
        print(k, im.size)
