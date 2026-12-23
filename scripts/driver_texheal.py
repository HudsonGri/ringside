"""One thread pucker beside the outer seam of the right upper arm reads as a flaw on the smooth sleeve of v13: it is filled from its surroundings, every other pixel stays as it is.
python driver_texheal.py OUTDIR FILE [FILE ...]      FILE = suit_height.png, suit_color.png or any recoloured copy (8192 x 8192, same UVs)"""
import os
import sys

import cv2
import numpy as np

SPOTS = [(1232, 6492, 1299, 6596, -.117)]                      # x0, y0, x1, y1 in pixels of the 8192 maps, slope dx/dy of the seam beside it


def heal(im, x0, y0, x1, y1, sl):
    """the profile across the seam just above and just below the spot, carried along the seam"""
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    t = (yy - y0) / (y1 - 1 - y0)
    t = t * t * (3 - 2 * t)
    a = im.astype(np.float64) if im.ndim == 3 else im[..., None].astype(np.float64)
    q = np.zeros(xx.shape + (a.shape[2],))
    for r in range(8):                                          # eight rows on each side keep the mottling of the cloth
        for ys, w in ((y0 - 2 - 3 * r, 1 - t), (y1 + 1 + 3 * r, t)):
            x = xx + sl * (ys - yy)
            i = np.floor(x).astype(int)
            f = (x - i)[..., None]
            q += (a[ys, i] * (1 - f) + a[ys, i + 1] * f) * w[..., None] / 8
    d = np.minimum.reduce([xx - x0 + 1, yy - y0 + 1, y1 - yy]).astype(float)      # soft towards the old pixels on three sides, on the fourth lies the seam
    k = np.clip(d / 10, 0, 1)
    k = (k * k * (3 - 2 * k))[..., None]
    o = a[y0:y1, x0:x1] * (1 - k) + q * k
    im[y0:y1, x0:x1] = np.clip(np.round(o), 0, np.iinfo(im.dtype).max).astype(im.dtype).reshape(im[y0:y1, x0:x1].shape)


if __name__ == "__main__":
    os.makedirs(sys.argv[1], exist_ok=True)
    for p in sys.argv[2:]:
        im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        assert im.shape[:2] == (8192, 8192), (p, im.shape)
        was = im.copy()
        for q in SPOTS:
            heal(im, *q)
        out = os.path.join(sys.argv[1], os.path.basename(p))
        cv2.imwrite(out, im)
        d = (im != was).reshape(8192, 8192, -1).any(2)
        y, x = np.where(d)
        print(out, im.dtype, "pixels changed", int(d.sum()), "of", d.size, "inside", (int(x.min()), int(y.min()), int(x.max()), int(y.max())))
