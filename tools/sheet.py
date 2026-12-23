"""contact sheet: sheet.py OUT COLS CELLW file1 file2 ... (labels = basenames)"""
import sys
from PIL import Image, ImageDraw, ImageFont
out, cols, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); fs = sys.argv[4:]
cells = []
for f in fs:
    try: im = Image.open(f).convert("RGB")
    except Exception as e: print("skip", f, e); continue
    h = round(im.height * w / im.width); im = im.resize((w, h), Image.LANCZOS)
    c = Image.new("RGB", (w, h + 16), "black"); c.paste(im, (0, 16)); ImageDraw.Draw(c).text((4, 2), f.split("/")[-1].rsplit(".", 1)[0], fill="yellow"); cells.append(c)
if not cells: sys.exit("no cells")
H = max(c.height for c in cells); rows = -(-len(cells) // cols)
s = Image.new("RGB", (w * cols, H * rows), "black")
for i, c in enumerate(cells): s.paste(c, ((i % cols) * w, (i // cols) * H))
s.save(out, quality=88); print(out, s.size)
