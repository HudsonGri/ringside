"""Draws the invented number plate (run with the venv python)."""
import os, math, glob
from PIL import Image, ImageDraw, ImageFont
F = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
if not os.path.exists(F): F = sorted(glob.glob(os.path.expanduser("~/opt/blender/**/*Bold*.*tf*"), recursive=True) + glob.glob("/usr/share/fonts/**/*Bold*.ttf", recursive=True))[0]
im = Image.new("RGB", (1040, 220), (228, 229, 226)); d = ImageDraw.Draw(im); d.rounded_rectangle((6, 6, 1033, 213), 16, outline=(18, 18, 18), width=7); d.rectangle((12, 12, 92, 207), fill=(12, 50, 140))
d.text((34, 140), "D", font=ImageFont.truetype(F, 52), fill="white")
for i in range(12): a = i * math.pi / 6; d.ellipse((52 + 26*math.cos(a) - 4, 66 + 26*math.sin(a) - 4, 52 + 26*math.cos(a) + 4, 66 + 26*math.sin(a) + 4), fill=(250, 210, 20))
f = ImageFont.truetype(F, 158)
def cond(txt, x, w):
    t = Image.new("L", (700, 220), 0); ImageDraw.Draw(t).text((10, 14), txt, font=f, fill=255); bb = t.getbbox(); t = t.crop(bb).resize((w, 150)); im.paste((16, 16, 17), (x, 35), t)
cond("AW", 125, 215); d.ellipse((372, 60, 412, 100), fill=(190, 60, 40)); d.ellipse((372, 118, 412, 158), fill=(150, 152, 150)); cond("RS", 440, 195); cond("0911", 680, 315)
im.save(os.path.expanduser("~/ring/tmp/plate.png")); print("plate font", F)
