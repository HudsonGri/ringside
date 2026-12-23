"""mix.wav + events.json -> a labelled waveform video. sound_clip.py MIX.wav EVENTS.json OUT.mp4"""
import sys, json, subprocess, numpy as np, soundfile as sf
from PIL import Image, ImageDraw, ImageFont
wav, evf, out = sys.argv[1:4]; x, sr = sf.read(wav); m = x.mean(1); D = len(m)/sr; ev = json.load(open(evf)); W, H = 1600, 520; im = Image.new("RGB", (W, H), (15, 16, 18)); d = ImageDraw.Draw(im)
def font(s):
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"):
        try: return ImageFont.truetype(f, s)
        except OSError: pass
    return ImageFont.load_default()
f1, f2 = font(19), font(15); X = lambda t: 40 + t/D*(W - 80); yc, hh = 330, 130; n = W - 80; k = len(m)//n
for i in range(n): q = m[i*k:(i+1)*k]; a, r = np.abs(q).max(), np.sqrt((q*q).mean()); d.line([(40+i, yc - a*hh*1.35), (40+i, yc + a*hh*1.35)], fill=(70, 76, 86)); d.line([(40+i, yc - r*hh*2.2), (40+i, yc + r*hh*2.2)], fill=(236, 106, 44))
L = [(s["t"], f"{s['to']}{'nd' if s['to'] == 2 else 'rd' if s['to'] == 3 else 'th'} gear") for s in ev["shifts"]] + [(t, "bug") for t in ev["bug_hits"]] + [(10.4, "compression"), (ev["lead_grass"][0], "Porsche on grass"), (11.9, "clods on our glass"), (ev["kerb"][0], "kerb")]
row = [-1e9]*6
for t, s in sorted(L):
    w = d.textlength(s, font=f1); r = next((i for i in range(6) if X(t) > row[i] + 14), 5); row[r] = X(t) + w; y = 30 + r*25; d.line([(X(t), y + 22), (X(t), yc + 150)], fill=(92, 98, 108)); d.text((X(t) + 4, y), s, font=f1, fill=(232, 234, 238))
for t in range(int(D) + 1): d.text((X(t) - 6, H - 28), f"{t}", font=f2, fill=(140, 146, 156))
png = out + ".png"; im.save(png)
subprocess.run(["ffmpeg", "-y", "-v", "error", "-loop", "1", "-framerate", "25", "-i", png, "-f", "lavfi", "-i", f"color=white:s=3x{H-60}:r=25", "-i", wav, "-filter_complex", f"[0][1]overlay=x='40+t/{D}*{W-80}':y=20:shortest=0[v]", "-map", "[v]", "-map", "2:a", "-t", f"{D}", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", out], check=True)
