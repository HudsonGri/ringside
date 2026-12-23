"""4K render farm on Modal. modal run cloud/render.py --run NAME --scene scenes/X.blend --frames 1-425 --nodes 40
Volume ring-render: /ring = copy of ~/ring files a scene needs (cloud/sync.sh), /out/RUN/f_####.exr, /out/RUN/live/f_####.jpg (graded preview), /out/RUN/meta/####.json, /nv/DRIVER = OptiX runtime."""
import modal, os, subprocess, time, json, sys
BL = "5.2.6"; VOL = modal.Volume.from_name("ring-render", create_if_missing=True); HERE = os.path.dirname(os.path.abspath(__file__))
image = (modal.Image.debian_slim(python_version="3.12").apt_install("curl", "xz-utils", "libxi6", "libxxf86vm1", "libxfixes3", "libxrender1", "libgl1", "libegl1", "libsm6", "libxkbcommon0", "libice6", "libgomp1", "kmod", "ffmpeg")
         .run_commands(f"mkdir -p /opt/blender && curl -fsSL https://download.blender.org/release/Blender{BL.rsplit('.', 1)[0]}/blender-{BL}-linux-x64.tar.xz | tar -xJ -C /opt/blender --strip-components=1 && ln -s /opt/blender/blender /usr/local/bin/blender")
         .pip_install("numpy", "scipy", "opencv-python-headless", "OpenEXR").run_commands("mkdir -p /home/hudson && ln -s /vol/ring /home/hudson/ring"))
image = image.add_local_file(os.path.join(HERE, "loop.py"), "/app/loop.py").add_local_file(os.path.join(HERE, "../scripts/grade.py"), "/app/grade.py").add_local_file(os.path.join(HERE, "gopro_cam.py"), "/app/gopro_cam.py").add_local_file(os.path.join(HERE, "reel.py"), "/app/reel.py").add_local_file(os.path.join(HERE, "reel_mat.py"), "/app/reel_mat.py").add_local_file(os.path.join(HERE, "try.json"), "/app/try.json").add_local_file(os.path.join(HERE, "../scripts/reel_world.py"), "/app/reel_world.py").add_local_file(os.path.join(HERE, "../scripts/reel_finish.py"), "/app/reel_finish.py").add_local_file(os.path.join(HERE, "../data/exposure_4k.json"), "/app/exposure_4k.json")
app = modal.App("ring-render", image=image)
def optix():
    r = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True); L = "/usr/lib/x86_64-linux-gnu"; v = r("nvidia-smi --query-gpu=driver_version --format=csv,noheader").stdout.split()[0]; d = f"/vol/nv/{v}"
    if not os.path.exists(d + "/ok"):
        q = r(f"mkdir -p /tmp/nv && cd /tmp/nv && (curl -fsSL -o nv.run https://us.download.nvidia.com/tesla/{v}/NVIDIA-Linux-x86_64-{v}.run || curl -fsSL -o nv.run https://us.download.nvidia.com/XFree86/Linux-x86_64/{v}/NVIDIA-Linux-x86_64-{v}.run) && sh nv.run --extract-only --target x >/dev/null && mkdir -p {d} && for f in libnvoptix libnvidia-rtcore libnvidia-gpucomp libnvidia-tls; do [ -f x/$f.so.{v} ] && cp x/$f.so.{v} {d}/; done; cp x/nvoptix.bin {d}/ && touch {d}/ok"); print("optix runtime fetched", v, q.stderr[-200:]); VOL.commit()
    r(f"cp {d}/lib*.so.{v} {L}/; ln -sf libnvoptix.so.{v} {L}/libnvoptix.so.1; mkdir -p /usr/share/nvidia && cp {d}/nvoptix.bin /usr/share/nvidia/; ldconfig"); return r("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader").stdout.strip()
def preview(run, f, src, ev):
    import cv2, numpy as np; sys.path.insert(0, "/app"); import grade as G; c, s, l, k = G.read(src); m = None; h, w = c.shape[:2]; sm = lambda q: None if q is None else cv2.resize(q, (960, round(h*960/w)), interpolation=cv2.INTER_AREA)
    q = cv2.resize(c, (96, 41), interpolation=cv2.INTER_AREA) @ G.Y; yy, xx = np.mgrid[:41, :96]; ww = np.exp(-((xx - 50)/38)**2 - ((yy - 19)/20)**2) + .15; m = float((np.log2(q + 1.5e-3)*ww).sum()/ww.sum())
    p = dict(G.P); p["cabev"] = ev.get("cabin", {}).get(str(f), 0.0); v = G.grade(sm(c), sm(s), sm(l), f, p, ev.get("offset", {}).get(str(f), 0.0), sm(k)); d = f"/vol/out/{run}"; os.makedirs(d + "/live", exist_ok=True); os.makedirs(d + "/meta", exist_ok=True); cv2.imwrite(f"{d}/live/f_{f:04d}.jpg", (v[..., ::-1]*255 + .5).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 88]); return m
def reel_preview(run, shot, f, src):
    import cv2; sys.path.insert(0, "/app"); import reel_finish as F; v = F.picture(src, shot, f, 960); d = f"/vol/out/{run}"; os.makedirs(d + "/live", exist_ok=True); os.makedirs(d + "/meta", exist_ok=True); cv2.imwrite(f"{d}/live/f_{f:04d}.jpg", (v[..., ::-1]*255 + .5).astype("uint8"), [cv2.IMWRITE_JPEG_QUALITY, 90])
def node(run, scene, opts, todo):
    t0 = time.time(); card = optix(); VOL.reload(); out = f"/vol/out/{run}"; os.makedirs(out, exist_ok=True); ev = json.load(open("/vol/ring/tmp/exposure.json")) if os.path.exists("/vol/ring/tmp/exposure.json") else {}
    b = subprocess.Popen(["blender", "-b", f"/home/hudson/ring/{scene}", "-P", "/app/loop.py", "--"] + opts, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=dict(os.environ, HOME="/home/hudson", OPTIX_CACHE_PATH="/tmp/optix")); tail = []; n = 0; log = []
    def wait(tag):
        for l in b.stdout:
            tail.append(l.rstrip()); del tail[:-60]
            if l.startswith(tag): return l.split()
            if "Peak" in l or "Mem:" in l: log.append(l.strip()[-160:]); del log[:-3]
        raise RuntimeError("blender ended: " + " | ".join(tail[-25:])[-1800:])
    wins = [q.split(":") for o in opts if o.startswith("windows=") for q in o[8:].split("|")]          # windows=W:x0,y0,x1,y1|H:... : only these parts of the picture, each into its own folder RUN/W, RUN/H (blended in by finish.py --patch)
    wait("READY"); print(card, "scene loaded after", round(time.time() - t0), "s", flush=True)
    while True:
        f = todo.get(block=False)
        if f is None: break
        if wins:
            ok = True; tt = 0.0
            for w, bx in wins:
                p = f"/tmp/{w}_{f:04d}.exr"; b.stdin.write(f"{f} {p} {bx}\n"); b.stdin.flush(); r = wait(("DONE", "FAIL"))
                if r[0] == "FAIL": print("FAILED", f, w, " ".join(r[2:]), flush=True); ok = False; break
                tt += float(r[2]); os.makedirs(f"{out}/{w}", exist_ok=True); subprocess.run(["cp", p, f"{out}/{w}/.f_{f:04d}.part"], check=True); os.replace(f"{out}/{w}/.f_{f:04d}.part", f"{out}/{w}/f_{f:04d}.exr"); os.remove(p)
            if ok: VOL.commit(); n += 1; print("frame", f, round(tt, 1), "s", flush=True)
            continue
        p = f"/tmp/f_{f:04d}.exr"; b.stdin.write(f"{f} {p}\n"); b.stdin.flush(); r = wait(("DONE", "FAIL"))
        if r[0] == "FAIL": print("FAILED", f, " ".join(r[2:]), flush=True); continue
        subprocess.run(["cp", p, f"{out}/.f_{f:04d}.part"], check=True); os.replace(f"{out}/.f_{f:04d}.part", f"{out}/f_{f:04d}.exr"); m = None
        try: m = None if "cam=gopro" in opts else reel_preview(run, next(o[5:] for o in opts if o.startswith("shot=")), f, p) if "cam=reel" in opts else preview(run, f, p, ev)
        except Exception as e: print("preview", f, repr(e)[:200], flush=True)
        json.dump(dict(frame=f, sec=float(r[2]), card=card, meter=m, mb=round(os.path.getsize(p)/1e6, 1), node_s=round(time.time() - t0)), open(f"{out}/meta/{f:04d}.json", "w")) if os.path.isdir(out + "/meta") else None; os.remove(p); VOL.commit(); n += 1; print("frame", f, r[2], "s", log[-1:] , flush=True)
    b.stdin.write("END\n"); b.stdin.flush(); b.wait(60); return dict(card=card, frames=n, total=round(time.time() - t0))
@app.function(gpu="RTX-PRO-6000", cpu=4, memory=24576, timeout=7200, volumes={"/vol": VOL}, max_containers=60, retries=modal.Retries(max_retries=3, initial_delay=2.0, backoff_coefficient=1.0))
def big(run, scene, opts, todo): return node(run, scene, opts, todo)
@app.function(gpu="L40S", cpu=4, memory=24576, timeout=7200, volumes={"/vol": VOL}, max_containers=60, retries=modal.Retries(max_retries=3, initial_delay=2.0, backoff_coefficient=1.0))
def mid(run, scene, opts, todo): return node(run, scene, opts, todo)
def order(fr):                                                     # spread over the film from the start: the preview shows all of it early
    fr = sorted(fr); o = []; st = 1
    while st < len(fr): st *= 2
    seen = set()
    while st >= 1: o += [f for i, f in enumerate(fr) if i % st == 0 and not (f in seen or seen.add(f))]; st //= 2
    return o
@app.local_entrypoint()
def main(run: str, scene: str = "scenes/shot.blend", frames: str = "1-425", w: int = 3840, spp: int = 256, thr: float = 0.01, nodes: int = 4, card: str = "big", extra: str = ""):
    fr = []
    for p in frames.split(","): a, _, b = p.partition("-"); fr += range(int(a), int(b or a) + 1)
    have = set()
    ws = [q.split(":")[0] for o in extra.split(" ") if o.startswith("windows=") for q in o[8:].split("|")]
    try: have = {int(e.path.split("f_")[-1][:4]) for e in VOL.listdir(f"/out/{run}" + (f"/{ws[-1]}" if ws else "")) if e.path.endswith(".exr") and "/f_" in e.path}
    except Exception: pass
    fr = order([f for f in fr if f not in have]); print("to render", len(fr), "already there", len(have)); opts = [f"w={w}", f"spp={spp}", f"thr={thr}"] + [q for q in extra.split(" ") if q]; t = time.time()
    if not fr: return
    with modal.Queue.ephemeral() as todo:
        todo.put_many(fr); F = {"big": big, "mid": mid}; cards = card.split("+"); calls = [F[cards[i % len(cards)]].spawn(run, scene, opts, todo) for i in range(min(nodes, len(fr)))]
        for c in calls:
            try: print("NODE", c.get(), flush=True)
            except Exception as e: print("NODE FAILED", repr(e)[:600], flush=True)
    print("ALL DONE in", round((time.time() - t)/60, 1), "min")
