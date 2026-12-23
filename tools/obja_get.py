"""Download Sketchfab CC models by uid from the Objaverse mirror. usage: obja_get.py OUTDIR uid=name ..."""
import sys, os, gzip, json, urllib.request, concurrent.futures as cf
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
idx = os.path.expanduser("~/ring/tmp/object-paths.json.gz")
if not os.path.exists(idx):
    urllib.request.urlretrieve("https://huggingface.co/datasets/allenai/objaverse/resolve/main/object-paths.json.gz", idx)
paths = json.load(gzip.open(idx))
def get(a):
    uid, _, name = a.partition("=")
    if uid not in paths: return f"{uid} {name}: not in objaverse"
    d = os.path.join(out, f"{name or uid}"); os.makedirs(d, exist_ok=True)
    f = os.path.join(d, uid + ".glb")
    if not os.path.exists(f):
        urllib.request.urlretrieve("https://huggingface.co/datasets/allenai/objaverse/resolve/main/" + paths[uid], f + ".part"); os.rename(f + ".part", f)
    return f"{name} {uid} {os.path.getsize(f)/1e6:.1f} MB"
with cf.ThreadPoolExecutor(6) as ex:
    for r in ex.map(get, sys.argv[2:]): print(r, flush=True)
