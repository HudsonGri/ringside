"""Poly Haven (CC0) + BlenderKit free assets for WORLD -> ~/ring/assets/world/{models,tex,bk}. usage: world_fetch.py models|tex|bk names..."""
import sys, os, json, urllib.request, concurrent.futures as cf, uuid
R = os.path.expanduser("~/ring/assets/world"); UA = {"User-Agent": "ring-film/1.0", "accept": "application/json"}
def js(u): return json.load(urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=90))
def dl(u, f):
    if os.path.exists(f) and os.path.getsize(f) > 0: return
    os.makedirs(os.path.dirname(f), exist_ok=True)
    with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=900) as r, open(f + ".p", "wb") as o:
        while (b := r.read(1 << 20)): o.write(b)
    os.rename(f + ".p", f)
kind, names = sys.argv[1], sys.argv[2:]
def model(a):
    n, _, res = a.partition(":"); res = res or "2k"; d = f"{R}/models/{n}"; F = js("https://api.polyhaven.com/files/" + n)["blend"]
    r = res if res in F else sorted(F)[0]; b = F[r]["blend"]; dl(b["url"], f"{d}/{n}.blend")
    for p, q in (b.get("include") or {}).items(): dl(q["url"], f"{d}/{p}")
    return f"{n} {r} {sum(os.path.getsize(os.path.join(x, y)) for x, _, z in os.walk(d) for y in z)/1e6:.0f} MB"
def tex(a):
    n, _, res = a.partition(":"); res = res or "4k"; F = js("https://api.polyhaven.com/files/" + n); out = []
    for m, fmt in (("Diffuse", "jpg"), ("diffuse", "jpg"), ("Rough", "jpg"), ("nor_gl", "jpg"), ("Displacement", "png"), ("AO", "jpg")):
        if m in F and res in F[m]:
            q = F[m][res].get(fmt) or next(iter(F[m][res].values())); e = q["url"].rsplit(".", 1)[1]; k = {"Diffuse": "diff", "diffuse": "diff", "Rough": "rough", "nor_gl": "nor", "Displacement": "disp", "AO": "ao"}[m]; dl(q["url"], f"{R}/tex/{n}/{k}.{e}"); out.append(k)
    return f"{n} {out}"
def bk(a):
    base, _, n = a.partition("="); d = js("https://www.blenderkit.com/api/v1/search/?query=asset_base_id:" + base)["results"][0]; F = {f["fileType"]: f["downloadUrl"] for f in d["files"]}
    p = js(F["blend"] + "?scene_uuid=" + str(uuid.uuid4()))["filePath"]; f = f"{R}/bk/{n}.blend"; dl(p, f); json.dump(dict(name=d["name"], license=d["license"], author=d["author"]["fullName"], id=base), open(f + ".json", "w"))
    return f"{n} | {d['name']} | {d['license']} | {d['author']['fullName']} {os.path.getsize(f)/1e6:.0f} MB"
with cf.ThreadPoolExecutor(6) as ex:
    for a, fu in [(a, ex.submit({"models": model, "tex": tex, "bk": bk}[kind], a)) for a in names]:
        try: print(fu.result(), flush=True)
        except Exception as e: print(a, "ERR", repr(e)[:200], flush=True)
