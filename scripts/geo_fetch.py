import urllib.request, os, sys
G = os.path.expanduser("~/ring/geo")
def grab(urls, f):
    if os.path.exists(f): print("have", f); return True
    for u in urls:
        try:
            urllib.request.urlretrieve(u, f + ".p"); os.rename(f + ".p", f); print("got", u, round(os.path.getsize(f)/1e6, 1), "MB", flush=True); return True
        except Exception as e: err = e
    print("missing", f, err); return False
Y = range(2026, 2016, -1)
for e, n in ((352, 5580), (352, 5581), (353, 5581), (353, 5580), (351, 5580), (351, 5581), (352, 5579)):
    grab([f"https://geobasis-rlp.de/data/dgm1/current/tif/dgm1_32_{e}_{n}_1_rp_{y}.tif" for y in Y], f"{G}/dgm1_{e}_{n}.tif")
    grab([f"https://geobasis-rlp.de/data/dom1/current/tif/dom1_32_{e}_{n}_1_rp_{y}.tif" for y in Y], f"{G}/dom1_{e}_{n}.tif")
for e, n in ((352, 5580), (352, 5581)):
    grab([f"https://geobasis-rlp.de/data/las/current/las/lpolpg_32_{e}_{n}_1_rp.laz"], f"{G}/las_{e}_{n}.laz")
grab([f"https://geobasis-rlp.de/data/dop20rgb/current/jp2/dop20rgb_32_352_5580_2_rp_{y}.jp2" for y in Y], f"{G}/dop20_352_5580.jp2")
