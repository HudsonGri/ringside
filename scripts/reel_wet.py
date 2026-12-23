"""Road wetness for the reel: the film's map without the dry ridge under the Porsche at s 3936-4004 (made for the film camera only). -> assets/world/baked_reel/road_data.1001-1010.png"""
import os, re, shutil, glob
R = os.path.expanduser("~/ring"); src = open(R + "/scripts/world_wet.py").read(); a = " - .56 * ss(X, 3936, 3950) * (1 - ss(X, 3988, 4004)) * np.exp(-.5 * ((Y - q[0] - .10 * np.sin(X / 5.1)) / .33) ** 2)"; assert src.count(a) == 1; src = src.replace(a, "").split('if __name__ == "__main__":')[0]; N = {"__name__": "reel_wet"}; exec(src, N)
D = R + "/assets/world/baked_reel"; os.makedirs(D, exist_ok=True); [shutil.copy(f, D) for f in glob.glob(R + "/assets/world/baked/road_data.*.png")]; N["O"] = D; print([N["tile"](t) for t in (4, 5)])
