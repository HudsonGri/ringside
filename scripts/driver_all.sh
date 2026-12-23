#!/usr/bin/env bash
# Builds the driver from the sources in ~/ring/driver_src and the cockpit's driver/collide.npz. Run in ~/ring:  bash scripts/driver_all.sh v15 v16 v19
# v15 = the bake, v16 = the same with the last corrections (driver_tuckin.py), v19 = the same movement with firm folds in the sleeves (driver_shape.py). Never run as a whole, only step by step: the gloves come from the coordinator in between.
# Times on the L4 box: about 4 min simulation, 7 min bake, 1 min corrections and blend.
set -euo pipefail
VER=${1:?version of the bake, for example v15}
FIN=${2:?version with the last corrections, for example v16}
SHP=${3:?version with the folds, for example v19}
export PYTHONPATH=scripts
B="blender -b --factory-startup"
# --- parts and body
$B -P scripts/driver_kit.py                      # Bell HP77 kit -> driver/kit.npz
python scripts/driver_seat.py                    # closed seat shell from driver/collide.npz
$B -P scripts/driver_rig.py                      # skin weights of the CC0 body (driver_src/male.npz comes from driver_body.py)
$B -P scripts/driver_handexport.py               # gloves from out/hands.blend -> driver/hands.npz (since v13 only for the shape of the first gloves)
python scripts/driver_hans.py .0011              # head restraint (driver_hans.py weave: only the laminate coordinates again)
python scripts/driver_arms.py                    # shoulder and elbow for every frame of driver/wrist_path.npz (the hands come from scripts/glove2_*.py); without that file over the steering range
python scripts/driver_sim.py armpath             # driver/arm_path.npz: whoever builds the gloves bakes them on it
python scripts/driver_hansfit.py                 # restraint on the shoulders, clear of helmet and seat
python scripts/driver_face.py
# --- suit: cut, UVs, maps
python scripts/driver_garment.py; python scripts/driver_uv.py
python scripts/driver_maps.py; python scripts/driver_decals.py; python scripts/driver_tex.py 8192
python scripts/driver_texheal.py driver/tex_v13 driver/tex/suit_height.png      # one pucker beside the outer seam taken out, for the smooth sleeve since v13
python scripts/driver_belts.py; python scripts/driver_belts_mesh.py
python scripts/driver_extras.py capmask
# --- cloth: performance from data/anim.npz + data/events.json, then the bake
python scripts/driver_sim.py drive driver/drive0.npz      # stiff cloth on the slow part of the performance, track.npz = the full performance
# python scripts/driver_sim.py retrack           # only after small changes to driver_act.py: the cloth rides on the new motion
python scripts/driver_bake.py "$VER"             # the suit becomes one shape per posture and rides on the bones (driver_ride.py), then finishing, cables, caches
# the gloves (DRV_Glove_R.pc2, DRV_Glove_L.pc2, out/hands4.blend) have to be in out/driver_cache/$VER before the next step
# python scripts/driver_capdip.py "$VER"         # only for the arms of v12 and before: far corner of the right shoulder cap, suit, cap and flange lowered together
python scripts/driver_tuckin.py "$VER" "$FIN"     # caps and flanges stop to flicker at the restraint, single threads at gauntlets and caps go under; the other caches become hard links
python scripts/driver_threads.py "$FIN"          # small fixed dents under belts and restraint -> driver/shape_extra.npy
python scripts/driver_shape.py "$FIN" "$SHP" gloves=v17      # fixed folds on the finished cache, visible sleeves at half the mesh size (driver/suit_fine.npz); gloves copied from the folder named here
$B -P scripts/driver_build.py -- bake=1 ver="$SHP" hands=out/hands4.blend out=out/driver_"$SHP".blend
python scripts/driver_check.py "$SHP"            # table of clearances over all frames
