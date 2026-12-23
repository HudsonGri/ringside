#!/usr/bin/env bash
# Rebuild WORLD from the raw survey data.  bash scripts/world_all.sh [first stage 1-6]
#   1 laser strip + road   2 barriers, trees   3 terrain, roadside survey   4 textures   5 plants, scatter, ruts   6 assembly, export
# Raw inputs (see notes/world.md): laser LAZ, DGM1/DOM1, DOP20, OSM, GLO-30 under ~/ring/geo; Poly Haven textures via world_fetch.py; car paths out/anim.npz.
# After NEW TELEMETRY: stage 4 (rubber marks follow the cars), 5 (sun gaps follow the path, ruts follow the Porsche) and 6, i.e. "world_all.sh 4".
set -euo pipefail
cd ~/ring; F=${1:-1}; PY=${PY:-python}; BL="blender -b --factory-startup --python-exit-code 1"
st() { [ "$F" -le "$1" ]; }
if st 1; then $PY scripts/world_strip.py; $PY scripts/world_strip_img.py; $PY scripts/world_track.py; $PY scripts/world_track2.py; W_S1=4720 W_SUF=_ext $PY scripts/world_strip.py; W_SUF=_ext $PY scripts/world_track.py; fi
if st 2; then $PY scripts/world_canopy.py; $PY scripts/world_species.py; $PY scripts/world_trees_final.py; $PY scripts/world_lines.py; fi
if st 3; then $PY scripts/world_geo.py; $PY scripts/world_survey.py; fi
if st 4; then $PY scripts/world_signart.py; $PY scripts/world_texdiet.py; $PY scripts/world_tex.py; $PY scripts/world_wet.py; fi
if st 5; then $BL -P scripts/world_treegen.py; $PY scripts/world_scatter.py; $PY scripts/world_rutgeo.py; $PY scripts/world_trackgeo.py; $PY scripts/world_passby.py; fi
$BL -P scripts/world_build.py; blender -b --python-exit-code 1 scenes/w_world.blend -P scripts/world_export.py      # -> out/world_r3.blend
for p in 0 1 2 3 4 5 6 7; do $BL -P scripts/world_spray.py -- part=$p/8 & done; wait; $PY scripts/world_wetlist.py      # tyre mist out/spray_r3, wetness for the sound
