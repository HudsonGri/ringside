#!/usr/bin/env bash
# finish.sh FRAMES_PATTERN(printf) FIRST AUDIO.wav OUTPREFIX [fade=1]  -> OUT_master.mov (ProRes 422 HQ, PCM) + OUT.mp4 (H.264, AAC, faststart)
set -euo pipefail
P=$1; S=$2; A=$3; O=$4; F=${5:-1}
N=$(ls $(dirname "$P") | grep -c -E "$(basename "$P" | sed -E 's/%0([0-9])d/[0-9]{\1}/')"); D=$(python3 -c "print($N/25)")
VF="null"; AF="anull"
if [ "$F" = 1 ]; then ST=$(python3 -c "print(max(0,$D-0.56))"); VF="fade=t=out:st=$ST:d=0.56"; AF="afade=t=in:st=0:d=0.03,afade=t=out:st=$ST:d=0.56"; fi
COL="-color_primaries bt709 -color_trc bt709 -colorspace bt709 -color_range tv"
ffmpeg -y -v error -framerate 25 -start_number $S -i "$P" -i "$A" -t $D -vf "$VF,scale=out_color_matrix=bt709:out_range=tv,format=yuv422p10le" -af "$AF" -c:v prores_ks -profile:v 3 -vendor apl0 $COL -c:a pcm_s24le "$O"_master.mov
ffmpeg -y -v error -framerate 25 -start_number $S -i "$P" -i "$A" -t $D -vf "$VF,scale=trunc(iw/2)*2:trunc(ih/2)*2:out_color_matrix=bt709:out_range=tv,format=yuv420p" -af "$AF" -c:v libx264 -preset slow -crf 15 -tune grain $COL -c:a aac -b:a 320k -movflags +faststart "$O".mp4
ffprobe -v error -show_entries stream=codec_name,width,height,nb_frames,duration -of csv=p=0 "$O".mp4; ls -la "$O"_master.mov "$O".mp4 | awk '{print $5,$9}'
