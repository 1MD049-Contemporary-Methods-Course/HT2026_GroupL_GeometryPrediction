#!/bin/bash
# Download and unpack ETH3D (high-res multi-view training) and 7-Scenes into $T/data.
# Run on the login node: nohup bash download_datasets.sh > ../logs/download_datasets.log 2>&1 &
set -uo pipefail
T=/proj/uppmax2026-1-299/jimcai/task3
D=$T/data
mkdir -p "$D/raw" "$D/eth3d" "$D/7scenes"

get() {  # get <url> <dest>; resumes partial files
  echo "[$(date +%T)] GET $1"
  curl -sSL --retry 5 --retry-delay 10 -C - -o "$2" "$1" || echo "FAILED $1"
}

# ---- ETH3D high-res multi-view training (13 scenes): undistorted DSLR images + COLMAP cameras,
#      laser-scan point clouds for evaluation, and per-image GT depth maps.
E=https://www.eth3d.net/data
get $E/multi_view_training_dslr_undistorted.7z "$D/raw/eth3d_undistorted.7z"
get $E/multi_view_training_dslr_scan_eval.7z "$D/raw/eth3d_scan_eval.7z"
for s in courtyard delivery_area electro facade kicker meadow office pipes playground relief relief_2 terrace terrains; do
  get $E/${s}_dslr_depth.7z "$D/raw/eth3d_${s}_depth.7z"
done
for f in "$D"/raw/eth3d_*.7z; do
  echo "[$(date +%T)] 7z x $f"
  7z x -y -o"$D/eth3d" "$f" > /dev/null || echo "UNPACK FAILED $f"
done

# ---- 7-Scenes (Microsoft, non-commercial licence). Each scene zip holds one zip per sequence.
M=http://download.microsoft.com/download/2/8/5/28564B23-0828-408F-8631-23B1EFF1DAC8
for s in chess fire heads office pumpkin redkitchen stairs; do
  get $M/$s.zip "$D/raw/7scenes_$s.zip"
  echo "[$(date +%T)] unzip $s"
  unzip -oq "$D/raw/7scenes_$s.zip" -d "$D/7scenes" || echo "UNPACK FAILED $s"
  for z in "$D/7scenes/$s"/seq-*.zip; do
    [ -f "$z" ] && unzip -oq "$z" -d "$D/7scenes/$s" && rm "$z"
  done
done

du -sh "$D"/*
echo "[$(date +%T)] DONE"
