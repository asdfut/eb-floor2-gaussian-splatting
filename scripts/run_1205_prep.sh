#!/usr/bin/env bash
# 2026-12-05 re-recording (~/Downloads/eebu, 18 bags): heights h1/h2/h3 x ZED view {forward, left, right} x loop
# direction {cw, cww}. Same rig/extrinsics.yaml (ZED yaw 0 in every bag) - for the side views the team turned only
# the ZED on its mount (WRONG - see below: the whole head incl. the lidar was turned), camera yaw measured with
# scripts/estimate_cam_yaw.py (kept for reference only).
# Per bag: FAST-LIO (sequential, ROS) -> relocalise vs v2 floor lidar map -> keyframes (0.12 m / 5 deg).
# Resumable. Bags are symlinked as bags/E1205_<h>_<view>_<dir> (h1_ccw renamed h1_fwd_cww for consistency).
ROOT=$HOME/gsplat_eb; cd $ROOT
source ~/miniconda3/etc/profile.d/conda.sh && conda activate gs
mkdir -p lio/floor sessions_lio_dense logs
ts() { date '+%m-%d %H:%M'; }
SRC=$HOME/Downloads/eebu
# measured camera yaw (deg, + = left); estimate_cam_yaw.py 2026-12-06. NOT passed to bag_to_colmap any more: on 12-05 the team
# turned the WHOLE sensor head (lidar + ZED together; lidar heading - travel = +-90 in lio/floor), so the relocalised lidar pose
# already carries the yaw and --cam_yaw_deg counted it twice (side priors 180 deg off -> refine triangulated ~0 points for them).
declare -A YAW=(
  [h1_fwd_cw]=-2.6  [h1_fwd_cww]=-7.0  [h1_left_cw]=89.5 [h1_left_cww]=84.4 [h1_right_cw]=-94.1 [h1_right_cww]=-97.5
  [h2_fwd_cw]=3.7   [h2_fwd_cww]=4.0   [h2_left_cw]=93.4 [h2_left_cww]=93.3 [h2_right_cw]=-86.5 [h2_right_cww]=-86.3
  [h3_fwd_cw]=-0.2  [h3_fwd_cww]=-0.1  [h3_left_cw]=90.1 [h3_left_cww]=91.3 [h3_right_cw]=-86.5 [h3_right_cww]=-87.3 )
src_name() { local k=$1; k=${k/_fwd/}; [ "$k" = h1_cww ] && k=h1_ccw; echo eb_$k; }
KEYS=${KEYS:-"h3_fwd_cw h3_fwd_cww h3_left_cw h3_left_cww h3_right_cw h3_right_cww h2_fwd_cw h2_fwd_cww h2_left_cw h2_left_cww h2_right_cw h2_right_cww h1_fwd_cw h1_fwd_cww h1_left_cw h1_left_cww h1_right_cw h1_right_cww"}
declare -A INIT=()   # fill "x y yaw_deg z" for a bag whose auto-init locks onto the wrong corridor

for k in $KEYS; do
  b=E1205_$k; s=$SRC/$(src_name $k)
  # keep the mcap file name that metadata.yaml refers to (ros2 bag play opens it by that name)
  [ -d bags/$b ] || { mkdir -p bags/$b; ln -s $s/$(basename $s)_0.mcap $s/metadata.yaml $s/extrinsics.yaml bags/$b/; }
done

post() {   # relocalise + keyframes for one bag (runs in background, up to 3 at once)
  local k=$1 b=E1205_$1
  if [ ! -s lio/floor/$b.tum ]; then
    python -I scripts/relocalise_bag.py bags/$b lio/$b.tum lio/floor/$b.tum ${INIT[$k]:+--init ${INIT[$k]}} \
      --plot lio/floor/${b}_reloc.png > logs/reloc_$b.txt 2>&1 || { echo "[$(ts)] RELOC FAILED $b"; return; }
    echo "[$(ts)] reloc $b: $(grep '^init' logs/reloc_$b.txt) | $(tail -1 logs/reloc_$b.txt | cut -c1-120)"
  fi
  if [ ! -f sessions_lio_dense/$b/session.npz ]; then
    python -I scripts/bag_to_colmap.py bags/$b sessions_lio_dense/$b --prep_only --odom_dir lio/floor --no_planar \
      --kf_dist 0.12 --kf_deg 5 > logs/prep_liod_$b.txt 2>&1 || { echo "[$(ts)] PREP FAILED $b"; return; }
    echo "[$(ts)] keyframes $b: $(grep -E 'keyframes:' logs/prep_liod_$b.txt)"
  fi
}

for k in $KEYS; do
  b=E1205_$k
  if [ ! -s lio/$b.tum ]; then
    ( conda deactivate; lio_ws/run/run_fastlio.sh bags/$b lio/$b.tum 2.0 ) > logs/fastlio_$b.txt 2>&1
    echo "[$(ts)] FAST-LIO $(tail -1 logs/fastlio_$b.txt)"
  fi
  while [ $(jobs -rp | wc -l) -ge 3 ]; do wait -n; done
  post $k &
done
wait
echo "[$(ts)] RUN_1205_PREP_DONE"
