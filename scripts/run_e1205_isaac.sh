#!/usr/bin/env bash
# Isaac Sim scene for results/EB_e1205_gs (runs after run_e1205.sh prints RUN_E1205_DONE; resumable):
#   collision mesh (floor = Gaussian height field, obstacles = session lidar, --drop_dynamic ALWAYS for session lidar)
#   -> .usdz (float, SH 3, 4 prims) -> headless test (render from a recorded camera, sphere drop + wall throw).
# Lidar sessions: the three new3h runs (h1 lidar sees the wall feet) + the six 12-05 forward runs (the lidar does not
# turn with the ZED, so the side-view runs would only repeat the same scans).
ROOT=$HOME/gsplat_eb; cd $ROOT
source ~/miniconda3/etc/profile.d/conda.sh
ts() { date '+%m-%d %H:%M'; }
O=results/isaac_usd_e1205; CK=results/EB_e1205_gs/ckpts/ckpt_merged.pt
until grep -q RUN_E1205_DONE logs/run_e1205.txt 2>/dev/null; do sleep 120; done
mkdir -p $O
S=sessions_lio_dense/EB_1121,sessions_lio_dense/EB_1123_h2,sessions_lio_dense/EB_1123_h1
for h in h3 h2 h1; do for d in cw cww; do S+=",sessions_lio_dense/E1205_${h}_fwd_${d}"; done; done
if [ ! -f $O/collision_obstacles.ply ]; then
  conda activate gs
  echo "[$(ts)] collision mesh"
  python -I scripts/make_collision_mesh.py $CK data/EB_e1205_floor $O/collision.ply --part_map data/floor2_lio/part8_e1205.json \
    --session $S --drop_dynamic 2>&1 | grep -v -i warn | tail -4
fi
if [ ! -f $O/EB2F_e1205.usdz ]; then
  conda activate isaaclab6
  echo "[$(ts)] usdz"
  python scripts/make_isaac_usdz.py $CK $O/collision $O/EB2F_e1205.usdz 2>&1 | grep -v -i warn | tail -2
fi
if [ ! -f $O/test_e1205_rgb.png ]; then
  conda activate isaaclab6
  echo "[$(ts)] headless Isaac test"
  python scripts/isaac_test_usdz.py $O/EB2F_e1205.usdz $O/test_e1205 > $O/isaac_test_e1205.txt 2>&1
  grep -iE "rest|stop|wall|floor|sphere|render" $O/isaac_test_e1205.txt | grep -v -iE "warn|omni\." | tail -8
fi
echo "[$(ts)] RUN_E1205_ISAAC_DONE"
