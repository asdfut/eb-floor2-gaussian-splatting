#!/usr/bin/env bash
# Whole-floor model = the latest model's data (EB_new3h: EB_1121 h3 + EB_1123 h2/h1, prefix n)
#   + the 2026-12-05 re-recording (18 runs: h1/h2/h3 x ZED forward/left/right x cw/cww, scripts/run_1205_prep.sh).
# 12-05 image names: e<F|L|R><c|a>_<h>_<frame>  (F/L/R = ZED forward/left/right, c = cw, a = cww)
# Poses: ONE joint refine_colmap with --mount_per_session (every side-looking run had the ZED turned by hand).
# Same v2/new3h recipe + 8-partition split; steps-scaler = images/2500 (2..4), cap 4M per partition.
# Fixed test: EB_1121_gs's 149 held-out h3 images excluded (direct comparison with EB_1121_gs / EB_new3h_gs).
# Resumable: finished steps are skipped. Waits for run_1205_prep.sh to finish first.
ROOT=$HOME/gsplat_eb; cd $ROOT
source ~/miniconda3/etc/profile.d/conda.sh && conda activate gs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# 'train once' settings (12-07): every N3H partition sat at the 3M cap (4.4 GB GPU) and this dataset has 2.6x the images
# -> cap 4M per partition; steps scale with partition size; side-view images kept down to 30 SfM observations.
export CAP=4000000 SIDE_MIN_OBS=30 SIDE_LOWOBS=prior   # plain-wall side images on lidar poses
PARTS="p1a p1b p2a p2b p3a p3b p4a p4b"
# training order: p1a last (12-07: retrained without the sunlit 12-05 west-hall images, see SUNX below)
ORDER="p1b p2a p2b p3a p3b p4a p4b p1a"
# 12-05 was recorded 10:50-11:30: morning sun floods the west hall/stairwell (x 2.5..10, y -10..7.5; all 501 12-05 frames
# with >5 % clipped pixels are there, 0 on 11-21/23). Mixed in, it cost p1a 1.4 dB on the cross-day v2 test (orange walls,
# floaters). results/e1205_sun_mode: A (default) = leave those 12-05 images out of partitions built from now on,
# B = keep them. SUNX = EB_1121 test + the 3792 12-05 images with the camera in that zone.
SUNX=data/floor2_lio/e1205_exclude_sun.json
declare -A FZ=([p1]=-0.205 [p2]=-0.155 [p3]=-0.185 [p4]=-0.175)
I=data/EB_e1205_init; D=data/EB_e1205_floor; PM=data/floor2_lio/part8_e1205.json; OUT=results/EB_e1205_gs
TEST=results/EB_1121_gs/heldout_names.json; PRE=E5_
ts() { date '+%m-%d %H:%M'; }

until grep -q RUN_1205_PREP_DONE logs/run_1205_prep.txt 2>/dev/null; do sleep 60; done
# relaunched while a refine started by an earlier driver is still running -> wait for it, do not start a second one
if [ -n "${REFINE_PID:-}" ]; then while kill -0 $REFINE_PID 2>/dev/null; do sleep 60; done; fi
# relaunched while a partition trained by an earlier driver is still running -> wait (it is then "already trained")
if [ -n "${WAIT_PID:-}" ]; then while kill -0 $WAIT_PID 2>/dev/null; do sleep 60; done; fi

SESS="sessions_lio_dense/EB_1121,sessions_lio_dense/EB_1123_h2,sessions_lio_dense/EB_1123_h1"; PFX="n,n,n"; TAG="h3,h2,h1"
declare -A V=([fwd]=F [left]=L [right]=R); declare -A W=([cw]=c [cww]=a)
for h in h3 h2 h1; do for v in fwd left right; do for d in cw cww; do
  s=sessions_lio_dense/E1205_${h}_${v}_${d}
  if [ -f $s/session.npz ]; then SESS+=",$s"; PFX+=",e${V[$v]}${W[$d]}"; TAG+=",$h"
  else echo "[$(ts)] WARNING: missing $s (prep failed?) - left out"; fi
done; done; done
if [ ! -f $I/sparse/0/images.bin ]; then
  echo "[$(ts)] init dataset ($(echo $SESS | tr ',' '\n' | wc -l) sessions)"
  python -I scripts/build_session_dataset.py init $SESS $I --prefix $PFX --tag $TAG 2>&1 | grep -v -i warn | grep -E "session|lidar points|init cloud|done"
fi
if [ ! -f $I/refined.npz ]; then
  echo "[$(ts)] COLMAP refine (joint BA, lidar pose priors, mount correction per session)"
  conda activate colmap
  python scripts/refine_colmap.py $I --mount_per_session > logs/refine_e1205.txt 2>&1 || { echo REFINE FAILED; exit 1; }
  conda activate gs
  grep -E "mount correction|pose change|kept" $I/colmap/refine_log.txt | tail -30
fi
if [ ! -f $D/sparse/0/images.bin ]; then
  python -I scripts/build_session_dataset.py refined $I $D 2>&1 | grep -v -i warn | tail -2
fi
if [ ! -f $PM ]; then   # image -> partition of the nearest v2 camera (xy), so the partitions match v2's
  python -I - <<'EOF'
import json, os, sys, numpy as np
sys.path.insert(0, os.path.expanduser('~/gsplat/examples'))
from pycolmap import SceneManager
from scipy.spatial import cKDTree
def cams(d):
    m = SceneManager(d + '/sparse/0/'); m.load_images()
    return [m.images[i].name for i in m.images], np.array([(-m.images[i].R().T @ m.images[i].tvec)[:2] for i in m.images])
on, oc = cams('data/EB_liod_floor'); pm = json.load(open('data/floor2_lio/part8.json'))
keep = [k for k, n in enumerate(on) if n in pm]; lab = np.array([pm[on[k]] for k in keep]); tree = cKDTree(oc[keep])
nn, nc = cams('data/EB_e1205_floor'); d, j = tree.query(nc)
out = {n: str(lab[k]) for n, k in zip(nn, j)}
json.dump(out, open('data/floor2_lio/part8_e1205.json', 'w'))
u, c = np.unique(list(out.values()), return_counts=True)
g = np.array(['_'.join(n.split('_')[:2]) for n in nn]); ug, cg = np.unique(g, return_counts=True)
print('part map:', dict(zip(u, c.tolist())), '| recordings:', dict(zip(ug, cg.tolist())),
      f'| nearest v2 camera: median {np.median(d):.2f} m, max {d.max():.2f} m')
EOF
fi

for q in $ORDER; do
  N=$PRE$q
  EXCL=$TEST
  if [ "$(cat results/e1205_sun_mode 2>/dev/null || echo A)" = A ]; then
    EXCL=$SUNX
    if [ $q = p1a ] && [ -d results/E5_p1a ] && [ ! -d results/E5_p1a_mixed ]; then
      echo "[$(ts)] p1a: retrain without the sunlit 12-05 west-hall images (old model -> results/E5_p1a_mixed)"
      mv results/E5_p1a results/E5_p1a_mixed; rm -rf data/E5_p1a
    fi
  fi
  if [ -f results/$N/ckpts/ckpt_colourfix.pt ]; then echo "  $q: done, skip"; continue; fi
  if [ ! -f data/$N/sparse/0/images.bin ]; then
    rm -rf data/${N}_raw data/$N
    EXCLUDE=$EXCL PART_MAP=$PM VIS_R=12 VIS_DEG=35 python -I scripts/subset_dataset.py $D data/${N}_raw $q 2.0 -0.0252 ${FZ[${q:0:2}]} 2>&1 | grep -v Warn
    MIN_D=1.0 python -I scripts/make_depth_dataset.py data/${N}_raw data/$N 2>&1 | grep -v Warning | tail -1
    rm -rf data/${N}_raw
  fi
  NI=$(ls data/$N/images | wc -l); SC=$(( (NI + 2499) / 2500 )); [ $SC -lt 2 ] && SC=2; [ $SC -gt 4 ] && SC=4
  SS=$(python -I -c "
import sys; sys.path.insert(0,'$HOME/gsplat/examples')
from datasets.colmap import Parser
print(Parser('data/$N',factor=1,normalize=False,test_every=8).scene_scale*1.1)" 2>/dev/null | tail -1)
  LAM=$(python3 -c "print(round(0.05/$SS,5))"); NOISE=$(python3 -c "print(round(5e4*1.21/$SS**2,1))")
  LAST=$(( SC * 30000 - 1 ))
  echo "[$(ts)] $q: $NI images, steps-scaler $SC, scene scale $SS -> depth_lambda $LAM, noise_lr $NOISE"
  if [ -f results/$N/stats/val_step$LAST.json ] && ls results/$N/ckpts/ckpt_${LAST}_rank0.pt >/dev/null 2>&1; then
    echo "  $q: already trained, calibrate only"
  else
    rm -rf results/$N
    scripts/train_mcmc.sh $N --steps-scaler $SC --no-normalize-world-space --near-plane 0.15 --max-scale 1.0 \
      --opacity-reg 0.001 --scale-reg 0.001 --strategy.noise-lr $NOISE --depth-loss --depth-lambda $LAM \
      --exposure-comp --wall-normals $ROOT/data/floor2_lio/surface_normals_d.npz || echo "$q TRAIN FAILED"
    echo "[$(ts)] $q trained: $(cut -c1-100 results/$N/stats/val_step$LAST.json 2>/dev/null)"
  fi
  python -I scripts/colour_calibrate.py results/$N data/$N 2>&1 | grep -v -i warn | tail -1
  if [ -f results/$N/ckpts/ckpt_colourfix.pt ]; then
    rm -rf results/$N/ckpts/ckpt_[0-9]*_rank0.pt results/$N/renders results/$N/videos
  else echo "$q CALIBRATE FAILED"; fi
done

if [ ! -f $OUT/eval_fair.json ]; then
  python -I scripts/merge_partitions.py --parts $PARTS --part_map $PM --prefix $PRE --ckpt_name ckpt_colourfix.pt \
    --data $ROOT/$D --out $OUT --carve_r 0 --prune_views 0 --min_opacity 0 --blend_m 1.5 2>&1 | grep -v Warning | tail -2
  python -I scripts/eval_colourfit.py $OUT $ROOT/$D 2>&1 | grep -v -i warn | tail -1
  echo "[$(ts)] merged + evaluated on its own held-out images (per recording)"
fi
# comparisons (exposure-fair PSNR):
#  - the previous latest model EB_new3h_gs at the new held-out cameras (incl. the 12-05 side views) = does it fix the walls
#  - h3 on EB_1121_gs's 149 fixed test images (both EB_1121_gs and EB_new3h_gs were evaluated there)
#  - v2's fixed 483-image test set (cross-day)
[ -f $OUT/eval_on_1121test.json ] || python -I scripts/eval_colourfit.py $OUT $ROOT/$D $TEST $OUT/eval_on_1121test.json 2>&1 | grep -v -i warn | tail -1
if [ ! -f $OUT/eval_new3h_on_new.json ]; then
  python -I -c "
import json; json.dump(list(json.load(open('$OUT/eval.json'))['per_image']), open('$OUT/heldout_names.json','w'))
n = [x for x in json.load(open('$OUT/heldout_names.json')) if x[1] in 'LR']; json.dump(n, open('$OUT/heldout_side.json','w'))"
  python -I scripts/eval_colourfit.py results/EB_new3h_gs $ROOT/$D $OUT/heldout_names.json $OUT/eval_new3h_on_new.json 2>&1 | grep -v -i warn | tail -1
fi
[ -f $OUT/eval_new_on_v2test.json ] || python -I scripts/eval_colourfit.py $OUT $ROOT/data/EB_liod_floor \
  data/floor2_lio/floor_test483.json $OUT/eval_new_on_v2test.json 2>&1 | grep -v -i warn | tail -1
[ -f $OUT/compare_side_new3h_vs_e1205.jpg ] || python -I scripts/compare_models_views.py $ROOT/$D $OUT/heldout_side.json \
  results/EB_new3h_gs/ckpts/ckpt_merged.pt $OUT/ckpts/ckpt_merged.pt $OUT/compare_side_new3h_vs_e1205.jpg --n 8 \
  --labels new3h e1205 2>&1 | grep -v -i warn | tail -1
echo "[$(ts)] evaluation done"

if [ ! -f $OUT/videos/floor2_h3_front_x2.mp4 ]; then
  python -I scripts/render_floor_video.py --ckpt $OUT/ckpts/ckpt_merged.pt --data $ROOT/$D \
    --route data/floor2_lio/route_v3.npy --walls_dir data/floor2_lio --clear 0.55 --snap_view 20 --hfov 75 --pitch -4 \
    --out $OUT/videos --modes stack front 2>&1 | grep -v -i warn | tail -4
  ( cd $OUT/videos && for f in floor2_3heights_front floor2_h3_front floor2_h2_front floor2_h1_front; do
      [ -f $f.mp4 ] || continue
      for sp in "1.5 45" "2 60"; do set -- $sp; g=$(( $2 / 2 ))
        ffmpeg -v error -y -i $f.mp4 -vf "setpts=PTS/$1" -r $2 -c:v libx264 -crf 18 -preset medium -g $g \
          -keyint_min $g -sc_threshold 0 -pix_fmt yuv420p -movflags +faststart ${f}_x$1.mp4; done; done )
  echo "[$(ts)] videos done"
fi
echo RUN_E1205_DONE
