#!/usr/bin/env python3
"""Estimate how far the ZED was turned on its mount (yaw, + = left, ROS base_link) from the bag alone.

The cart only drives forward, so in the true base frame the motion direction is +x. ZED visual odometry
(/zed/zed_node/odom) reports the pose of the (turned) camera body; expressed in that body frame the forward
motion therefore points at -yaw. yaw = -median(atan2(v_y, v_x)) over moving, non-turning samples.
Sanity: on a forward-looking bag (EB_1121) this must give ~0.

Usage: python -I estimate_cam_yaw.py <bag_dir> [<bag_dir> ...]
"""
import glob, sys
import numpy as np
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
from scipy.spatial.transform import Rotation as R

TOPIC = "/zed/zed_node/odom"
# On forward-looking bags (extrinsics yaw 0: EB_1121 177.5, EB_1123_h1 178.6, eebu eb_h3_cww 177.9) the raw estimate is
# ~178 deg, i.e. the ZED odom body frame is reversed w.r.t. base_link -> report yaw relative to that reference.
REF = 178.0


def read_odom(bag):
    path = sorted(glob.glob(bag + "/*.mcap"))[0]
    t, p, q = [], [], []
    with open(path, "rb") as f:
        for _, _, _, msg in make_reader(f, decoder_factories=[DecoderFactory()]).iter_decoded_messages(topics=[TOPIC]):
            h = msg.header.stamp
            t.append(h.sec + h.nanosec * 1e-9)
            P, O = msg.pose.pose.position, msg.pose.pose.orientation
            p.append([P.x, P.y, P.z]); q.append([O.x, O.y, O.z, O.w])
    return np.array(t), np.array(p), np.array(q), msg.child_frame_id


def estimate(bag, step=0.5):
    t, p, q, child = read_odom(bag)
    # resample at `step` s so per-frame VO jitter does not dominate the direction
    idx = np.searchsorted(t, np.arange(t[0], t[-1], step))
    idx = np.unique(np.clip(idx, 0, len(t) - 1))
    Rw = R.from_quat(q[idx]); P = p[idx]; T = t[idx]
    dp = P[1:] - P[:-1]; dt = np.maximum(T[1:] - T[:-1], 1e-3)
    vb = Rw[:-1].inv().apply(dp) / dt[:, None]                       # velocity in camera body frame
    dyaw = np.degrees(np.abs((Rw[1:] * Rw[:-1].inv()).magnitude())) / dt   # turn rate deg/s
    speed = np.linalg.norm(vb[:, :2], axis=1)
    ok = (speed > 0.15) & (dyaw < 5)
    ang = np.degrees(np.arctan2(vb[ok, 1], vb[ok, 0]))
    yaw = -np.median(ang)
    spread = np.percentile(ang, 75) - np.percentile(ang, 25)
    back = np.mean(np.abs(((ang + yaw) + 180) % 360 - 180) > 90)      # share moving opposite to the median
    return dict(bag=bag.rstrip("/").split("/")[-1], child=child, n=int(ok.sum()), dur=float(t[-1] - t[0]),
                path=float(np.linalg.norm(dp, axis=1).sum()), yaw=float(yaw), iqr=float(spread), back=float(back))


if __name__ == "__main__":
    for b in sys.argv[1:]:
        r = estimate(b)
        rel = (r['yaw'] - REF + 180) % 360 - 180
        print(f"{r['bag']:22s} cam_yaw {rel:+7.1f} deg (raw {r['yaw']:+7.1f})  (IQR {r['iqr']:.1f}, n {r['n']}, reverse {r['back']*100:.0f}%, "
              f"{r['dur']:.0f} s, ZED path {r['path']:.0f} m, child {r['child']})", flush=True)
