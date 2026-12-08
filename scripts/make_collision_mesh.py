#!/usr/bin/env python3
"""Collision mesh of the 2F floor for Isaac Sim (gs env).

floor  : height field from the v2 Gaussian model itself (opaque, flat Gaussians in the floor band, per cell median),
         so the collision floor coincides with the rendered floor (the lidar maps had their floor carved out and
         replaced by a synthetic one during preprocessing, so lidar cannot give the floor).
walls / furniture / ceiling : lidar points of the four places (data/EB_<p>_liod_merged, rigid place_T -> floor frame,
         synthetic floor points removed), 5 cm occupancy, isolated voxels dropped, 1 voxel dilation, marching cubes,
         quadric decimation.
usage: make_collision_mesh.py <ckpt_merged.pt> <dataset_dir> <out.ply> [target_tris=600000]
       [--part_map part.json]  place of each camera from a partition map (image names without a pN_ prefix)
       [--session sessions_lio_dense/<bag>[,<bag2>...]]  obstacles from those floor-frame sessions' lidar maps instead of
                                             the four v2 place maps (e.g. EB_1121, so the mesh matches that recording)
       [--add_v2_lidar]  with --session: ALSO use the v2 place maps. A single h3-height recording (lidar 1.4 m up,
                         Mid-360 sees only 7 deg below horizontal) misses the lower ~0.6 m of nearby walls; the v2 h1
                         recordings (lidar near the floor) cover them. EB_1121 alone: walls hit by 6.6 % of rays at
                         0.05 m above the floor (v2: 51 %).
       [--drop_dynamic]  with --session: build the session lidar from the 10 s submaps and drop people walking with
                         the rig (see drop_dynamic); without it, the operator's legs (h1 lidar) leave holes in the
                         walkable floor and invisible pillars in the corridors."""
import os, sys, numpy as np, torch, open3d as o3d
from pycolmap import SceneManager
from scipy import ndimage
from skimage.measure import marching_cubes

import argparse
ap = argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("ds"); ap.add_argument("out")
ap.add_argument("target", nargs="?", type=int, default=600000)
ap.add_argument("--part_map", default=None); ap.add_argument("--session", default=None)
ap.add_argument("--add_v2_lidar", action="store_true")
ap.add_argument("--drop_dynamic", action="store_true")
A = ap.parse_args(); ck, ds, out, target = A.ckpt, A.ds, A.out, A.target
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VOX, CELL = 0.05, 0.10

# ---- camera footprint (where the recording went)
m = SceneManager(ds + "/sparse/0/"); m.load_images()
C = np.array([-m.images[i].R().T @ m.images[i].tvec for i in m.images])
if A.part_map:
    import json; _pm = json.load(open(A.part_map))
    CP = np.array([int(_pm[m.images[i].name][1]) for i in m.images])
else:
    CP = np.array([int(m.images[i].name[1]) for i in m.images])      # place of each camera (p1..p4)
lo, hi = C[:, :2].min(0) - 6.0, C[:, :2].max(0) + 6.0
nx, ny = np.ceil((hi - lo) / CELL).astype(int)
cam_cells = np.zeros((nx, ny), bool)
ci = np.floor((C[:, :2] - lo) / CELL).astype(int); cam_cells[ci[:, 0], ci[:, 1]] = True

# ---- floor height field from the Gaussians
sp = torch.load(ck, map_location="cpu", weights_only=False)["splats"]
M = sp["means"].numpy(); op = torch.sigmoid(sp["opacities"]).numpy(); sc = torch.exp(sp["scales"]).numpy()
q = torch.nn.functional.normalize(sp["quats"], dim=1).numpy()
w, x, y, z = q.T
# third column of the rotation matrix of each axis; normal = axis of the smallest scale
R = np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], 1),
              np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], 1),
              np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1)], 1)  # (N,3,3)
amin = sc.argmin(1)
nz = np.abs(R[np.arange(len(M)), 2, amin])
sel = (op > 0.3) & (M[:, 2] > -0.32) & (M[:, 2] < -0.06) & (nz > 0.8)
# the floor of each place is planar (levelled lidar) -> one height per place = median of the flat opaque Gaussians
# within 1 m of that place's cameras (avoids furniture tops and the mirror Gaussians of the glossy floor);
# heights blend smoothly over ~1 m at the junctions
from scipy.spatial import cKDTree
tree = cKDTree(C[:, :2])
d, j = tree.query(M[sel, :2])
Fz, Fp = M[sel, 2][d < 1.0], CP[j[d < 1.0]]
zp = {k: float(np.median(Fz[Fp == k])) for k in range(1, 5)}
print("floor height per place (m):", {f"p{k}": round(v, 3) for k, v in zp.items()},
      "n =", [int((Fp == k).sum()) for k in range(1, 5)])
gx_, gy_ = np.meshgrid(lo[0] + (np.arange(nx) + 0.5) * CELL, lo[1] + (np.arange(ny) + 0.5) * CELL, indexing="ij")
_, jj = tree.query(np.c_[gx_.ravel(), gy_.ravel()])
Hs = np.vectorize(zp.get)(CP[jj]).reshape(nx, ny).astype(np.float64)
Hs = ndimage.gaussian_filter(Hs, 1.0 / CELL / 2)

# ---- obstacles from lidar
def floor_at(X):
    ij = np.clip(np.floor((X[:, :2] - lo) / CELL).astype(int), 0, [nx - 1, ny - 1])
    return Hs[ij[:, 0], ij[:, 1]]


def drop_dynamic(dirs, vox=0.10, low=1.8, carve_r=0.30):
    """People walking with the rig (the operator's legs at turn-arounds / junctions; mostly seen by the h1 lidar,
    0.11 m above the floor) survive the per-10-s-submap static test of bag_to_colmap, and end up as obstacles.
    Low points (< <low> m above the floor) are kept only if
      (a) not within <carve_r> (xy) of any rig trajectory of these sessions: the rig physically passed there, so
          nothing static stands there, and
      (b) their 10 cm voxel (or a 26-neighbour) is seen in >= 2 of the 10 s submaps of the same session, or by
          another session."""
    S = [np.load(os.path.join(d, "session.npz")) for d in dirs]
    traj = cKDTree(np.concatenate([s["base_traj"][:, :2] for s in S]))
    key = lambda g: (g[:, 0] * 4000 + g[:, 1]) * 4000 + g[:, 2]
    off = np.array([[a, b, c] for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)])
    base = np.array([lo[0] - 50, lo[1] - 50, -50.0])
    per_sess, out = [], []
    for s in S:
        X = s["seg_pts"].astype(np.float64); sid = np.repeat(np.arange(len(s["seg_len"])), s["seg_len"])
        g = np.floor((X - base) / vox).astype(np.int64)
        u, inv = np.unique(np.c_[key(g), sid], axis=0, return_inverse=True)      # (voxel, segment) pairs
        vk, nseg = np.unique(u[:, 0], return_counts=True)                       # segments per voxel
        per_sess.append((X, g, vk, nseg))
    for k, (X, g, vk, nseg) in enumerate(per_sess):
        lowp = (X[:, 2] - floor_at(X) > 0.03) & (X[:, 2] - floor_at(X) < low)
        Xl, gl = X[lowp], g[lowp]
        best = np.zeros(len(Xl), np.int64); other = np.zeros(len(Xl), bool)
        for o in off:
            kk = key(gl + o)
            i = np.clip(np.searchsorted(vk, kk), 0, len(vk) - 1); hit = vk[i] == kk
            best = np.maximum(best, np.where(hit, nseg[i], 0))
            for m, (_, _, vk2, _) in enumerate(per_sess):
                if m != k:
                    i2 = np.clip(np.searchsorted(vk2, kk), 0, len(vk2) - 1); other |= vk2[i2] == kk
        d, _ = traj.query(Xl[:, :2], distance_upper_bound=carve_r)
        carved = d < carve_r; single = (best < 2) & ~other
        keep = np.ones(len(X), bool); keep[np.nonzero(lowp)[0][carved | single]] = False
        print(f"  {dirs[k]}: {len(X):,} submap points, low {lowp.sum():,}: dropped {carved.sum():,} on the rig path, "
              f"{(single & ~carved).sum():,} seen in one 10 s submap only")
        Y = X[keep]
        out.append(np.unique(np.floor(Y / 0.03).astype(np.int64), axis=0) * 0.03 + 0.015)   # 3 cm like lidar_map
    return out


P_s = []
if A.session:   # floor-frame static lidar voxels (3 cm) of one recording
    if A.drop_dynamic:
        P_s = drop_dynamic(A.session.split(","))
    else:
        P_s = [np.load(os.path.join(d, "session.npz"))["lidar_map"].astype(np.float64) for d in A.session.split(",")]
    print(f"lidar from {A.session}: {[len(x) for x in P_s]} points")
if A.session and not A.add_v2_lidar:
    P = np.concatenate(P_s)
else:
    T = dict(np.load(f"{ROOT}/data/floor2_lio/place_T.npz"))
    P = []
    for p in ["p1", "p2", "p3", "p4"]:
        mm = SceneManager(f"{ROOT}/data/EB_{p}_liod_merged/sparse/0/"); mm.load_points3D()
        X = mm.points3D @ T[p][:3, :3].T + T[p][:3, 3]
        P.append(X[np.abs(X[:, 2] + 0.0252) > 0.004])          # synthetic floor points of the preprocessing
    print(f"lidar from the v2 place maps: {sum(len(x) for x in P)} points")
    P = np.concatenate(P + P_s)
pi = np.floor((P[:, :2] - lo) / CELL).astype(int)
ok = (pi >= 0).all(1) & (pi[:, 0] < nx) & (pi[:, 1] < ny); P, pi = P[ok], pi[ok]
# walkable footprint = free 2D cells (no lidar between 0.15 and 1.5 m above the floor) within 2 m of the camera
# path and connected to it
fl0 = Hs[pi[:, 0], pi[:, 1]]; band = (P[:, 2] - fl0 > 0.15) & (P[:, 2] - fl0 < 1.5)
W = np.zeros((nx, ny), np.int32); np.add.at(W, (pi[band, 0], pi[band, 1]), 1)
wall = ndimage.binary_dilation(W >= 2, iterations=1)
dpath = ndimage.distance_transform_edt(~cam_cells) * CELL
free = ~wall & (dpath < 2.0)
lab, _ = ndimage.label(free)
foot = np.isin(lab, np.unique(lab[cam_cells & free]))
foot = ndimage.binary_closing(foot, iterations=2) | (cam_cells & ~wall)
near = ndimage.binary_dilation(foot, iterations=int(1.0 / CELL))   # keep walls up to 1 m outside the floor
fl = Hs[pi[:, 0], pi[:, 1]]
dz = P[:, 2] - fl
P = P[near[pi[:, 0], pi[:, 1]] & (dz > 0.05) & (dz < 3.3)]
print(f"lidar obstacle points: {len(P)}")

zlo = float(np.nanmin(Hs[foot])) - 0.1
gi = np.floor((P - np.array([lo[0], lo[1], zlo])) / VOX).astype(int)
shape = gi.max(0) + 3
G = np.zeros(shape, np.uint8); np.add.at(G, (gi[:, 0], gi[:, 1], gi[:, 2]), 1)
occ = G > 0
nb = ndimage.convolve(occ.astype(np.uint8), np.ones((3, 3, 3), np.uint8), mode="constant")
occ &= nb >= 4                                                        # isolated / sparse noise
occ = ndimage.binary_dilation(occ, iterations=1)
print(f"occupied voxels: {occ.sum()}")
v, f, _, _ = marching_cubes(np.pad(occ, 1).astype(np.float32), 0.5)
v = (v - 1) * VOX + np.array([lo[0], lo[1], zlo])
obst = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(f[:, ::-1].copy()))
obst = obst.simplify_quadric_decimation(target)
obst.remove_degenerate_triangles(); obst.remove_unreferenced_vertices()
print(f"obstacle mesh: {len(obst.triangles)} triangles")

# ---- floor mesh: one quad per footprint cell (2 triangles), shared vertices on the cell grid
F2 = ndimage.binary_dilation(foot, iterations=2)   # floor slightly under the walls
vid = -np.ones((nx + 1, ny + 1), np.int64)
corner = np.zeros((nx + 1, ny + 1), bool)
ii, jj = np.nonzero(F2)
for a, b in [(0, 0), (1, 0), (0, 1), (1, 1)]:
    corner[ii + a, jj + b] = True
ci_, cj_ = np.nonzero(corner)
vid[ci_, cj_] = np.arange(len(ci_))
Hp = np.pad(Hs, ((0, 1), (0, 1)), mode="edge")
Hc = ndimage.uniform_filter(Hp, 2, origin=-1)                         # corner = mean of neighbouring cells
fv = np.stack([lo[0] + ci_ * CELL, lo[1] + cj_ * CELL, Hc[ci_, cj_]], 1)
a, b, c, d = vid[ii, jj], vid[ii + 1, jj], vid[ii, jj + 1], vid[ii + 1, jj + 1]
ff = np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)])
floor = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(fv), o3d.utility.Vector3iVector(ff))
floor = floor.simplify_quadric_decimation(max(20000, len(ff) // 8))
print(f"floor mesh: {F2.sum() * CELL * CELL:.0f} m2, {len(floor.triangles)} triangles, "
      f"z range {np.asarray(floor.vertices)[:, 2].min():.3f}..{np.asarray(floor.vertices)[:, 2].max():.3f}")

os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
o3d.io.write_triangle_mesh(out.replace(".ply", "_floor.ply"), floor)
o3d.io.write_triangle_mesh(out.replace(".ply", "_obstacles.ply"), obst)
np.savez(out.replace(".ply", "_floorgrid.npz"), H=Hs, foot=foot, lo=lo, cell=CELL)
print("written", out.replace(".ply", "_{floor,obstacles}.ply"))
