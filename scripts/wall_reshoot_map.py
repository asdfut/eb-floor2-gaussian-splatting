#!/usr/bin/env python3
"""Which walls were never filmed head-on? Top-down re-shoot map (gs env, GPU).

A forward-looking camera walking straight down a corridor sees a side wall at >= 90 - HFOV/2 deg from its normal
(ZED2 left, HFOV 101 deg -> >= 39.5 deg), so the near-head-on views a robot gets when it turns towards a wall are
missing and 3DGS renders smeared blobs there.
Walls = vertical faces of the collision obstacle mesh, 0.2-1.8 m above the floor. For every wall sample: the smallest
angle between a training camera's line of sight and the wall normal, counting only cameras within --max_dist that see
it (point z-buffer per camera at 1/8 res).
Only wall faces that face the walkable corridor count (the mesh is a closed shell).
Map: 0.25 m wall cells by median best angle: <= 30 deg OK, 30-45 re-shoot (seen only near the image edge; a forward
camera's limit is ~40 deg), > 45 (or never within --max_dist) re-shoot first.
Re-shoot runs >= --min_run m are numbered; the table says where the camera has to look (towards the wall).
usage: wall_reshoot_map.py <dataset> <collision_prefix> <out_prefix> [--max_dist 3]"""
import argparse, json, os, numpy as np, torch, torch.nn.functional as F, open3d as o3d
from pycolmap import SceneManager
from scipy import ndimage

ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("coll"); ap.add_argument("out")
ap.add_argument("--max_dist", type=float, default=3.0); ap.add_argument("--min_run", type=float, default=1.5)
ap.add_argument("--part_map", default=None)
a = ap.parse_args()
dv = "cuda"

# ---- wall samples
m = o3d.io.read_triangle_mesh(a.coll + "_obstacles.ply"); m.compute_triangle_normals()
pc = m.sample_points_uniformly(2_000_000, use_triangle_normal=True)
X = np.asarray(pc.points); N = np.asarray(pc.normals)
g = np.load(a.coll + "_floorgrid.npz"); H, foot, lo, cell = g["H"], g["foot"].astype(bool), g["lo"], float(g["cell"])
ij = np.clip(np.floor((X[:, :2] - lo) / cell).astype(int), 0, np.array(H.shape) - 1)
dz = X[:, 2] - H[ij[:, 0], ij[:, 1]]
wall = (np.abs(N[:, 2]) < 0.3) & (dz > 0.2) & (dz < 1.8)
X, N = X[wall], N[wall]
# only wall faces that face the walkable corridor (the mesh is a closed shell: its room-side / back faces are never
# filmed from the corridor and must not count as "never seen head-on")
nxy = N[:, :2] / np.linalg.norm(N[:, :2], axis=1, keepdims=True)
walk = ndimage.binary_dilation(foot, iterations=2)
face = np.zeros(len(X), bool)
for step in (0.25, 0.4, 0.6):
    q = np.floor((X[:, :2] + nxy * step - lo) / cell).astype(int)
    okq = (q >= 0).all(1) & (q[:, 0] < foot.shape[0]) & (q[:, 1] < foot.shape[1])
    face[okq] |= walk[q[okq, 0], q[okq, 1]]
print(f"wall samples 0.2-1.8 m above the floor: {len(X):,}, facing the corridor: {face.sum():,}")
X, N = X[face], N[face]

# ---- best viewing angle per wall sample
Pall = torch.tensor(np.asarray(pc.points), dtype=torch.float32, device=dv)
W_ = torch.tensor(X, dtype=torch.float32, device=dv); Wn = torch.tensor(N, dtype=torch.float32, device=dv)
best = torch.full((len(W_),), 90.0, device=dv)
sm = SceneManager(a.data + "/sparse/0/"); sm.load_cameras(); sm.load_images()
ims = list(sm.images.values()); ds = 8
C_all = []
for im in ims:
    c = sm.cameras[im.camera_id]
    R = torch.tensor(im.R(), dtype=torch.float32, device=dv); t = torch.tensor(im.tvec, dtype=torch.float32, device=dv)
    w, h = c.width // ds, c.height // ds; fx, fy, cx, cy = c.fx / ds, c.fy / ds, c.cx / ds, c.cy / ds

    def proj(P):
        Q = P @ R.T + t; z = Q[:, 2]
        u = (Q[:, 0] / z * fx + cx).floor().long(); v = (Q[:, 1] / z * fy + cy).floor().long()
        return z, u, v, (z > 0.2) & (z < 8.0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    z, u, v, ok = proj(Pall)
    zb = torch.full((h * w,), 1e6, device=dv); zb.scatter_reduce_(0, (v * w + u)[ok], z[ok], reduce="amin")
    zb = -F.max_pool2d(-zb.view(1, 1, h, w), 3, 1, 1).view(-1)
    z, u, v, ok = proj(W_)
    vis = ok.clone(); vis[ok] = z[ok] <= zb[(v * w + u)[ok]] * 1.05 + 0.05
    C = -R.T @ t; C_all.append(C.cpu().numpy())
    d = W_[vis] - C; dist = d.norm(dim=1); ray = d / dist[:, None]
    ang = torch.rad2deg(torch.arccos((-(ray * Wn[vis]).sum(1)).clamp(-1, 1)))
    ang = torch.where(dist < a.max_dist, ang, torch.full_like(ang, 90.0))
    best[vis] = torch.minimum(best[vis], ang)
b = best.cpu().numpy(); C_all = np.array(C_all)
print(f"{len(ims)} cameras, {len(X):,} wall samples; best angle within {a.max_dist} m: "
      f"<30 {(b < 30).mean()*100:.1f}%, 30-45 {((b >= 30) & (b < 45)).mean()*100:.1f}%, >=45 {(b >= 45).mean()*100:.1f}%")

# ---- 0.25 m wall cells
WC = 0.25
gi = np.floor((X[:, :2] - lo) / WC).astype(int); shp = gi.max(0) + 1
key = gi[:, 0] * shp[1] + gi[:, 1]
uk, inv = np.unique(key, return_inverse=True)
med = np.array([np.median(b[inv == k]) for k in range(len(uk))]) if len(uk) < 2000 else None
if med is None:
    order = np.argsort(inv); bs = b[order]; st = np.searchsorted(inv[order], np.arange(len(uk)))
    med = np.array([np.median(x) for x in np.split(bs, st[1:])])
nsum = np.zeros((len(uk), 2)); np.add.at(nsum, inv, N[:, :2])
cnt = np.bincount(inv, minlength=len(uk))
keep = cnt >= 20                                          # drop specks
uk, med, nsum = uk[keep], med[keep], nsum[keep]
ci = np.stack([uk // shp[1], uk % shp[1]], 1)
cls = np.where(med <= 30, 0, np.where(med <= 45, 1, 2))   # 0 ok, 1 partial, 2 re-shoot
nd = nsum / (np.linalg.norm(nsum, axis=1, keepdims=True) + 1e-9)
dbin = np.where(np.abs(nd[:, 0]) >= np.abs(nd[:, 1]), np.where(nd[:, 0] > 0, 0, 1), np.where(nd[:, 1] > 0, 2, 3))
runs = []
for db in range(4):          # group re-shoot cells (best > 30 deg) per facing direction, so opposite / perpendicular walls never merge
    lab_img = np.zeros(shp, bool); s_ = (cls >= 1) & (dbin == db); lab_img[ci[s_, 0], ci[s_, 1]] = True
    lab, nl = ndimage.label(ndimage.binary_dilation(lab_img, iterations=2), structure=np.ones((3, 3)))
    for k in range(1, nl + 1):
        runs.append(s_ & (lab[ci[:, 0], ci[:, 1]] == k))
sels, runs = runs, []
for sel in sels:
    if not sel.any(): continue
    P = lo + (ci[sel] + 0.5) * WC
    ext = P.max(0) - P.min(0); length = float(max(ext)) + WC
    if length < a.min_run: continue
    n = nsum[sel].sum(0); n /= np.linalg.norm(n) + 1e-9
    runs.append(dict(center=P.mean(0).round(1).tolist(), x=[round(float(P[:, 0].min()), 1), round(float(P[:, 0].max()), 1)],
                     y=[round(float(P[:, 1].min()), 1), round(float(P[:, 1].max()), 1)], length_m=round(length, 1),
                     look=(-n).round(2).tolist(), grazing_pct=int(round(100 * (cls[sel] == 2).mean()))))       # camera must look against the wall normal
runs.sort(key=lambda r: -r["length_m"])
tot = {k: float((cls == k).sum() * WC) for k in range(3)}
print(f"wall cells (~m of wall): OK {tot[0]:.0f}, partial {tot[1]:.0f}, re-shoot {tot[2]:.0f}; runs >= {a.min_run} m: {len(runs)}")
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
np.savez(a.out + ".npz", X=X, N=N, best=b, cells=ci, cls=cls, lo=lo, wc=WC)

# ---- place labels (p1..p4) from the partition map
places = {}
if a.part_map:
    pm = json.load(open(a.part_map))
    for im, C in zip(ims, C_all):
        p = pm.get(im.name, "")[:2]
        if p: places.setdefault(p, []).append(C[:2])

# ---- figure
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.colors
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.collections import PatchCollection
plt.rcParams["font.family"] = ["Noto Sans CJK TC", "DejaVu Sans"]
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COL = {0: "#0ca30c", 1: "#fab219", 2: "#d03b3b"}
NAME = {0: "OK：有接近正面的視角（≤30°）", 1: "要補拍：只在畫面邊緣拍到（30–45°）", 2: "優先補拍：只被斜著掃過（>45°）"}
Fi, Fj = np.nonzero(foot)
xs = lo[0] + Fi * cell; ys = lo[1] + Fj * cell
x0, x1, y0, y1 = xs.min() - 2, xs.max() + 2, ys.min() - 2, ys.max() + 2
fig, ax = plt.subplots(figsize=(18, 18 * (y1 - y0) / (x1 - x0) + 1.6), dpi=130)
fig.patch.set_facecolor(SURF); ax.set_facecolor(SURF)
ax.imshow(np.where(foot.T, 1.0, np.nan), origin="lower", extent=[lo[0], lo[0] + H.shape[0] * cell, lo[1], lo[1] + H.shape[1] * cell],
          cmap=matplotlib.colors.ListedColormap(["#ecebe7"]), interpolation="nearest", zorder=0)
ax.plot(C_all[::5, 0], C_all[::5, 1], ".", ms=0.6, color="#b9b8b2", zorder=1)
for k in (0, 1, 2):
    P = lo + ci[cls == k] * WC
    ax.add_collection(PatchCollection([Rectangle((p[0], p[1]), WC, WC) for p in P], facecolor=COL[k], edgecolor="none", zorder=2 + k))
    ax.plot([], [], "s", color=COL[k], ms=9, label=f"{NAME[k]}　{tot[k]:.0f} m")
ax.plot([], [], ".", color="#b9b8b2", ms=6, label="錄影相機軌跡")
for n_, r in enumerate(runs, 1):
    cx, cy = r["center"]; lx, ly = r["look"]
    sh = min(r["length_m"] * 0.25, 6.0)          # slide along the wall: opposite walls slide opposite ways
    cx, cy = cx - ly * sh, cy + lx * sh
    ax.add_patch(FancyArrowPatch((cx - lx * 1.0, cy - ly * 1.0), (cx - lx * 0.2, cy - ly * 0.2), arrowstyle="-|>", mutation_scale=12,
                                 color=INK, lw=1.2, zorder=6))
    ax.text(cx - lx * 1.35, cy - ly * 1.35, str(n_), ha="center", va="center", fontsize=9, color=INK, zorder=7,
            bbox=dict(boxstyle="circle,pad=0.25", fc=SURF, ec=INK, lw=0.8))
for p, L in sorted(places.items()):
    L = np.array(L); c = np.median(L, 0)
    ax.text(c[0], c[1] + 0.0, p, fontsize=15, color=INK2, ha="center", va="center", alpha=0.55, weight="bold", zorder=1.5)
ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal")
ax.set_xticks(np.arange(np.ceil(x0 / 10) * 10, x1, 10)); ax.set_yticks(np.arange(np.ceil(y0 / 10) * 10, y1, 10))
ax.grid(color=GRID, lw=0.6, zorder=-1); ax.tick_params(colors=INK2, labelsize=9)
for s in ax.spines.values(): s.set_visible(False)
ax.set_xlabel("x (m)", color=INK2); ax.set_ylabel("y (m)", color=INK2)
ax.set_title(f"2F 走廊牆面：哪裡要補拍（只算 {a.max_dist:.0f} m 內的視角；箭頭 = 補拍時相機要朝的方向）",
             loc="left", fontsize=14, color=INK, pad=12)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=4, frameon=False, fontsize=10, labelcolor=INK)
fig.tight_layout(); fig.savefig(a.out + ".png", facecolor=SURF); print("map ->", a.out + ".png")

# ---- table
dirs = {(0, 1): "上", (0, -1): "下", (1, 0): "右", (-1, 0): "左"}
with open(a.out + "_runs.txt", "w") as f:
    f.write(f"# re-shoot runs >= {a.min_run} m (map coordinates, metres); look = camera direction on the map\n")
    for n_, r in enumerate(runs, 1):
        lx, ly = r["look"]; dname = dirs[(0, int(np.sign(ly)))] if abs(ly) > abs(lx) else dirs[(int(np.sign(lx)), 0)]
        r["look_map"] = dname
        f.write(f"{n_:2d}  x {r['x'][0]:6.1f}..{r['x'][1]:6.1f}  y {r['y'][0]:6.1f}..{r['y'][1]:6.1f}  "
                f"{r['length_m']:5.1f} m  >45deg {r['grazing_pct']:3d}%  camera looks {dname}\n")
json.dump(runs, open(a.out + "_runs.json", "w"), indent=1, ensure_ascii=False)
print(open(a.out + "_runs.txt").read())
