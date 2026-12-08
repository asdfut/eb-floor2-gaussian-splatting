#!/usr/bin/env python3
"""Free-view stress test: render a merged model from viewpoints NOT on the recorded paths' view directions.

Positions = recorded h3 camera positions thinned to a --grid m grid (guaranteed free corridor space); at each position
the camera is placed at the median recorded height of h1 / h2 / h3 and turned through 360 deg (--yaws views, pitch 0).
No ground truth exists for these views, so per view we record reference-free defect signals:
  hole  = share of pixels with accumulated alpha < 0.9 (see-through / missing geometry)
  sharp = mean gradient magnitude of the grey image (smeared blobs on walls -> low)
  cover = angle to the closest training view within 1 m and +-0.3 m height (how far the view is from the data)
Run for one or more models on the SAME views; worst views (by E5 sharpness relative to the other model, and by
holes) are re-rendered side by side into a contact sheet.
usage (gs env): freeview_test.py <data> <out_dir> --ckpt NAME=path [NAME=path ...] [--grid 2] [--yaws 12]
"""
import argparse, json, os, numpy as np, torch, torch.nn.functional as F, imageio.v2 as imageio
from pycolmap import SceneManager
from gsplat.rendering import rasterization

ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("out")
ap.add_argument("--ckpt", nargs="+", required=True, help="NAME=path, first = model under test")
ap.add_argument("--grid", type=float, default=2.0); ap.add_argument("--yaws", type=int, default=12)
ap.add_argument("--hfov", type=float, default=75.0); ap.add_argument("--W", type=int, default=640)
ap.add_argument("--H", type=int, default=360); ap.add_argument("--n_worst", type=int, default=12)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); dv = "cuda"

sm = SceneManager(a.data + "/sparse/0/"); sm.load_images()
names = [sm.images[i].name for i in sm.images]
C = np.array([-sm.images[i].R().T @ sm.images[i].tvec for i in sm.images])
D = np.array([sm.images[i].R()[2] for i in sm.images])                      # view direction (world)
hz = {h: float(np.median(C[[f"_{h}_" in n for n in names], 2])) for h in ["h1", "h2", "h3"]}
h3 = C[[n.startswith("n_h3_") for n in names]]
cells = {}
for c in h3: cells.setdefault(tuple(np.floor(c[:2] / a.grid).astype(int)), c[:2])
P = np.array(list(cells.values()))
print(f"{len(P)} positions x 3 heights x {a.yaws} yaws = {len(P) * 3 * a.yaws} views; heights {hz}", flush=True)

views = []                                   # (x, y, z, yaw_deg, height)
for p in P:
    for h, z in hz.items():
        for k in range(a.yaws):
            views.append((p[0], p[1], z, 360.0 * k / a.yaws, h))

def viewmat(x, y, z, yaw):
    f = np.array([np.cos(np.radians(yaw)), np.sin(np.radians(yaw)), 0.0])
    r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); d = np.cross(f, r)
    Rw = np.stack([r, d, f], 1); T = np.eye(4); T[:3, :3] = Rw.T; T[:3, 3] = -Rw.T @ np.array([x, y, z])
    return torch.tensor(T, dtype=torch.float32, device=dv)[None]

fx = a.W / 2 / np.tan(np.radians(a.hfov / 2))
K = torch.tensor([[fx, 0, a.W / 2], [0, fx, a.H / 2], [0, 0, 1]], dtype=torch.float32, device=dv)[None]

# coverage: closest training view direction near each view
cover = []
for x, y, z, yaw, h in views:
    near = (np.linalg.norm(C[:, :2] - [x, y], axis=1) < 1.0) & (np.abs(C[:, 2] - z) < 0.3)
    f = np.array([np.cos(np.radians(yaw)), np.sin(np.radians(yaw)), 0.0])
    cover.append(float(np.degrees(np.arccos(np.clip(D[near] @ f, -1, 1))).min()) if near.any() else 180.0)

def load(path):
    sp = torch.load(path, map_location=dv, weights_only=False)["splats"]
    return (sp["means"], sp["quats"], torch.exp(sp["scales"]), torch.sigmoid(sp["opacities"]),
            torch.cat([sp["sh0"], sp["shN"]], 1))

def render(G, v):
    with torch.no_grad():
        img, alpha, _ = rasterization(*G, viewmat(*v[:4]), K, a.W, a.H, sh_degree=3, near_plane=0.15)
    return img[0].clamp(0, 1), alpha[0, ..., 0]

def metrics(img, alpha):
    g = img.mean(-1)
    gx = (g[:, 1:] - g[:, :-1]).abs()[:-1]; gy = (g[1:] - g[:-1]).abs()[:, :-1]
    return float((alpha < 0.9).float().mean()), float((gx + gy).mean())

res = {}
for spec in a.ckpt:
    name, path = spec.split("=", 1); G = load(path); m = []
    for v in views:
        m.append(metrics(*render(G, v)))
    res[name] = np.array(m); del G; torch.cuda.empty_cache()
    hole, sharp = res[name][:, 0], res[name][:, 1]
    print(f"{name}: hole>1% in {np.mean(hole > 0.01) * 100:.1f}% of views (mean {hole.mean() * 100:.2f}%), "
          f"sharpness median {np.median(sharp):.4f}", flush=True)

names_m = [s.split("=", 1)[0] for s in a.ckpt]; A = res[names_m[0]]
cov = np.array(cover); vh = np.array([v[4] for v in views])
summ = {"views": len(views), "heights": hz, "per_model": {}}
for n in names_m:
    r = res[n]
    summ["per_model"][n] = {"hole_views_pct": float(np.mean(r[:, 0] > 0.01) * 100), "hole_mean_pct": float(r[:, 0].mean() * 100),
                            "sharp_median": float(np.median(r[:, 1])),
                            "sharp_by_cover": {f"{lo}-{hi}": float(np.median(r[(cov >= lo) & (cov < hi), 1]))
                                               for lo, hi in [(0, 30), (30, 60), (60, 90), (90, 181)] if ((cov >= lo) & (cov < hi)).any()},
                            "sharp_by_height": {h: float(np.median(r[vh == h, 1])) for h in hz}}
summ["cover_pct"] = {f"{lo}-{hi}": float(np.mean((cov >= lo) & (cov < hi)) * 100) for lo, hi in [(0, 30), (30, 60), (60, 90), (90, 181)]}
if len(names_m) > 1:
    B = res[names_m[1]]; ratio = A[:, 1] / np.maximum(B[:, 1], 1e-6)
    summ["sharper_than_" + names_m[1] + "_pct"] = float(np.mean(ratio > 1.0) * 100)
    summ["sharp_ratio_median"] = float(np.median(ratio))
    worst = np.argsort(ratio)[: a.n_worst // 2].tolist()
else:
    worst = np.argsort(A[:, 1])[: a.n_worst // 2].tolist()
worst += [i for i in np.argsort(-A[:, 0]).tolist() if i not in worst][: a.n_worst - len(worst)]
summ["worst"] = [{"x": round(views[i][0], 2), "y": round(views[i][1], 2), "height": views[i][4], "yaw": views[i][3],
                  "cover_deg": round(cover[i], 1), **{n: [round(float(res[n][i, 0]), 4), round(float(res[n][i, 1]), 4)] for n in names_m}}
                 for i in worst]
json.dump(summ, open(os.path.join(a.out, "freeview.json"), "w"), indent=1)
np.savez(os.path.join(a.out, "freeview_views.npz"), views=np.array([v[:4] for v in views]), height=vh, cover=cov,
         **{n: res[n] for n in names_m})

# contact sheet: worst views, one row each, models side by side
rows = [[] for _ in worst]
for spec in a.ckpt:
    G = load(spec.split("=", 1)[1])
    for r, i in zip(rows, worst):
        r.append((render(G, views[i])[0].cpu().numpy() * 255).astype(np.uint8))
    del G; torch.cuda.empty_cache()
sheet = np.concatenate([np.concatenate(r, 1) for r in rows], 0)
imageio.imwrite(os.path.join(a.out, "freeview_worst.jpg"), sheet, quality=88)
print(json.dumps({k: v for k, v in summ.items() if k != "worst"}, indent=1))
print("worst views (x, y, height, yaw, cover):", [(w["x"], w["y"], w["height"], w["yaw"], w["cover_deg"]) for w in summ["worst"]])
