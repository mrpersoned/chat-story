"""Quick software preview: z-buffered triangle-centroid splatting with simple cel-ish shading.

usage: python3 render.py out_dir [png]
"""
import glob
import os
import sys
import numpy as np
import trimesh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import model

OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
PNG = sys.argv[2] if len(sys.argv) > 2 else os.path.join(OUT, "preview.png")
COL = {m[0]: np.array(m[1]) for m in model.MATERIALS}
COL["clip"] = COL["clip"]

pts, nrm, cols, isl = [], [], [], []
for f in sorted(glob.glob(os.path.join(OUT, "parts", "*.stl"))):
    n = os.path.basename(f)[:-4]
    m = trimesh.load(f)
    # sample several points per triangle so splats close up
    for w in ((1/3, 1/3, 1/3), (0.7, 0.15, 0.15), (0.15, 0.7, 0.15), (0.15, 0.15, 0.7)):
        tri = m.triangles
        pts.append(tri[:, 0] * w[0] + tri[:, 1] * w[1] + tri[:, 2] * w[2])
        nrm.append(m.face_normals)
        cols.append(np.repeat(COL[n][None], len(tri), 0))
        isl.append(np.full(len(tri), n == "lens"))
P = np.concatenate(pts); N = np.concatenate(nrm); C = np.concatenate(cols)
IS_LENS = np.concatenate(isl)


def rot(az, el):
    az, el = np.radians(az), np.radians(el)
    Rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(el), -np.sin(el)], [0, np.sin(el), np.cos(el)]])
    return Rx @ Rz


def view(az, el, W=520, scale=6.0, center=(0, 2, 38)):
    R = rot(az, el)
    q = (P - np.array(center)) @ R.T
    n = N @ R.T
    # camera looks along -y in view space (from +y toward the figure)
    u = (q[:, 0] * scale + W / 2).astype(int)
    v = (-q[:, 2] * scale + W / 2).astype(int)
    depth = -q[:, 1]
    ok = (u >= 0) & (u < W - 1) & (v >= 0) & (v < W - 1)
    u, v, depth, n2, c = u[ok], v[ok], depth[ok], n[ok], C[ok]
    lens = IS_LENS[ok]
    L = np.array([-0.45, 0.75, 0.55]); L /= np.linalg.norm(L)
    nn = n2 * np.sign(n2[:, 1:2] + 1e-9)  # face the camera
    lam = np.clip(nn @ L, 0, 1)
    shade = np.where(lam > 0.35, 1.0, 0.78) * (0.85 + 0.15 * lam)  # two-tone cel shading
    rim = np.clip(1 - np.abs(n2[:, 1]), 0, 1) ** 4 * 0.25
    rgb = np.clip(c * shade[:, None] - rim[:, None] * 0.5, 0, 1)
    img = np.ones((W, W, 3)) * np.array([0.93, 0.94, 0.96])
    zbuf = np.full(W * W, np.inf)
    cand = []
    for du in (0, 1):
        for dv in (0, 1):
            pix = (v + dv) * W + (u + du)
            np.minimum.at(zbuf, pix[~lens], depth[~lens])
            cand.append(pix)
    for pix in cand:
        win = (depth <= zbuf[pix] + 1e-6) & ~lens
        img.reshape(-1, 3)[pix[win]] = rgb[win]
    # translucent lenses: blend over whatever is behind them
    lz = np.full(W * W, np.inf)
    for pix in cand:
        np.minimum.at(lz, pix[lens], depth[lens])
    front = (lz < zbuf + 0.05) & np.isfinite(lz)
    flat = img.reshape(-1, 3)
    flat[front] = 0.5 * flat[front] + 0.5 * np.array([0.72, 0.97, 0.45])
    return img


HERO = len(sys.argv) > 3
if HERO:
    head = model.head_to_world((0, 0, 0))
    shots = [(-30, 10, 11.0, (0, 2, 38)), (0, 6, 22.0, tuple(head))]
    fig, axs = plt.subplots(1, 2, figsize=(16, 8))
    for ax, (az, el, sc, c) in zip(axs, shots):
        ax.imshow(view(az, el, W=1000, scale=sc, center=c)); ax.axis("off")
    plt.tight_layout(); plt.savefig(PNG, dpi=90); print("saved", PNG); sys.exit()

views = [("front", 0, 0), ("3/4 left", -40, 8), ("side", -90, 0),
         ("back", 180, 0), ("3/4 right high", 35, 25), ("other side", 90, 0)]
fig, axs = plt.subplots(2, 3, figsize=(15, 10))
for ax, (t, az, el) in zip(axs.flat, views):
    ax.imshow(view(az, el)); ax.set_title(t); ax.axis("off")
plt.tight_layout()
plt.savefig(PNG, dpi=80)
print("saved", PNG)
