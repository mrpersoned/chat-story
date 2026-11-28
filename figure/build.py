"""Sample the SDF model on a grid, split it into colour parts and export print files.

usage: python3 build.py [voxel_mm] [out_dir]
"""
import os
import sys
import time
import numpy as np
import trimesh
from skimage import measure

import model

VOX = float(sys.argv[1]) if len(sys.argv) > 1 else 0.3
OUT = sys.argv[2] if len(sys.argv) > 2 else "out"
os.makedirs(OUT, exist_ok=True)

LO = np.array([-32.0, -34.0, -1.0]) + np.array([0.0371, 0.0213, 0.0157])  # avoid shape edges landing exactly on samples
HI = np.array([32.0, 30.0, 84.0])
xs = np.arange(LO[0], HI[0] + VOX, VOX)
ys = np.arange(LO[1], HI[1] + VOX, VOX)
zs = np.arange(LO[2], HI[2] + VOX, VOX)
names = [m[0] for m in model.MATERIALS]
print(f"grid {len(xs)}x{len(ys)}x{len(zs)} = {len(xs)*len(ys)*len(zs)/1e6:.1f}M voxels @ {VOX} mm")

# final (priority-resolved) field per material
final = {n: np.empty((len(xs), len(ys), len(zs)), np.float32) for n in names}
X, Y = np.meshgrid(xs, ys, indexing="ij")
t0 = time.time()
CH = 12
for k0 in range(0, len(zs), CH):
    zz = zs[k0:k0 + CH]
    Xc = np.repeat(X[:, :, None], len(zz), 2)
    Yc = np.repeat(Y[:, :, None], len(zz), 2)
    Zc = np.broadcast_to(zz[None, None, :], Xc.shape).copy()
    F = model.fields((Xc, Yc, Zc))
    higher = None
    for n in names:
        f = F[n]
        g = f if higher is None else np.maximum(f, -higher)
        final[n][:, :, k0:k0 + CH] = g
        higher = f if higher is None else np.minimum(higher, f)
    if k0 % (CH * 5) == 0:
        print(f"  z={zz[0]:5.1f}  {time.time()-t0:5.1f}s", flush=True)
print(f"sampled in {time.time()-t0:.1f}s")


REDUCE = float(os.environ.get("REDUCE", "0.55"))  # fraction of triangles removed on big parts


def mesh_from(field):
    if field.min() >= 0:
        return None
    v, f, n, _ = measure.marching_cubes(field, 0.0, spacing=(VOX, VOX, VOX))
    v = v + LO
    m = trimesh.Trimesh(v, f[:, ::-1], process=True)
    if REDUCE > 0 and len(m.faces) > 20000:
        s = m.simplify_quadric_decimation(percent=REDUCE)
        if s.is_watertight:
            m = s
    # marching cubes (skimage) winding: make sure normals point outward
    if m.volume < 0:
        m.invert()
    return m


parts = {}
for n, col, fil in model.MATERIALS:
    m = mesh_from(final[n])
    if m is None:
        continue
    # drop tiny floating fragments created at material boundaries
    comps = m.split(only_watertight=False)
    comps = [c for c in comps if len(c.faces) > 40]
    m = trimesh.util.concatenate(comps)
    m.merge_vertices()
    if not m.is_watertight:
        trimesh.repair.fill_holes(m)
        trimesh.repair.fix_normals(m)
    m.visual.face_colors = (np.array(col) * 255).astype(np.uint8).tolist() + [255]
    parts[n] = m
    print(f"{n:10s} faces={len(m.faces):7d} watertight={m.is_watertight}")

# merge materials that share a colour into one printable part
merge = {"shirt": "clip"}
for a, b in merge.items():
    if a in parts and b in parts:
        parts[b] = trimesh.util.concatenate([parts[b], parts.pop(a)])
        parts[b].merge_vertices()

# single-piece model (all colours fused) for one-colour printing / painting
union = final[names[0]].copy()
for n in names[1:]:
    np.minimum(union, final[n], out=union)
whole = mesh_from(union)
whole = trimesh.util.concatenate([c for c in whole.split(only_watertight=False) if len(c.faces) > 200])
whole.merge_vertices()
print(f"WHOLE faces={len(whole.faces)} watertight={whole.is_watertight} "
      f"size={whole.extents.round(1)} mm  volume={whole.volume/1000:.1f} cm3")

whole.export(os.path.join(OUT, "figure_single_color.stl"))
os.makedirs(os.path.join(OUT, "parts"), exist_ok=True)
for n, m in parts.items():
    m.export(os.path.join(OUT, "parts", f"{n}.stl"))

scene = trimesh.Scene()
for n, m in parts.items():
    scene.add_geometry(m, node_name=n, geom_name=n)
scene.export(os.path.join(OUT, "figure_multicolor.3mf"))
scene.export(os.path.join(OUT, "figure_preview.glb"))
print("done")
