"""
Crouching red toad samurai (pipe, navy vest, belly sash, dagger) as a 3D-printable figure.

Modelled as a signed-distance field (smoothly blended primitives), meshed with marching cubes.
Units: mm. Z up. The toad faces -Y; its own left side is +X.

Outputs (./out):
  print/toad.stl        single watertight solid, flat base at z=0 (print as-is, supports for the claw arm)
  parts/*.stl           surface split by paint colour (for renders / painting reference)
  parts.json            colour manifest for the renderer
  overhang.json         manifest for the overhang-check render
"""
import json
import os
import numpy as np
import trimesh
from scipy import ndimage
from skimage import measure

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
RES = float(os.environ.get("RES", 0.45))  # grid step in mm
rng = np.random.default_rng(7)

COL = dict(
    rose="#c9505c", crimson="#a42c38", navy="#26345a", white="#ece6d8", eye_yellow="#f2c02a",
    pupil="#111111", eye_grey="#7d7a80", pipe="#5a2f1c", bowl="#e9df8a", blade="#a9adb3",
    emblem_red="#d4453a", kanji="#1a1a1a", mouth="#6e1a22",
)


# ============================================================================ SDF primitives
def rot(rx=0, ry=0, rz=0):
    rx, ry, rz = np.radians([rx, ry, rz])
    X = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Y = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Z = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    return (Z @ Y @ X).astype(np.float32)


class Prim:
    """A primitive with a bounding sphere so we only evaluate it where it matters."""

    def __init__(self, fn, center, radius):
        self.fn, self.c, self.r = fn, np.asarray(center, np.float32), float(radius)

    def __call__(self, P, margin=4.0):
        d = np.linalg.norm(P - self.c, axis=1) - self.r  # lower bound outside the sphere
        m = d < margin
        if m.any():
            d[m] = self.fn(P[m])
        return d


def ell(c, r, R=None):
    c = np.asarray(c, np.float32)
    r = np.asarray(r, np.float32)
    Rm = np.eye(3, dtype=np.float32) if R is None else R

    def f(P):
        q = (P - c) @ Rm  # world -> local
        k0 = np.linalg.norm(q / r, axis=1)
        k1 = np.linalg.norm(q / (r * r), axis=1)
        return k0 * (k0 - 1.0) / np.maximum(k1, 1e-6)
    return Prim(f, c, r.max())


def sph(c, r):
    c = np.asarray(c, np.float32)
    return Prim(lambda P: np.linalg.norm(P - c, axis=1) - r, c, r)


def cap(a, b, ra, rb=None, flat=1.0):
    """Tapered capsule from a to b. flat<1 squashes it across (for blades/fingers)."""
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    rb = ra if rb is None else rb
    ba = b - a
    L2 = float(ba @ ba)
    # a squash axis perpendicular to the segment (horizontal-ish)
    ax = np.cross(ba, [0, 0, 1]).astype(np.float32)
    ax = ax / (np.linalg.norm(ax) + 1e-9)

    def f(P):
        pa = P - a
        h = np.clip(pa @ ba / L2, 0, 1)
        v = pa - np.outer(h, ba)
        if flat != 1.0:
            t = v @ ax
            v = v + np.outer(t * (1.0 / flat - 1.0), ax)
            return (np.linalg.norm(v, axis=1) - (ra + (rb - ra) * h) / flat) * flat
        return np.linalg.norm(v, axis=1) - (ra + (rb - ra) * h)
    return Prim(f, (a + b) / 2, np.sqrt(L2) / 2 + max(ra, rb))


def smin(a, b, k):
    if k <= 0:
        return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


def sunion(P, prims, k):
    d = None
    for p in prims:
        dp = p(P, margin=k + 4)
        d = dp if d is None else smin(d, dp, k)
    return d


# ============================================================================ model
# ---- head -------------------------------------------------------------------------------------
HEAD_C = np.array([0.0, -30.0, 47.0], np.float32)
HEAD_R = np.array([21.0, 18.0, 13.5], np.float32)
HEAD_ROT = rot(-12, 0, 0)
head_main = [
    ell(HEAD_C, HEAD_R, HEAD_ROT),
    ell((0, -18, 51), (17, 12, 12), rot(-20, 0, 0)),             # back of skull into the neck
    ell((11.5, -38, 55.5), (8.5, 8, 5.2), rot(-10, 0, -25)),      # heavy brow ridges
    ell((-11.5, -38, 55.5), (8.5, 8, 5.2), rot(-10, 0, 25)),
    ell((0, -36, 57), (7, 9, 4.5), rot(-15, 0, 0)),               # forehead ridge
    ell((14.5, -33, 41), (8.5, 10, 7)),                           # jowls
    ell((-14.5, -33, 41), (8.5, 10, 7)),
    ell((0, -44, 45.5), (13.5, 6.5, 6)),                          # upper lip / snout
    ell((0, -42, 39.5), (12, 7.5, 5)),                            # lower lip / chin
    ell((0, -30, 37), (15, 13, 6)),                               # throat
]
EYE_R_C = np.array([-15.6, -40.5, 51.5], np.float32)   # open yellow eye (toad's right, -X)
EYE_L_C = np.array([15.6, -40.5, 51.5], np.float32)    # scarred grey eye (toad's left, +X)
eye_yellow = sph(EYE_R_C, 4.6)
eye_grey = ell(EYE_L_C, (2.6, 5.4, 5.4), rot(0, 0, -40))
MOUTH_Z = 42.6

# ---- torso, belly (hunched, tall back) ---------------------------------------------------------
TORSO = ell((0, 8, 35), (24, 26, 23.5), rot(-25, 0, 0))
torso_extra = [ell((0, -10, 27), (18, 14, 17.5)),                # belly
               ell((0, -14, 43), (16, 12, 11))]                  # neck/chest into head

# ---- arms -------------------------------------------------------------------------------------
# toad's left arm (+X): sleeve, then a long clawed arm reaching out and back
L_SH, L_EL, L_WR = (19, 8, 45), (38, 20, 37), (51, 30, 28)
l_arm = [cap(L_SH, L_EL, 7.5, 6.5), cap(L_EL, L_WR, 6.2, 4.6),
         ell((54.5, 33.5, 24), (6.2, 5.2, 3.6), rot(30, -20, 35))]
l_fingers = []
for tip in [(68, 29, 11), (66, 39, 9), (59, 45.5, 10.5), (50, 42, 14)]:
    base = np.array((55, 34, 23.5))
    tip = np.array(tip, float)
    mid = base + (tip - base) * 0.5 + np.array([0, 0, 2.0])
    l_fingers += [cap(base, mid, 2.4, 2.0), cap(mid, tip, 2.0, 1.4), sph(tip, 1.7)]
# toad's right arm (-X): elbow down/back, forearm up to the chin, fist holding the dagger
R_SH, R_EL, R_WR = (-18, -4, 42), (-30, -18, 25), (-19, -41, 34)
FIST_C = (-15.5, -46.5, 35.5)
r_arm = [cap(R_SH, R_EL, 7.2, 6.2), cap(R_EL, R_WR, 6.0, 5.0), ell(FIST_C, (6.2, 5.4, 5.6))]
r_fingers = [cap((-10.5, -48, z + 1.5), (-13, -51.5, z), 1.9, 1.7) for z in (39, 36, 33)]

# ---- hind legs --------------------------------------------------------------------------------
def leg(sx, hip, knee, ankle, foot_c, tips):
    hip, knee, ankle, foot_c = [np.array(v, float) * [sx, 1, 1] for v in (hip, knee, ankle, foot_c)]
    out = [ell((hip + knee) / 2, (10.5, 15, 10.5), rot(0, 0, sx * 35)),   # thigh
           cap(knee, ankle, 6.5, 4.2),                                    # shin folded back
           ell(foot_c, (6.5, 9, 2.8))]                                    # foot pad
    for t in tips:
        t = np.array(t, float) * [sx, 1, 1]
        out += [cap(foot_c + [0, -5, 0], t, 2.1, 1.6), sph(t + [0, 0, 0.2], 2.3)]
    return out


l_leg = leg(1, (16, 12, 20), (33, -12, 14), (25, 6, 5), (27, -14, 2.6),
            [(38, -29, 2.2), (31.5, -34, 2.2), (24, -34, 2.2), (17, -29, 2.2)])
r_leg = leg(-1, (16, 10, 20), (31, -15, 13), (23, 7, 5), (27, -15, 2.6),
            [(37, -30, 2.2), (30.5, -35, 2.2), (23, -35, 2.2), (16.5, -30, 2.2)])

# ---- warts --------------------------------------------------------------------------------------
def warts_on(center, radii, R, n, zmin=-1.0, ymax=1.0, rmin=1.1, rmax=2.3, sink=0.35):
    out = []
    tries = 0
    while len(out) < n and tries < n * 50:
        tries += 1
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        if d[2] < zmin or d[1] > ymax:
            continue
        p = np.asarray(center) + R @ (np.asarray(radii) * d)
        r = rng.uniform(rmin, rmax)
        out.append(sph(p - (R @ d) * r * sink, r))
    return out


warts = (warts_on(HEAD_C, HEAD_R, HEAD_ROT, 34, zmin=0.15, ymax=0.75)
         + warts_on((0, -18, 51), (17, 12, 12), rot(-20, 0, 0), 10, zmin=0.3)
         + warts_on((44.5, 25, 32.5), (5.0, 6.5, 4.6), rot(0, 0, 50), 6, zmin=-0.2, rmin=0.9, rmax=1.6)
         + warts_on((24.5, 0, 16.5), (10.5, 15, 10.5), rot(0, 0, 35), 9, zmin=0.1, rmin=1.0, rmax=2.0)
         + warts_on((-23.5, -2.5, 16.5), (10.5, 15, 10.5), rot(0, 0, -35), 9, zmin=0.1, rmin=1.0, rmax=2.0)
         + warts_on((-24.5, -29.5, 29.5), (5.5, 9, 5), rot(0, 0, -20), 5, zmin=0.0, rmin=0.9, rmax=1.6))

# ---- clothing -----------------------------------------------------------------------------------
VEST_BODY = ell((0, 8.5, 35.5), (26.8, 28.5, 26), rot(-25, 0, 0))
VEST_SKIRT = ell((0, 20, 16), (26.5, 16, 15.5), rot(8, 0, 0))
VEST_TOP = 56.0
OPEN_Z = 38.0
sleeves = [cap((17, 8, 45), (33, 17, 39), 10.5, 9.4), cap((-17, -1, 43), (-26, -11, 34), 9.6, 8.8)]
SASH = ell((0, -10, 27), (19.7, 15.7, 18))
SASH_Z = 24.5

# ---- props --------------------------------------------------------------------------------------
pipe_stem = [cap((-6, -45.5, MOUTH_Z), (-11, -61, 37.5), 1.5, 1.4)]
pipe_ring = sph((-7.4, -49.6, 41.2), 2.1)
BOWL_C = np.array((-12.5, -63.5, 38.5), np.float32)
bowl_outer = ell(BOWL_C, (3.6, 3.6, 3.9))
bowl_hole = ell(BOWL_C + [0, 0, 2.6], (2.3, 2.3, 2.6))
HANDLE_A, HANDLE_B = np.array((-11, -44.5, 43.5)), np.array((-16.5, -50.5, 29.5))
handle = cap(HANDLE_A, HANDLE_B, 2.0, 2.0)
BLADE_TIP = np.array((-24.5, -68, 0.6))
guard = cap(HANDLE_B, HANDLE_B + (HANDLE_B - HANDLE_A) * 0.06, 3.0, 3.0)
blade = cap(HANDLE_B, BLADE_TIP, 0.85, 0.5, flat=0.42)   # ~1.7 mm thick, ~4 mm wide

# ---- back emblem (raised disc + kanji) ---------------------------------------------------------
EMB_C = np.array((0.0, 0.0, 37.0))   # x,z centre on the back; projected along +Y
EMB_R = 10.5


def make_glyph_sdf():
    """2-D signed distance (mm) of the kanji glyph, on the x/z plane of the back emblem."""
    from matplotlib.textpath import TextPath
    from matplotlib.font_manager import FontProperties
    from matplotlib.path import Path
    font = FontProperties(fname="/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc")
    tp = TextPath((0, 0), "蝦", size=14.0, prop=font)
    ext = tp.get_extents()
    n, span = 400, 16.0
    xs = np.linspace(-span / 2, span / 2, n)
    X, Z = np.meshgrid(xs, xs, indexing="xy")
    pts = np.c_[X.ravel() + ext.x0 + ext.width / 2, Z.ravel() + ext.y0 + ext.height / 2]
    inside = np.zeros(len(pts), bool)
    for poly in tp.to_polygons():
        inside ^= Path(poly).contains_points(pts)  # even-odd
    inside = inside.reshape(n, n)
    px = span / (n - 1)
    sd = (ndimage.distance_transform_edt(~inside) - ndimage.distance_transform_edt(inside)) * px

    def f(x, z):  # x mirrored because we look at the back from behind (+Y)
        ix = np.clip(((-x) + span / 2) / px, 0, n - 1)
        iz = np.clip((z + span / 2) / px, 0, n - 1)
        return ndimage.map_coordinates(sd, [iz, ix], order=1, mode="nearest")
    return f


GLYPH = make_glyph_sdf()
GLYPH_SCALE = 1.05


# ============================================================================ field assembly
def fields(P):
    """Returns dict of group distance fields at points P (N,3)."""
    g = {}
    # skin: head/body (rose) and limbs (crimson) smoothly merged
    head = sunion(P, head_main, 3.0)
    body = sunion(P, [TORSO] + torso_extra, 5.0)
    rose = smin(head, body, 5.0)
    w = sunion(P, warts, 0.6)
    limbs = sunion(P, l_arm + r_arm, 3.0)
    limbs = smin(limbs, sunion(P, l_fingers, 1.2), 1.4)
    limbs = smin(limbs, sunion(P, r_fingers, 0.8), 1.2)
    legs = smin(sunion(P, l_leg, 2.5), sunion(P, r_leg, 2.5), 0.5)
    limbs = np.minimum(limbs, legs)
    # mouth groove carved into the head
    groove_slab = np.abs(P[:, 2] - (MOUTH_Z - 0.06 * np.abs(P[:, 0]))) - 0.55
    groove = np.maximum(groove_slab, P[:, 1] - (-30.0))
    rose = smax(rose, -np.maximum(groove, -(rose + 1.6)), 0.4)
    g["rose"] = smin(rose, w, 0.6)
    g["crimson"] = smin(limbs, w + 0.02, 0.6)
    # eyes (sit in sockets under the brows)
    g["eye_yellow"] = eye_yellow(P)
    g["eye_grey"] = eye_grey(P)

    # vest: body + back skirt, open at the front, plus sleeves
    vest = smin(VEST_BODY(P), VEST_SKIRT(P), 4.0)
    vest = np.minimum(vest, sunion(P, sleeves, 2.0))
    open_front = np.maximum(np.abs(P[:, 0]) - (10.5 + 0.12 * np.maximum(0, OPEN_Z - P[:, 2])), P[:, 1] - 4.0)
    vest = np.maximum(vest, -open_front)
    vest = np.maximum(vest, P[:, 2] - VEST_TOP)               # nothing above the shoulders
    vest = np.maximum(vest, -(P[:, 2] - 3.0))             # hem stops just above the table
    # raised back emblem disc (0.9 mm) and kanji (+0.6 mm)
    rr = np.hypot(P[:, 0] - EMB_C[0], P[:, 2] - EMB_C[2])
    back = P[:, 1] > 10
    disc = np.where(back, np.maximum(VEST_BODY(P) - 0.9, rr - EMB_R), 1e3)
    gl = GLYPH((P[:, 0] - EMB_C[0]) / GLYPH_SCALE, (P[:, 2] - EMB_C[2]) / GLYPH_SCALE) * GLYPH_SCALE
    kanji = np.where(back, np.maximum(VEST_BODY(P) - 1.5, np.maximum(gl, rr - (EMB_R - 1.0))), 1e3)
    g["navy"] = vest
    g["emblem_red"] = disc
    g["kanji"] = kanji
    g["sash"] = np.maximum(SASH(P), np.abs(P[:, 2] - SASH_Z) - 6.0)

    # props
    g["pipe"] = sunion(P, pipe_stem, 0)
    g["pipe_ring"] = pipe_ring(P)
    g["bowl"] = np.maximum(bowl_outer(P), -bowl_hole(P))
    g["handle"] = np.minimum(handle(P), guard(P))
    g["blade"] = blade(P)
    g["_open_front"] = open_front
    g["_groove"] = groove
    return g


SOLID_KEYS = ["rose", "crimson", "eye_yellow", "eye_grey", "navy", "emblem_red", "kanji", "sash",
              "pipe", "pipe_ring", "bowl", "handle", "blade"]


def total(g, P):
    d = smin(g["rose"], g["crimson"], 2.5)
    for k in SOLID_KEYS[2:]:
        d = np.minimum(d, g[k])
    return np.maximum(d, -P[:, 2])  # flat base at z = 0


# ============================================================================ meshing
def build():
    lo = np.array([-42.137, -74.113, -1.371])  # off-grid origin: no grid node lands exactly on a cut plane
    hi = np.array([75, 56, 72])
    xs, ys, zs = [np.arange(lo[i], hi[i] + RES, RES, dtype=np.float32) for i in range(3)]
    vol = np.empty((len(xs), len(ys), len(zs)), np.float32)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    step = 6
    for k0 in range(0, len(zs), step):
        zc = zs[k0:k0 + step]
        P = np.stack([np.repeat(X[..., None], len(zc), 2), np.repeat(Y[..., None], len(zc), 2),
                      np.broadcast_to(zc, X.shape + (len(zc),))], -1).reshape(-1, 3)
        vol[:, :, k0:k0 + len(zc)] = total(fields(P), P).reshape(len(xs), len(ys), len(zc))
    vol[vol == 0] = 1e-6
    v, f, _, _ = measure.marching_cubes(vol, 0.0, spacing=(RES, RES, RES))
    v += lo
    mesh = trimesh.Trimesh(v, f, process=True)
    return largest(mesh)


def largest(mesh):
    """Keep the outer shell only (drops sliver triangles and any sealed internal voids)."""
    parts = mesh.split(only_watertight=False)
    mesh = max(parts, key=lambda p: len(p.faces))
    trimesh.repair.fix_normals(mesh)
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def label_vertices(V):
    g = fields(V.astype(np.float32))
    keys = SOLID_KEYS
    D = np.stack([g[k] for k in keys], 1)
    lab = np.array(keys)[np.argmin(D, 1)]
    col = np.array([COL.get(k, "#ff00ff") for k in lab], dtype=object)
    names = lab.astype(object)
    remap = {"sash": "white", "handle": "white", "pipe_ring": "bowl"}
    names = np.array([remap.get(n, n) for n in names], dtype=object)
    # white trim along the vest opening
    trim = (names == "navy") & (g["_open_front"] > -0.2) & (g["_open_front"] < 2.4)
    names[trim] = "white"
    # dark line in the mouth groove
    names[(names == "rose") & (g["_groove"] < 0.35)] = "mouth"
    # slit pupil on the yellow eye (looks forward/out)
    d = V - EYE_R_C
    look = np.array([-0.55, -0.83, 0.05])
    look /= np.linalg.norm(look)
    up = np.array([0, 0, 1.0])
    side = np.cross(look, up)
    on_eye = names == "eye_yellow"
    pup = on_eye & (d @ look > 0) & (np.abs(d @ up) < 0.75) & (np.abs(d @ side) < 2.2)
    names[pup] = "pupil"
    # crimson tattoo-like swirls on the rose skin (paint guide)
    sw = np.sin(V[:, 0] * 0.35 + np.sin(V[:, 2] * 0.3) * 2.2) * np.sin(V[:, 1] * 0.28 + V[:, 2] * 0.12)
    names[(names == "rose") & (sw > 0.8)] = "crimson"
    return names


def main():
    os.makedirs(os.path.join(OUT, "print"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "parts"), exist_ok=True)
    mesh = build()
    print("raw mesh", len(mesh.faces), "faces, watertight", mesh.is_watertight)
    target = int(os.environ.get("FACES", 350000))
    if len(mesh.faces) > target:
        import fast_simplification
        v, f = fast_simplification.simplify(mesh.vertices, mesh.faces, 1 - target / len(mesh.faces))
        mesh = largest(trimesh.Trimesh(v, f, process=True))
    print(f"print mesh {len(mesh.faces)} faces, watertight={mesh.is_watertight}, "
          f"bodies={len(mesh.split(only_watertight=False))}, volume={mesh.volume / 1000:.1f} cm3")
    ext = mesh.bounds[1] - mesh.bounds[0]
    print(f"size {ext[0]:.1f} x {ext[1]:.1f} x {ext[2]:.1f} mm")
    mesh.export(os.path.join(OUT, "print", "toad.stl"))

    # paint map: split faces by vertex label (majority)
    names = label_vertices(mesh.vertices)
    fl = names[mesh.faces]
    face_lab = np.where(fl[:, 1] == fl[:, 2], fl[:, 1], fl[:, 0])
    manifest = []
    for lab in sorted(set(face_lab)):
        sub = mesh.submesh([np.nonzero(face_lab == lab)[0]], append=True)
        fn = f"parts/toad__{lab}.stl"
        sub.export(os.path.join(OUT, fn))
        hexcol = {"white": COL["white"]}.get(lab, COL.get(lab, "#ff00ff"))
        manifest.append(dict(group="toad", name=lab, file=fn, color=hexcol))
    json.dump(manifest, open(os.path.join(OUT, "parts.json"), "w"), indent=1)

    # overhang check: faces pointing down steeper than 45 deg that are above the bed
    n = mesh.face_normals
    cz = mesh.triangles_center[:, 2]
    over = (n[:, 2] < -0.7071) & (cz > 0.6)
    oman = []
    for name, m, c in [("ok", ~over, "#b9b4ad"), ("needs_support", over, "#e0342c")]:
        sub = mesh.submesh([np.nonzero(m)[0]], append=True)
        fn = f"parts/overhang__{name}.stl"
        sub.export(os.path.join(OUT, fn))
        oman.append(dict(group="toad", name=name, file=fn, color=c))
    json.dump(oman, open(os.path.join(OUT, "overhang.json"), "w"), indent=1)
    print(f"overhang faces: {over.mean() * 100:.1f}% of surface")


if __name__ == "__main__":
    main()
