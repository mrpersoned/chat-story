"""
Parametric generator for a chibi "friends on the orange couch" desk display.

Units: millimetres. Z is up, the couch faces -Y (the front).

Outputs (in ./out):
  print/        printable STLs (couch with nameplate, and 6 figures, each lying on its print bed)
  parts/        one STL per colour region, positioned in the assembled scene (for multi-colour / renders)
  parts.json    manifest of the colour parts (name, file, colour, group)
  scene.3mf     assembled scene with one object per colour part (open in Bambu Studio / PrusaSlicer / Orca)
"""
import json
import os
import numpy as np
import trimesh
import manifold3d as mf
from manifold3d import Manifold as M, CrossSection, FillRule
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
mf.set_circular_segments(64)

# ----------------------------------------------------------------------------- colours
C = dict(
    orange="#e8772e", brown="#7a4526", white="#f4f1ea", black="#151515",
    skin="#f0c4a0", dark_hair="#1d1a18", brown_hair="#5a3420", blonde="#f2cf3a",
    navy="#1f3350", blue="#3d6fb6", red="#b8322c", tan="#c99a64", sand="#e5c98d",
    purple="#5b3b8a", yellow="#f3c623", green="#4e8a4a", teal="#2f8f8a",
    wood="#8a5a33", pale_yellow="#f3e2a0", dot_red="#d8352a", dot_blue="#2f6fd0", dot_yellow="#f2c21a",
)


# ----------------------------------------------------------------------------- helpers
def sphere(r, c=(0, 0, 0), s=(1, 1, 1), seg=48):
    return M.sphere(r, seg).scale(s).translate(c)


def cyl(h, r, c=(0, 0, 0), r2=None, seg=64):
    return M.cylinder(h, r, r if r2 is None else r2, seg).translate(c)


def box(x0, x1, y0, y1, z0, z1):
    return M.cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])


def rbox(x0, x1, y0, y1, z0, z1, r, flat_bottom=True, seg=32):
    """Box with rounded vertical + top edges (bottom kept flat so it sits on the bed)."""
    parts = []
    for x in (x0 + r, x1 - r):
        for y in (y0 + r, y1 - r):
            parts.append(sphere(r, (x, y, z1 - r), seg=seg))
            if flat_bottom:
                parts.append(cyl(0.01, r, (x, y, z0), seg=seg))
            else:
                parts.append(sphere(r, (x, y, z0 + r), seg=seg))
    return M.batch_hull(parts)


def capsule(p0, p1, r, seg=24):
    return M.batch_hull([sphere(r, p0, seg=seg), sphere(r, p1, seg=seg)])


def union(ms):
    ms = [m for m in ms if m is not None and not m.is_empty()]
    return M.batch_boolean(ms, mf.OpType.Add) if len(ms) > 1 else ms[0]


def text_solid(s, size, depth, font):
    """Extruded text in XY plane, baseline at y=0, starting at x=0."""
    tp = TextPath((0, 0), s, size=size, prop=font)
    polys = [np.asarray(p, dtype=float) for p in tp.to_polygons(closed_only=True) if len(p) >= 3]
    cs = CrossSection(polys, FillRule.EvenOdd)
    return cs.extrude(depth), tp.get_extents()


# ----------------------------------------------------------------------------- couch
SEAT_TOP = 20.0
RISER_TOP = 32.0
SOCKET_R = 7.45          # figure disc radius 7.0 -> 0.45 mm radial clearance
SOCKET_DEPTH = 2.0
FRONT_X = (-32.0, 0.0, 32.0)
FRONT_Y = -6.0
BACK_Y = 35.0


def build_couch():
    parts = {}

    # brown plinth / skirt that runs around the bottom
    plinth = union([rbox(-66, 66, -25.5, 25.5, 0, 6.5, 3), rbox(-52.5, 52.5, -10, 49, 0, 6.5, 3)])

    # seat block
    seat = rbox(-50.5, 50.5, -24, 16, 3, SEAT_TOP, 3.5)
    # front cushion lip: slight roll on the front edge of the seat
    lip = M.batch_hull([cyl(101, 3.2, seg=40).rotate([0, 90, 0]).translate([-50.5, -21, SEAT_TOP - 3.2]),
                        cyl(101, 3.2, seg=40).rotate([0, 90, 0]).translate([-50.5, -21, 8])])

    # backrest with a rolled top
    back = union([
        rbox(-50.5, 50.5, 12, 24, 3, 40, 2.5),
        cyl(101, 6, seg=48).rotate([0, 90, 0]).translate([-50.5, 18, 40]),
    ])

    # rolled arms (slightly wider at the top roll, like the real thing)
    arms = []
    for sx in (-1, 1):
        xc = sx * 57.5
        arm_block = rbox(xc - 7.5, xc + 7.5, -24, 24, 3, 28, 2.5)
        roll = cyl(48, 8.6, seg=48).rotate([-90, 0, 0]).translate([xc + sx * 0.8, -24, 28])
        roll = roll ^ box(xc - 10, xc + 10, -24, 24, 0, 60)
        arms.append(arm_block + roll)
    arms = union(arms)

    # rear riser that lifts the back row so their heads clear the backrest
    riser = union([rbox(-49.5, 49.5, 22, 47, 3, RISER_TOP, 5),
                   cyl(99, 4.5, seg=40).rotate([0, 90, 0]).translate([-49.5, 43.5, RISER_TOP - 4.5])])

    body = union([seat, lip, back, arms, riser])

    # sockets for the 6 figures
    sockets = []
    for x in FRONT_X:
        sockets.append(cyl(SOCKET_DEPTH + 5, SOCKET_R, (x, FRONT_Y, SEAT_TOP - SOCKET_DEPTH)))
        sockets.append(cyl(SOCKET_DEPTH + 5, SOCKET_R, (x, BACK_Y, RISER_TOP - SOCKET_DEPTH)))
    sockets = union(sockets)
    body = body - sockets

    # brown scroll plates on the front of each arm (as in the reference photo)
    arm_plates = []
    for sx in (-1, 1):
        xc = sx * 57.5
        prof = union([
            box(xc - 6.0, xc + 6.0, -24.8, -23.5, 6, 27),
            cyl(1.3, 7.2, seg=48).rotate([90, 0, 0]).translate([xc + sx * 0.8, -23.5, 28]),
        ])
        inner = union([
            box(xc - 3.6, xc + 3.6, -26, -23, 6, 26),
            cyl(4, 4.8, seg=48).rotate([90, 0, 0]).translate([xc + sx * 0.8, -23, 28]),
        ])
        arm_plates.append(prof - inner)
    arm_plates = union(arm_plates)

    parts["couch_orange"] = (body, C["orange"])
    parts["couch_brown"] = (union([plinth, arm_plates]), C["brown"])
    return parts


def build_nameplate():
    """White plaque with 'F.R.I.E.N.D.S' (letters black, dots coloured), attached to the plinth front."""
    font = FontProperties(fname="/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf")
    W, H, T = 74.0, 13.0, 3.0
    y_front = -25.5 - T
    plate = rbox(-W / 2, W / 2, y_front, -25.0, 0, H, 1.2)

    letters = "FRIENDS"
    size, emb = 8.0, 1.1
    pitch = 9.6
    x_start = -pitch * (len(letters) - 1) / 2
    glyphs, dots = [], []
    dot_cols = [C["dot_red"], C["dot_blue"], C["dot_yellow"], C["dot_red"], C["dot_blue"], C["dot_yellow"]]
    for i, ch in enumerate(letters):
        g, ext = text_solid(ch, size, emb, font)
        cx = ext.x0 + ext.width / 2
        cy = ext.y0 + ext.height / 2
        # baseline wobble like the hand-lettered sign
        wob = [0.0, 0.5, -0.3, 0.4, -0.4, 0.3, 0.0][i]
        g = g.translate([-cx, -cy, 0]).translate([x_start + i * pitch, H / 2 + wob, 0])
        glyphs.append(g)
        if i < len(letters) - 1:
            d = cyl(emb, 0.85, (x_start + (i + 0.5) * pitch, H / 2 - 1.2, 0), seg=20)
            dots.append((d, dot_cols[i]))

    def to_front(m):  # XY plane extrude(+Z) -> on plate front face, embossed toward -Y
        return m.rotate([90, 0, 0]).translate([0, y_front + 0.3, 0])

    parts = {"plate_white": (plate, C["white"]),
             "plate_letters": (to_front(union(glyphs)), C["black"])}
    for i, (d, col) in enumerate(dots):
        parts[f"plate_dot{i}"] = (to_front(d), col)
    return parts


# ----------------------------------------------------------------------------- figures
HEAD_C = np.array([0.0, 0.0, 24.0])
HEAD_R = np.array([10.8, 10.0, 9.6])
DISC_R, DISC_H = 7.0, 3.0


def head():
    return sphere(1.0, HEAD_C, HEAD_R, seg=64)


def eyes():
    out = []
    for sx in (-1, 1):
        x, z = sx * 3.7, 23.2
        dz = z - HEAD_C[2]
        y = -HEAD_R[1] * np.sqrt(max(0.0, 1 - (x / HEAD_R[0]) ** 2 - (dz / HEAD_R[2]) ** 2))
        out.append(sphere(1.0, (x, y + 0.55, z), (1.05, 0.8, 1.3), seg=24))
    return union(out)


def body_parts(shirt, disc, arms_pose="mug", pants=None):
    disc_m = cyl(DISC_H, DISC_R, (0, 0, 0))
    legs = M.batch_hull([cyl(0.5, 5.0, (0, -0.3, DISC_H - 0.2)), sphere(1, (0, -0.2, 8.5), (5.0, 4.2, 1.0))])
    torso = M.batch_hull([cyl(0.5, 5.2, (0, -0.2, 7.5)), sphere(1, (0, 0, 13.5), (5.6, 4.6, 3.6))])
    feet = union([sphere(1, (sx * 2.2, -3.6, DISC_H + 0.9), (1.7, 2.2, 1.2), seg=20) for sx in (-1, 1)])
    out = {
        "disc": (disc_m, disc),
        "legs": (union([legs, feet]), pants or C["navy"]),
        "torso": (torso, shirt),
    }
    if arms_pose == "mug":
        arms_m = union([capsule((sx * 5.2, 0, 13.6), (sx * 1.8, -5.0, 10.0), 1.55) for sx in (-1, 1)])
        mug = cyl(3.2, 1.9, (0, -6.0, 8.6), seg=24)
        out["arms"] = (arms_m, shirt)
        out["hands"] = (union([sphere(1.45, (sx * 1.6, -5.4, 10.0), seg=20) for sx in (-1, 1)]), C["skin"])
        out["mug"] = (mug, C["white"])
    elif arms_pose == "guitar":
        arms_m = union([capsule((-5.2, 0, 13.6), (-3.8, -6.6, 11.6), 1.5),
                        capsule((5.2, 0, 13.6), (2.6, -6.6, 8.2), 1.5)])
        out["arms"] = (arms_m, shirt)
        out["hands"] = (union([sphere(1.4, (-3.8, -7.0, 11.6), seg=20), sphere(1.4, (2.6, -7.0, 8.2), seg=20)]), C["skin"])
        gbody = union([sphere(1, (1.6, -6.4, 7.6), (3.5, 0.9, 3.5), seg=36),
                       sphere(1, (-0.6, -6.4, 10.0), (2.8, 0.9, 2.8), seg=36)])
        neck = capsule((-1.5, -6.6, 10.8), (-6.8, -6.6, 15.4), 0.95, seg=16)
        hole = sphere(1, (0.3, -7.4, 9.0), (1.0, 0.5, 1.0), seg=20)
        out["guitar"] = (union([gbody, neck]) - hole, C["tan"])
    return out


def hair_cap(col, hairline=27.0, back_bottom=17.5, part="center", volume=1.0, long_to=None, top_extra=0.0):
    """Hair as a shell around the head with a face window cut out.

    part: 'center' (inverted-V centre part), 'side' (side-swept fringe), 'flat' (straight fringe)
    long_to: if set, hair falls down the back/sides to this Z.
    """
    cap = sphere(1.0, HEAD_C + [0, 0.5, 0.6 + top_extra * 0.5],
                 HEAD_R * [1.07, 1.09, 1.07] * [volume, volume, 1.0] + [0, 0, top_extra], seg=64)
    if long_to is not None:
        cap = M.batch_hull([cap, sphere(1, (0, 2.6, long_to + 1.0), (11.6 * volume, 8.6, 1.0), seg=48)])

    # face window
    if part == "center":
        window = M.batch_hull([box(-9.0, 9.0, -30, -2.0, 0, hairline - 2.5),
                               box(-0.5, 0.5, -30, -2.0, 0, hairline + 3.0)])
        window = window + M.batch_hull([box(-9.0, 9.0, -30, -2.0, 0, hairline - 3.5),
                                         box(-11.5, 11.5, -30, -2.0, 0, hairline - 7.5)])
    elif part == "side":
        window = M.batch_hull([box(-9.5, 9.5, -30, -2.0, 0, hairline - 3.0),
                               box(-9.5, -6.0, -30, -2.0, 0, hairline + 1.0)])
        window = window + M.batch_hull([box(-9.5, 9.5, -30, -2.0, 0, hairline - 4.0),
                                         box(-11.5, 11.5, -30, -2.0, 0, hairline - 8.0)])
    else:
        window = M.batch_hull([box(-9.0, 9.0, -30, -2.0, 0, hairline - 1.0),
                               box(-11.5, 11.5, -30, -2.0, 0, hairline - 6.5)])
    hair = cap - window
    if long_to is None:
        hair = hair - box(-30, 30, -30, 30, -10, back_bottom)
        hair = hair - box(-30, 30, -30, 1.5, -10, 20.5)  # no hair hanging around the jaw
    else:
        hair = hair - box(-30, 30, -30, 30, -10, long_to)
    return hair


def chef_hat():
    band = cyl(4.0, 8.2, (0, 0.6, 30.2), r2=8.6, seg=64)
    puffs = [sphere(5.2, (np.cos(a) * 4.2, 0.6 + np.sin(a) * 4.2, 37.0), seg=40) for a in np.linspace(0, 2 * np.pi, 7)[:-1]]
    puffs.append(sphere(6.0, (0, 0.6, 38.5), seg=40))
    hat = union([band] + puffs)
    return hat


def chick():
    bodyc = sphere(1, (0, 1.2, 35.8), (2.8, 3.2, 2.4), seg=32)
    headc = sphere(2.0, (0, -1.2, 38.2), seg=32)
    beak = M.cylinder(1.6, 0.7, 0.0, 16).rotate([90, 0, 0]).translate([0, -3.0, 38.0])
    return union([bodyc, headc]), beak, union([sphere(0.35, (sx * 0.9, -2.95, 38.7), seg=12) for sx in (-1, 1)])


def figure(kind):
    """Returns {part: (manifold, colour)} for a figure standing at the origin, facing -Y."""
    p = {}
    if kind == "chef":
        p.update(body_parts(C["white"], C["green"], "mug", pants=C["navy"]))
        p["hair"] = (hair_cap(C["dark_hair"], hairline=27.5, back_bottom=17.5, part="side") - box(-30, 30, -30, 30, 30.4, 60),
                     C["dark_hair"])
        p["hat"] = (chef_hat(), C["white"])
    elif kind == "wavy":
        p.update(body_parts(C["sand"], C["orange"], "mug", pants=C["brown"]))
        p["hair"] = (hair_cap(C["dark_hair"], hairline=28.0, part="center", volume=1.04, top_extra=1.4), C["dark_hair"])
    elif kind == "chick":
        p.update(body_parts(C["red"], C["teal"], "mug", pants=C["navy"]))
        p["hair"] = (hair_cap(C["dark_hair"], hairline=28.5, part="flat", volume=1.03, top_extra=1.0), C["dark_hair"])
        cb, beak, ce = chick()
        p["chick"] = (cb, C["pale_yellow"])
        p["beak"] = (beak, C["orange"])
        p["chick_eyes"] = (ce, C["black"])
    elif kind == "long_brown":
        p.update(body_parts(C["navy"], C["blue"], "mug", pants=C["navy"]))
        p["hair"] = (hair_cap(C["brown_hair"], hairline=27.5, part="center", volume=1.06, long_to=11.0), C["brown_hair"])
    elif kind == "long_blonde":
        p.update(body_parts(C["blue"], C["purple"], "guitar", pants=C["blue"]))
        p["hair"] = (hair_cap(C["blonde"], hairline=28.0, part="center", volume=1.05, long_to=10.0), C["blonde"])
    elif kind == "short_brown":
        p.update(body_parts(C["blue"], C["yellow"], "mug", pants=C["navy"]))
        p["hair"] = (hair_cap(C["brown_hair"], hairline=28.0, part="side", volume=1.05, top_extra=1.6), C["brown_hair"])
    else:
        raise ValueError(kind)

    p["head"] = (head(), C["skin"])
    p["eyes"] = (eyes(), C["black"])

    return p


FIG_ORDER = ["hat", "beak", "chick_eyes", "chick", "guitar", "mug", "hands", "eyes", "hair", "head", "arms", "torso", "legs", "disc"]
COUCH_ORDER = ["plate_letters"] + [f"plate_dot{i}" for i in range(6)] + ["plate_white", "couch_brown", "couch_orange"]


def disjoint(parts, order):
    """Colour bodies that don't overlap (earlier in `order` wins). Used for multi-colour printing/renders."""
    taken, out = None, {}
    for k in order:
        if k not in parts:
            continue
        m, col = parts[k]
        if taken is not None:
            m = m - taken
        out[k] = (m, col)
        taken = parts[k][0] if taken is None else union([taken, parts[k][0]])
    return out


# back row (left->right as seen from the front): chef, wavy, chick
# front row: long_brown, long_blonde, short_brown
LAYOUT = [
    ("chef", (FRONT_X[0], BACK_Y, RISER_TOP - SOCKET_DEPTH)),
    ("wavy", (FRONT_X[1], BACK_Y, RISER_TOP - SOCKET_DEPTH)),
    ("chick", (FRONT_X[2], BACK_Y, RISER_TOP - SOCKET_DEPTH)),
    ("long_brown", (FRONT_X[0], FRONT_Y, SEAT_TOP - SOCKET_DEPTH)),
    ("long_blonde", (FRONT_X[1], FRONT_Y, SEAT_TOP - SOCKET_DEPTH)),
    ("short_brown", (FRONT_X[2], FRONT_Y, SEAT_TOP - SOCKET_DEPTH)),
]


# ----------------------------------------------------------------------------- export
def to_trimesh(m):
    mesh = m.to_mesh()
    v = np.asarray(mesh.vert_properties)[:, :3]
    f = np.asarray(mesh.tri_verts)
    return trimesh.Trimesh(vertices=v, faces=f, process=False)


def hex_rgba(h):
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)] + [255]


def main():
    os.makedirs(os.path.join(OUT, "print"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "parts"), exist_ok=True)

    manifest = []
    scene = trimesh.Scene()

    def add_part(group, name, m, col):
        if m.is_empty():
            return
        tm = to_trimesh(m)
        fn = f"parts/{group}__{name}.stl"
        tm.export(os.path.join(OUT, fn))
        manifest.append(dict(group=group, name=name, file=fn, color=col))
        tm.visual.face_colors = hex_rgba(col)
        scene.add_geometry(tm, node_name=f"{group}__{name}", geom_name=f"{group}__{name}")

    couch = build_couch()
    plate = build_nameplate()
    # carve the plaque out of the plinth so bodies don't overlap
    couch_raw = {**couch, **plate}
    for k, (m, col) in disjoint(couch_raw, COUCH_ORDER).items():
        add_part("couch", k, m, col)

    # printable couch: single body
    couch_print = union([m for m, _ in couch_raw.values()])
    to_trimesh(couch_print).export(os.path.join(OUT, "print", "couch_with_nameplate.stl"))

    stats = {"couch_with_nameplate": couch_print.bounding_box()}
    for kind, pos in LAYOUT:
        fig = figure(kind)
        for k, (m, col) in disjoint(fig, FIG_ORDER).items():
            add_part(kind, k, m.translate(pos), col)
        fp = union([m for m, _ in fig.values()])
        to_trimesh(fp).export(os.path.join(OUT, "print", f"figure_{kind}.stl"))
        stats[f"figure_{kind}"] = fp.bounding_box()

    with open(os.path.join(OUT, "parts.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    scene.export(os.path.join(OUT, "scene.3mf"))

    for k, bb in stats.items():
        bb = np.array(bb)
        print(f"{k:28s} size {bb[3]-bb[0]:6.1f} x {bb[4]-bb[1]:6.1f} x {bb[5]-bb[2]:6.1f} mm")
    print(f"{len(manifest)} colour parts written")


if __name__ == "__main__":
    main()
