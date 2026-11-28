"""Chibi seated figure, described as signed distance fields per colour/material.

Coordinates (mm): z up, ground at z = 0, the figure faces +y, x is the figure's left/right.
"""
import numpy as np
from sdf import *  # noqa: F401,F403

# ---------------------------------------------------------------- materials
# (name, display colour, suggested filament)   -- listed from highest to lowest priority:
# where two solids overlap, the one earlier in this list wins.
MATERIALS = [
    ("eye_white", (0.98, 0.98, 0.98), "White (eye highlights)"),
    ("pupil", (0.16, 0.10, 0.08), "Dark brown / black"),
    ("iris", (0.42, 0.33, 0.28), "Brown-taupe"),
    ("dark_trim", (0.10, 0.14, 0.30), "Dark navy"),
    ("teal", (0.10, 0.70, 0.68), "Teal / turquoise"),
    ("frame", (0.86, 0.87, 0.90), "Silver / pearl white"),
    ("lens", (0.70, 0.95, 0.45), "Translucent lime green"),
    ("ball", (0.98, 0.70, 0.80), "Pale bubblegum pink"),
    ("clip", (0.97, 0.97, 0.96), "White"),
    ("shirt", (0.97, 0.97, 0.96), "White"),
    ("hair", (0.93, 0.13, 0.55), "Hot pink / magenta"),
    ("skin", (1.00, 0.86, 0.76), "Pale peach"),
    ("sole", (0.30, 0.42, 0.78), "Lighter blue"),
    ("shoe", (0.10, 0.20, 0.62), "Navy / royal blue"),
    ("uniform", (0.52, 0.85, 0.74), "Mint / teal green"),
]

# Head pose -------------------------------------------------------------------
NECK_PIVOT = np.array([0.0, -2.0, 33.0])
HEAD_TILT = np.radians(14.0)          # tipped back -> looks up and forward
HEAD_OFFSET = np.array([0.0, 2.5, 16.0])  # head centre in the (unrotated) neck frame

# hair volume (head-local frame)
HAIR_C = np.array([0.0, -1.5, 2.5])
HAIR_R = np.array([18.8, 18.6, 18.2])

# head skin ellipsoid (head-local frame)
HEAD_R = (17.0, 15.5, 16.0)


def head_local(P):
    x, y, z = P
    x = x - NECK_PIVOT[0]
    y = y - NECK_PIVOT[1]
    z = z - NECK_PIVOT[2]
    ca, sa = np.cos(HEAD_TILT), np.sin(HEAD_TILT)
    yl = y * ca + z * sa
    zl = -y * sa + z * ca
    return (x, yl - HEAD_OFFSET[1], zl - HEAD_OFFSET[2])


def head_to_world(p):
    p = np.asarray(p, float) + HEAD_OFFSET
    ca, sa = np.cos(HEAD_TILT), np.sin(HEAD_TILT)
    y = p[1] * ca - p[2] * sa
    z = p[1] * sa + p[2] * ca
    return np.array([p[0], y, z]) + NECK_PIVOT


def mirror(fn, P):
    """Evaluate a left-side shape for both sides by folding x."""
    x, y, z = P
    return fn((np.abs(x), y, z))


# ------------------------------------------------------------------ head
def skin_head(H):
    x, y, z = H
    d = ellipsoid(H, (0, 0, 0), HEAD_R)
    ax = np.abs(x)
    Hm = (ax, y, z)
    d = smin(d, ellipsoid(Hm, (7.2, 7.5, -7.0), (8.0, 7.2, 7.2)), 4.0)  # full cheeks
    d = smin(d, ellipsoid(H, (0, 8.5, -11.5), (6.0, 5.5, 5.0)), 4.0)    # small rounded chin
    ear = ellipsoid(Hm, (16.2, -3.0, -4.5), (2.2, 3.0, 3.4))
    d = smin(d, ear, 1.0)
    return d


def surface_y(x, z):
    """Approximate front surface depth of the bare head ellipsoid (for placing locks)."""
    rx, ry, rz = HEAD_R
    t = 1 - (x / rx) ** 2 - (z / rz) ** 2
    return ry * np.sqrt(max(t, 0.0))


# face features: 2D shapes in the head-local (x, z) plane, projected along +y
EYE_C = (6.9, -3.6)
LENS_C = (7.0, -3.2)
LENS_B = (5.0, 4.0)


def face_front(H):
    return 5.0 - H[1]  # <0 only on the front of the head


def eye_shapes(H):
    x, y, z = H
    ax = np.abs(x)
    iris = ellipse2(ax, z, EYE_C, (3.2, 3.9))
    pupil = ellipse2(ax, z, (EYE_C[0], EYE_C[1] - 0.4), (1.5, 2.0))
    hl = np.minimum(circle2(ax, z, (EYE_C[0] - 1.1, EYE_C[1] + 1.8), 0.85),
                    circle2(ax, z, (EYE_C[0] + 1.2, EYE_C[1] - 1.6), 0.45))
    # upper lash line: an arc hugging the top of the eye
    lash = np.maximum(np.abs(ellipse2(ax, z, EYE_C, (3.6, 4.3))) - 0.38,
                      -(z - (EYE_C[1] + 1.2)))
    return iris, pupil, hl, lash


def lens_shape(H):
    x, y, z = H
    return rrect2(np.abs(x), z, LENS_C, LENS_B, 2.0)


def frame_shape(H):
    x, y, z = H
    ax = np.abs(x)
    ring = np.abs(rrect2(ax, z, LENS_C, LENS_B, 2.0)) - 0.55
    # keep the top and the outer edge only
    u = ax - LENS_C[0]
    v = z - LENS_C[1]
    keep = np.minimum(1.2 - v, 2.6 - u)
    rims = np.maximum(ring, keep)
    # "X" bridge between the lenses
    xb = np.minimum(segment2(x, z, (-2.3, -0.4), (2.3, -4.6), 0.45),
                    segment2(x, z, (-2.3, -4.6), (2.3, -0.4), 0.45))
    xb = np.maximum(xb, np.abs(x) - 2.4)
    return np.minimum(rims, xb)


def brow_shape(H):
    x, y, z = H
    return segment2(np.abs(x), z, (3.8, 4.1), (10.2, 4.1), 0.45)


def mouth_shape(H):
    x, y, z = H
    # tiny, slightly downturned line
    return np.minimum(segment2(x, z, (-1.7, -11.7), (0.0, -11.35), 0.32),
                      segment2(x, z, (0.0, -11.35), (1.7, -11.7), 0.32))


def temple_arms(H):
    def side(Hm):
        z0 = 0.4
        p0 = (LENS_C[0] + LENS_B[0] - 0.3, surface_y(LENS_C[0] + LENS_B[0] - 0.3, z0) + 0.2, z0)
        p1 = (16.9, 5.0, z0)
        p2 = (17.5, -3.0, z0 - 0.6)
        p3 = (16.4, -9.0, -3.0)
        return union(capsule(Hm, p0, p1, 0.6), capsule(Hm, p1, p2, 0.6), capsule(Hm, p2, p3, 0.6))
    return mirror(side, H)


# --------------------------------------------------------------- hair
def _dir(az_deg, el_deg):
    az, el = np.radians(az_deg), np.radians(el_deg)
    return np.array([np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)])


def _norm(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def hair_spikes():
    """List of (a, b, r1, r2) round cones in head-local coordinates."""
    s = []

    def radial(az, el, L, r1, down, out=1.0, r2=0.35, sink=0.78, side=(0, 0, 0)):
        d = _dir(az, el)
        a = HAIR_C + sink * HAIR_R * d
        surf = HAIR_C + HAIR_R * d
        tipdir = _norm(out * d + np.array([0, 0, -down]) + np.asarray(side, float))
        b = surf + L * tipdir
        s.append((a, b, r1, r2))

    # crown cowlick: a few short spikes flicking upward
    s.append((HAIR_C + np.array([0, -3, 14]), HAIR_C + np.array([1.0, -6.5, 22.0]), 3.8, 0.4))
    s.append((HAIR_C + np.array([-4, 0, 14.5]), HAIR_C + np.array([-7.0, -0.5, 21.0]), 3.2, 0.4))
    s.append((HAIR_C + np.array([4, 1, 14.5]), HAIR_C + np.array([6.5, 3.0, 20.5]), 3.2, 0.4))
    # (the bangs over the forehead are flat triangular spikes, see bang_shapes())
    # two longer locks framing the face down to cheek level
    for sx in (-1, 1):
        a = np.array([sx * 12.0, 7.5, 8.0])
        b = np.array([sx * 15.6, 6.8, -10.5])
        s.append((a, b, 3.4, 0.45))
        a = np.array([sx * 14.5, 3.0, 6.0])
        b = np.array([sx * 17.4, 2.5, -7.0])
        s.append((a, b, 3.6, 0.45))
    return s


SPIKES = hair_spikes()


# Flat locks lying on the hair volume like overlapping shingles, points facing down.
# (centre azimuth, root elevation, tip elevation, half width at root [mm], tip sideways lean [mm], max height [mm])
# azimuth 0 = face, +-90 = sides, 180 = back of the head.
LOCKS = []
for _az in range(0, 360, 45):                       # row 1: crown, all around
    _front = min(_az, 360 - _az) < 50
    LOCKS.append((_az, 80, 48 if _front else 28, 8.5, 1.0, 2.3))
for _az in range(68, 300, 33):                      # row 2: sides and back
    LOCKS.append((_az + 0.0, 46, 0, 8.0, 1.5 if _az < 180 else -1.5, 2.7))
for _az in (112, 140, 165, 195, 220, 248):          # row 3: lower back, tapering to the nape
    LOCKS.append((_az, 14, -50 if 130 < _az < 230 else -30, 7.2, 0.0, 2.8))
LOCK_R = float(np.mean(HAIR_R))


def hair_locks(H):
    x, y, z = H
    qx, qy, qz = x - HAIR_C[0], y - HAIR_C[1], z - HAIR_C[2]
    r = length(qx, qy, qz)
    az = np.degrees(np.arctan2(qx, qy))
    el = np.degrees(np.arcsin(np.clip(qz / np.maximum(r, 1e-6), -1, 1)))
    base = ellipsoid(H, HAIR_C, HAIR_R)
    ce = np.cos(np.radians(np.clip(el, -80, 80)))
    k = np.radians(LOCK_R)
    out = None
    for az0, el_root, el_tip, hw, lean, hmax in LOCKS:
        daz = (az - az0 + 180.0) % 360.0 - 180.0
        u = daz * k * ce
        v = (el - el_tip) * k
        L = (el_root - el_tip) * k
        tri = _tri2(u, v, (-hw, L), (hw, L), (lean, 0.0))
        bulge = _tri2(u, v, (-hw * 0.95, L), (hw * 0.95, L), (lean * 0.5, 0.45 * L)) - 0.4
        tri = np.minimum(tri, bulge)
        # shingle profile: thin at the root (tucked under the row above), thickest near the
        # lower edge, domed across the width and tapering into the point
        s = np.clip(1.0 - v / L, 0.0, 1.0)
        h = hmax * (0.12 + 0.88 * s ** 0.7) * np.sqrt(np.clip(-tri / 2.0, 0.12, 1.0))
        lock = np.maximum(tri, base - h)
        out = lock if out is None else np.minimum(out, lock)
    return out


def hair(H):
    x, y, z = H
    d = ellipsoid(H, HAIR_C, HAIR_R)
    # carve the face opening (below the hairline, in front)
    face_cut = ellipsoid(H, (0, 19.0, -3.0), (16.5, 14.0, 16.5))
    d = np.maximum(d, -face_cut)
    # hair stops above the jaw at the sides, lower at the back
    lower = (-6.0 + 0.2 * np.minimum(y, 0.0)) - z
    d = np.maximum(d, lower)
    locks = hair_locks(H)
    # keep the locks out of the face opening, and leave room for the antenna clips
    locks = np.maximum(locks, -np.maximum(face_cut, -(y - 3.0)))
    xa = np.abs(x)
    locks = np.maximum(locks, -sphere((xa, y, z), CLIP_C, 4.2))
    d = np.minimum(d, locks)
    for a, b, r1, r2 in SPIKES:
        d = smin(d, round_cone(H, a, b, r1, r2), 0.7)
    return d


# bangs: (root x, half width at the root, tip x, tip z) in the head-local (x, z) plane.
# Roots overlap under the hair so the visible edge is a zigzag of sharp points.
BANGS = [
    (-13.6, 3.9, -14.6, 6.4),
    (-9.2, 3.7, -9.6, 5.0),
    (-4.6, 3.6, -4.6, 5.9),
    (0.0, 3.6, 0.3, 4.7),
    (4.6, 3.6, 5.1, 5.6),
    (9.2, 3.7, 9.8, 5.0),
    (13.6, 3.9, 14.8, 6.6),
]
BANG_ROOT_Z = 17.0


def _tri2(u, v, p0, p1, p2):
    """Signed distance (exact inside, edge distance outside) to a 2D triangle."""
    pts = [np.asarray(p, float) for p in (p0, p1, p2)]
    d = None
    for i in range(3):
        a, b = pts[i], pts[(i + 1) % 3]
        e = b - a
        n = np.array([e[1], -e[0]]) / np.linalg.norm(e)
        c = pts[(i + 2) % 3]
        if (c - a).dot(n) > 0:  # make n point outward
            n = -n
        di = (u - a[0]) * n[0] + (v - a[1]) * n[1]
        d = di if d is None else np.maximum(d, di)
    return d


def bang_shapes(H):
    x, y, z = H
    d = None
    for xr, hw, xt, zt in BANGS:
        # slightly convex sides: union of two triangles with a bent mid-point
        mid_z = 0.5 * (BANG_ROOT_Z + zt)
        mid_x = 0.5 * (xr + xt)
        t = _tri2(x, z, (xr - hw, BANG_ROOT_Z), (xr + hw, BANG_ROOT_Z), (xt, zt))
        t2 = _tri2(x, z, (xr - hw * 0.95, BANG_ROOT_Z), (xr + hw * 0.95, BANG_ROOT_Z),
                   (mid_x, mid_z - 1.0))
        t = np.minimum(t, t2 - 0.25)
        d = t if d is None else np.minimum(d, t)
    return d


def bang_thickness(z):
    """Bangs are thick at the root (merging into the hair volume) and thin at the tips."""
    return np.clip(1.1 + 0.5 * (z - 5.0), 1.1, 6.0)


# ---------------------------------------------------------- antenna clips
CLIP_C = np.array([19.0, 1.0, 7.0])


def clip_parts(H):
    def side(Hm):
        x, y, z = Hm
        # slightly curved clip: a rounded box bent by following a sphere around the hair centre
        rad = length(x - HAIR_C[0], y - HAIR_C[1], z - HAIR_C[2])
        Rc = np.linalg.norm(CLIP_C - HAIR_C)
        sh = np.abs(rad - (Rc + 0.2)) - 0.9
        box = rbox(Hm, CLIP_C, (6.0, 4.4, 2.3), 0.8)
        clip = smax(sh, box, 0.5)
        # teal stepped / circuit marks on the outer face
        outer = shell(rad - (Rc + 0.2), 0.45, 1.3)
        marks = union(
            rbox(Hm, CLIP_C + np.array([0, -2.6, 0.9]), (6, 0.55, 0.45), 0.1),
            rbox(Hm, CLIP_C + np.array([0, -1.7, 0.1]), (6, 0.55, 1.25), 0.1),
            rbox(Hm, CLIP_C + np.array([0, 0.9, -0.7]), (6, 1.4, 0.45), 0.1),
            rbox(Hm, CLIP_C + np.array([0, 2.6, 0.5]), (6, 0.5, 0.85), 0.1),
        )
        teal = np.maximum(np.maximum(marks, outer), box - 0.05)
        stalk_a = CLIP_C + np.array([0.4, 0, 0])
        stalk_b = CLIP_C + np.array([4.6, 0.0, 3.0])
        stalk = round_cone(Hm, stalk_a, stalk_b, 1.35, 1.05)
        ball_c = CLIP_C + np.array([6.4, 0.0, 4.2])
        ball = sphere(Hm, ball_c, 2.6)
        shine = np.maximum(sphere(Hm, ball_c + np.array([0.9, 1.3, 1.6]), 0.9), ball + 0.0)
        shine = np.maximum(shine, -(ball + 0.5))
        return clip, teal, stalk, ball, shine
    x, y, z = H
    return side((np.abs(x), y, z))


# ------------------------------------------------------------------ body
# key joints (world), left side (x > 0); mirrored for the right
HIP = np.array([6.0, -1.5, 7.5])
KNEE = np.array([6.6, 9.0, 21.0])
ANKLE = np.array([6.8, 12.6, 6.0])
SHOULDER = np.array([10.0, -3.5, 25.0])
ELBOW = np.array([13.0, 2.5, 17.5])
WRIST = np.array([8.6, 8.4, 27.2])
HAND = np.array([7.2, 10.0, 28.6])


def body_uniform(P):
    x, y, z = P
    Pm = (np.abs(x), y, z)
    # seat / hips and the jacket skirt that flares on the ground behind
    seat = ellipsoid(P, (0, -3.5, 6.5), (12.5, 11.0, 6.5))
    hem = ellipsoid(P, (0, -6.5, 1.6), (13.6, 11.0, 2.4))
    # boxy, slightly hunched torso
    Pt = (x / 1.12, y, z)
    torso = round_cone(Pt, (0, -5.0, 9.0), (0, -3.0, 24.0), 10.0, 8.0)
    shoulders = ellipsoid(P, (0, -3.2, 24.5), (11.5, 7.6, 5.0))
    upper = sunion(3.0, seat, hem, torso, shoulders)
    # legs: thigh -> knee hump -> nearly vertical shin
    thigh = round_cone(Pm, HIP, KNEE, 5.6, 5.3)
    knee = sphere(Pm, KNEE, 5.5)
    shin = round_cone(Pm, KNEE, ANKLE, 5.0, 4.9)
    legs = sunion(1.5, thigh, knee, shin)
    # arms with loose sleeves and slightly wide cuffs
    uarm = round_cone(Pm, SHOULDER, ELBOW, 3.9, 3.5)
    farm = round_cone(Pm, ELBOW, WRIST, 3.5, 3.9)
    elbow_bunch = ellipsoid(Pm, ELBOW + np.array([-1.2, 1.0, 0.8]), (2.4, 2.4, 2.4))
    arms = sunion(1.2, uarm, farm, elbow_bunch)
    d = smin(upper, legs, 2.0)
    d = smin(d, arms, 1.5)
    # stand-up collar
    collar = collar_sdf(P)
    d = smin(d, collar, 0.8)
    # gentle creases across the back (shallow grooves)
    for zc, depth in ((13.0, 0.35), (17.5, 0.4), (21.5, 0.3)):
        crease = np.maximum(np.abs(z - zc) - 0.55, y + 8.0)
        d = np.maximum(d, -(np.maximum(crease, -(d + depth))))
    # soft creases at the hips / behind the knees
    for sx in (-1, 1):
        g = capsule(P, (sx * 2.5, 2.5, 12.0), (sx * 10.5, 2.5, 12.5), 0.5)
        d = np.maximum(d, -np.maximum(g, -(d + 0.4)))
    return d, (legs, farm)


COLLAR_TOP = 31.2


def collar_sdf(P):
    """Solid stand-up collar with a flat, level top (no ring gap around the neck)."""
    x, y, z = P
    rho = length(x / 1.05, y + 3.0)
    return np.maximum(rho - 6.6, np.maximum(z - COLLAR_TOP, 27.2 - z))


def neck(P):
    return capsule(P, (0, -3.0, 26.0), NECK_PIVOT + np.array([0, 0.5, 3.0]), 4.3)


def shirt(P):
    """White shirt strip: a flush ring set into the flat collar top, around the neck."""
    x, y, z = P
    rho = length(x / 1.05, y + 3.0)
    return np.maximum(np.maximum(rho - 5.2, z - COLLAR_TOP), COLLAR_TOP - 0.6 - z)


def hands(P):
    x, y, z = P
    Pm = (np.abs(x), y, z)
    fist = ellipsoid(Pm, HAND, (3.1, 3.4, 2.9))
    fist = smin(fist, capsule(Pm, WRIST, HAND, 2.3), 1.0)
    # faint finger lines on the front of the fists
    for dz in (-0.9, 0.5):
        g = capsule(Pm, HAND + np.array([-2.2, 2.6, dz]), HAND + np.array([2.2, 2.6, dz]), 0.22)
        fist = np.maximum(fist, -np.maximum(g, -(fist + 0.3)))
    return fist


def shoes(P):
    x, y, z = P
    Pm = (np.abs(x), y, z)
    body = ellipsoid(Pm, (7.0, 14.8, 4.0), (5.0, 7.2, 3.8))
    toe = sphere(Pm, (7.3, 19.2, 4.6), 4.5)
    heel = ellipsoid(Pm, (6.9, 11.2, 4.2), (4.6, 4.0, 3.9))
    upper = sunion(2.0, body, toe, heel)
    sole = np.maximum(sunion(2.0, body, toe, heel) - 0.55, z - 1.9)
    sole = np.maximum(sole, -(z - 0.0))
    return upper, sole


# ------------------------------------------------------------- assemble
def fields(P):
    x, y, z = P
    H = head_local(P)
    F = {}

    d_skin_head = skin_head(H)
    front = face_front(H)
    iris, pupil, hl, lash = eye_shapes(H)
    mouth = mouth_shape(H)

    # carve the mouth groove into the face
    groove = np.maximum(np.maximum(mouth, front), -(d_skin_head + 0.45))
    skin_head_carved = np.maximum(d_skin_head, -groove)

    inlay = lambda shape, depth: np.maximum(np.maximum(shape, front), shell(d_skin_head, -depth, 0.0))
    relief = lambda shape, h: np.maximum(np.maximum(shape, front), shell(d_skin_head, -0.8, h))

    F["eye_white"] = inlay(hl, 0.7)
    F["pupil"] = inlay(pupil, 0.7)
    F["iris"] = inlay(iris, 0.7)
    F["dark_trim"] = union(
        inlay(lash, 0.7),
        np.maximum(np.maximum(mouth, front), shell(d_skin_head, -1.1, -0.45)),
    )
    F["lens"] = relief(lens_shape(H), 0.7)
    F["frame"] = union(relief(frame_shape(H), 1.25), temple_arms(H))
    bsd = bang_shapes(H)
    # domed cross-section: full thickness along each spike's centre, thinning at its edges
    dome = np.sqrt(np.clip(-bsd / 1.8, 0.2, 1.0))
    bangs = np.maximum(np.maximum(bsd, front),
                       np.maximum(d_skin_head - bang_thickness(H[2]) * dome, -0.8 - d_skin_head))
    F["hair"] = union(hair(H), bangs, relief(brow_shape(H), 0.55))

    clip, teal, stalk, ball, shine = clip_parts(H)
    F["teal"] = teal
    F["frame"] = union(F["frame"], stalk)
    F["ball"] = ball
    F["eye_white"] = union(F["eye_white"], shine)
    F["clip"] = clip

    uni, (legs, farm) = body_uniform(P)
    # trim stripes: two rings near each cuff, two near each pant hem, collar edge, placket
    Pm = (np.abs(x), y, z)
    fdir = (WRIST - ELBOW) / np.linalg.norm(WRIST - ELBOW)
    s_along = (Pm[0] - WRIST[0]) * fdir[0] + (Pm[1] - WRIST[1]) * fdir[1] + (Pm[2] - WRIST[2]) * fdir[2]
    sleeve_bands = np.minimum(np.abs(s_along + 1.6) - 0.35, np.abs(s_along + 2.9) - 0.35)
    sleeve_trim = np.maximum(sleeve_bands, shell(farm, -0.8, 0.3))
    hem_bands = np.minimum(np.abs(z - 8.2) - 0.35, np.abs(z - 9.6) - 0.35)
    pant_trim = np.maximum(np.maximum(hem_bands, shell(legs, -0.8, 0.3)), z - 11.0)
    collar_trim = np.maximum(collar_sdf(P), np.maximum(COLLAR_TOP - 0.5 - z,
                             6.0 - length(x / 1.05, y + 3.0)))  # flush dark edge
    placket = np.maximum(np.maximum(np.abs(x) - 0.55, shell(uni, -0.8, 0.35)), np.maximum(z - 27.5, 6.0 - z))
    placket = np.maximum(placket, -(y + 0.5))
    F["dark_trim"] = union(F["dark_trim"], sleeve_trim, pant_trim, collar_trim, placket)

    F["shirt"] = shirt(P)
    F["skin"] = union(skin_head_carved, neck(P), hands(P))
    upper, sole = shoes(P)
    F["shoe"] = upper
    F["sole"] = sole
    F["uniform"] = uni

    # everything sits on a flat base at z = 0
    for k in F:
        F[k] = np.maximum(F[k], -z)
    return F
