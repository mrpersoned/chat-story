"""
Crouching orange toad (purple markings, open navy vest, gold bell on a neck cord, cigarette, leaning on a tall pole)
as a 3D-printable figure.

Modelled as a signed-distance field (smoothly blended primitives), meshed with marching cubes.
Units: mm. Z up. The toad faces -Y; its own left side is +X.

Outputs (./out):
  print/gamakichi.stl        single watertight solid, flat base at z=0 (print as-is; the pole hand grips the pole with no overhangs)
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

COL = {}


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
COL = dict(
    orange="#ea7426", purple="#4a2a6e", navy="#22314a", white="#ece6d8", eye_yellow="#efd45c",
    pupil="#1a1410", emblem="#df7d6b", kanji="#1a1a1a", tympanum="#8b5546", gold="#d6a92e", pole="#ecd2cf", cord="#3a2216", cig="#f4f2ee", cig_tip="#c98a4a", mouth="#3a1f55",
)
BOUNDS = (np.array([-85.137, -68.113, -1.371]), np.array([62, 46, 86]))

# ---- head ---------------------------------------------------------------------------------------
HEAD_C = np.array([0.0, -24.0, 46.0], np.float32)
HEAD_R = np.array([19.0, 16.0, 13.5], np.float32)
HEAD_ROT = rot(-10, 0, 0)
head_main = [
    ell(HEAD_C, HEAD_R, HEAD_ROT),
    ell((0, -14, 49), (15, 11, 11), rot(-15, 0, 0)),               # back of skull
    ell((14, -28, 40), (7.5, 9, 7)),                               # cheeks
    ell((-14, -28, 40), (7.5, 9, 7)),
    ell((0, -36, 43.5), (13, 6.5, 6.5)),                           # snout / upper lip
    ell((0, -34, 37.5), (12, 7.5, 5)),                             # chin
]
# angry V-shaped brow ridges: low at the centre, high at the outer ends
BROWS = []
for sx in (1, -1):
    BROWS += [cap((sx * 3.5, -38.0, 52.2), (sx * 10.5, -35.5, 55.8), 3.6, 4.4),
              cap((sx * 10.5, -35.5, 55.8), (sx * 17.0, -30.5, 57.0), 4.4, 3.8)]
EYE_CS = [np.array([9.6, -35.8, 50.0], np.float32), np.array([-9.6, -35.8, 50.0], np.float32)]
EYE_R = 3.6
eyes = [sph(c, EYE_R) for c in EYE_CS]
lids = [ell(c + [0, 0.8, 2.6], (4.6, 4.0, 2.8), rot(-25, 0, 0)) for c in EYE_CS]   # heavy upper lids
MOUTH_Z = 40.6


def mouth_z(x):
    return MOUTH_Z - 0.018 * x * x          # down-turned grumpy mouth


# ---- torso ----------------------------------------------------------------------------------------
TORSO = ell((0, -2, 29), (20, 21, 18), rot(-20, 0, 0))
torso_extra = [ell((0, -16, 27), (15.5, 10.5, 14)),               # chest/belly
               ell((0, -14, 39), (14, 10, 9))]                     # neck

# ---- arms -----------------------------------------------------------------------------------------
POLE_X, POLE_Y, POLE_TOP, POLE_R = 47.0, -17.0, 78.0, 4.4   # thick enough to survive a 50% print
# left arm (+X) raised, hand gripping the side of the pole near the top, fingers wrapped around it.
# Both arm segments rise at ~45 deg and the grip is filleted into the pole underneath, so nothing
# hangs in the air around the pole (no supports needed there).
GRIP_Z = 69.0
GRIP_ANG = np.radians(160.0)                      # side of the pole that faces the toad
_gdir = np.array([np.cos(GRIP_ANG), np.sin(GRIP_ANG), 0.0])
_pc = np.array([POLE_X, POLE_Y, 0.0])
L_SH, L_EL = (16, -6, 40), (30, -6, 55)
L_WR = tuple(_pc + _gdir * (POLE_R + 4.6) + [0, 0, GRIP_Z - 1.0])
l_arm = [cap(L_SH, L_EL, 6.6, 5.4), cap(L_EL, L_WR, 5.4, 4.4),
         ell(_pc + _gdir * (POLE_R + 1.6) + [0, 0, GRIP_Z], (2.8, 6.0, 6.4), rot(0, 0, 160.0))]   # palm
FINGER_R = 2.2


def wrap_finger(z, a0, a1, r0, r1, n=10, dz=-0.8):
    """A finger curled around the pole: an arc of capsules hugging the pole surface."""
    angs = np.radians(np.linspace(a0, a1, n + 1))
    rr = np.linspace(r0, r1, n + 1)
    R = POLE_R + 0.55 * rr                        # half sunk into the pole: firmly attached
    pts = [(_pc + [np.cos(a) * Ri, np.sin(a) * Ri, 0]) + [0, 0, z + dz * i / n]
           for i, (a, Ri) in enumerate(zip(angs, R))]
    segs = [cap(pts[i], pts[i + 1], rr[i], rr[i + 1]) for i in range(n)]
    return segs, sph(pts[-1], r1 * 1.15)


l_fingers, L_TIPS = [], []
for z in (GRIP_Z + 3.6, GRIP_Z, GRIP_Z - 3.6):     # three fingers round the front of the pole
    segs, tip = wrap_finger(z, 165, 315, FINGER_R, 1.8)
    l_fingers += segs + [tip]
    L_TIPS.append(tip)
segs, tip = wrap_finger(GRIP_Z + 5.4, 150, 55, FINGER_R, 1.8, n=7, dz=0.3)   # thumb round the back
l_fingers += segs + [tip]
L_TIPS.append(tip)


def grip_fillet(P):
    """~60-degree 'shadow' under the hand, kept within a few mm of the pole: fills the gap under
    the curled fingers/palm so their undersides don't overhang."""
    hand = lambda Q: smin(sunion(Q, l_arm[2:], 1.0), sunion(Q, l_fingers, 1.0), 1.4)
    d = np.full(len(P), 1e3, np.float32)
    near = np.hypot(P[:, 0] - POLE_X, P[:, 1] - POLE_Y) < POLE_R + 9
    near &= (P[:, 2] > GRIP_Z - 16) & (P[:, 2] < GRIP_Z + 8)
    if near.any():
        Q = P[near]
        best = np.full(len(Q), 1e3, np.float32)
        for s in np.arange(0, 7.01, 0.35):
            best = np.minimum(best, hand(Q + np.array([0, 0, s], np.float32)) + 0.6 * s)
        rxy = np.hypot(Q[:, 0] - POLE_X, Q[:, 1] - POLE_Y)
        d[near] = np.maximum(best, rxy - (POLE_R + 2 * FINGER_R + 0.5))
    return d


# right arm (-X) planted on the ground in front
R_SH, R_EL, R_WR = (-16, -10, 37), (-27, -22, 22), (-25, -38, 5)
r_arm = [cap(R_SH, R_EL, 6.6, 5.6), cap(R_EL, R_WR, 5.6, 4.4), ell((-26, -42, 2.8), (6, 7, 2.8))]
FINGER_TIPS_R = [(-38, -50, 2.1), (-32, -55, 2.1), (-24, -56, 2.1), (-16, -51, 2.1)]
r_fingers = []
for t in FINGER_TIPS_R:
    t = np.array(t, float)
    r_fingers += [cap((-26, -45, 2.6), t, 2.1, 1.7), sph(t + [0, 0, 0.2], 2.3)]


# ---- hind legs ------------------------------------------------------------------------------------
def fcap(a, b, ra, rb, zs=0.62):
    """Tapered capsule squashed vertically (zs<1): a flat, wide toe that lies on the ground."""
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    ba = b - a
    L2 = float(ba @ ba)

    def f(P):
        pa = P - a
        h = np.clip(pa @ ba / L2, 0, 1)
        v = pa - np.outer(h, ba)
        v[:, 2] /= zs
        return (np.linalg.norm(v, axis=1) - (ra + (rb - ra) * h)) * zs
    return Prim(f, (a + b) / 2, np.sqrt(L2) / 2 + max(ra, rb))


def web(h, a, b, thick=1.8, scallop=0.4):
    """Thin webbing membrane lying on the ground, filling the triangle heel-a-b (xy), with a
    concave scalloped free edge between the two toes."""
    h, a, b = [np.asarray(v, np.float32)[:2] for v in (h, a, b)]
    m = (a + b) / 2
    out = m - h
    out /= np.linalg.norm(out)
    sc_r = np.linalg.norm(a - b) * 0.62
    sc_c = m + out * sc_r * (1.0 - scallop)          # circle that bites the scallop out of the edge
    tri = [h, a, b]

    def f(P):
        p = P[:, :2]
        # 2-D signed distance to the triangle
        d = np.full(len(p), np.inf, np.float32)
        s = np.ones(len(p), np.float32)
        for i in range(3):
            e = tri[(i + 1) % 3] - tri[i]
            w = p - tri[i]
            t = np.clip(w @ e / (e @ e), 0, 1)
            d = np.minimum(d, np.linalg.norm(w - np.outer(t, e), axis=1))
        c = [(p - tri[i])[:, 0] * (tri[(i + 1) % 3] - tri[i])[1] - (p - tri[i])[:, 1] * (tri[(i + 1) % 3] - tri[i])[0]
             for i in range(3)]
        inside = ((c[0] >= 0) & (c[1] >= 0) & (c[2] >= 0)) | ((c[0] <= 0) & (c[1] <= 0) & (c[2] <= 0))
        d2 = np.where(inside, -d, d)
        d2 = np.maximum(d2, -(np.linalg.norm(p - sc_c, axis=1) - sc_r))
        return np.maximum(d2, np.abs(P[:, 2] - thick / 2) - thick / 2)
    c3 = np.r_[(h + a + b) / 3, thick / 2]
    return Prim(f, c3, max(np.linalg.norm(v - c3[:2]) for v in tri) + 1)


FOOT_TOES = []   # (base, tip, width) per hind toe, for the purple stripe paint


def webbed_foot(heel, heading, spread, lengths):
    """Long splayed webbed hind foot: flat toes fanning out from the heel, a scalloped web
    between each pair, slightly raised rounded toe pads. heading/spread in degrees (xy plane)."""
    heel = np.array(heel, float)
    toes, webs, pads, knuckles = [], [], [], []
    n = len(lengths)
    for i, L in enumerate(lengths):
        ang = np.radians(heading + spread * (i / (n - 1) - 0.5))
        d = np.array([np.cos(ang), np.sin(ang), 0.0])
        curl = np.radians(6 * (i / (n - 1) - 0.5))      # outer toes bend a little further out
        d2 = np.array([np.cos(ang + curl), np.sin(ang + curl), 0.0])
        base = heel + d * 3.0 + [0, 0, 1.9 - heel[2]]
        knuck = heel + d * L * 0.6 + [0, 0, 1.55 - heel[2]]
        tip = knuck + d2 * L * 0.4 + [0, 0, 0.15]
        toes += [fcap(base, knuck, 3.7, 2.9), fcap(knuck, tip, 2.9, 1.1)]   # tapers to a point
        pads.append(sph(tip, 0.9))                                          # blunt tip (printable)
        knuckles.append(knuck + d2 * L * 0.4 * 0.7)                        # web reaches ~4/5 of the toe
        FOOT_TOES.append((base, tip, 3.4, heel))
    for i in range(n - 1):
        webs.append(web(heel, knuckles[i], knuckles[i + 1]))
    sole = ell(heel + [0, 0, 2.6 - heel[2]], (7.0, 7.0, 3.0))
    return [sole] + toes, webs, pads


def leg(hip, knee, ankle, heel, heading, spread, lengths, thigh_r=(9.5, 15, 9.5), thigh_rot=0):
    hip, knee, ankle = [np.array(v, float) for v in (hip, knee, ankle)]
    toes, webs, pads = webbed_foot(heel, heading, spread, lengths)
    heel = np.array(heel, float)
    out = [ell((hip + knee) / 2, thigh_r, rot(0, 0, thigh_rot)), cap(knee, ankle, 6.0, 4.0),
           cap(ankle, heel + [0, 0, 1.0], 4.0, 3.6)] + toes
    return out, webs, pads


r_leg, r_webs, r_toes = leg((-14, 8, 16), (-40, 2, 16), (-38, 18, 5), (-47, 12, 2.6),
                            heading=180, spread=95, lengths=(23, 27, 28, 25),
                            thigh_r=(15, 9, 9), thigh_rot=-12)
l_leg, l_webs, l_toes = leg((14, 6, 16), (30, -4, 22), (30, 12, 5), (30, -4, 2.6),
                            heading=-105, spread=90, lengths=(22, 25, 24, 20),
                            thigh_r=(9, 14, 10), thigh_rot=40)
FOOT_WEBS = r_webs + l_webs
TIPS = r_toes + l_toes + L_TIPS + r_fingers[1::2]

# ---- head bumps (rows of small warts on top) ---------------------------------------------------------
bumps = []
for (x, y) in [(-6, -27), (0, -28.5), (6, -27), (-9, -21), (-3, -22), (3, -22), (9, -21), (-5, -15), (5, -15), (0, -16)]:
    # place on head top surface: find z by sampling the head ellipsoid
    q = HEAD_ROT.T @ (np.array([x, y, 0.0]) - HEAD_C)
    zz = np.linspace(40, 70, 300)
    pts = np.c_[np.full(300, x), np.full(300, y), zz].astype(np.float32)
    d = sunion(pts, head_main, 3.0)
    ztop = zz[np.nonzero(d < 0)[0].max()] if (d < 0).any() else 55
    bumps.append(sph((x, y, ztop - 0.6), 1.7))

# ---- clothing ----------------------------------------------------------------------------------------
VEST_BODY = ell((0, -1, 30.5), (23.2, 23.8, 21), rot(-20, 0, 0))     # shoulders / upper vest
COLLAR = ell((0, -8, 44), (17.5, 10, 6.5), rot(-30, 0, 0))             # stand-up collar behind the head
VEST_T = 1.9                                                           # cloth thickness (mm)
# front panels hanging straight down beside the chest, standing off the body
FRONT_PANELS = [cap((sx * 15.5, -16, 40), (sx * 18.5, -20.5, 13), 5.0, 6.8, flat=0.55) for sx in (-1, 1)]


def _cape(P):
    """The draped part of the vest: a curved sheet that wraps the body from the shoulders and
    flares out and away from it toward the hem, with soft folds that deepen toward the bottom."""
    z_top, z_bot = 37.0, 8.0
    s = np.clip((z_top - P[:, 2]) / (z_top - z_bot), 0, 1)      # 0 at the shoulders .. 1 at the hem
    s2 = s ** 1.3
    cx, cy = 0.0, 1.0 + 7.0 * s2                                  # hem swings back, away from the body
    a = 17.5 + 11.0 * s2                                          # half-width
    b = 16.0 + 11.0 * s2                                          # half-depth
    qx, qy = P[:, 0] - cx, P[:, 1] - cy
    k0 = np.hypot(qx / a, qy / b)
    k1 = np.hypot(qx / (a * a), qy / (b * b))
    d = k0 * (k0 - 1.0) / np.maximum(k1, 1e-6)
    th = np.arctan2(qy, qx)
    amp = 1.9 * np.clip(s - 0.2, 0, 1) / 0.8
    folds = np.sin(th * 9 + 0.7) + 0.35 * np.sin(th * 23 + 1.3)
    d = d - amp * folds
    return np.maximum(d, P[:, 2] - z_top)


CAPE = Prim(_cape, (0, 4, 24), 45)


def hem_z(x):
    return 9.5 + 1.3 * np.sin(x * 0.21 + 0.4) + 0.5 * np.sin(x * 0.57)

SASH = ell((0, -16.5, 27), (16.6, 11.4, 14.6))
SASH_Z = 25.5

# ---- props --------------------------------------------------------------------------------------------
# neck cord: a thin cord wrapped around the neck (tucked in the crease under the chin at the front,
# rising toward the back of the neck), with the bell hanging from it on a small loop
CORD_R = 1.2


def neck_cord(n=64, z_front=29.2, z_back=40.0, c=(0.0, -16.0)):
    def skin(P):
        return smin(sunion(P, head_main, 3.0), sunion(P, [TORSO] + torso_extra, 5.0), 5.0)
    pts = []
    rs = np.linspace(0, 40, 800)
    for th in np.linspace(0, 2 * np.pi, n, endpoint=False):
        dxy = np.array([np.sin(th), -np.cos(th)])            # th=0 points to the front (-Y)
        z = z_front + (z_back - z_front) * (1 - np.cos(th)) / 2
        P = np.c_[c[0] + rs * dxy[0], c[1] + rs * dxy[1], np.full_like(rs, z)].astype(np.float32)
        out = np.nonzero(skin(P) > 0)[0][0]                   # first exit from the body along the ray
        r = rs[out] + CORD_R * 0.35                           # sit on the skin, slightly sunk in
        pts.append((c[0] + r * dxy[0], c[1] + r * dxy[1], z))
    pts = np.array(pts)
    return [cap(pts[i], pts[(i + 1) % n], CORD_R) for i in range(n)], pts[0]


CORD, CORD_FRONT = neck_cord()
BELL_C = np.array((0, CORD_FRONT[1] - 3.4, CORD_FRONT[2] - 5.4), np.float32)
bell = sph(BELL_C, 4.6)
bell_slot = ell(BELL_C + [0, -2.5, -2.2], (3.2, 3.0, 0.5))
bell_loop = cap(CORD_FRONT + [0, -0.6, -0.4], BELL_C + [0, -0.4, 4.0], 1.1)
CIG_A, CIG_B = np.array((-6.5, -38.5, 40.2)), np.array((-17.5, -47, 39.5))
cig = cap(CIG_A, CIG_B, 1.35, 1.35)
pole = cap((POLE_X, POLE_Y, -2), (POLE_X, POLE_Y, POLE_TOP), POLE_R, POLE_R)
pole_band = [np.array((POLE_X, POLE_Y, 58.0))]


# ---- ear drums (tympana) behind the eyes ---------------------------------------------------
TYMP_CS = [np.array((sx * 17.6, -27.0, 50.0), np.float32) for sx in (1, -1)]
TYMPANA = [ell(c, (1.6, 4.0, 4.0), rot(0, 0, float(np.sign(c[0])) * 28)) for c in TYMP_CS]

# ---- back emblem ----------------------------------------------------------------------------------
EMB_C = np.array((0.0, 0.0, 35.0))
EMB_R = 9.0
GLYPH_SCALE = 0.86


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


# ============================================================================ field assembly
def fields(P):
    g = {}
    head = sunion(P, head_main, 3.0)
    head = smin(head, sunion(P, BROWS, 1.0), 2.0)
    head = smin(head, sunion(P, bumps, 0.5), 0.8)
    body = sunion(P, [TORSO] + torso_extra, 5.0)
    skin = smin(head, body, 5.0)
    # eye sockets: lids blend into the head, eyeballs sit under them
    lid = sunion(P, lids, 0.5)
    skin = smin(skin, lid, 1.2)
    # mouth groove
    groove_slab = np.abs(P[:, 2] - mouth_z(P[:, 0])) - 0.55
    groove = np.maximum(groove_slab, P[:, 1] - (-24.0))
    skin = smax(skin, -np.maximum(groove, -(skin + 1.6)), 0.4)
    limbs = sunion(P, l_arm + r_arm, 3.0)
    limbs = smin(limbs, sunion(P, l_fingers, 1.0), 1.4)
    limbs = np.minimum(limbs, grip_fillet(P))
    limbs = smin(limbs, sunion(P, r_fingers, 1.0), 1.4)
    legs = []
    for lg, pads, webs in ((r_leg, r_toes, r_webs), (l_leg, l_toes, l_webs)):
        d = sunion(P, lg, 2.0)
        d = smin(d, sunion(P, webs, 0), 1.4)
        legs.append(d)
    legs = np.minimum(*legs)
    limbs = np.minimum(limbs, legs)
    g["skin"] = skin
    g["limb"] = limbs
    g["eye"] = sunion(P, eyes, 0)

    # outer envelope of the garment
    env = smin(VEST_BODY(P), CAPE(P), 6.0)
    env = np.minimum(env, COLLAR(P))
    open_front = np.maximum(np.abs(P[:, 0]) - (9.5 + 0.22 * np.maximum(0, 38 - P[:, 2])), P[:, 1] - (-6.0))
    env = np.maximum(env, -open_front)
    env = np.maximum(env, P[:, 2] - 50.0)
    # cloth shell: VEST_T thick, but solid where it lies on the body (no hairline gaps to the skin)
    near_body = body - 2.5
    vest = np.maximum(env, np.minimum(-(env + VEST_T), near_body))
    vest = np.maximum(vest, hem_z(P[:, 0]) - P[:, 2])          # open, wavy hem
    g["navy"] = vest
    # raised emblem disc + kanji on the back of the cape (projected along +Y)
    rr = np.hypot(P[:, 0] - EMB_C[0], P[:, 2] - EMB_C[2])
    back = P[:, 1] > 12
    disc = np.where(back, np.maximum(env - 0.8, rr - EMB_R), 1e3)
    gl = GLYPH((P[:, 0] - EMB_C[0]) / GLYPH_SCALE, (P[:, 2] - EMB_C[2]) / GLYPH_SCALE) * GLYPH_SCALE
    g["emblem"] = np.maximum(disc, np.minimum(-(env + VEST_T), near_body))
    g["kanji"] = np.where(back, np.maximum(env - 1.4, np.maximum(gl, rr - (EMB_R - 0.8))), 1e3)
    g["tympanum"] = sunion(P, TYMPANA, 0)
    g["sash"] = np.maximum(SASH(P), np.abs(P[:, 2] - SASH_Z) - 7.5)

    g["gold"] = np.maximum(bell(P), -bell_slot(P))
    g["gold"] = np.minimum(g["gold"], bell_loop(P))
    g["cord"] = sunion(P, CORD, 0)
    g["cig"] = cig(P)
    g["pole"] = pole(P)
    g["_open_front"] = open_front
    g["_groove"] = groove
    return g


SOLID_KEYS = ["skin", "limb", "eye", "navy", "emblem", "kanji", "tympanum", "sash", "gold", "cig", "pole", "cord"]


def total(g, P):
    d = smin(g["skin"], g["limb"], 2.5)
    for k in SOLID_KEYS[2:]:
        d = np.minimum(d, g[k])
    return np.maximum(d, -P[:, 2])


def label_vertices(V, N):
    V = V.astype(np.float32)
    g = fields(V)
    D = np.stack([g[k] for k in SOLID_KEYS], 1)
    lab = np.array(SOLID_KEYS, dtype=object)[np.argmin(D, 1)]
    names = lab.copy()
    remap = {"skin": "orange", "limb": "orange", "eye": "eye_yellow", "sash": "white", "cig": "cig"}
    names = np.array([remap.get(n, n) for n in names], dtype=object)
    skin_like = (lab == "skin") | (lab == "limb")
    # --- purple markings ---
    # limbs: purple on the upper / outer surfaces, orange underneath and on the finger/toe pads
    tip_d = sunion(V, TIPS, 0)
    up = N[:, 2] > 0.05
    names[(lab == "limb") & up] = "purple"
    names[(lab == "limb") & (tip_d < 0.6)] = "orange"
    # hind feet: orange webbing and toe sides, a purple stripe running along the top of each toe
    foot = (lab == "limb") & (V[:, 2] < 4.6)
    names[foot] = "orange"
    top = N[:, 2] > 0.3
    for a, b, w, heel in FOOT_TOES:
        # purple patch over the back of the foot ...
        names[foot & top & (np.linalg.norm((V - heel)[:, :2], axis=1) < 7.5)] = "purple"
        # ... running down each toe as a stripe that narrows to a point
        ab = b - a
        t = np.clip((V - a) @ ab / (ab @ ab), 0, 1)
        lat = np.linalg.norm((V - a - np.outer(t, ab))[:, :2], axis=1)
        half = w * 0.75 * (1 - t / 0.72)
        names[foot & top & (lat < half)] = "purple"
    # orange band across the right forearm, like the figure
    seg = np.array(R_WR) - np.array(R_EL)
    t = (V - np.array(R_EL)) @ seg / (seg @ seg)
    names[(lab == "limb") & (t > 0.35) & (t < 0.6) & (V[:, 0] < -15)] = "orange"
    # head: purple rings around the eyes, under the brows, and lips
    eye_d = sunion(V, eyes, 0)
    names[skin_like & (eye_d < 2.0)] = "purple"
    brow_d = sunion(V, BROWS, 0)
    names[skin_like & (brow_d < 0.8) & (N[:, 2] < -0.25)] = "purple"
    lip = skin_like & (np.abs(V[:, 2] - mouth_z(V[:, 0])) < 1.9) & (V[:, 1] < -27)
    names[lip] = "purple"
    names[skin_like & (g["_groove"] < 0.35)] = "mouth"
    # eyes: half-shut look, slit pupil
    for c in EYE_CS:
        d = V - c
        on = (lab == "eye") & (np.linalg.norm(d, axis=1) < EYE_R + 0.5)
        look = np.array([0.25 * np.sign(c[0]), -1.0, 0.0])
        look /= np.linalg.norm(look)
        side = np.cross(look, [0, 0, 1.0])
        pup = on & (d @ look > 2.2) & (np.abs(d[:, 2]) < 0.55) & (np.abs(d @ side) < 2.0)
        names[pup] = "pupil"
    # ear-drum slit
    for c in TYMP_CS:
        on = (lab == "tympanum") & (np.abs(V[:, 1] - c[1]) < 0.45) & (np.abs(V[:, 2] - c[2]) < 2.6)
        names[on] = "mouth"
    # vest trim
    trim = (names == "navy") & (g["_open_front"] > -0.2) & (g["_open_front"] < 1.6)
    names[trim] = "navy"
    # cigarette: filter end near the mouth tan
    names[(lab == "cig") & (np.linalg.norm(V - CIG_A, axis=1) < 3.0)] = "cig_tip"
    # pole: darker band
    names[(lab == "pole") & (np.abs(V[:, 2] - 58.0) < 0.8)] = "white"
    return names

# ============================================================================ meshing
def build():
    lo, hi = BOUNDS  # lo is off-grid so no grid node lands exactly on a cut plane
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
    mesh.export(os.path.join(OUT, "print", "gamakichi.stl"))

    # paint map: split faces by vertex label (majority)
    names = label_vertices(mesh.vertices, mesh.vertex_normals)
    fl = names[mesh.faces]
    face_lab = np.where(fl[:, 1] == fl[:, 2], fl[:, 1], fl[:, 0])
    manifest = []
    for lab in sorted(set(face_lab)):
        sub = mesh.submesh([np.nonzero(face_lab == lab)[0]], append=True)
        fn = f"parts/gamakichi__{lab}.stl"
        sub.export(os.path.join(OUT, fn))
        hexcol = COL.get(lab, "#ff00ff")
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
