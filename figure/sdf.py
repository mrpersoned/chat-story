"""Small vectorised signed-distance-field toolkit (numpy).

Points are passed as a tuple of three equally shaped arrays (x, y, z).
All distances are in millimetres.
"""
import numpy as np


def length(*c):
    s = c[0] * c[0]
    for ci in c[1:]:
        s = s + ci * ci
    return np.sqrt(s)


def smin(a, b, k):
    if k <= 0:
        return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1 - h) + a * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


def union(*ds):
    out = ds[0]
    for d in ds[1:]:
        out = np.minimum(out, d)
    return out


def sunion(k, *ds):
    out = ds[0]
    for d in ds[1:]:
        out = smin(out, d, k)
    return out


def sphere(P, c, r):
    x, y, z = P
    return length(x - c[0], y - c[1], z - c[2]) - r


def ellipsoid(P, c, r):
    x, y, z = P
    px, py, pz = x - c[0], y - c[1], z - c[2]
    k0 = length(px / r[0], py / r[1], pz / r[2])
    k1 = length(px / (r[0] * r[0]), py / (r[1] * r[1]), pz / (r[2] * r[2]))
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)


def capsule(P, a, b, r):
    x, y, z = P
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ba = b - a
    pax, pay, paz = x - a[0], y - a[1], z - a[2]
    h = np.clip((pax * ba[0] + pay * ba[1] + paz * ba[2]) / ba.dot(ba), 0, 1)
    return length(pax - ba[0] * h, pay - ba[1] * h, paz - ba[2] * h) - r


def round_cone(P, a, b, r1, r2):
    """Inigo Quilez's exact round cone: sphere r1 at a blended to sphere r2 at b."""
    x, y, z = P
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ba = b - a
    l2 = ba.dot(ba)
    rr = r1 - r2
    a2 = l2 - rr * rr
    il2 = 1.0 / l2
    pax, pay, paz = x - a[0], y - a[1], z - a[2]
    yv = pax * ba[0] + pay * ba[1] + paz * ba[2]
    zv = yv - l2
    xx = pax * l2 - ba[0] * yv
    xy = pay * l2 - ba[1] * yv
    xz = paz * l2 - ba[2] * yv
    x2 = xx * xx + xy * xy + xz * xz
    y2 = yv * yv * l2
    z2 = zv * zv * l2
    k = np.sign(rr) * rr * rr * x2
    d3 = (np.sqrt(np.maximum(x2 * a2 * il2, 0)) + yv * rr) * il2 - r1
    d1 = np.sqrt(x2 + z2) * il2 - r2
    d2 = np.sqrt(x2 + y2) * il2 - r1
    out = np.where(np.sign(zv) * a2 * z2 > k, d1, np.where(np.sign(yv) * a2 * y2 < k, d2, d3))
    return out


def rbox(P, c, b, r):
    x, y, z = P
    qx = np.abs(x - c[0]) - b[0] + r
    qy = np.abs(y - c[1]) - b[1] + r
    qz = np.abs(z - c[2]) - b[2] + r
    outside = length(np.maximum(qx, 0), np.maximum(qy, 0), np.maximum(qz, 0))
    inside = np.minimum(np.maximum(qx, np.maximum(qy, qz)), 0)
    return outside + inside - r


# ---------- 2D helpers (u, v) ----------

def ellipse2(u, v, c, r):
    pu, pv = u - c[0], v - c[1]
    k0 = np.sqrt((pu / r[0]) ** 2 + (pv / r[1]) ** 2)
    k1 = np.sqrt((pu / r[0] ** 2) ** 2 + (pv / r[1] ** 2) ** 2)
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)


def rrect2(u, v, c, b, r):
    qu = np.abs(u - c[0]) - b[0] + r
    qv = np.abs(v - c[1]) - b[1] + r
    return np.sqrt(np.maximum(qu, 0) ** 2 + np.maximum(qv, 0) ** 2) + np.minimum(np.maximum(qu, qv), 0) - r


def segment2(u, v, a, b, r):
    bau, bav = b[0] - a[0], b[1] - a[1]
    pau, pav = u - a[0], v - a[1]
    h = np.clip((pau * bau + pav * bav) / (bau * bau + bav * bav), 0, 1)
    return np.sqrt((pau - bau * h) ** 2 + (pav - bav * h) ** 2) - r


def circle2(u, v, c, r):
    return np.sqrt((u - c[0]) ** 2 + (v - c[1]) ** 2) - r


def shell(d, inner, outer):
    """Region where inner <= d <= outer (a layer following a surface)."""
    return np.maximum(d - outer, inner - d)
