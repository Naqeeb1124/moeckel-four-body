from itertools import combinations

from flint import arb, fmpq

from ..kite import interval
from .configuration import cartesian, cross, polar

ZONE_RADIUS = fmpq(1, 16)
P1_ZONE_SQUARED = fmpq(1, 64)


def negative(v):
    return v.is_finite() and v < 0


def positive(v):
    return v.is_finite() and v > 0


def nonzero(v):
    return v.is_finite() and not v.contains(0)


def square(v):
    return v * v


def balls(box):
    return [interval(lo, hi) for lo, hi in box]


def violates_normal_form(a, h, x, y):
    pa, pb, pc, pd = (a, h), (x, y), (arb(0), arb(1)), (arb(0), arb(-1))
    if a * a + square(h - 1) > 4 or a * a + square(h + 1) > 4:
        return True
    c = [cross(pa, pc, pb), cross(pc, pd, pb), cross(pd, pa, pb)]
    return any((negative(u) and positive(v)) or (positive(u) and negative(v)) for u, v in combinations(c, 2))


def outside_normal_form(box, chart=cartesian):
    return violates_normal_form(*chart(*balls(box)))


def edge_lemma_excludes(a, h, x, y):
    inner = [square(x - a) + square(y - h), x * x + square(y - 1), x * x + square(y + 1)]
    outer = [a * a + square(h - 1), a * a + square(h + 1)]
    return any(i.lower() >= o.upper() for i in inner for o in outer)


def short_ac_excludes(a, h):
    return a * a + (h - 1) * (h - 1) <= 1


def dziobek_excludes(a, h, x, y, pieces=24):
    pts = {"A": (a, h), "B": (x, y), "C": (arb(0), arb(1)), "D": (arb(0), arb(-1))}

    def s(p, q):
        dx, dy = pts[p][0] - pts[q][0], pts[p][1] - pts[q][1]
        r2 = dx * dx + dy * dy
        return 1 / (r2 * r2.sqrt())

    inner = {"AB": s("A", "B"), "CB": s("C", "B"), "DB": s("D", "B")}
    outer = {"CD": s("C", "D"), "AD": s("A", "D"), "AC": s("A", "C")}
    if not all(v.is_finite() for v in list(inner.values()) + list(outer.values())):
        return False
    lo = max(v.lower() for v in outer.values())
    hi = min(v.upper() for v in inner.values())
    if not lo < hi:
        return True
    pairs = (("AB", "CD"), ("CB", "AD"), ("DB", "AC"))
    for k in range(pieces):
        lam = arb(lo + (hi - lo) * k / pieces).union(arb(lo + (hi - lo) * (k + 1) / pieces))
        prods = [(inner[i] - lam) * (outer[o] - lam) for i, o in pairs]
        if all(p.overlaps(q) for p, q in combinations(prods, 2)):
            return False
    return True


def circumcentre_right_of(a, h, bound):
    return negative(a * a - 2 * arb(bound) * a + h * h - 1)


def wedge_excludes(vertex, a, h, theta):
    pts = [(a, h), None, (arb(0), arb(1)), (arb(0), arb(-1))]
    v = pts[vertex]
    p, q = [pts[j] for j in (0, 2, 3) if j != vertex]
    e = (theta.cos(), theta.sin())
    for u, w in ((p, q), (q, p)):
        du, dw = (u[0] - v[0], u[1] - v[1]), (w[0] - v[0], w[1] - v[1])
        side = du[0] * e[1] - du[1] * e[0]
        ref = du[0] * dw[1] - du[1] * dw[0]
        if (positive(side) and negative(ref)) or (negative(side) and positive(ref)):
            return True
    return False


def zone_of(a, h, x, y, radius=ZONE_RADIUS):
    x0 = (a * a + h * h - 1) / (2 * a)
    if square(x - x0) + y * y < square(arb(radius)):
        return "zone-S"
    for vx, vy in ((a, h), (arb(0), arb(1)), (arb(0), arb(-1))):
        if square(x - vx) + square(y - vy) < square(arb(radius)):
            return "zone-C"
    return None


def near_p1(a, h):
    rt = arb(3).sqrt()
    return (a + rt) * (a + rt) + h * h < arb(P1_ZONE_SQUARED)


def shape_verdict(a, h, x, y):
    if violates_normal_form(a, h, x, y):
        return "domain"
    if edge_lemma_excludes(a, h, x, y):
        return "edges"
    if dziobek_excludes(a, h, x, y):
        return "dziobek"
    return None


def polar_shape_verdict(box):
    a, h, x, y = polar(*balls(box))
    if violates_normal_form(a, h, x, y):
        return "domain"
    if edge_lemma_excludes(a, h, x, y):
        return "edges"
    return None
