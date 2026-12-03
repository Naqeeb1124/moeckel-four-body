import numpy as np
from flint import arb, fmpq

from ..kite import interval, quartic, quartic_discriminant
from .configuration import collision_position, p1_curve, pair_geometry, polar, positions
from .exclusions import (ZONE_RADIUS, balls, circumcentre_right_of, dziobek_excludes, edge_lemma_excludes, near_p1,
                         negative, nonzero, polar_shape_verdict, shape_verdict, short_ac_excludes, violates_normal_form,
                         wedge_excludes, zone_of)
from .linear_system import best_rows, cc_rows, p1_masses, pair_system, solve_overdetermined, solve_series, solve_taylor
from .linearization import collision_linearization_matrix, project, reduced_quartic, value_range
from .series import Expansion
from .taylor import TM, Space

COLLISION_VERTEX = {"pair_A": 0, "pair_C": 2, "pair_D": 3}
NUMERICAL_FAILURES = (ZeroDivisionError, ValueError, np.linalg.LinAlgError)


def quartic_verdict(residual, masses, p):
    if any(nonzero(r) for r in residual):
        return "no-cc"
    if any(negative(m) for m in masses):
        return "outside"
    for k in range(4):
        if negative(p[k]):
            return f"p{k}<0"
    if negative(quartic_discriminant(p)):
        return "disc<0"
    return None


def scaled_verdict(residual, outer, p0_over_square, p1_over):
    if any(nonzero(r) for r in residual):
        return "no-cc"
    if any(negative(v) for v in outer):
        return "outside"
    if negative(p0_over_square):
        return "p0/rho^2<0"
    if negative(p1_over):
        return "p1/rho<0"
    return None


def taylor_variables(box, degree, extra=()):
    lo = [fmpq(b[0]) for b in box]
    hi = [fmpq(b[1]) for b in box]
    radii = [(hi[i] - lo[i]) / 2 for i in range(len(box))] + [r for r, _ in extra]
    space = Space(radii, [degree] * len(radii), degree)
    variables = [TM.var(space, i, arb((lo[i] + hi[i]) / 2)) for i in range(len(box))]
    variables += [TM.var(space, len(box) + k, arb(c)) for k, (_, c) in enumerate(extra)]
    return variables


def bulk_quartic(box, degree):
    a, h, x, y = taylor_variables(box, degree)
    used = best_rows(a.mid_float(), h.mid_float(), x.mid_float(), y.mid_float())
    pos = positions(a, h, x, y)
    d2, s = pair_geometry(pos)
    rows, rhs = cc_rows(pos, s)
    v, residual = solve_overdetermined(rows, rhs, solve_taylor, used)
    return reduced_quartic(a, h, x, y, pos, d2, s, v[:4]), v, residual


def bulk_verdict(box):
    a, h, x, y = balls(box)
    if violates_normal_form(a, h, x, y):
        return "domain"
    if edge_lemma_excludes(a, h, x, y):
        return "edges"
    if dziobek_excludes(a, h, x, y):
        return "dziobek"
    zone = zone_of(a, h, x, y)
    if zone:
        return zone
    for degree in (1, 2):
        try:
            p, v, residual = bulk_quartic(box, degree)
        except NUMERICAL_FAILURES:
            continue
        verdict = quartic_verdict([r.range() for r in residual], [m.range() for m in v[:4]],
                                  [c.range() for c in p[:4]] + [arb(1)])
        if verdict:
            return verdict
    return None


def pair_quartic(vertex, box, degree):
    a, h, theta, r, t, s = taylor_variables(box, degree, extra=[(fmpq(1, 2), fmpq(1, 2))])
    pos, others, e, rows, rhs = pair_system(vertex, a, h, theta, r, t, s, 5)
    v, residual = solve_overdetermined(rows, rhs, solve_taylor)
    total = v[2]
    masses = [v[0], v[1], t * total, (1 - t) * total]
    d = collision_linearization_matrix(pos, vertex, others, e, masses, r)
    x, y = pos[1]
    return quartic(project(a, h, x, y, d)), [v[0], v[1], total], residual


def pair_verdict(vertex, box):
    a, h, theta, r, _ = balls(box)
    if wedge_excludes(vertex, a, h, theta):
        return "wedge"
    _, (x, y) = collision_position(vertex, a, h, theta, r)
    excluded = shape_verdict(a, h, x, y)
    if excluded:
        return excluded
    for degree in (1, 2):
        try:
            q, masses, residual = pair_quartic(vertex, box, degree)
        except NUMERICAL_FAILURES + (AttributeError,):
            continue
        verdict = quartic_verdict([value_range(v) for v in residual], [value_range(m) for m in masses],
                                  [value_range(c) for c in q[:4]] + [arb(1)])
        if verdict:
            return verdict
    return None


def dominant_bottom_quantities(box, degree=1, order=3):
    a, h, phi = taylor_variables(box[:3], degree)
    rho = Expansion.variable(interval(0, box[3][1]), order)
    shape = polar(a, h, phi, rho)
    pos = positions(*shape)
    d2, s = pair_geometry(pos)
    rows, rhs = cc_rows(pos, s)
    v, residual = solve_overdetermined(rows, rhs, solve_series)
    q = reduced_quartic(*shape, pos, d2, s, v[:4])
    return ([value_range(r.shift(1)) for r in residual], [value_range(v[j].shift(1)) for j in (0, 2, 3)],
            value_range(q[0].shift(2)), value_range(q[1].shift(1)))


def dominant_bottom_verdict(box):
    a, h = interval(*box[0]), interval(*box[1])
    if near_p1(a, h):
        return "p1-zone"
    if short_ac_excludes(a, h):
        return "edges"
    if circumcentre_right_of(a, h, ZONE_RADIUS):
        return "domain"
    excluded = polar_shape_verdict(box)
    if excluded:
        return excluded
    for degree in (1, 2):
        try:
            v = scaled_verdict(*dominant_bottom_quantities(box, degree=degree))
        except NUMERICAL_FAILURES:
            v = None
        if v is not None:
            return "bottom:" + v
    return None


def p1_tau_bottom_quantities(box, degree=1, order=3, pieces=4):
    psi, phi, eta, sv = taylor_variables(box[:3], degree, extra=[(fmpq(1, 2 * pieces), fmpq(1, 2 * pieces))])
    tau = Expansion.variable(interval(0, box[3][1]), order)
    (a, h, x, y), _ = p1_curve(psi, phi, eta, tau)
    pos = positions(a, h, x, y)
    along = []
    for piece in range(pieces):
        pos_s, vel_s = p1_curve(psi, phi, (sv + arb(fmpq(piece, pieces))) * eta, tau)
        along.append((positions(*pos_s), vel_s))
    masses, residual = p1_masses(pos, along, eta, 3)
    d2, s = pair_geometry(pos)
    q = reduced_quartic(a, h, x, y, pos, d2, s, masses)
    return ([value_range(r.shift(1)) for r in residual], [value_range(masses[j].shift(1)) for j in (0, 2, 3)],
            value_range(q[0].shift(2)), value_range(q[1].shift(1)))


def p1_tau_bottom_verdict(box):
    if fmpq(box[3][0]) != 0:
        raise ValueError("the tau-bottom verdict needs tau_min = 0")
    psi, phi, eta, tau = balls(box)
    (a, h, x, y), _ = p1_curve(psi, phi, eta, tau)
    excluded = shape_verdict(a, h, x, y)
    if excluded:
        return excluded
    for degree in (1, 2):
        try:
            v = scaled_verdict(*p1_tau_bottom_quantities(box, degree=degree))
        except NUMERICAL_FAILURES:
            continue
        if v is not None:
            return v
    return None


def chart_verdict(chart, box):
    if chart == "bulk":
        return bulk_verdict(box)
    if chart in COLLISION_VERTEX:
        return pair_verdict(COLLISION_VERTEX[chart], box)
    if chart == "dominant":
        return dominant_bottom_verdict(box)
    if chart == "p1_t":
        return p1_tau_bottom_verdict(box)
    raise KeyError(chart)


def safe_chart_verdict(task):
    chart, box = task
    try:
        return chart_verdict(chart, box)
    except (ZeroDivisionError, ValueError, ArithmeticError, np.linalg.LinAlgError):
        return None
