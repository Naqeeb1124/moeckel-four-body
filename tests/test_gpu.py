import math
import random
from fractions import Fraction as F

import torch
from flint import arb, arb_mat, ctx

from moeckel.fourbody import gpu_arith as G
from moeckel.fourbody import verdicts_gpu as GC
from moeckel.fourbody.configuration import pair_geometry, positions
from moeckel.fourbody.linear_system import cc_rows
from moeckel.fourbody.linearization import reduced_quartic

ctx.prec = 200
DEV = G.CTX.device


def _t(values):
    return torch.tensor(values, dtype=torch.float64, device=DEV)


def test_interval_ops_contain_exact_results():
    random.seed(2)
    n = 2000
    lo1 = [random.uniform(-1, 1) * 2.0 ** random.choice([-20, 0, 20]) for _ in range(n)]
    lo2 = [random.uniform(-1, 1) * 2.0 ** random.choice([-20, 0, 20]) for _ in range(n)]
    w = [random.choice([0.0, 1e-9, 1.0]) for _ in range(n)]
    x = G.iv(_t(lo1), _t([a + b for a, b in zip(lo1, w)]))
    y = G.iv(_t(lo2), _t([a + b for a, b in zip(lo2, w)]))
    for gop, fop in ((G.iadd, lambda a, b: a + b), (G.isub, lambda a, b: a - b), (G.imul, lambda a, b: a * b)):
        r = gop(x, y).cpu().tolist()
        for k in range(0, n, 13):
            ends = [fop(F(x[i, k].item()), F(y[j, k].item())) for i in (0, 1) for j in (0, 1)]
            assert F(r[0][k]) <= min(ends) and max(ends) <= F(r[1][k])
    p = G.iv(_t([abs(v) + 1e-3 for v in lo1]), _t([abs(v) + 1e-3 + d for v, d in zip(lo1, w)]))
    ri, rs = G.iinv(p).cpu().tolist(), G.isqrt(p).cpu().tolist()
    for k in range(0, n, 13):
        a, b = F(p[0, k].item()), F(p[1, k].item())
        assert F(ri[0][k]) <= 1 / b and 1 / a <= F(ri[1][k])
        assert F(rs[0][k]) ** 2 <= a and F(rs[1][k]) ** 2 >= b


def _cpu_reference(t, ymat):
    a, h, x, y = t
    pos = positions(a, h, x, y)
    d2, s = pair_geometry(pos)
    rows, rhs = cc_rows(pos, s)
    ym = arb_mat([[arb(v) for v in row] for row in ymat])
    sol = (ym * arb_mat(rows)).solve(ym * arb_mat([[v] for v in rhs]))
    w = [sol[i, 0] for i in range(4)]
    return w, reduced_quartic(a, h, x, y, pos, d2, s, w)


def test_pipeline_encloses_point_values():
    random.seed(4)
    n = 6
    lo = _t([[random.uniform(-1.5, -0.5), random.uniform(0.1, 0.8), random.uniform(-1.2, -0.3),
              random.uniform(-0.5, 0.5)] for _ in range(n)])
    hi = lo + 2.0 ** -11
    a, h, x, y = GC.make_vars(lo, hi)
    pos, d2, s, diff, m, res, ypre = GC.solve_cc(a, h, x, y)
    p = GC.quartic_coefficients(GC.quotient(a, h, x, y, GC.dmatrix(pos, d2, s, diff, m)))
    mr = [e.rng().cpu().tolist() for e in m]
    pr = [e.rng().cpu().tolist() for e in p[:4]]
    for b in range(n):
        t = [arb(lo[b, i].item() + random.random() * (hi[b, i] - lo[b, i]).item()) for i in range(4)]
        w, q = _cpu_reference(t, ypre[b].cpu().tolist())
        for j in range(4):
            assert mr[j][0][b] <= float(w[j].mid()) <= mr[j][1][b]
            assert pr[j][0][b] <= float(q[j].mid()) <= pr[j][1][b]


def test_sin_cos_point_encloses_exact_values():
    random.seed(7)
    xs = [random.uniform(-7, 7) for _ in range(3000)] + [0.0, -0.0, 3.1416, 6.2832, math.pi, math.pi / 2, 2.0 ** -40]
    s, c = G.sin_cos_point(_t(xs))
    s, c = s.cpu().tolist(), c.cpu().tolist()
    old = ctx.prec
    ctx.prec = 300
    try:
        for k, x in enumerate(xs):
            es, ec = arb(x).sin_cos()
            assert arb(s[0][k]) < es < arb(s[1][k]) or s[0][k] == s[1][k] == x == 0.0
            assert arb(c[0][k]) < ec < arb(c[1][k]) or c[0][k] == c[1][k] == 1.0 and x == 0.0
            assert s[1][k] - s[0][k] <= 2.0 ** -51 * max(abs(s[1][k]), 2.0 ** -60)
            assert c[1][k] - c[0][k] <= 2.0 ** -51 * max(abs(c[1][k]), 2.0 ** -60)
    finally:
        ctx.prec = old
