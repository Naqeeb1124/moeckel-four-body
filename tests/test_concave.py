from flint import arb, ctx, fmpq

from moeckel.fourbody.configuration import p1_curve, positions
from moeckel.fourbody.linear_system import average, p1_constants, pair_system, pull, reduced_entries, reduced_velocity
from moeckel.fourbody.taylor import Space, TM

ctx.prec = 128


def test_average_integrates_polynomial():
    sp = Space([fmpq(1, 2)], [4], 4)
    s = TM.var(sp, 0, arb(fmpq(1, 2)))
    avg = (s * s * s).average(0).range()
    assert avg.contains(arb(fmpq(1, 4)))
    assert avg.rad() < 1e-30


def _reduced_defect(psi, phi, eta, tau, m0):
    (a, h, x, y), _ = p1_curve(arb(psi), arb(phi), arb(eta), arb(tau))
    pos = positions(a, h, x, y)
    e = reduced_entries(pos)
    return [sum((e[i, j][c] * m0[j] for j in range(4)), arb(0)) - (pos[3][c] - pos[i][c])
            for i in range(3) for c in range(2)]


def test_p1_quotient_encloses_difference_quotient():
    psi, phi, eta, tau = fmpq(1), fmpq(2), fmpq(3, 100), fmpq(1, 10)
    k, m0, _ = p1_constants()
    exact = [g / arb(eta) for g in _reduced_defect(psi, phi, eta, tau, m0)]
    sp = Space([fmpq(1, 10**12)] * 4 + [fmpq(1, 2)], [2] * 5, 2)
    p, f, e, t = [TM.var(sp, i, arb(v)) for i, v in enumerate((psi, phi, eta, tau))]
    s = TM.var(sp, 4, arb(fmpq(1, 2)))
    ps, vs = p1_curve(p, f, s * e, t)
    de = reduced_velocity(positions(*ps), vs)
    rows = [(i, c) for i in range(3) for c in range(2)]
    for n, (i, c) in enumerate(rows):
        q = sum((de[i, j][c] * m0[j] for j in range(4)), 0) - (vs[3][c] - vs[i][c])
        assert average(q, 4).range().contains(exact[n])


def test_p1_base_point_is_exact():
    k, m0, _ = p1_constants()
    for g in _reduced_defect(fmpq(1), fmpq(2), fmpq(0), fmpq(1, 10), m0):
        assert g.contains(0) and g.rad() < 1e-30


def test_pair_rows_enclose_difference_quotient():
    a0, h0, th0, r0, t0 = fmpq(-1, 4), fmpq(1, 50), fmpq(6, 5), fmpq(1, 100), fmpq(1, 2)
    e = (arb(th0).cos(), arb(th0).sin())
    a = (arb(a0), arb(h0))
    b = (a[0] + arb(r0) * e[0], a[1] + arb(r0) * e[1])
    others = [(arb(0), arb(1)), (arb(0), arb(-1))]
    exact = [[(pull(p, b)[c] - pull(p, a)[c]) / arb(r0) for c in range(2)] for p in others]
    sp = Space([fmpq(1, 10**12)] * 5 + [fmpq(1, 2)], [2] * 6, 2)
    v = [TM.var(sp, i, arb(x)) for i, x in enumerate((a0, h0, th0, r0, t0))]
    s = TM.var(sp, 5, arb(fmpq(1, 2)))
    rows = pair_system(0, *v, s, 5)[3]
    for c in range(2):
        for k in range(2):
            assert rows[6 + c][k].range().overlaps(exact[k][c])
