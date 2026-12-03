import numpy as np
import pytest
from flint import arb, arb_series, ctx, fmpq

from moeckel.kite import (collision_chart, corner_s_chart, corner_t_chart, gamma_b, gamma_chart, general,
                          plain_certificate, quartic, quotient_matrix, taylor_certificate)
from moeckel.linear import hamiltonian_matrix, reduce
from moeckel.potential import center


@pytest.fixture(autouse=True)
def precision():
    ctx.prec = 128


def couplings(c):
    return [float(v.mid()) for v in (c.mA, c.mB, c.m)]


def test_charts_agree_with_general_mass_map():
    charts = [
        gamma_chart(arb(-1.3), arb(0.03))[0],
        gamma_chart(arb(-2.6), arb(-0.02))[0],
        corner_t_chart(arb(0.03), arb(0.4))[0],
        corner_s_chart(arb(-0.02), arb(0.7))[0],
        collision_chart(arb(0.03), arb(0.4))[0],
    ]
    for c in charts:
        assert np.allclose(couplings(c), couplings(general(c.a, c.b)[0]), rtol=1e-12)


def test_quartic_matches_independent_linearization():
    for a, b in [(-1.5, -0.3), (-2.5, -1.2), (-1.9, -0.7)]:
        c = general(arb(a), arb(b))[0]
        p = [float(v.mid()) for v in quartic(quotient_matrix(c))]
        q = np.array([[a, 0.0], [b, 0.0], [0.0, 1.0], [0.0, -1.0]])
        m = np.array(couplings(c))
        masses = np.array([m[0], m[1], m[2], m[2]])
        red = reduce(center(q, masses), masses)
        ref = np.real(np.poly(hamiltonian_matrix(red)))[::2][::-1]
        assert np.allclose(p, ref, atol=1e-9)


def test_dominant_limit_structure():
    p = quartic(quotient_matrix(gamma_chart(arb(-2.5), arb_series([arb(0), 1], prec=3))[0]))
    p0, p1 = p[0].coeffs(), p[1].coeffs()
    assert abs(float(p0[0].mid())) < 1e-30 and abs(float(p0[1].mid())) < 1e-30
    assert abs(float(p1[0].mid())) < 1e-30
    assert float(p0[2].mid()) < 0


def test_certificates_on_sample_boxes():
    h = fmpq(1, 256)
    assert plain_certificate(general, fmpq(-5, 2), fmpq(-5, 2) + h, fmpq(-6, 5), fmpq(-6, 5) + h)
    assert plain_certificate(corner_s_chart, fmpq(1, 100), fmpq(1, 100) + h, fmpq(1, 2), fmpq(1, 2) + h)
    assert plain_certificate(collision_chart, fmpq(1, 50), fmpq(1, 50) + h, fmpq(1, 2), fmpq(1, 2) + h)
    assert taylor_certificate(gamma_chart, fmpq(-6, 5), fmpq(-6, 5) + fmpq(1, 1024), 0, fmpq(1, 1024), 1)


def test_stable_convex_kite_is_not_certified():
    a0, b0 = fmpq(-797935, 10**6), fmpq(484001, 10**6)
    c = general(arb(a0), arb(b0))[0]
    assert min(couplings(c)) > 0
    p = [float(v.mid()) for v in quartic(quotient_matrix(c))]
    roots = np.roots(p[::-1])
    assert np.all(np.abs(roots.imag) < 1e-9) and np.all(roots.real < 0)
    for k in (12, 20):
        h = fmpq(1, 2**k)
        assert plain_certificate(general, a0, a0 + h, b0, b0 + h) is None


def test_gamma_parametrisation():
    a = arb(-2.0)
    c = gamma_chart(a, arb(0))[0]
    assert abs(float((c.r2 - c.r3).mid())) < 1e-30
    assert abs(float((c.b - gamma_b(a)).mid())) < 1e-30
