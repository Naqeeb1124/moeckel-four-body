from dataclasses import dataclass

from flint import arb, arb_series, fmpq


def sqrt3():
    return arb(3).sqrt()


def gamma_b(a):
    return (a * a - 1) / (2 * a)


def interval(lo, hi):
    lo, hi = fmpq(lo), fmpq(hi)
    return arb((lo + hi) / 2, (hi - lo) / 2)


@dataclass
class Couplings:
    a: object
    b: object
    r1: object
    r2: object
    r3: object
    mA: object
    mB: object
    m: object
    w_ab: object = None
    w_ba: object = None


def lengths(a, b):
    return (a * a + 1).sqrt(), (b * b + 1).sqrt(), b - a


def _k(a, b, r1, r2, r3):
    return r1**3 * r2**3 + r3**2 * (a * r2**3 - b * r1**3)


def _u1(a, r1):
    return (a - sqrt3()) * (r1**2 + 2 * r1 + 4) / (r1 + 2)


def _fhat(a, r2, r3):
    return 2 * a * (r2**2 + r2 * r3 + r3**2) / (r2 + r3)


def general(a, b):
    r1, r2, r3 = lengths(a, b)
    f1, f2 = r1**3 - r3**3, r2**3 - r3**3
    den = (r1**3 * r2**3 - 8 * r3**3) * _k(a, b, r1, r2, r3)
    na = b * (r2**3 - 8) * f2 * r1**6 * r3**2
    nb = -a * (r1**3 - 8) * f1 * r2**6 * r3**2
    nm = 4 * f1 * f2 * r1**3 * r2**3
    return Couplings(a, b, r1, r2, r3, na / den, nb / den, nm / den), (na, nb, nm)


def gamma_chart(a, zeta):
    b = gamma_b(a) + zeta
    r1, r2, r3 = lengths(a, b)
    f1, fh = r1**3 - r3**3, _fhat(a, r2, r3)
    u = r1**3 - 8
    den = (r2**3 * u + 8 * zeta * fh) * _k(a, b, r1, r2, r3)
    xa = b * (r2**3 - 8) * fh * r1**6 * r3**2 / den
    xm = 4 * f1 * fh * r1**3 * r2**3 / den
    mb = -a * u * f1 * r2**6 * r3**2 / den
    return Couplings(a, b, r1, r2, r3, zeta * xa, mb, zeta * xm), (xa, mb, xm)


def corner_t_chart(eta, t):
    a = -sqrt3() + eta
    b = gamma_b(a) + t * eta
    r1, r2, r3 = lengths(a, b)
    f1, fh, u1 = r1**3 - r3**3, _fhat(a, r2, r3), _u1(a, r1)
    den = (r2**3 * u1 + 8 * t * fh) * _k(a, b, r1, r2, r3)
    xa = b * (r2**3 - 8) * fh * r1**6 * r3**2 / den
    xm = 4 * f1 * fh * r1**3 * r2**3 / den
    mb = -a * u1 * f1 * r2**6 * r3**2 / den
    return Couplings(a, b, r1, r2, r3, t * xa, mb, t * xm), (xa, mb, xm)


def corner_s_chart(zeta, s):
    a = -sqrt3() + s * zeta
    b = gamma_b(a) + zeta
    r1, r2, r3 = lengths(a, b)
    f1, fh, u1 = r1**3 - r3**3, _fhat(a, r2, r3), _u1(a, r1)
    den = (s * r2**3 * u1 + 8 * fh) * _k(a, b, r1, r2, r3)
    ma = b * (r2**3 - 8) * fh * r1**6 * r3**2 / den
    mb = -a * s * u1 * f1 * r2**6 * r3**2 / den
    m = 4 * f1 * fh * r1**3 * r2**3 / den
    return Couplings(a, b, r1, r2, r3, ma, mb, m), (ma, mb, m)


def collision_chart(sigma, s):
    rt = sqrt3()
    a = -rt - sigma * s
    b = -rt + sigma * (1 - s)
    r1, r2 = (a * a + 1).sqrt(), (b * b + 1).sqrt()
    r3 = sigma
    f1, f2 = r1**3 - r3**3, r2**3 - r3**3
    den = (r1**3 * r2**3 - 8 * r3**3) * _k(a, b, r1, r2, r3)
    wba = (1 - s) * b * (b - rt) * (r2**2 + 2 * r2 + 4) / (r2 + 2) * f2 * r1**6 / den
    wab = s * a * (a - rt) * (r1**2 + 2 * r1 + 4) / (r1 + 2) * f1 * r2**6 / den
    m = 4 * f1 * f2 * r1**3 * r2**3 / den
    c = Couplings(a, b, r1, r2, r3, sigma**3 * wba, sigma**3 * wab, m, w_ab=wab, w_ba=wba)
    return c, (wba, wab, m)


def _proj(x, y, r2):
    return [[1 - 3 * x * x / r2, -3 * x * y / r2], [-3 * x * y / r2, 1 - 3 * y * y / r2]]


def dmatrix(c):
    zero, one = arb(0), arb(1)
    a, b = c.a, c.b
    w_ab = c.w_ab if c.w_ab is not None else c.mB / c.r3**3
    w_ba = c.w_ba if c.w_ba is not None else c.mA / c.r3**3
    pab = [[arb(-2), zero], [zero, one]]
    pcd = [[one, zero], [zero, arb(-2)]]
    pac, pad = _proj(-a, one, a * a + 1), _proj(-a, -one, a * a + 1)
    pbc, pbd = _proj(-b, one, b * b + 1), _proj(-b, -one, b * b + 1)
    wa, wb, wm = c.mA, c.mB, c.m
    r13, r23 = c.r1**3, c.r2**3
    blocks = {
        (0, 1): (w_ab, pab), (0, 2): (wm / r13, pac), (0, 3): (wm / r13, pad),
        (1, 0): (w_ba, pab), (1, 2): (wm / r23, pbc), (1, 3): (wm / r23, pbd),
        (2, 0): (wa / r13, pac), (2, 1): (wb / r23, pbc), (2, 3): (wm / 8, pcd),
        (3, 0): (wa / r13, pad), (3, 1): (wb / r23, pbd), (3, 2): (wm / 8, pcd),
    }
    d = [[zero] * 8 for _ in range(8)]
    for i in range(4):
        d[2 * i][2 * i] = one
        d[2 * i + 1][2 * i + 1] = one
    for (i, j), (w, p) in blocks.items():
        for r in range(2):
            for s in range(2):
                v = w * p[r][s]
                d[2 * i + r][2 * j + s] = v
                d[2 * i + r][2 * i + s] = d[2 * i + r][2 * i + s] - v
    return d


def quotient_matrix(c):
    d = dmatrix(c)
    half = arb(1) / 2
    a2, b2 = c.a / 2, c.b / 2
    rows = [
        {0: 1, 4: -half, 5: -a2, 6: -half, 7: a2},
        {1: 1, 4: a2, 5: -half, 6: -a2, 7: -half},
        {2: 1, 4: -half, 5: -b2, 6: -half, 7: b2},
        {3: 1, 4: b2, 5: -half, 6: -b2, 7: -half},
    ]
    return [[sum((w * d[j][k] for j, w in row.items()), arb(0)) for k in range(4)] for row in rows]


ROTATION = ((0, -1, 0, 0), (1, 0, 0, 0), (0, 0, 0, -1), (0, 0, 1, 0))
PERMUTATIONS = [((0, 1, 2, 3), 1), ((0, 1, 3, 2), -1), ((0, 2, 1, 3), -1), ((0, 2, 3, 1), 1), ((0, 3, 1, 2), 1),
                ((0, 3, 2, 1), -1), ((1, 0, 2, 3), -1), ((1, 0, 3, 2), 1), ((1, 2, 0, 3), 1), ((1, 2, 3, 0), -1),
                ((1, 3, 0, 2), -1), ((1, 3, 2, 0), 1), ((2, 0, 1, 3), 1), ((2, 0, 3, 1), -1), ((2, 1, 0, 3), -1),
                ((2, 1, 3, 0), 1), ((2, 3, 0, 1), 1), ((2, 3, 1, 0), -1), ((3, 0, 1, 2), -1), ((3, 0, 2, 1), 1),
                ((3, 1, 0, 2), 1), ((3, 1, 2, 0), -1), ((3, 2, 0, 1), -1), ((3, 2, 1, 0), 1)]


def _poly_mul(p, q):
    out = [0] * (len(p) + len(q) - 1)
    for i, x in enumerate(p):
        if isinstance(x, int) and x == 0:
            continue
        for j, y in enumerate(q):
            if isinstance(y, int) and y == 0:
                continue
            out[i + j] = out[i + j] + x * y
    return out


def quartic(dq):
    entries = [[[-dq[i][k], 2 * ROTATION[i][k], 1 if i == k else 0] for k in range(4)] for i in range(4)]
    total = [0] * 9
    for perm, sign in PERMUTATIONS:
        term = [sign]
        for i in range(4):
            term = _poly_mul(term, entries[i][perm[i]])
        for k, v in enumerate(term):
            total[k] = total[k] + v
    return [total[2 * k] if not isinstance(total[2 * k], int) else arb(total[2 * k]) for k in range(5)]


def _is_series(x):
    return isinstance(x, arb_series)


def _coef(x, k):
    if not _is_series(x):
        return x if k == 0 else arb(0)
    c = x.coeffs()
    return c[k] if k < len(c) else arb(0)


def _series(x, u, length):
    return arb_series([x, u], prec=length) if u else x


def _dmat(chart, x, y, ux, uy, length):
    return quotient_matrix(chart(_series(x, ux, length), _series(y, uy, length))[0])


def _second_order(centre, gx, gy, hx, hy, hd, rx, ry):
    cx, cy = _coef(hx, 2), _coef(hy, 2)
    return (centre + _coef(gx, 1) * arb(0, rx) + _coef(gy, 1) * arb(0, ry) + cx * interval(0, rx * rx)
            + cy * interval(0, ry * ry) + (_coef(hd, 2) - cx - cy) * arb(0, rx * ry))


def _retighten(mat, tight, length):
    return [[arb_series([tight[i][k]] + [_coef(mat[i][k], j) for j in range(1, length)], prec=length)
             for k in range(4)] for i in range(4)]


class BoxExpansion:
    def __init__(self, chart, xlo, xhi, ylo, yhi):
        self.rx, self.ry = (fmpq(xhi) - fmpq(xlo)) / 2, (fmpq(yhi) - fmpq(ylo)) / 2
        xc, yc = arb((fmpq(xlo) + fmpq(xhi)) / 2), arb((fmpq(ylo) + fmpq(yhi)) / 2)
        x, y = interval(xlo, xhi), interval(ylo, yhi)
        self.dc = _dmat(chart, xc, yc, 0, 0, 1)
        self.gx, self.gy = _dmat(chart, xc, yc, 1, 0, 2), _dmat(chart, xc, yc, 0, 1, 2)
        self.hx, self.hy, self.hd = (_dmat(chart, x, y, 1, 0, 3), _dmat(chart, x, y, 0, 1, 3),
                                     _dmat(chart, x, y, 1, 1, 3))
        self.tight = [[_second_order(self.dc[i][k], self.gx[i][k], self.gy[i][k], self.hx[i][k], self.hy[i][k],
                                     self.hd[i][k], self.rx, self.ry) for k in range(4)] for i in range(4)]

    def along(self, which):
        return _retighten(getattr(self, which), self.tight, 3)


def enclose_quartic(chart, xlo, xhi, ylo, yhi):
    e = BoxExpansion(chart, xlo, xhi, ylo, yhi)
    centre = quartic(e.dc)
    gx, gy = quartic(e.gx), quartic(e.gy)
    hx, hy, hd = quartic(e.along("hx")), quartic(e.along("hy")), quartic(e.along("hd"))
    return [_second_order(centre[k], gx[k], gy[k], hx[k], hy[k], hd[k], e.rx, e.ry) for k in range(4)] + [arb(1)]


def quartic_discriminant(p):
    a0, a1, a2, a3 = (x / p[4] for x in p[:4])
    return (256 * a0**3 - 192 * a3 * a1 * a0**2 - 128 * a2**2 * a0**2 + 144 * a2 * a1**2 * a0 - 27 * a1**4
            + 144 * a3**2 * a2 * a0**2 - 6 * a3**2 * a1**2 * a0 - 80 * a3 * a2**2 * a1 * a0 + 18 * a3 * a2 * a1**3
            + 16 * a2**4 * a0 - 4 * a2**3 * a1**2 - 27 * a3**4 * a0**2 + 18 * a3**3 * a2 * a1 * a0
            - 4 * a3**3 * a1**3 - 4 * a3**2 * a2**3 * a0 + a3**2 * a2**2 * a1**2)


def plain_certificate(chart, xlo, xhi, ylo, yhi):
    p = enclose_quartic(chart, xlo, xhi, ylo, yhi)
    for k in range(4):
        if p[k] < 0:
            return f"p{k}<0"
    if quartic_discriminant(p) < 0:
        return "disc<0"
    return None


def taylor_certificate(chart, xlo, xhi, elo, ehi, sign):
    e = BoxExpansion(chart, xlo, xhi, elo, ehi)
    p = quartic(e.along("hy"))
    g, h = _coef(p[0], 2), _coef(p[1], 1)
    if g < 0:
        return "p0/e^2<0"
    if sign > 0 and h < 0:
        return "p1/e<0"
    if sign < 0 and h > 0:
        return "p1/e>0"
    return None
