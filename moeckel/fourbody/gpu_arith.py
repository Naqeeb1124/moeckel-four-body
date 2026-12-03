import math
from fractions import Fraction

import torch
from flint import arb, ctx

DTYPE = torch.float64
ROTATION = ((0, -1, 0, 0), (1, 0, 0, 0), (0, 0, 0, -1), (0, 0, 1, 0))
PERMUTATIONS = [((0, 1, 2, 3), 1), ((0, 1, 3, 2), -1), ((0, 2, 1, 3), -1), ((0, 2, 3, 1), 1), ((0, 3, 1, 2), 1),
                ((0, 3, 2, 1), -1), ((1, 0, 2, 3), -1), ((1, 0, 3, 2), 1), ((1, 2, 0, 3), 1), ((1, 2, 3, 0), -1),
                ((1, 3, 0, 2), -1), ((1, 3, 2, 0), 1), ((2, 0, 1, 3), 1), ((2, 0, 3, 1), -1), ((2, 1, 0, 3), -1),
                ((2, 1, 3, 0), 1), ((2, 3, 0, 1), 1), ((2, 3, 1, 0), -1), ((3, 0, 1, 2), -1), ((3, 0, 2, 1), 1),
                ((3, 1, 0, 2), 1), ((3, 1, 2, 0), -1), ((3, 2, 0, 1), -1), ((3, 2, 1, 0), 1)]
TRIG_PREC = 128

VERDICTS = ["open", "domain", "edges", "dziobek", "p1-zone", "no-cc", "outside", "p0<0", "p1<0", "p2<0", "p3<0",
            "disc<0", "zone-S", "zone-C"]
CODE = {name: k for k, name in enumerate(VERDICTS)}


class Context:
    def __init__(self, device=None):
        self._device = device
        self._inf = None

    @property
    def device(self):
        if self._device is None:
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        return self._device

    @property
    def neg_inf(self):
        return self._infs()[0]

    @property
    def pos_inf(self):
        return self._infs()[1]

    def _infs(self):
        if self._inf is None:
            self._inf = (torch.tensor(-math.inf, dtype=DTYPE, device=self.device),
                         torch.tensor(math.inf, dtype=DTYPE, device=self.device))
        return self._inf


CTX = Context()


def down(t):
    return torch.nextafter(t, CTX.neg_inf)


def up(t):
    return torch.nextafter(t, CTX.pos_inf)


def iv(lo, hi):
    return torch.stack((lo, hi))


def iadd(x, y):
    return iv(down(x[0] + y[0]), up(x[1] + y[1]))


def isub(x, y):
    return iv(down(x[0] - y[1]), up(x[1] - y[0]))


def ineg(x):
    return iv(-x[1], -x[0])


def imul(x, y):
    a, b, c, d = torch.broadcast_tensors(x[0], x[1], y[0], y[1])
    p = torch.stack((a * c, a * d, b * c, b * d))
    return iv(down(torch.amin(p, 0)), up(torch.amax(p, 0)))


def isq(x):
    a2, b2 = x[0] * x[0], x[1] * x[1]
    lo = torch.where((x[0] <= 0) & (x[1] >= 0), torch.zeros_like(a2), torch.minimum(a2, b2))
    return iv(down(lo).clamp_min(0), up(torch.maximum(a2, b2)))


def iinv(x):
    ok = (x[0] > 0) | (x[1] < 0)
    lo = torch.where(ok, down(1 / x[1]), CTX.neg_inf)
    hi = torch.where(ok, up(1 / x[0]), CTX.pos_inf)
    return iv(lo, hi)


def isqrt(x):
    return iv(down(torch.sqrt(x[0].clamp_min(0))).clamp_min(0), up(torch.sqrt(x[1])))


def point(t):
    return iv(t, t)


def finite(x):
    return torch.isfinite(x[0]) & torch.isfinite(x[1])


def exact_value(x):
    if not x.is_exact():
        raise ValueError("inexact endpoint")
    man, exp = x.man_exp()
    return Fraction(int(man)) * Fraction(2) ** int(exp)


def outward_double(ball):
    lo, hi = exact_value(ball.lower()), exact_value(ball.upper())
    lo_d, hi_d = float(lo), float(hi)
    if Fraction(lo_d) > lo:
        lo_d = math.nextafter(lo_d, -math.inf)
    if Fraction(hi_d) < hi:
        hi_d = math.nextafter(hi_d, math.inf)
    return lo_d, hi_d


def sin_cos_point(u0):
    values = u0.detach().reshape(-1).cpu().tolist()
    bounds = []
    old = ctx.prec
    ctx.prec = TRIG_PREC
    try:
        for x in values:
            if math.isfinite(x):
                s, c = arb(x).sin_cos()
                bounds.append(outward_double(s) + outward_double(c))
            else:
                bounds.append((math.nan,) * 4)
    finally:
        ctx.prec = old
    t = torch.tensor(bounds, dtype=DTYPE).reshape(len(values), 4).T.to(u0.device).reshape((4,) + tuple(u0.shape))
    return iv(t[0], t[1]), iv(t[2], t[3])


class MV:
    __slots__ = ("t",)
    radius = None

    def __init__(self, t):
        self.t = t

    @classmethod
    def var(cls, centre, rad, index, dim):
        n = centre.shape[0]
        t = torch.zeros((2, dim + 2, n), dtype=DTYPE, device=CTX.device)
        t[:, 0] = centre
        t[:, 1 + index] = 1
        return cls(t)

    @classmethod
    def const(cls, lo, hi, like):
        t = torch.zeros_like(like.t)
        t[0, 0] = lo
        t[1, 0] = hi
        return cls(t)

    @property
    def c(self):
        return self.t[:, 0]

    @property
    def a(self):
        return self.t[:, 1:-1]

    @property
    def r(self):
        return self.t[:, -1]

    @staticmethod
    def _pack(c, a, r):
        return MV(torch.cat((c[:, None], a, r[:, None]), 1))

    def bound(self):
        mag = torch.maximum(self.a[0].abs(), self.a[1].abs())
        prod = up(mag * MV.radius[1])
        acc = prod[0]
        for i in range(1, prod.shape[0]):
            acc = up(acc + prod[i])
        return acc

    def poly(self):
        b = self.bound()
        return iadd(self.c, iv(-b, b))

    def rng(self):
        acc = self.c
        prod = imul(self.a, MV.radius)
        for i in range(prod.shape[1]):
            acc = iadd(acc, prod[:, i])
        return iadd(acc, self.r)

    def _scalar(self, k):
        return torch.tensor([k, k], dtype=DTYPE, device=CTX.device).view(2, 1, 1)

    def __add__(self, o):
        if isinstance(o, MV):
            return MV(iadd(self.t, o.t))
        k = float(o)
        if k == 0:
            return self
        t = self.t.clone()
        t[0, 0] = down(t[0, 0] + k)
        t[1, 0] = up(t[1, 0] + k)
        return MV(t)

    __radd__ = __add__

    def __neg__(self):
        return MV(ineg(self.t))

    def __sub__(self, o):
        if isinstance(o, MV):
            return MV(isub(self.t, o.t))
        return self + (-float(o))

    def __rsub__(self, o):
        return (-self) + o

    def __mul__(self, o):
        if not isinstance(o, MV):
            k = float(o)
            if k == 1:
                return self
            return MV(imul(self.t, self._scalar(k)))
        c1, a1, r1, c2, a2, r2 = self.c, self.a, self.r, o.c, o.a, o.r
        c = imul(c1, c2)
        a = iadd(imul(c1[:, None], a2), imul(c2[:, None], a1))
        b1, b2 = self.bound(), o.bound()
        q = up(b1 * b2)
        p1 = iadd(c1, iv(-b1, b1))
        p2 = iadd(c2, iv(-b2, b2))
        r = iadd(iadd(iv(-q, q), imul(r1, p2)), iadd(imul(r2, p1), imul(r1, r2)))
        return MV._pack(c, a, r)

    __rmul__ = __mul__

    def square(self):
        c, a, r = self.c, self.a, self.r
        b = self.bound()
        two = point(torch.full_like(c[0], 2.0))
        cn = isq(c)
        an = imul(imul(c, two)[:, None], a)
        p = iadd(c, iv(-b, b))
        rn = iadd(iadd(iv(torch.zeros_like(b), up(b * b)), imul(imul(r, p), two)), isq(r))
        return MV._pack(cn, an, rn)

    def scale(self, s):
        return MV(imul(self.t, point(s)[:, None]))

    def _times_interval(self, k):
        return MV(imul(self.t, k[:, None]))

    def _apply(self, g0, g1, g2half):
        u0 = 0.5 * (self.c[0] + self.c[1])
        delta = self - MV.const(u0, u0, self)
        dr = delta.rng()
        lin = delta._times_interval(g1)
        t = lin.t.clone()
        t[:, 0] = iadd(t[:, 0], g0)
        t[:, -1] = iadd(t[:, -1], imul(g2half, isq(dr)))
        return MV(t), u0

    def inv(self):
        u0 = 0.5 * (self.c[0] + self.c[1])
        rng = self.rng()
        i0 = iinv(point(u0))
        g1 = ineg(isq(i0))
        iu = iinv(rng)
        g2 = imul(iu, isq(iu))
        return self._apply(i0, g1, g2)[0]

    def __truediv__(self, o):
        if not isinstance(o, MV):
            k = float(o)
            m, e = math.frexp(k)
            if abs(m) != 0.5:
                raise ValueError(k)
            return self * (1.0 / k)
        return self * o.inv()

    def __rtruediv__(self, o):
        return self.inv() * o

    def sqrt(self):
        u0 = 0.5 * (self.c[0] + self.c[1])
        rng = self.rng()
        s0 = isqrt(point(u0))
        g1 = imul(iinv(s0), point(torch.full_like(u0, 0.5)))
        g2 = ineg(imul(iinv(imul(rng, isqrt(rng))), point(torch.full_like(u0, 0.125))))
        return self._apply(s0, g1, g2)[0]

    def cos(self):
        u0 = 0.5 * (self.c[0] + self.c[1])
        half = iv(torch.full_like(u0, -0.5), torch.full_like(u0, 0.5))
        s0, c0 = sin_cos_point(u0)
        return self._apply(c0, ineg(s0), half)[0]

    def sin(self):
        u0 = 0.5 * (self.c[0] + self.c[1])
        half = iv(torch.full_like(u0, -0.5), torch.full_like(u0, 0.5))
        s0, c0 = sin_cos_point(u0)
        return self._apply(s0, c0, half)[0]

    def mid(self):
        return 0.5 * (self.c[0] + self.c[1])

    def average(self, index):
        t = self.t.clone()
        a = t[:, 1 + index]
        centre = 0.5 * (a[0] + a[1])
        spread = up(torch.maximum(up(a[1] - centre), up(centre - a[0])))
        extra = up(up(spread * MV.radius[1, index]) * 0.5)
        t[:, 1 + index] = 0
        t[:, -1] = iadd(t[:, -1], iv(-extra, extra))
        return MV(t)


def neg(x):
    r = x.rng() if hasattr(x, "rng") else x
    return finite(r) & (r[1] < 0)


def pos(x):
    r = x.rng() if hasattr(x, "rng") else x
    return finite(r) & (r[0] > 0)


def nonzero(x):
    r = x.rng() if hasattr(x, "rng") else x
    return finite(r) & ((r[0] > 0) | (r[1] < 0))


def sqrt3_interval():
    s = torch.tensor(math.sqrt(3.0), dtype=DTYPE, device=CTX.device)
    return down(s), up(s)


def poly_mul(p, q):
    out = [0] * (len(p) + len(q) - 1)
    for i, x in enumerate(p):
        if isinstance(x, int) and x == 0:
            continue
        for j, y in enumerate(q):
            if isinstance(y, int) and y == 0:
                continue
            if isinstance(x, int) and isinstance(y, int):
                term = x * y
            elif isinstance(x, int):
                term = y * x
            else:
                term = x * y
            out[i + j] = term if isinstance(out[i + j], int) and out[i + j] == 0 else out[i + j] + term
    return out


def quartic(dq):
    entries = [[[-dq[i][k], 2 * ROTATION[i][k], 1 if i == k else 0] for k in range(4)] for i in range(4)]
    total = [0] * 9
    for perm, sign in PERMUTATIONS:
        term = [sign]
        for i in range(4):
            term = poly_mul(term, entries[i][perm[i]])
        for k, v in enumerate(term):
            if isinstance(v, int) and v == 0:
                continue
            total[k] = v if isinstance(total[k], int) and total[k] == 0 else total[k] + v
    return [total[2 * k] for k in range(5)]


def discriminant(p):
    a0, a1, a2, a3 = p[:4]
    return (256 * a0 * a0 * a0 - 192 * a3 * a1 * a0 * a0 - 128 * a2 * a2 * a0 * a0 + 144 * a2 * a1 * a1 * a0
            - 27 * a1 * a1 * a1 * a1 + 144 * a3 * a3 * a2 * a0 * a0 - 6 * a3 * a3 * a1 * a1 * a0
            - 80 * a3 * a2 * a2 * a1 * a0 + 18 * a3 * a2 * a1 * a1 * a1 + 16 * a2 * a2 * a2 * a2 * a0
            - 4 * a2 * a2 * a2 * a1 * a1 - 27 * a3 * a3 * a3 * a3 * a0 * a0 + 18 * a3 * a3 * a3 * a2 * a1 * a0
            - 4 * a3 * a3 * a3 * a1 * a1 * a1 - 4 * a3 * a3 * a2 * a2 * a2 * a0 + a3 * a3 * a2 * a2 * a1 * a1)


class MV2:
    __slots__ = ("t",)
    radius = None
    dim = None
    pairs = None

    def __init__(self, t):
        self.t = t

    @classmethod
    def setup(cls, dim):
        cls.dim = dim
        cls.pairs = [(i, j) for i in range(dim) for j in range(i, dim)]

    @classmethod
    def size(cls):
        return 2 + cls.dim + len(cls.pairs)

    @classmethod
    def var(cls, centre, rad, index, dim):
        if cls.dim != dim:
            cls.setup(dim)
        n = centre.shape[0]
        t = torch.zeros((2, cls.size(), n), dtype=DTYPE, device=CTX.device)
        t[:, 0] = centre
        t[:, 1 + index] = 1
        return cls(t)

    @classmethod
    def const(cls, lo, hi, like):
        t = torch.zeros_like(like.t)
        t[0, 0] = lo
        t[1, 0] = hi
        return cls(t)

    @property
    def c(self):
        return self.t[:, 0]

    @property
    def a(self):
        return self.t[:, 1:1 + MV2.dim]

    @property
    def b(self):
        return self.t[:, 1 + MV2.dim:-1]

    @property
    def r(self):
        return self.t[:, -1]

    @staticmethod
    def _pack(c, a, b, r):
        return MV2(torch.cat((c[:, None], a, b, r[:, None]), 1))

    @staticmethod
    def _monomial_ranges():
        rad = MV2.radius[1]
        out = []
        for i, j in MV2.pairs:
            if i == j:
                sq = up(rad[i] * rad[i])
                out.append(iv(torch.zeros_like(sq), sq))
            else:
                m = up(rad[i] * rad[j])
                out.append(iv(-m, m))
        return torch.stack(out, 1)

    @staticmethod
    def _mag(x):
        return torch.maximum(x[0].abs(), x[1].abs())

    def lin_bound(self):
        prod = up(MV2._mag(self.a) * MV2.radius[1])
        acc = prod[0]
        for i in range(1, prod.shape[0]):
            acc = up(acc + prod[i])
        return acc

    def quad_bound(self):
        rad = MV2.radius[1]
        mag = MV2._mag(self.b)
        acc = torch.zeros_like(mag[0])
        for k, (i, j) in enumerate(MV2.pairs):
            acc = up(acc + up(mag[k] * up(rad[i] * rad[j])))
        return acc

    def poly(self):
        b = up(self.lin_bound() + self.quad_bound())
        return iadd(self.c, iv(-b, b))

    def rng(self):
        acc = self.c
        lin = imul(self.a, MV2.radius)
        for i in range(lin.shape[1]):
            acc = iadd(acc, lin[:, i])
        quad = imul(self.b, MV2._monomial_ranges())
        for k in range(quad.shape[1]):
            acc = iadd(acc, quad[:, k])
        return iadd(acc, self.r)

    def _scalar(self, k):
        return torch.tensor([k, k], dtype=DTYPE, device=CTX.device).view(2, 1, 1)

    def __add__(self, o):
        if isinstance(o, MV2):
            return MV2(iadd(self.t, o.t))
        k = float(o)
        if k == 0:
            return self
        t = self.t.clone()
        t[0, 0] = down(t[0, 0] + k)
        t[1, 0] = up(t[1, 0] + k)
        return MV2(t)

    __radd__ = __add__

    def __neg__(self):
        return MV2(ineg(self.t))

    def __sub__(self, o):
        if isinstance(o, MV2):
            return MV2(isub(self.t, o.t))
        return self + (-float(o))

    def __rsub__(self, o):
        return (-self) + o

    def _cross_quad(self, o):
        a1, a2 = self.a, o.a
        out = []
        for i, j in MV2.pairs:
            if i == j:
                out.append(imul(a1[:, i], a2[:, i]))
            else:
                out.append(iadd(imul(a1[:, i], a2[:, j]), imul(a1[:, j], a2[:, i])))
        return torch.stack(out, 1)

    def __mul__(self, o):
        if not isinstance(o, MV2):
            k = float(o)
            if k == 1:
                return self
            return MV2(imul(self.t, self._scalar(k)))
        c1, c2 = self.c, o.c
        c = imul(c1, c2)
        a = iadd(imul(c1[:, None], o.a), imul(c2[:, None], self.a))
        b = iadd(iadd(imul(c1[:, None], o.b), imul(c2[:, None], self.b)), self._cross_quad(o))
        l1, l2 = self.lin_bound(), o.lin_bound()
        q1, q2 = self.quad_bound(), o.quad_bound()
        cub = up(up(up(l1 * q2) + up(q1 * l2)) + up(q1 * q2))
        p1, p2 = self.poly(), o.poly()
        r = iadd(iadd(iv(-cub, cub), imul(self.r, p2)), iadd(imul(o.r, p1), imul(self.r, o.r)))
        return MV2._pack(c, a, b, r)

    __rmul__ = __mul__

    def square(self):
        return self * self

    def scale(self, s):
        return MV2(imul(self.t, point(s)[:, None]))

    def _times_interval(self, k):
        return MV2(imul(self.t, k[:, None]))

    def _apply(self, g0, g1, g2half, g3sixth):
        u0 = 0.5 * (self.c[0] + self.c[1])
        delta = self - MV2.const(u0, u0, self)
        dr = delta.rng()
        out = delta._times_interval(g1) + (delta * delta)._times_interval(g2half)
        t = out.t.clone()
        t[:, 0] = iadd(t[:, 0], g0)
        cube = imul(isq(dr), dr)
        t[:, -1] = iadd(t[:, -1], imul(g3sixth, cube))
        return MV2(t)

    def _u0(self):
        return 0.5 * (self.c[0] + self.c[1])

    def inv(self):
        u0 = self._u0()
        i0 = iinv(point(u0))
        i2 = isq(i0)
        g1 = ineg(i2)
        g2 = imul(i2, i0)
        iu = iinv(self.rng())
        iu2 = isq(iu)
        g3 = ineg(isq(iu2))
        return self._apply(i0, g1, g2, g3)

    def __truediv__(self, o):
        if not isinstance(o, MV2):
            k = float(o)
            m, e = math.frexp(k)
            if abs(m) != 0.5:
                raise ValueError(k)
            return self * (1.0 / k)
        return self * o.inv()

    def __rtruediv__(self, o):
        return self.inv() * o

    def sqrt(self):
        u0 = self._u0()
        s0 = isqrt(point(u0))
        i0 = iinv(point(u0))
        half = point(torch.full_like(u0, 0.5))
        g1 = imul(imul(s0, i0), half)
        g2 = ineg(imul(imul(g1, i0), point(torch.full_like(u0, 0.25))))
        rng = self.rng()
        sr = isqrt(rng)
        ir = iinv(rng)
        g3 = imul(imul(sr, imul(isq(ir), ir)), point(torch.full_like(u0, 0.0625)))
        return self._apply(s0, g1, g2, g3)

    def _trig(self):
        u0 = self._u0()
        half = point(torch.full_like(u0, 0.5))
        sixth = iv(torch.full_like(u0, -1.0 / 6 - 2.0 ** -50), torch.full_like(u0, 1.0 / 6 + 2.0 ** -50))
        s0, c0 = sin_cos_point(u0)
        return half, sixth, s0, c0

    def cos(self):
        half, sixth, s0, c0 = self._trig()
        return self._apply(c0, ineg(s0), ineg(imul(c0, half)), sixth)

    def sin(self):
        half, sixth, s0, c0 = self._trig()
        return self._apply(s0, c0, ineg(imul(s0, half)), sixth)

    def mid(self):
        return 0.5 * (self.c[0] + self.c[1])

    def average(self, index):
        t = self.t.clone()
        rad = MV2.radius[1, index]
        a = t[:, 1 + index]
        ca = 0.5 * (a[0] + a[1])
        sa = up(torch.maximum(up(a[1] - ca), up(ca - a[0])))
        ea = up(up(sa * rad) * 0.5)
        t[:, 0] = iadd(t[:, 0], iv(-ea, ea))
        t[:, 1 + index] = 0
        third = iv(torch.full_like(rad, 1.0 / 3 - 2.0 ** -50), torch.full_like(rad, 1.0 / 3 + 2.0 ** -50))
        r2 = up(rad * rad)
        for k, (i, j) in enumerate(MV2.pairs):
            col = 1 + MV2.dim + k
            if i == index and j == index:
                t[:, 0] = iadd(t[:, 0], imul(t[:, col], imul(iv(torch.zeros_like(r2), r2), third)))
                t[:, col] = 0
            elif i == index or j == index:
                other = j if i == index else i
                bc = t[:, col]
                cb = 0.5 * (bc[0] + bc[1])
                sb = up(torch.maximum(up(bc[1] - cb), up(cb - bc[0])))
                eb = up(up(sb * rad) * 0.5)
                t[:, 1 + other] = iadd(t[:, 1 + other], iv(-eb, eb))
                t[:, col] = 0
        return MV2(t)
