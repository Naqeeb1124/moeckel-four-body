from itertools import product
from math import factorial

from flint import arb, arb_series, fmpq

SCALARS = (arb, arb_series, int, float, fmpq)


def _is_series(x):
    return isinstance(x, arb_series)


def _sym(x):
    if _is_series(x):
        return arb_series([arb(0, c.abs_upper()) for c in x.coeffs()], prec=x.prec)
    return arb(0, x.abs_upper())


def _const_part(x):
    if _is_series(x):
        c = x.coeffs()
        return c[0] if c else arb(0)
    return x


def _inv(c):
    return c.inv() if _is_series(c) else 1 / c


def _binom_half(k):
    out = fmpq(1)
    for j in range(k):
        out *= (fmpq(1, 2) - j)
    return out / factorial(k)


def _derivatives(name, c, count):
    if name == "inv":
        ic = _inv(c)
        out, p = [], ic
        for k in range(count):
            out.append(p if k % 2 == 0 else -p)
            p = p * ic
        return out
    if name == "sqrt":
        sc = c.sqrt()
        ic = _inv(c)
        out, p = [], sc
        for k in range(count):
            out.append(p * arb(_binom_half(k)))
            p = p * ic
        return out
    cs, sn = c.cos(), c.sin()
    cycle = [cs, -sn, -cs, sn] if name == "cos" else [sn, cs, -sn, -cs]
    return [cycle[k % 4] * arb(fmpq(1, factorial(k))) for k in range(count)]


class Space:
    def __init__(self, radii, caps, total):
        self.n = len(radii)
        self.radii = [arb(fmpq(r)) for r in radii]
        self.caps = caps
        self.total = total
        self.allowed = {m for m in product(*[range(c + 1) for c in caps]) if sum(m) <= total}
        self._bounds = {}

    def bound(self, mono):
        b = self._bounds.get(mono)
        if b is None:
            b = arb(1)
            for e, r in zip(mono, self.radii):
                for _ in range(e):
                    b = b * r
            if any(e % 2 for e in mono):
                b = arb(0, b)
            elif any(mono):
                b = b / 2 + arb(0, b / 2)
            self._bounds[mono] = b
        return b

    def zero(self):
        return (0,) * self.n


class TM:
    __slots__ = ("space", "c", "rem")

    def __init__(self, space, coeffs, rem=None):
        self.space = space
        self.c = coeffs
        self.rem = rem if rem is not None else arb(0)

    @classmethod
    def const(cls, space, value):
        return cls(space, {space.zero(): value if isinstance(value, (arb, arb_series)) else arb(value)})

    @classmethod
    def var(cls, space, index, centre):
        unit = tuple(1 if k == index else 0 for k in range(space.n))
        return cls(space, {space.zero(): arb(centre), unit: arb(1)})

    def _lift(self, other):
        return other if isinstance(other, TM) else TM.const(self.space, other)

    def poly_range(self):
        total = arb(0)
        for mono, v in self.c.items():
            total = total + (v * self.space.bound(mono) if any(mono) else v)
        return total

    def range(self):
        return self.poly_range() + self.rem

    def __add__(self, other):
        if not isinstance(other, (TM,) + SCALARS):
            return NotImplemented
        other = self._lift(other)
        out = dict(self.c)
        for m, v in other.c.items():
            out[m] = out[m] + v if m in out else v
        return TM(self.space, out, self.rem + other.rem)

    __radd__ = __add__

    def __neg__(self):
        return TM(self.space, {m: -v for m, v in self.c.items()}, -self.rem)

    def __sub__(self, other):
        if not isinstance(other, (TM,) + SCALARS):
            return NotImplemented
        return self + (-self._lift(other))

    def __rsub__(self, other):
        if not isinstance(other, (TM,) + SCALARS):
            return NotImplemented
        return self._lift(other) - self

    def __mul__(self, other):
        if not isinstance(other, (TM,) + SCALARS):
            return NotImplemented
        if not isinstance(other, TM):
            v = other if isinstance(other, (arb, arb_series)) else arb(other)
            return TM(self.space, {m: c * v for m, c in self.c.items()}, self.rem * v)
        sp = self.space
        out, dropped = {}, arb(0)
        for m1, v1 in self.c.items():
            for m2, v2 in other.c.items():
                m = tuple(a + b for a, b in zip(m1, m2))
                if m in sp.allowed:
                    out[m] = out[m] + v1 * v2 if m in out else v1 * v2
                else:
                    dropped = dropped + v1 * v2 * sp.bound(m)
        rem = dropped + self.rem * other.poly_range() + other.rem * self.poly_range() + self.rem * other.rem
        return TM(sp, out, _sym(rem))

    __rmul__ = __mul__

    def _apply(self, name):
        sp = self.space
        c0 = self.c.get(sp.zero(), arb(0))
        y = self - c0
        yr = y.range()
        n = sp.total
        coeffs = _derivatives(name, c0, n + 1)
        top = _derivatives(name, c0 + yr, n + 2)[n + 1]
        result = TM.const(sp, coeffs[0])
        power = TM.const(sp, 1)
        for k in range(1, n + 1):
            power = power * y
            result = result + power * coeffs[k]
        tail = top
        for _ in range(n + 1):
            tail = tail * yr
        return TM(sp, result.c, result.rem + _sym(tail))

    def inv(self):
        return self._apply("inv")

    def __truediv__(self, other):
        if not isinstance(other, (TM,) + SCALARS):
            return NotImplemented
        if not isinstance(other, TM):
            return self * _inv(other if isinstance(other, (arb, arb_series)) else arb(other))
        return self * other.inv()

    def __rtruediv__(self, other):
        if not isinstance(other, (TM,) + SCALARS):
            return NotImplemented
        return self.inv() * other

    def sqrt(self):
        return self._apply("sqrt")

    def cos(self):
        return self._apply("cos")

    def sin(self):
        return self._apply("sin")

    def __pow__(self, k):
        out = TM.const(self.space, 1)
        for _ in range(k):
            out = out * self
        return out

    def average(self, index):
        r = self.space.radii[index]
        out = {}
        for m, v in self.c.items():
            k = m[index]
            if k % 2:
                continue
            w = v
            for _ in range(k):
                w = w * r
            w = w / (k + 1)
            m0 = m[:index] + (0,) + m[index + 1:]
            out[m0] = out[m0] + w if m0 in out else w
        return TM(self.space, out, self.rem)

    def mid_float(self):
        return float(_const_part(self.c.get(self.space.zero(), arb(0))).mid())
