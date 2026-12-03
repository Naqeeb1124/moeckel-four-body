from math import factorial

from flint import arb, fmpq


def _is(x):
    return isinstance(x, Expansion)


def _same(a, b):
    return _is(b) and b.var is a.var


def _pow(x, n):
    out = 1
    for _ in range(n):
        out = out * x
    return out


class Expansion:
    __slots__ = ("var", "comps", "rem")

    def __init__(self, var, comps, rem):
        self.var = var
        self.comps = comps
        self.rem = rem

    @property
    def order(self):
        return len(self.comps)

    @classmethod
    def const(cls, var, order, value):
        return cls(var, [value] + [0] * (order - 1), 0)

    @classmethod
    def variable(cls, var, order):
        comps = [0] * order
        rem = 0
        if order >= 2:
            comps[1] = 1
        else:
            rem = 1
        return cls(var, comps, rem)

    def _lift(self, other):
        if _same(self, other):
            return other
        return Expansion.const(self.var, self.order, other)

    def value(self):
        total = self.rem
        for k in reversed(range(self.order)):
            total = total * self.var + self.comps[k]
        return total

    def __add__(self, other):
        other = self._lift(other)
        k = min(self.order, other.order)
        comps = [self.comps[i] + other.comps[i] for i in range(k)]
        rem = self._tail(k) + other._tail(k)
        return Expansion(self.var, comps, rem)

    __radd__ = __add__

    def _tail(self, k):
        total = self.rem
        for i in reversed(range(k, self.order)):
            total = total * self.var + self.comps[i]
        return total

    def __neg__(self):
        return Expansion(self.var, [-c for c in self.comps], -self.rem)

    def __sub__(self, other):
        return self + (-self._lift(other))

    def __rsub__(self, other):
        return self._lift(other) - self

    def __mul__(self, other):
        if not _same(self, other):
            return Expansion(self.var, [c * other for c in self.comps], self.rem * other)
        k = min(self.order, other.order)
        a, b = self.comps[:k], other.comps[:k]
        ra, rb = self._tail(k), other._tail(k)
        comps = [sum((a[i] * b[j - i] for i in range(j + 1)), 0) for j in range(k)]
        rem = 0
        for i in range(k):
            for j in range(k):
                if i + j >= k:
                    rem = rem + a[i] * b[j] * _pow(self.var, i + j - k)
        rem = rem + ra * other.value() + self._head_value(k) * rb
        return Expansion(self.var, comps, rem)

    __rmul__ = __mul__

    def _head_value(self, k):
        total = 0
        for i in reversed(range(k)):
            total = total * self.var + self.comps[i]
        return total

    def compose(self, derivs, bound):
        k = self.order
        u = Expansion(self.var, [0] + list(self.comps[1:]), self.rem)
        result = Expansion.const(self.var, k, derivs[0])
        power = Expansion.const(self.var, k, 1)
        for j in range(1, k):
            power = power * u
            result = result + power * derivs[j]
        power = power * u
        tail = Expansion(self.var, [0] * k, power._tail(k) * bound if k else power.rem * bound)
        return result + tail

    def shift(self, amount=1):
        return Expansion(self.var, list(self.comps[amount:]), self.rem) if amount < self.order else \
            Expansion(self.var, [], self._tail(amount) if amount == self.order else self.rem)

    def inv(self):
        return _apply(self, "inv")

    def sqrt(self):
        return _apply(self, "sqrt")

    def cos(self):
        return _apply(self, "cos")

    def sin(self):
        return _apply(self, "sin")

    def __truediv__(self, other):
        if not _same(self, other):
            return self * (1 / other)
        return self * other.inv()

    def __rtruediv__(self, other):
        return self.inv() * other

    def __radd_scalar__(self, other):
        return self + other

    def __pow__(self, n):
        out = Expansion.const(self.var, self.order, 1)
        for _ in range(n):
            out = out * self
        return out


def derivative_sequence(name, x, count):
    if name == "inv":
        ix = 1 / x
        out, p = [], ix
        for k in range(count):
            out.append(p if k % 2 == 0 else -p)
            p = p * ix
        return out
    if name == "sqrt":
        sx, ix = x.sqrt(), 1 / x
        out, p = [], sx
        for k in range(count):
            c = fmpq(1)
            for j in range(k):
                c *= fmpq(1, 2) - j
            out.append(p * arb(c / factorial(k)))
            p = p * ix
        return out
    cs, sn = x.cos(), x.sin()
    cycle = [cs, -sn, -cs, sn] if name == "cos" else [sn, cs, -sn, -cs]
    return [cycle[k % 4] * arb(fmpq(1, factorial(k))) for k in range(count)]


def _range(x):
    if _is(x):
        return _range(x.value())
    if hasattr(x, "range"):
        return x.range()
    return x


def _scalar(x):
    return arb(x) if isinstance(x, (int, fmpq)) else x


def _apply(e, name):
    k = e.order
    x0 = _scalar(e.comps[0])
    derivs = derivative_sequence(name, x0, k)
    hull = _scalar(_range(e.value())).union(_scalar(_range(x0)))
    top = derivative_sequence(name, hull, k + 1)[k]
    return e.compose(derivs, top)
