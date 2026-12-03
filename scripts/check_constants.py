import sympy as sp
from flint import arb, ctx

r3 = sp.sqrt(3)
t, z, s = sp.symbols("t z s", real=True)


def sign_surd(a, b):
    a, b = sp.Rational(a), sp.Rational(b)
    if a >= 0 and b >= 0:
        return 1 if (a, b) != (0, 0) else 0
    if a <= 0 and b <= 0:
        return -1
    lhs, rhs = a * a, 3 * b * b
    if a > 0:
        return 1 if lhs > rhs else -1
    return 1 if rhs > lhs else -1


def split_surd(x):
    x = sp.nsimplify(sp.expand(x), [r3])
    x = sp.expand(x)
    b = x.coeff(r3)
    a = sp.expand(x - b * r3)
    assert a.is_Rational and b.is_Rational, x
    return a, b


def rational_bracket(a, b, digits=6):
    lo3, hi3 = sp.Rational(17320508, 10 ** 7), sp.Rational(17320509, 10 ** 7)
    assert lo3 ** 2 < 3 < hi3 ** 2
    ends = sorted([a + b * lo3, a + b * hi3])
    q = sp.Rational(1, 10 ** digits)
    return sp.floor(ends[0] / q) * q, sp.ceiling(ends[1] / q) * q


print("=== Proposition (1+3)-gon ===")
e = (3 * r3 - 1) / (2 * (t + 1))
Psi = (t + 14) / (2 * (t + 1) ** 2)
u = sp.Rational(9, 2) * (sp.Rational(1, 2) + e + e ** 2 - Psi)
pW = (z ** 2 + (1 - 2 * e) * z + (sp.Rational(3, 2) + e) ** 2 - u) * (z ** 2 + z + sp.Rational(9, 4) - u) + u * e ** 2
pW = sp.expand(pW)
poly = sp.Poly(pW, z)
p3 = sp.simplify(poly.coeff_monomial(z ** 3))
print("p3 matches:", sp.simplify(p3 - (2 * t + 3 - 3 * r3) / (t + 1)) == 0)
p0 = poly.coeff_monomial(1)
print("p0 matches:", sp.simplify(p0 - (sp.Rational(3, 2) * (sp.Rational(3, 2) + e) - u) ** 2) == 0)
disc = sp.discriminant(pW, z)
Q4 = (t ** 4 + (2168 * r3 / 83 - sp.Rational(6200, 249)) * t ** 3
      + (sp.Rational(83146, 249) - 22916 * r3 / 83) * t ** 2
      + (6641 * r3 / 83 + sp.Rational(15840, 83)) * t
      - 6129 * r3 / 166 - sp.Rational(20673, 332))
claimed = -(84384 * r3 - 126096) * (t + 3 * r3) * Q4 / (t + 1) ** 10
diff = sp.expand(sp.cancel(sp.together(disc - claimed)) * (t + 1) ** 10)
diff = sp.expand(sp.radsimp(diff))
print("discriminant formula matches:", sp.simplify(diff) == 0)
print("sign of 84384*sqrt3 - 126096:", sign_surd(-126096, 84384))

Qs = sp.Poly(sp.expand(Q4.subs(t, 1 + s)), s)
cs = {k: split_surd(Qs.coeff_monomial(s ** k)) for k in range(5)}
assert cs[4] == (1, 0)
for k in (3, 2, 1, 0):
    a, b = cs[k]
    lo, hi = rational_bracket(a, b)
    print(f"c{k} = {a} + ({b})*sqrt3, sign {sign_surd(a, b)}, in [{float(lo)}, {float(hi)}]")
c3 = cs[3][0] + cs[3][1] * r3
c2 = cs[2][0] + cs[2][1] * r3
c1 = cs[1][0] + cs[1][1] * r3
D = split_surd(4 * c3 * c1 - c2 ** 2)
lo, hi = rational_bracket(*D)
print(f"4 c3 c1 - c2^2 = {D[0]} + ({D[1]})*sqrt3, sign {sign_surd(*D)}, in [{float(lo)}, {float(hi)}]")
tstar = (3 * r3 - 3) / 2
print("p3 < 0 threshold (3sqrt3-3)/2 > 1:", sign_surd(sp.Rational(-3, 2) - 1, sp.Rational(3, 2)) > 0)
tt = (64 + 27 * r3) / 83
print("p0 = 0 at t* = (64+27sqrt3)/83:", sp.simplify(p0.subs(t, tt)) == 0)
print("m* = t*/sqrt3 = (81+64sqrt3)/249:", sp.simplify(tt / r3 - (81 + 64 * r3) / 249) == 0)

print("=== Theorem ring ===")
ctx.prec = 200
pi = arb.pi()


def deg(d):
    return pi * d / 180


def f1(a):
    return -(a / 2).cos() / (4 * (a / 2).sin() ** 2) + a.sin()


def f2(a):
    return a.cos() + (1 + (a / 2).cos() ** 2) / (8 * (a / 2).sin() ** 3)


a109 = deg(109)
print("f''(109 deg) =", f2(a109).str(10, radius=True), "< -0.0157:", f2(a109) < arb("-0.0157"))
print("f''(60 deg) =", f2(deg(60)).str(10), "positive:", f2(deg(60)) > 0)
print("f'(90 deg) =", f1(deg(90)).str(15), "vs 1 - sqrt2/4 =", (1 - arb(2).sqrt() / 4).str(15))
print("f''(90 deg) =", f2(deg(90)).str(15), "vs 3sqrt2/8 =", (3 * arb(2).sqrt() / 8).str(15))
hlow = (4 * sp.sqrt(2) - 2) / 3
print("H lower bound (1 - sqrt2/4)/(3sqrt2/8) == (4sqrt2-2)/3:",
      sp.simplify((1 - sp.sqrt(2) / 4) / (3 * sp.sqrt(2) / 8) - hlow) == 0)
print("(4sqrt2-2)/3 > 1218/1000:", sp.Rational(1218, 1000) < hlow, " value", sp.N(hlow, 12))
num = deg(140).sin()
den = -deg(140).cos() - (1 + deg(70).cos() ** 2) / (8 * deg(70).sin() ** 3)
print("denominator |f''| lower bound at 140 deg:", den.str(12), "positive:", den > 0)
h3 = num / den
print("|H3| upper bound sin140/den =", h3.str(12), "<= 1.0753:", h3 <= arb("1.0753"))
print("margin H_big - |H3| >= ", (arb(2).sqrt() * 4 - 2) / 3 - h3)
print("360 - 2*109 > 140:", 360 - 2 * 109 > 140)
