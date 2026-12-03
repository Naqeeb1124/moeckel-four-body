import sympy as sp


def projection(x, y, r2):
    return sp.Matrix([[1 - 3 * x * x / r2, -3 * x * y / r2], [-3 * x * y / r2, 1 - 3 * y * y / r2]])


def main():
    a = sp.symbols("a", negative=True)
    s = sp.symbols("s", positive=True)
    b = (a * a - 1) / (2 * a)
    r1, r3 = sp.sqrt(a * a + 1), b - a
    r2 = -(a * a + 1) / (2 * a)
    assert sp.simplify(r2**2 - (b * b + 1)) == 0 and sp.simplify(r2 - r3) == 0

    f1 = r1**3 - r3**3
    k = r1**3 * r2**3 + r3**2 * (a * r2**3 - b * r1**3)
    m_b = -a * f1 * r2**3 * r3**2 / k
    assert sp.simplify(m_b - r3**3) == 0

    d = sp.zeros(8, 8)
    for i in range(4):
        d[2 * i:2 * i + 2, 2 * i:2 * i + 2] = sp.eye(2)
    blocks = {(0, 1): (1, sp.Matrix([[-2, 0], [0, 1]])),
              (2, 1): (r3**3 / r2**3, projection(-b, 1, b * b + 1)),
              (3, 1): (r3**3 / r2**3, projection(-b, -1, b * b + 1))}
    for (i, j), (w, p) in blocks.items():
        d[2 * i:2 * i + 2, 2 * j:2 * j + 2] = w * p
        d[2 * i:2 * i + 2, 2 * i:2 * i + 2] -= w * p
    half = sp.Rational(1, 2)
    proj = sp.Matrix([[1, 0, 0, 0, -half, -a / 2, -half, a / 2],
                      [0, 1, 0, 0, a / 2, -half, -a / 2, -half],
                      [0, 0, 1, 0, -half, -b / 2, -half, b / 2],
                      [0, 0, 0, 1, b / 2, -half, -b / 2, -half]])
    dq = sp.simplify(proj * d[:, 0:4])
    jq = sp.Matrix([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]])
    pw = sp.factor(sp.expand(sp.simplify((s**2 * sp.eye(4) + 2 * s * jq - dq).det())))
    print("quotient matrix at epsilon = 0:", dq)
    print("rank:", dq.rank(simplify=True))
    print("reduced characteristic polynomial (s^2 = z):", pw)
    assert dq.rank(simplify=True) == 2
    assert sp.simplify(pw - s**4 * (s**2 + 1) ** 2) == 0
    print("OK: p0 = O(eps^2), p1 = O(eps) along Gamma")


if __name__ == "__main__":
    main()
