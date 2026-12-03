from flint import arb

from ..kite import quartic
from .series import Expansion
from .taylor import TM


def projection(dx, dy, r2):
    return [[1 - 3 * dx * dx / r2, -3 * dx * dy / r2], [-3 * dx * dy / r2, 1 - 3 * dy * dy / r2]]


def linearization_matrix(pos, d2, s, w):
    zero, one = arb(0), arb(1)
    d = [[zero] * 8 for _ in range(8)]
    for i in range(4):
        d[2 * i][2 * i] = one
        d[2 * i + 1][2 * i + 1] = one
    for i in range(4):
        for j in range(4):
            if i == j:
                continue
            key = (min(i, j), max(i, j))
            dx, dy = pos[j][0] - pos[i][0], pos[j][1] - pos[i][1]
            p = projection(dx, dy, d2[key])
            c = w[j] * s[key]
            for r in range(2):
                for t in range(2):
                    v = c * p[r][t]
                    d[2 * i + r][2 * j + t] = v
                    d[2 * i + r][2 * i + t] = d[2 * i + r][2 * i + t] - v
    return d


def collision_linearization_matrix(pos, vertex, others, e, masses, r):
    zero, one = arb(0), arb(1)
    m_b, m_v = masses[len(others)], masses[len(others) + 1]
    full = {j: masses[k] for k, j in enumerate(others)}
    d = [[zero] * 8 for _ in range(8)]
    for i in range(4):
        d[2 * i][2 * i] = one
        d[2 * i + 1][2 * i + 1] = one
    pe = [[1 - 3 * e[0] * e[0], -3 * e[0] * e[1]], [-3 * e[0] * e[1], 1 - 3 * e[1] * e[1]]]
    for i in range(4):
        for j in range(4):
            if i == j:
                continue
            if {i, j} == {1, vertex}:
                c, p = (m_v if j == vertex else m_b), pe
            else:
                dx, dy = pos[j][0] - pos[i][0], pos[j][1] - pos[i][1]
                r2 = dx * dx + dy * dy
                inv3 = 1 / (r2 * r2.sqrt())
                if j == 1:
                    c = r * r * r * m_b * inv3
                elif j == vertex:
                    c = r * r * r * m_v * inv3
                else:
                    c = full[j] * inv3
                p = projection(dx, dy, r2)
            for rr in range(2):
                for t in range(2):
                    v = c * p[rr][t]
                    d[2 * i + rr][2 * j + t] = v
                    d[2 * i + rr][2 * i + t] = d[2 * i + rr][2 * i + t] - v
    return d


def quotient_rows(a, h, x, y):
    half = arb(1) / 2
    return [
        {0: 1, 4: -h / 2 - half, 5: -a / 2, 6: h / 2 - half, 7: a / 2},
        {1: 1, 4: a / 2, 5: -h / 2 - half, 6: -a / 2, 7: h / 2 - half},
        {2: 1, 4: -y / 2 - half, 5: -x / 2, 6: y / 2 - half, 7: x / 2},
        {3: 1, 4: x / 2, 5: -y / 2 - half, 6: -x / 2, 7: y / 2 - half},
    ]


def project(a, h, x, y, d):
    return [[sum((c * d[j][k] for j, c in row.items()), arb(0)) for k in range(4)] for row in quotient_rows(a, h, x, y)]


def reduced_quartic(a, h, x, y, pos, d2, s, w):
    return quartic(project(a, h, x, y, linearization_matrix(pos, d2, s, w)))


def value_range(x):
    while isinstance(x, Expansion):
        x = x.value()
    return x.range() if isinstance(x, TM) else arb(x) if isinstance(x, int) else x

