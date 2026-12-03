from itertools import combinations

from flint import arb

VERTICES = {0: None, 2: (0, 1), 3: (0, -1)}


def positions(a, h, x, y):
    one = arb(1)
    return [(a, h), (x, y), (arb(0), one), (arb(0), -one)]


def pair_geometry(pos):
    d2, s = {}, {}
    for i, j in combinations(range(4), 2):
        dx, dy = pos[j][0] - pos[i][0], pos[j][1] - pos[i][1]
        r2 = dx * dx + dy * dy
        d2[i, j] = r2
        s[i, j] = 1 / (r2 * r2.sqrt())
    return d2, s


def pair(table, i, j):
    return table[min(i, j), max(i, j)]


def cross(o, p, q):
    return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])


def cartesian(a, h, x, y):
    return a, h, x, y


def circumcentre_x(a, h):
    return (a * a + h * h - 1) / (2 * a)


def polar(a, h, phi, rho):
    x0 = circumcentre_x(a, h)
    return a, h, x0 + rho * phi.cos(), rho * phi.sin()


def p1_curve(psi, phi, eta, tau):
    rt = arb(3).sqrt()
    cp, sp, cf, sf = psi.cos(), psi.sin(), phi.cos(), phi.sin()
    a = -rt + eta * cp
    h = eta * sp
    x0 = (a * a + h * h - 1) / (2 * a)
    x = x0 + tau * eta * cf
    y = tau * eta * sf
    dx0 = (a * a - h * h + 1) / (2 * a * a) * cp + h / a * sp
    velocity = [(cp, sp), (dx0 + tau * cf, tau * sf), (arb(0), arb(0)), (arb(0), arb(0))]
    return (a, h, x, y), velocity


def collision_position(vertex, a, h, theta, r):
    corner = (a, h) if vertex == 0 else (arb(VERTICES[vertex][0]), arb(VERTICES[vertex][1]))
    return corner, (corner[0] + r * theta.cos(), corner[1] + r * theta.sin())
