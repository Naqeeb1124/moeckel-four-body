from itertools import combinations

import numpy as np
from flint import arb, fmpq

from .configuration import collision_position, pair, positions
from .series import Expansion
from .taylor import TM


def cc_rows(pos, s):
    rows, rhs = [], []
    for i in range(4):
        for c in range(2):
            row = [arb(0) if i == j else (pos[j][c] - pos[i][c]) * pair(s, i, j) for j in range(4)]
            row += [arb(-1), arb(0)] if c == 0 else [arb(0), arb(-1)]
            rows.append(row)
            rhs.append(-pos[i][c])
    return rows, rhs


def best_rows(a, h, x, y):
    pos = [(a, h), (x, y), (0.0, 1.0), (0.0, -1.0)]
    m = np.zeros((8, 6))
    for i in range(4):
        for c in range(2):
            for j in range(4):
                if i != j:
                    d = np.subtract(pos[j], pos[i])
                    m[2 * i + c, j] = d[c] / np.linalg.norm(d) ** 3
            m[2 * i + c, 4 + c] = -1.0
    return max(combinations(range(8), 6), key=lambda rows: np.linalg.svd(m[list(rows)], compute_uv=False)[-1])


def centre_value(x):
    while isinstance(x, Expansion):
        x = x.comps[0] if x.comps else x.rem
    if isinstance(x, TM):
        return x.mid_float()
    if isinstance(x, (int, fmpq)):
        return float(x)
    return float(x.mid())


def centre_matrix(rows):
    return np.array([[centre_value(e) for e in row] for row in rows])


def best_square_rows(rows, size):
    m = centre_matrix(rows)
    return max(combinations(range(len(rows)), size), key=lambda rs: np.linalg.svd(m[list(rs)], compute_uv=False)[-1])


def solve_taylor(mat, rhs):
    n = len(mat)
    r = np.linalg.inv(centre_matrix(mat))
    rm = [[arb(float(v)) for v in row] for row in r]
    a = [[sum((rm[i][j] * mat[j][k] for j in range(n)), arb(0)) for k in range(n)] for i in range(n)]
    b = [sum((rm[i][j] * rhs[j] for j in range(n)), arb(0)) for i in range(n)]
    for col in range(n):
        inv = a[col][col].inv()
        for row in range(col + 1, n):
            f = a[row][col] * inv
            for k in range(col + 1, n):
                a[row][k] = a[row][k] - f * a[col][k]
            b[row] = b[row] - f * b[col]
    out = [None] * n
    for row in reversed(range(n)):
        acc = b[row]
        for k in range(row + 1, n):
            acc = acc - a[row][k] * out[k]
        out[row] = acc / a[row][row]
    return out


def solve_series(mat, rhs):
    n = len(mat)
    r = np.linalg.inv(centre_matrix(mat))
    rm = [[arb(float(v)) for v in row] for row in r]
    a = [[sum((mat[j][k] * rm[i][j] for j in range(n)), 0) for k in range(n)] for i in range(n)]
    b = [sum((rhs[j] * rm[i][j] for j in range(n)), 0) for i in range(n)]
    for col in range(n):
        inv = 1 / a[col][col]
        for row in range(col + 1, n):
            f = a[row][col] * inv
            for k in range(col + 1, n):
                a[row][k] = a[row][k] - f * a[col][k]
            b[row] = b[row] - f * b[col]
    out = [None] * n
    for row in reversed(range(n)):
        acc = b[row]
        for k in range(row + 1, n):
            acc = acc - a[row][k] * out[k]
        out[row] = acc / a[row][row]
    return out


def solve_overdetermined(rows, rhs, solver, used=None):
    size = len(rows[0])
    used = used if used is not None else best_square_rows(rows, size)
    v = solver([rows[i] for i in used], [rhs[i] for i in used])
    residual = [sum((rows[i][k] * v[k] for k in range(size)), arb(0) if solver is solve_taylor else 0) - rhs[i]
                for i in range(len(rows)) if i not in used]
    return v, residual


def pull(p, q):
    dx, dy = p[0] - q[0], p[1] - q[1]
    r2 = dx * dx + dy * dy
    inv3 = 1 / (r2 * r2.sqrt())
    return dx * inv3, dy * inv3


def pull_derivative(p, q, e):
    dx, dy = p[0] - q[0], p[1] - q[1]
    r2 = dx * dx + dy * dy
    inv3 = 1 / (r2 * r2.sqrt())
    inv5 = inv3 / r2
    de = dx * e[0] + dy * e[1]
    return -e[0] * inv3 + 3 * de * dx * inv5, -e[1] * inv3 + 3 * de * dy * inv5


def pull_velocity(p, q, vp, vq):
    dx, dy = p[0] - q[0], p[1] - q[1]
    vx, vy = vp[0] - vq[0], vp[1] - vq[1]
    r2 = dx * dx + dy * dy
    inv3 = 1 / (r2 * r2.sqrt())
    inv5 = inv3 / r2
    dv = dx * vx + dy * vy
    return vx * inv3 - 3 * dv * dx * inv5, vy * inv3 - 3 * dv * dy * inv5


def average(x, index):
    if isinstance(x, Expansion):
        return Expansion(x.var, [average(c, index) for c in x.comps], average(x.rem, index))
    if isinstance(x, TM):
        return x.average(index)
    return x


def pair_system(vertex, a, h, theta, r, t, s, s_index):
    e = (theta.cos(), theta.sin())
    corner, b = collision_position(vertex, a, h, theta, r)
    pos = positions(a, h, b[0], b[1])
    others = [j for j in (0, 2, 3) if j != vertex]
    r3 = r * r * r
    rows, rhs = [], []
    for i in others:
        p_v = {j: pull(pos[j], corner) for j in others}
        p_i = {j: pull(pos[j], pos[i]) for j in others if j != i}
        pb, pv = pull(pos[1], pos[i]), pull(corner, pos[i])
        for c in range(2):
            row = [(p_i[j][c] if j != i else arb(0)) - p_v[j][c] for j in others]
            row += [r3 * (t * pb[c] + (1 - t) * pv[c]), r * (c == 0), r * (c == 1)]
            rows.append(row)
            rhs.append(-(pos[i][c] - corner[c]))
    for c in range(2):
        rows.append([arb(0), arb(0), t * e[c], arb(1) * (c == 0), arb(1) * (c == 1)])
        rhs.append(arb(0))
    mid = (corner[0] + s * r * e[0], corner[1] + s * r * e[1])
    along = [[average(v, s_index) for v in pull_derivative(pos[j], mid, e)] for j in others]
    for c in range(2):
        rows.append([along[k][c] for k in range(len(others))] + [-(1 - t) * e[c], arb(1) * (c == 0), arb(1) * (c == 1)])
        rhs.append(-e[c])
    return pos, others, e, rows, rhs


def p1_constants():
    rt = arb(3).sqrt()
    kernel = [-rt, arb(1), -rt, -rt]
    base = [arb(0), 8 / (3 * rt), arb(0), arb(0)]
    kf = np.array([float(v.mid()) for v in kernel])
    basis = np.linalg.svd(kf[None, :])[2][1:]
    complement = [[arb(float(basis[c][r])) for c in range(3)] for r in range(4)]
    return kernel, base, complement


def reduced_entries(pos, ref=3):
    out = {}
    for i in range(3):
        for j in range(4):
            u = (arb(0), arb(0)) if j == i else pull(pos[j], pos[i])
            w = (arb(0), arb(0)) if j == ref else pull(pos[j], pos[ref])
            out[i, j] = (u[0] - w[0], u[1] - w[1])
    return out


def reduced_velocity(pos, vel, ref=3):
    out = {}
    for i in range(3):
        for j in range(4):
            u = (arb(0), arb(0)) if j == i else pull_velocity(pos[j], pos[i], vel[j], vel[i])
            w = (arb(0), arb(0)) if j == ref else pull_velocity(pos[j], pos[ref], vel[j], vel[ref])
            out[i, j] = (u[0] - w[0], u[1] - w[1])
    return out


def p1_quotients(pieces, s_index, kernel, base):
    q1, q2 = [0] * 6, [0] * 6
    for pos_s, vel_s in pieces:
        dentries = reduced_velocity(pos_s, vel_s)
        idx = 0
        for i in range(3):
            for c in range(2):
                dr = [dentries[i, j][c] for j in range(4)]
                drhs = vel_s[3][c] - vel_s[i][c]
                q1[idx] = q1[idx] + average(sum((dr[j] * base[j] for j in range(4)), 0) - drhs, s_index)
                q2[idx] = q2[idx] + average(sum((dr[j] * kernel[j] for j in range(4)), 0), s_index)
                idx += 1
    scale = arb(fmpq(1, len(pieces)))
    return [q * scale for q in q1], [q * scale for q in q2]


def p1_masses(pos, pieces, eta, s_index):
    kernel, base, complement = p1_constants()
    entries = reduced_entries(pos)
    rows = [[entries[i, j][c] for j in range(4)] for i in range(3) for c in range(2)]
    q1, q2 = p1_quotients(pieces, s_index, kernel, base)
    aw = [[sum((rows[i][j] * complement[j][c] for j in range(4)), 0) for c in range(3)] for i in range(6)]
    mat = [[q2[i]] + aw[i] for i in range(6)]
    rhs = [-q1[i] for i in range(6)]
    used = best_square_rows(mat, 4)
    sol = solve_series([mat[i] for i in used], [rhs[i] for i in used])
    kappa, what = sol[0], sol[1:]
    residual = [sum((mat[i][c] * sol[c] for c in range(4)), 0) - rhs[i] for i in range(6) if i not in used]
    masses = [base[j] + kappa * kernel[j] + eta * sum((what[c] * complement[j][c] for c in range(3)), 0) for j in range(4)]
    return masses, residual
