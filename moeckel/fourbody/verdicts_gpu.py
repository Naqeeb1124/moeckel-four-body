import torch

from . import gpu_arith as G
from .gpu_arith import CODE, MV, neg, nonzero, pos

MV1 = MV


def use_degree(degree):
    global MV
    MV = G.MV2 if degree == 2 else MV1


def make_vars(lo, hi):
    centre = 0.5 * (lo + hi)
    rad = G.up(torch.maximum(G.up(centre - lo), G.up(hi - centre)))
    d = lo.shape[1]
    MV.radius = G.iv(-rad.T.contiguous(), rad.T.contiguous())
    return [MV.var(centre[:, i], rad[:, i], i, d) for i in range(d)]


def const(value, like):
    return MV.const(value, value, like)


def sqrt3(like):
    lo, hi = G.sqrt3_interval()
    return MV.const(lo, hi, like)


def circumcentre(a, h):
    return (a.square() + h.square() - 1) * (a * 2).inv()


def chart_bulk(v):
    return tuple(v)


def chart_dominant(v):
    a, h, phi, rho = v
    x0 = circumcentre(a, h)
    return a, h, x0 + rho * phi.cos(), rho * phi.sin()


def chart_p1_t(v):
    psi, phi, eta, tau = v
    a = eta * psi.cos() - sqrt3(psi)
    h = eta * psi.sin()
    x0 = circumcentre(a, h)
    te = tau * eta
    return a, h, x0 + te * phi.cos(), te * phi.sin()


def chart_p1_s(v):
    psi, phi, rho, sigma = v
    rs = rho * sigma
    a = rs * psi.cos() - sqrt3(psi)
    h = rs * psi.sin()
    x0 = circumcentre(a, h)
    return a, h, x0 + rho * phi.cos(), rho * phi.sin()


CHARTS = {"bulk": chart_bulk, "dominant": chart_dominant, "p1_t": chart_p1_t, "p1_s": chart_p1_s}


def _either_sign(u, v):
    return (neg(u) & pos(v)) | (pos(u) & neg(v))


def domain_mask(a, h, x, y):
    far = ((a.square() + (h - 1).square()).rng()[0] > 4) | ((a.square() + (h + 1).square()).rng()[0] > 4)
    c1 = (-a) * (y - h) - (1 - h) * (x - a)
    c2 = x * 2
    c3 = a * (y + 1) - (h + 1) * x
    cross = _either_sign(c1, c2) | _either_sign(c1, c3) | _either_sign(c2, c3)
    return far | cross


def edges_mask(a, h, x, y):
    inner = [((x - a).square() + (y - h).square()).rng(), (x.square() + (y - 1).square()).rng(),
             (x.square() + (y + 1).square()).rng()]
    outer = [(a.square() + (h - 1).square()).rng(), (a.square() + (h + 1).square()).rng()]
    out = outer[0][1] <= 1
    for i in inner:
        for o in outer:
            out = out | (i[0] >= o[1])
    return out


def _inv_cube(r2):
    return (r2 * r2.sqrt()).inv()


def dziobek_mask(a, h, x, y, pieces=24):
    def s(dx, dy):
        return _inv_cube(dx.square() + dy.square()).rng()

    inner = [s(a - x, h - y), s(-x, 1 - y), s(-x, -1 - y)]
    outer = [s(a * 0, a * 0 - 2), s(a, h + 1), s(a, h - 1)]
    ok = torch.ones_like(inner[0][0], dtype=torch.bool)
    for v in inner + outer:
        ok = ok & G.finite(v)
    lo = torch.maximum(torch.maximum(outer[0][0], outer[1][0]), outer[2][0])
    hi = torch.minimum(torch.minimum(inner[0][1], inner[1][1]), inner[2][1])
    empty = ok & ~(lo < hi)
    span = hi - lo
    ends = [lo] + [lo + span * (k / pieces) for k in range(1, pieces)] + [hi]
    every = ok & (lo < hi)
    for k in range(pieces):
        lam = G.iv(ends[k], ends[k + 1])
        prods = [G.imul(G.isub(inner[i], lam), G.isub(outer[i], lam)) for i in range(3)]
        sep = torch.zeros_like(lo, dtype=torch.bool)
        for i in range(3):
            for j in range(i + 1, 3):
                p, q = prods[i], prods[j]
                sep = sep | (p[1] < q[0]) | (q[1] < p[0])
        every = every & sep
    return empty | every


def positions(a, h, x, y):
    zero, one = const(0.0, a), const(1.0, a)
    return [(a, h), (x, y), (zero, one), (zero, -one)]


def geometry(pos):
    d2, s, diff = {}, {}, {}
    for i in range(4):
        for j in range(i + 1, 4):
            dx, dy = pos[j][0] - pos[i][0], pos[j][1] - pos[i][1]
            r2 = dx.square() + dy.square()
            d2[i, j] = r2
            s[i, j] = _inv_cube(r2)
            diff[i, j] = (dx, dy)
    return d2, s, diff


def _pair(table, i, j):
    return table[min(i, j), max(i, j)]


def cc_system(pos, s):
    rows, rhs = [], []
    for i in range(4):
        for c in range(2):
            row = [None if i == j else (pos[j][c] - pos[i][c]) * _pair(s, i, j) for j in range(4)]
            row += [-1, 0] if c == 0 else [0, -1]
            rows.append(row)
            rhs.append(-pos[i][c])
    return rows, rhs


def _mid(e, n, device):
    if e is None:
        return torch.zeros(n, dtype=G.DTYPE, device=device)
    if isinstance(e, int):
        return torch.full((n,), float(e), dtype=G.DTYPE, device=device)
    return e.mid()


def _times(e, coef, like):
    if e is None or (isinstance(e, int) and e == 0):
        return None
    if isinstance(e, int):
        k = coef * float(e)
        return MV.const(k, k, like)
    return e.scale(coef)


def _sum(terms):
    out = None
    for t in terms:
        if t is None:
            continue
        out = t if out is None else out + t
    return out


def solve_cc(a, h, x, y):
    pos = positions(a, h, x, y)
    d2, s, diff = geometry(pos)
    rows, rhs = cc_system(pos, s)
    n, dev = a.t.shape[2], a.t.device
    am = torch.stack([torch.stack([_mid(e, n, dev) for e in row], -1) for row in rows], 1)
    y_pre = torch.linalg.pinv(am)
    u = torch.linalg.svd(am)[0]
    null = u[:, :, 6:]
    mat = [[_sum(_times(rows[j][k], y_pre[:, i, j], a) for j in range(8)) for k in range(6)] for i in range(6)]
    vec = [_sum(rhs[j].scale(y_pre[:, i, j]) for j in range(8)) for i in range(6)]
    for col in range(6):
        inv = mat[col][col].inv()
        for row in range(col + 1, 6):
            f = mat[row][col] * inv
            for k in range(col + 1, 6):
                mat[row][k] = mat[row][k] - f * mat[col][k]
            vec[row] = vec[row] - f * vec[col]
    sol = [None] * 6
    for row in reversed(range(6)):
        acc = vec[row]
        for k in range(row + 1, 6):
            acc = acc - mat[row][k] * sol[k]
        sol[row] = acc * mat[row][row].inv()
    residual = []
    for j in range(8):
        terms = [rows[j][k] * sol[k] for k in range(4) if rows[j][k] is not None]
        terms.append(-sol[4] if j % 2 == 0 else -sol[5])
        residual.append(_sum(terms) - rhs[j])
    projected = [_sum(residual[j].scale(null[:, j, l]) for j in range(8)) for l in range(2)]
    return pos, d2, s, diff, sol[:4], residual + projected, y_pre


def dmatrix(pos, d2, s, diff, w):
    d = [[0] * 8 for _ in range(8)]
    for i in range(8):
        d[i][i] = 1
    for i in range(4):
        for j in range(4):
            if i == j:
                continue
            key = (min(i, j), max(i, j))
            dx, dy = diff[key]
            if i > j:
                dx, dy = -dx, -dy
            inv_r2 = d2[key].inv()
            p = [[1 - 3 * (dx.square() * inv_r2), -3 * (dx * dy * inv_r2)],
                 [-3 * (dx * dy * inv_r2), 1 - 3 * (dy.square() * inv_r2)]]
            c = w[j] * s[key]
            for r in range(2):
                for t in range(2):
                    v = c * p[r][t]
                    d[2 * i + r][2 * j + t] = v
                    d[2 * i + r][2 * i + t] = d[2 * i + r][2 * i + t] - v
    return d


def quotient(a, h, x, y, d):
    rows = [
        {0: 1, 4: -h * 0.5 - 0.5, 5: -a * 0.5, 6: h * 0.5 - 0.5, 7: a * 0.5},
        {1: 1, 4: a * 0.5, 5: -h * 0.5 - 0.5, 6: -a * 0.5, 7: h * 0.5 - 0.5},
        {2: 1, 4: -y * 0.5 - 0.5, 5: -x * 0.5, 6: y * 0.5 - 0.5, 7: x * 0.5},
        {3: 1, 4: x * 0.5, 5: -y * 0.5 - 0.5, 6: -x * 0.5, 7: y * 0.5 - 0.5},
    ]
    out = []
    for row in rows:
        line = []
        for k in range(4):
            terms = []
            for j, c in row.items():
                e = d[j][k]
                if isinstance(e, int) and isinstance(c, int):
                    if e * c:
                        terms.append(const(float(e * c), a))
                elif isinstance(e, int):
                    if e:
                        terms.append(c * e)
                else:
                    terms.append(e * c)
            line.append(_sum(terms))
        out.append(line)
    return out


def cc_codes(a, h, x, y):
    pos, d2, s, diff, m, res, _ = solve_cc(a, h, x, y)
    n = a.t.shape[2]
    code = torch.zeros(n, dtype=torch.long, device=a.t.device)
    nocc = torch.zeros(n, dtype=torch.bool, device=a.t.device)
    for r in res:
        nocc = nocc | nonzero(r)
    outside = torch.zeros_like(nocc)
    for mj in m:
        outside = outside | neg(mj)
    d = dmatrix(pos, d2, s, diff, m)
    dq = quotient(a, h, x, y, d)
    p = quartic_coefficients(dq)
    disc = G.discriminant(p)
    tests = [(nocc, "no-cc"), (outside, "outside")]
    tests += [(neg(p[k]), f"p{k}<0") for k in range(4)]
    tests.append((neg(disc), "disc<0"))
    for mask, name in reversed(tests):
        code = torch.where(mask, CODE[name], code)
    return code


def quartic_coefficients(dq):
    for row in dq:
        for e in row:
            if e is None:
                raise ValueError("structural zero in quotient")
    p = G.quartic(dq)
    if not (isinstance(p[4], int) and p[4] == 1):
        raise ValueError("leading coefficient")
    return p


P1_ZONE = 1.0 / 64


def zone_codes(chart, v, a, h, x, y):
    n = a.t.shape[2]
    code = torch.zeros(n, dtype=torch.long, device=a.t.device)
    q = 1.0 / 256
    if chart == "dominant":
        s3 = sqrt3(a)
        near = ((a + s3).square() + h.square()).rng()[1] < P1_ZONE
        right = (a.square() - a * 0.125 + h.square() - 1).rng()[1] < 0
        code = torch.where(near, CODE["p1-zone"], code)
        code = torch.where(right, CODE["domain"], code)
    if chart == "bulk":
        x0 = circumcentre(a, h)
        zs = ((x - x0).square() + y.square()).rng()[1] < q
        zc = torch.zeros_like(zs)
        for vx, vy in ((a, h), (const(0.0, a), const(1.0, a)), (const(0.0, a), const(-1.0, a))):
            zc = zc | (((x - vx).square() + (y - vy).square()).rng()[1] < q)
        code = torch.where(zc, CODE["zone-C"], code)
        code = torch.where(zs, CODE["zone-S"], code)
    return code


def evaluate(chart, lo, hi):
    v = make_vars(lo, hi)
    a, h, x, y = CHARTS[chart](v)
    code = zone_codes(chart, v, a, h, x, y)
    code = torch.where((code == 0) & dziobek_mask(a, h, x, y), CODE["dziobek"], code)
    code = torch.where((code == 0) & edges_mask(a, h, x, y), CODE["edges"], code)
    code = torch.where(domain_mask(a, h, x, y), CODE["domain"], code)
    rest = torch.nonzero(code == 0).flatten()
    if rest.numel():
        code[rest] = evaluate_cc(chart, lo[rest], hi[rest])
    return code


def evaluate_cc(chart, lo, hi):
    v = make_vars(lo, hi)
    a, h, x, y = CHARTS[chart](v)
    return cc_codes(a, h, x, y)


def _zero(like):
    return const(0.0, like)


def pull(p, q):
    dx, dy = p[0] - q[0], p[1] - q[1]
    inv3 = _inv_cube(dx.square() + dy.square())
    return dx * inv3, dy * inv3


def pull_velocity(p, q, vp, vq):
    dx, dy = p[0] - q[0], p[1] - q[1]
    vx, vy = vp[0] - vq[0], vp[1] - vq[1]
    r2 = dx.square() + dy.square()
    inv3 = _inv_cube(r2)
    inv5 = inv3 * r2.inv()
    dv = dx * vx + dy * vy
    return vx * inv3 - 3 * (dv * dx * inv5), vy * inv3 - 3 * (dv * dy * inv5)


def _reduced(pos, fn, ref=3):
    out = {}
    for i in range(3):
        for j in range(4):
            u = (_zero(pos[0][0]), _zero(pos[0][0])) if j == i else fn(j, i)
            w = (_zero(pos[0][0]), _zero(pos[0][0])) if j == ref else fn(j, ref)
            out[i, j] = (u[0] - w[0], u[1] - w[1])
    return out


def p1_curve_t(psi, phi, eta, tau):
    cp, sp, cf, sf = psi.cos(), psi.sin(), phi.cos(), phi.sin()
    a = eta * cp - sqrt3(psi)
    h = eta * sp
    x0 = circumcentre(a, h)
    te = tau * eta
    inv_a = a.inv()
    dx0 = (a.square() - h.square() + 1) * inv_a.square() * 0.5 * cp + h * inv_a * sp
    zero = _zero(psi)
    vel = [(cp, sp), (dx0 + tau * cf, tau * sf), (zero, zero), (zero, zero)]
    return (a, h, x0 + te * cf, te * sf), vel


def p1_curve_s(psi, phi, rho, sigma):
    cp, sp, cf, sf = psi.cos(), psi.sin(), phi.cos(), phi.sin()
    rs = rho * sigma
    a = rs * cp - sqrt3(psi)
    h = rs * sp
    x0 = circumcentre(a, h)
    va, vh = sigma * cp, sigma * sp
    inv_a = a.inv()
    dx0 = (a.square() - h.square() + 1) * inv_a.square() * 0.5 * va + h * inv_a * vh
    zero = _zero(psi)
    vel = [(va, vh), (dx0 + cf, sf), (zero, zero), (zero, zero)]
    return (a, h, x0 + rho * cf, rho * sf), vel


P1_CURVES = {"p1_t": (p1_curve_t, 2), "p1_s": (p1_curve_s, 2)}


def _p1_constants(like):
    import numpy as np
    s3 = sqrt3(like)
    k = [-s3, const(1.0, like), -s3, -s3]
    ninth = torch.tensor(1 / 9, dtype=G.DTYPE, device=like.t.device)
    m0b = s3 * 8 * MV.const(G.down(ninth), G.up(ninth), like)
    m0 = [_zero(like), m0b, _zero(like), _zero(like)]
    kf = np.array([-3 ** 0.5, 1.0, -3 ** 0.5, -3 ** 0.5])
    basis = np.linalg.svd(kf[None, :])[2][1:]
    w = [[float(basis[c][r]) for c in range(3)] for r in range(4)]
    return k, m0, w


def _solve_projected(mat, rhs, like):
    n_rows, n_cols = len(mat), len(mat[0])
    am = torch.stack([torch.stack([e.mid() for e in row], -1) for row in mat], 1)
    y_pre = torch.linalg.pinv(am)
    null = torch.linalg.svd(am)[0][:, :, n_cols:]
    m = [[_sum(mat[j][k].scale(y_pre[:, i, j]) for j in range(n_rows)) for k in range(n_cols)] for i in range(n_cols)]
    v = [_sum(rhs[j].scale(y_pre[:, i, j]) for j in range(n_rows)) for i in range(n_cols)]
    for col in range(n_cols):
        inv = m[col][col].inv()
        for row in range(col + 1, n_cols):
            f = m[row][col] * inv
            for k in range(col + 1, n_cols):
                m[row][k] = m[row][k] - f * m[col][k]
            v[row] = v[row] - f * v[col]
    sol = [None] * n_cols
    for row in reversed(range(n_cols)):
        acc = v[row]
        for k in range(row + 1, n_cols):
            acc = acc - m[row][k] * sol[k]
        sol[row] = acc * m[row][row].inv()
    residual = [_sum(mat[j][k] * sol[k] for k in range(n_cols)) - rhs[j] for j in range(n_rows)]
    projected = [_sum(residual[j].scale(null[:, j, l]) for j in range(n_rows)) for l in range(n_rows - n_cols)]
    return sol, residual + projected, y_pre


def _quotient_rows(curve, blow, v, pieces, k, m0):
    e = v[blow]
    q1 = [None] * 6
    q2 = [None] * 6
    for piece in range(pieces):
        scaled = list(v[:4])
        scaled[blow] = (v[4] + piece / pieces) * e
        (as_, hs, xs, ys), vel_s = curve(*scaled)
        pos_s = positions(as_, hs, xs, ys)
        dentries = _reduced(pos_s, lambda j, i: pull_velocity(pos_s[j], pos_s[i], vel_s[j], vel_s[i]))
        idx = 0
        for i in range(3):
            for c in range(2):
                dr = [dentries[i, j][c] for j in range(4)]
                drhs = vel_s[3][c] - vel_s[i][c]
                a1 = (_sum(dr[j] * m0[j] for j in range(4)) - drhs).average(4)
                a2 = _sum(dr[j] * k[j] for j in range(4)).average(4)
                q1[idx] = a1 if q1[idx] is None else q1[idx] + a1
                q2[idx] = a2 if q2[idx] is None else q2[idx] + a2
                idx += 1
    if pieces > 1:
        q1 = [q / pieces for q in q1]
        q2 = [q / pieces for q in q2]
    return q1, q2


def p1_bottom_codes(chart, lo, hi, debug=False, pieces=4):
    s_col = torch.stack((torch.zeros_like(lo[:, 0]), torch.full_like(lo[:, 0], 1.0 / pieces)), -1)
    lo5 = torch.cat((lo, s_col[:, :1]), 1)
    hi5 = torch.cat((hi, s_col[:, 1:]), 1)
    v = make_vars(lo5, hi5)
    curve, blow = P1_CURVES[chart]
    (a, h, x, y), _ = curve(*v[:4])
    e = v[blow]
    pos = positions(a, h, x, y)
    n = lo.shape[0]
    code = torch.zeros(n, dtype=torch.long, device=lo.device)
    code = torch.where(dziobek_mask(a, h, x, y), CODE["dziobek"], code)
    code = torch.where(edges_mask(a, h, x, y), CODE["edges"], code)
    code = torch.where(domain_mask(a, h, x, y), CODE["domain"], code)
    k, m0, w = _p1_constants(a)
    entries = _reduced(pos, lambda j, i: pull(pos[j], pos[i]))
    rows = [[entries[i, j][c] for j in range(4)] for i in range(3) for c in range(2)]
    q1, q2 = _quotient_rows(curve, blow, v, pieces, k, m0)
    aw = [[_sum(rows[i][j] * w[j][cc] for j in range(4)) for cc in range(3)] for i in range(6)]
    mat = [[q1[i], q2[i]] + aw[i] for i in range(6)]
    centre = torch.stack([torch.stack([el.mid() for el in row], -1) for row in mat], 1)
    ell = torch.linalg.svd(centre)[2][:, -1, :]
    mat.append([MV.const(ell[:, c], ell[:, c], a) for c in range(5)])
    rhs = [_zero(a)] * 6 + [const(1.0, a)]
    sol, res, y_pre = _solve_projected(mat, rhs, a)
    lam, kappa, what = sol[0], sol[1], sol[2:]
    masses = [lam * m0[j] + kappa * k[j] + e * _sum(what[cc] * w[j][cc] for cc in range(3)) for j in range(4)]
    d2, s, diff = geometry(pos)
    nocc = torch.zeros(n, dtype=torch.bool, device=lo.device)
    for r in res:
        nocc = nocc | nonzero(r)
    signs = masses + [lam]
    outside = torch.zeros_like(nocc)
    for i in range(5):
        for j in range(i + 1, 5):
            outside = outside | (G.neg(signs[i]) & G.pos(signs[j])) | (G.pos(signs[i]) & G.neg(signs[j]))
    inv_lam = lam.inv()
    couplings = [mj * inv_lam for mj in masses]
    p = quartic_coefficients(quotient(a, h, x, y, dmatrix(pos, d2, s, diff, couplings)))
    tests = [(nocc, "no-cc"), (outside, "outside")] + [(neg(p[kk]), f"p{kk}<0") for kk in range(4)]
    tests.append((neg(G.discriminant(p)), "disc<0"))
    cc = torch.zeros_like(code)
    for mask, name in reversed(tests):
        cc = torch.where(mask, CODE[name], cc)
    out = torch.where(code > 0, code, cc)
    return (out, couplings, p, (y_pre, ell)) if debug else out
