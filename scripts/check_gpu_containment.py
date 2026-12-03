import argparse
import json
import math
import random
import time
from multiprocessing import Pool

import torch
from flint import arb, arb_mat, ctx

from moeckel.fourbody import gpu_arith as G
from moeckel.fourbody import verdicts_gpu as GC
from moeckel.fourbody.charts import GPU_CHARTS
from moeckel.fourbody.configuration import pair_geometry, positions
from moeckel.fourbody.linear_system import cc_rows
from moeckel.fourbody.linearization import reduced_quartic

DEGREES = {"bulk": 1, "dominant": 2, "p1_t": 2, "p1_s": 2}
MASKED = ("domain", "edges", "dziobek")


def set_precision(prec):
    ctx.prec = prec


def random_box(spec, rng, depth):
    box = [[float(lo), float(hi)] for lo, hi in spec["box"]]
    scales = spec["scales"]
    for _ in range(depth):
        k = max(range(len(box)), key=lambda i: (box[i][1] - box[i][0]) / scales[i])
        mid = 0.5 * (box[k][0] + box[k][1])
        box[k][rng.randrange(2)] = mid
    return box


def candidates(chart, rng, count, depths):
    spec = GPU_CHARTS[chart]
    out = []
    while len(out) < count:
        box = random_box(spec, rng, rng.randint(*depths))
        if any(box[d][0] == 0 for d in spec["singular"]):
            continue
        out.append(box)
    return out


def mask_codes(chart, lo, hi):
    v = GC.make_vars(lo, hi)
    a, h, x, y = GC.CHARTS[chart](v)
    code = torch.zeros(lo.shape[0], dtype=torch.long, device=lo.device)
    if GPU_CHARTS[chart]["regular"] == "plain":
        code = GC.zone_codes(chart, v, a, h, x, y)
    code = torch.where((code == 0) & GC.dziobek_mask(a, h, x, y), G.CODE["dziobek"], code)
    code = torch.where((code == 0) & GC.edges_mask(a, h, x, y), G.CODE["edges"], code)
    return torch.where(GC.domain_mask(a, h, x, y), G.CODE["domain"], code)


def gpu_enclosures(chart, boxes, dev):
    spec = GPU_CHARTS[chart]
    GC.use_degree(DEGREES[chart])
    lo = torch.tensor([[b[i][0] for i in range(4)] for b in boxes], dtype=G.DTYPE, device=dev)
    hi = torch.tensor([[b[i][1] for i in range(4)] for b in boxes], dtype=G.DTYPE, device=dev)
    idx = torch.nonzero(mask_codes(chart, lo, hi) == 0).flatten()
    if idx.numel() == 0:
        return [], [], [], [], None
    lo, hi = lo[idx], hi[idx]
    kept = [boxes[i] for i in idx.tolist()]
    if spec["regular"] == "plain":
        v = GC.make_vars(lo, hi)
        a, h, x, y = GC.CHARTS[chart](v)
        pos, d2, s, diff, m, res, y_pre = GC.solve_cc(a, h, x, y)
        p = GC.quartic_coefficients(GC.quotient(a, h, x, y, GC.dmatrix(pos, d2, s, diff, m)))
        ok = [True] * len(kept)
        ell = [None] * len(kept)
    else:
        code, m, p, (y_pre, ell) = GC.p1_bottom_codes(chart, lo, hi, debug=True, pieces=spec["pieces"])
        ok = torch.ones_like(code, dtype=torch.bool)
        for name in MASKED:
            ok = ok & (code != G.CODE[name])
        ok = ok.cpu().tolist()
        ell = ell.cpu().tolist()
    ranges = [e.rng().cpu().tolist() for e in list(m) + list(p[:4])]
    bounds = [[(r[0][b], r[1][b]) for r in ranges] for b in range(len(kept))]
    w = None if spec["regular"] == "plain" else GC._p1_constants(GC.make_vars(lo[:1], hi[:1])[0])[2]
    keep = [b for b in range(len(kept)) if ok[b]]
    return [kept[b] for b in keep], [bounds[b] for b in keep], [y_pre[b].cpu().tolist() for b in keep], \
        [ell[b] for b in keep], w


def chart_point(chart, t):
    if chart == "bulk":
        return tuple(t)
    if chart == "dominant":
        a, h, phi, rho = t
        x0 = (a * a + h * h - 1) / (2 * a)
        return a, h, x0 + rho * phi.cos(), rho * phi.sin()
    psi, phi, e, z = t
    shift, radius = (e, z * e) if chart == "p1_t" else (e * z, e)
    a = shift * psi.cos() - arb(3).sqrt()
    h = shift * psi.sin()
    x0 = (a * a + h * h - 1) / (2 * a)
    return a, h, x0 + radius * phi.cos(), radius * phi.sin()


def pull(p, q):
    dx, dy = p[0] - q[0], p[1] - q[1]
    r2 = dx * dx + dy * dy
    inv3 = 1 / (r2 * r2.sqrt())
    return dx * inv3, dy * inv3


def blowup_rows(pos):
    zero = (arb(0), arb(0))
    rows, rhs = [], []
    for i in range(3):
        for c in range(2):
            row = []
            for j in range(4):
                u = zero if j == i else pull(pos[j], pos[i])
                v = zero if j == 3 else pull(pos[j], pos[3])
                row.append(u[c] - v[c])
            rows.append(row)
            rhs.append(pos[3][c] - pos[i][c])
    return rows, rhs


def quartic_at(point, couplings):
    a, h, x, y = point
    pos = positions(a, h, x, y)
    d2, s = pair_geometry(pos)
    return list(reduced_quartic(a, h, x, y, pos, d2, s, couplings)[:4])


def reference_plain(chart, t, y_pre):
    point = chart_point(chart, t)
    pos = positions(*point)
    d2, s = pair_geometry(pos)
    rows, rhs = cc_rows(pos, s)
    ym = arb_mat([[arb(v) for v in row] for row in y_pre])
    sol = (ym * arb_mat(rows)).solve(ym * arb_mat([[v] for v in rhs]))
    masses = [sol[i, 0] for i in range(4)]
    return masses + quartic_at(point, masses)


def reference_blowup(chart, t, y_pre, ell, w):
    r3 = arb(3).sqrt()
    k = [-r3, arb(1), -r3, -r3]
    m0 = [arb(0), 8 * r3 / 9, arb(0), arb(0)]
    e = t[2]
    point = chart_point(chart, t)
    rows, rhs = blowup_rows(positions(*point))
    rows0, rhs0 = blowup_rows(positions(*chart_point(chart, [t[0], t[1], arb(0), t[3]])))
    wa = [[arb(w[j][c]) for c in range(3)] for j in range(4)]
    mat = []
    for r in range(6):
        f1 = sum((rows[r][j] * m0[j] for j in range(4)), arb(0)) - rhs[r]
        f0 = sum((rows0[r][j] * m0[j] for j in range(4)), arb(0)) - rhs0[r]
        g1 = sum((rows[r][j] * k[j] for j in range(4)), arb(0))
        g0 = sum((rows0[r][j] * k[j] for j in range(4)), arb(0))
        aw = [sum((rows[r][j] * wa[j][c] for j in range(4)), arb(0)) for c in range(3)]
        mat.append([(f1 - f0) / e, (g1 - g0) / e] + aw)
    mat.append([arb(v) for v in ell])
    ym = arb_mat([[arb(v) for v in row] for row in y_pre])
    sol = (ym * arb_mat(mat)).solve(ym * arb_mat([[arb(0)]] * 6 + [[arb(1)]]))
    lam, kappa = sol[0, 0], sol[1, 0]
    what = [sol[2 + c, 0] for c in range(3)]
    masses = [lam * m0[j] + kappa * k[j] + e * sum((what[c] * wa[j][c] for c in range(3)), arb(0)) for j in range(4)]
    couplings = [mj / lam for mj in masses]
    return couplings + quartic_at(point, couplings)


def contained(ref, lo, hi):
    if arb(lo) <= ref and ref <= arb(hi):
        return "ok"
    if ref < arb(lo) or ref > arb(hi):
        return "failures"
    return "undecided"


def reference_task(task):
    chart, t, y_pre, ell, w, bounds = task
    t = [arb(v) for v in t]
    try:
        ref = reference_plain(chart, t, y_pre) if ell is None else reference_blowup(chart, t, y_pre, ell, w)
    except (ZeroDivisionError, ValueError):
        return None
    return [contained(r, lo, hi) for r, (lo, hi) in zip(ref, bounds)]


def check_chart(chart, args, rng, dev, pool):
    stats = dict(drawn=0, evaluated=0, finite=0, reference_errors=0, tested=0, comparisons=0, failures=0,
                 undecided=0)
    start = time.time()
    while stats["tested"] < args.boxes:
        boxes = candidates(chart, rng, args.batch, args.depth)
        stats["drawn"] += len(boxes)
        kept, bounds, y_pre, ell, w = gpu_enclosures(chart, boxes, dev)
        stats["evaluated"] += len(kept)
        tasks = []
        for box, bd, yp, el in zip(kept, bounds, y_pre, ell):
            if not all(math.isfinite(lo) and math.isfinite(hi) for lo, hi in bd):
                continue
            stats["finite"] += 1
            t = [min(max(lo + rng.random() * (hi - lo), lo), hi) for lo, hi in box]
            tasks.append((chart, t, yp, el, w, bd))
        tasks = tasks[:args.boxes - stats["tested"]]
        for verdicts in pool.map(reference_task, tasks, chunksize=4):
            if verdicts is None:
                stats["reference_errors"] += 1
                continue
            stats["tested"] += 1
            for verdict in verdicts:
                stats["comparisons"] += 1
                if verdict != "ok":
                    stats[verdict] += 1
    stats["seconds"] = round(time.time() - start)
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--boxes", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--prec", type=int, default=256)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--depth", type=int, nargs=2, default=(12, 28))
    parser.add_argument("--charts", nargs="+", default=["bulk", "dominant", "p1_t", "p1_s"])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ctx.prec = args.prec
    rng = random.Random(args.seed)
    record = {"boxes_per_chart": args.boxes, "seed": args.seed, "precision": args.prec, "depth": list(args.depth),
              "gpu": torch.cuda.get_device_name(), "charts": {}}
    with Pool(args.workers, initializer=set_precision, initargs=(args.prec,)) as pool:
        for chart in args.charts:
            record["charts"][chart] = check_chart(chart, args, rng, G.CTX.device, pool)
            print(chart, record["charts"][chart], flush=True)
    keys = ("tested", "comparisons", "failures", "undecided", "reference_errors")
    record["total"] = {k: sum(c[k] for c in record["charts"].values()) for k in keys}
    print("total", record["total"], flush=True)
    with open(args.out, "w") as f:
        json.dump(record, f, indent=1)


if __name__ == "__main__":
    main()
