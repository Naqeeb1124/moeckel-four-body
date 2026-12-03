import argparse
import json
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from flint import arb, ctx, fmpq

from moeckel.kite import (collision_chart, corner_s_chart, corner_t_chart, gamma_b, gamma_chart, general, interval,
                          plain_certificate, sqrt3, taylor_certificate)

ETA0 = fmpq(1, 20)
T_MAX = fmpq(1)
ZETA0 = fmpq(1, 20)
SIGMA0 = fmpq(1, 20)
SQ3_LO, SQ3_HI = fmpq(17320508, 10**7), fmpq(17320509, 10**7)
OVERLAP = fmpq(1, 1000)
TYPE1_A = (-SQ3_HI + ETA0 - OVERLAP, fmpq(-95, 100))
TYPE2_A = (fmpq(-376, 100), -SQ3_LO - ETA0 + OVERLAP)
CHARTS = {
    "interior": ((fmpq(-375, 100), fmpq(-95, 100)), (fmpq(-175, 100), fmpq(0))),
    "gamma_type1": (TYPE1_A, (fmpq(0), ZETA0)),
    "gamma_type2": (TYPE2_A, (-ZETA0, fmpq(0))),
    "corner_t": ((-ETA0, ETA0), (fmpq(0), T_MAX)),
    "corner_s": ((-T_MAX * ETA0, T_MAX * ETA0), (fmpq(0), 1 / T_MAX)),
    "collision": ((fmpq(0), SIGMA0), (fmpq(0), fmpq(1))),
}


def certainly_inside(x, lo, hi):
    return x.lower() >= arb(lo) and x.upper() <= arb(hi)


def opposite(x, y):
    return (x < 0 and y > 0) or (x > 0 and y < 0)


def evaluate(chart, box):
    (x0, x1), (y0, y1) = box
    x, y = interval(x0, x1), interval(y0, y1)
    if chart == "interior":
        a, b = x, y
        if b > 0 or (b - a) < arb(SIGMA0):
            return "skip"
        eta, zeta = a + sqrt3(), b - gamma_b(a)
        if certainly_inside(eta, -ETA0, ETA0) and certainly_inside(zeta, -T_MAX * ETA0, T_MAX * ETA0):
            return "skip"
        in_type1 = certainly_inside(a, *TYPE1_A)
        in_type2 = certainly_inside(a, *TYPE2_A)
        if (in_type1 or in_type2) and certainly_inside(zeta, -ZETA0, ZETA0):
            return "skip"
        _, (na, nb, nm) = general(a, b)
        if opposite(na, nb) or opposite(na, nm) or opposite(nb, nm):
            return "outside"
        return plain_certificate(general, x0, x1, y0, y1)
    if chart in ("gamma_type1", "gamma_type2"):
        sign = 1 if chart == "gamma_type1" else -1
        a, zeta = x, y
        c, (xa, mb, xm) = gamma_chart(a, zeta)
        if mb < 0 or (sign > 0 and (xa < 0 or xm < 0)) or (sign < 0 and (xa > 0 or xm > 0)):
            return "outside"
        if c.b > 0:
            return "outside"
        if sign > 0 and y0 == 0:
            return taylor_certificate(gamma_chart, x0, x1, 0, y1, sign)
        if sign < 0 and y1 == 0:
            return taylor_certificate(gamma_chart, x0, x1, y0, 0, sign)
        return plain_certificate(gamma_chart, x0, x1, y0, y1)
    if chart == "corner_t":
        eta, t = x, y
        c, (xa, mb, xm) = corner_t_chart(eta, t)
        if xa < 0 or xm < 0 or mb < 0:
            return "outside"
        if y0 == 0:
            return taylor_certificate(corner_t_chart, x0, x1, 0, y1, 1)
        return plain_certificate(corner_t_chart, x0, x1, y0, y1)
    if chart == "corner_s":
        c, (ma, mb, m) = corner_s_chart(x, y)
        if ma < 0 or mb < 0 or m < 0:
            return "outside"
        return plain_certificate(corner_s_chart, x0, x1, y0, y1)
    if chart == "collision":
        c, (wba, wab, m) = collision_chart(x, y)
        if wba < 0 or wab < 0 or m < 0:
            return "outside"
        return plain_certificate(collision_chart, x0, x1, y0, y1)
    raise ValueError(chart)


def split(box):
    (x0, x1), (y0, y1) = box
    if x1 - x0 >= y1 - y0:
        xm = (x0 + x1) / 2
        return [((x0, xm), (y0, y1)), ((xm, x1), (y0, y1))]
    ym = (y0 + y1) / 2
    return [((x0, x1), (y0, ym)), ((x0, x1), (ym, y1))]


def cover(args):
    chart, box, prec, max_depth = args
    ctx.prec = prec
    stack = [(box, 0)]
    counts, failures = Counter(), []
    while stack:
        b, depth = stack.pop()
        try:
            verdict = evaluate(chart, b)
        except (ValueError, ZeroDivisionError):
            verdict = None
        if verdict is None:
            if depth >= max_depth:
                failures.append([[str(v) for v in b[0]], [str(v) for v in b[1]]])
                continue
            stack.extend((s, depth + 1) for s in split(b))
            continue
        counts[verdict] += 1
    return chart, counts, failures


def initial_boxes(chart, n):
    (x0, x1), (y0, y1) = CHARTS[chart]
    xs = [x0 + (x1 - x0) * fmpq(k, n) for k in range(n + 1)]
    ys = [y0 + (y1 - y0) * fmpq(k, n) for k in range(n + 1)]
    return [((xs[i], xs[i + 1]), (ys[j], ys[j + 1])) for i in range(n) for j in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--charts", nargs="*", default=list(CHARTS))
    ap.add_argument("--grid", type=int, default=16)
    ap.add_argument("--prec", type=int, default=128)
    ap.add_argument("--max-depth", type=int, default=24)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out")
    args = ap.parse_args()
    jobs = [(c, b, args.prec, args.max_depth) for c in args.charts for b in initial_boxes(c, args.grid)]
    summary = {c: {"counts": Counter(), "failures": []} for c in args.charts}
    start = time.time()
    with Pool(args.workers) as pool:
        for k, (chart, counts, failures) in enumerate(pool.imap_unordered(cover, jobs), 1):
            summary[chart]["counts"].update(counts)
            summary[chart]["failures"].extend(failures)
            if k % 50 == 0 or k == len(jobs):
                print(f"{k}/{len(jobs)} jobs, {time.time() - start:.0f}s", flush=True)
    ok = True
    for chart in args.charts:
        counts = {k: v for k, v in summary[chart]["counts"].items() if v}
        nfail = len(summary[chart]["failures"])
        ok = ok and nfail == 0
        print(f"{chart}: {dict(sorted(counts.items()))} failures={nfail}")
    print("ALL CHARTS CERTIFIED" if ok else "SOME BOXES FAILED")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({c: {"counts": dict(s["counts"]), "failures": s["failures"]}
                                              for c, s in summary.items()}, indent=1))


if __name__ == "__main__":
    main()
