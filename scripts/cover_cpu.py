import argparse
import json
import time
from collections import Counter
from multiprocessing import Pool

from flint import ctx, fmpq

from moeckel.fourbody.charts import CPU_CHARTS
from moeckel.fourbody.verdicts_cpu import safe_chart_verdict


def split(box, scales):
    widths = [(fmpq(hi) - fmpq(lo)) / fmpq(sc) for (lo, hi), sc in zip(box, scales)]
    k = max(range(len(box)), key=lambda i: widths[i])
    lo, hi = box[k]
    mid = (fmpq(lo) + fmpq(hi)) / 2
    left, right = list(box), list(box)
    left[k], right[k] = (lo, mid), (mid, hi)
    return [left, right]


def set_precision(prec):
    ctx.prec = prec


def as_strings(boxes):
    return [[[str(lo), str(hi)] for lo, hi in box] for box in boxes]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("chart", choices=sorted(CPU_CHARTS))
    parser.add_argument("--rounds", type=int, default=60)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--initial", type=int, default=64)
    parser.add_argument("--prec", type=int, default=128)
    parser.add_argument("--log", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    spec = CPU_CHARTS[args.chart]
    pending = [spec["box"]]
    while len(pending) < args.initial:
        pending = [part for box in pending for part in split(box, spec["scales"])]
    totals = Counter()
    start = time.time()
    with Pool(args.workers, initializer=set_precision, initargs=(args.prec,)) as pool:
        for rnd in range(args.rounds):
            verdicts = pool.map(safe_chart_verdict, [(args.chart, box) for box in pending], chunksize=2)
            failed = [box for box, v in zip(pending, verdicts) if v is None]
            totals.update(v for v in verdicts if v is not None)
            with open(args.log, "a") as f:
                f.write(f"{args.chart} round {rnd}: evaluated {len(pending)}, failed {len(failed)}, "
                        f"{dict(totals)}, {time.time() - start:.0f}s\n")
            if not failed:
                break
            pending = [part for box in failed for part in split(box, spec["scales"])]
    record = {"chart": args.chart, "totals": dict(totals), "unresolved": as_strings(failed), "rounds": rnd + 1,
              "seconds": round(time.time() - start), "precision": args.prec}
    with open(args.out, "w") as f:
        json.dump(record, f, indent=1)
    with open(args.log, "a") as f:
        f.write(f"{args.chart} done: unresolved {len(failed)}\n")


if __name__ == "__main__":
    main()
