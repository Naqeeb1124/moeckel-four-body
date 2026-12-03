import argparse
import json
import math
import time
from collections import Counter
from fractions import Fraction
from multiprocessing import Pool

import numpy as np
import torch
from flint import ctx, fmpq

from moeckel.fourbody import verdicts_gpu as gpu
from moeckel.fourbody.charts import GPU_CHARTS
from moeckel.fourbody.gpu_arith import VERDICTS
from moeckel.fourbody.verdicts_cpu import safe_chart_verdict


def to_fmpq(x):
    f = Fraction(float(x))
    return fmpq(f.numerator, f.denominator)


def set_precision(prec):
    ctx.prec = prec


def cpu_verdict(task):
    chart, box = task
    return safe_chart_verdict((chart, [(to_fmpq(lo), to_fmpq(hi)) for lo, hi in box]))


def outward(lo, hi):
    lo_d, hi_d = float(lo), float(hi)
    if Fraction(lo_d) > Fraction(lo):
        lo_d = math.nextafter(lo_d, -math.inf)
    if Fraction(hi_d) < Fraction(hi):
        hi_d = math.nextafter(hi_d, math.inf)
    return lo_d, hi_d


def split(boxes, scales, dims=None):
    lo, hi = boxes[:, :, 0], boxes[:, :, 1]
    k = ((hi - lo) / scales).argmax(1) if dims is None else dims
    idx = torch.arange(boxes.shape[0], device=boxes.device)
    mid = 0.5 * (lo[idx, k] + hi[idx, k])
    left, right = boxes.clone(), boxes.clone()
    left[idx, k, 1] = mid
    right[idx, k, 0] = mid
    return torch.cat((left, right))


def route(boxes, singular):
    forced = torch.full((boxes.shape[0],), -1, dtype=torch.long, device=boxes.device)
    bottom = torch.zeros(boxes.shape[0], dtype=torch.bool, device=boxes.device)
    for dim, cut in singular.items():
        touches = boxes[:, dim, 0] == 0
        bottom = bottom | touches
        big = touches & (boxes[:, dim, 1] > cut) & (forced < 0)
        forced = torch.where(big, dim, forced)
    return bottom, forced


def evaluate_in_batches(fn, boxes, batch):
    codes = [fn(boxes[s:s + batch, :, 0].contiguous(), boxes[s:s + batch, :, 1].contiguous())
             for s in range(0, boxes.shape[0], batch)]
    torch.cuda.empty_cache()
    return torch.cat(codes) if codes else torch.zeros(0, dtype=torch.long, device=boxes.device)


def count(totals, codes, prefix=""):
    for k, c in zip(*torch.unique(codes, return_counts=True)):
        if int(k):
            totals[prefix + VERDICTS[int(k)]] += int(c)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("chart", choices=sorted(GPU_CHARTS))
    parser.add_argument("--rounds", type=int, default=90)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--initial", type=int, default=4096)
    parser.add_argument("--batch", type=int, default=30000)
    parser.add_argument("--prec", type=int, default=128)
    parser.add_argument("--gpu-fraction", type=float, default=0.3)
    parser.add_argument("--degree", type=int, default=2)
    parser.add_argument("--log", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    spec = GPU_CHARTS[args.chart]
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(args.gpu_fraction)
    gpu.use_degree(args.degree)
    scales = torch.tensor(spec["scales"], dtype=torch.float64, device=dev)
    pending = torch.tensor([[outward(Fraction(lo), Fraction(hi)) for lo, hi in spec["box"]]], dtype=torch.float64,
                           device=dev)
    while pending.shape[0] < args.initial:
        pending = split(pending, scales)
    totals = Counter()
    start = time.time()
    plain = lambda lo, hi: gpu.evaluate(args.chart, lo, hi)
    blowup = lambda lo, hi: gpu.p1_bottom_codes(args.chart, lo, hi, pieces=spec.get("pieces", 8))
    with Pool(args.workers, initializer=set_precision, initargs=(args.prec,)) as pool:
        for rnd in range(args.rounds):
            bottom, forced = route(pending, spec["singular"])
            force_mask = forced >= 0
            forced_boxes = pending[force_mask]
            cpu_boxes = pending[bottom & ~force_mask]
            job = pool.map_async(cpu_verdict, [(args.chart, b.tolist()) for b in cpu_boxes.cpu().numpy()], chunksize=1)
            regular = pending[~bottom]
            if spec["regular"] == "plain":
                code = evaluate_in_batches(plain, regular, args.batch)
                count(totals, code)
            else:
                code = evaluate_in_batches(blowup, regular, args.batch // 2)
                count(totals, code, "blowup:")
            regular_open = regular[code == 0]
            cpu_codes = job.get()
            totals.update(v for v in cpu_codes if v is not None)
            cpu_open_idx = [i for i, v in enumerate(cpu_codes) if v is None]
            cpu_open = cpu_boxes[cpu_open_idx] if cpu_open_idx else cpu_boxes[:0]
            with open(args.log, "a") as f:
                f.write(f"{args.chart} round {rnd}: gpu {regular.shape[0]} (open {regular_open.shape[0]}), cpu "
                        f"{cpu_boxes.shape[0]} (open {cpu_open.shape[0]}), forced {forced_boxes.shape[0]}, "
                        f"{dict(totals)}, {time.time() - start:.0f}s\n")
            if regular_open.shape[0] + cpu_open.shape[0] + forced_boxes.shape[0] == 0:
                pending = pending[:0]
                break
            parts = [split(torch.cat((regular_open, cpu_open)), scales)]
            if forced_boxes.shape[0]:
                parts.append(split(forced_boxes, scales, forced[force_mask]))
            pending = torch.cat(parts)
    record = {"chart": args.chart, "totals": dict(totals), "unresolved": int(pending.shape[0]), "rounds": rnd + 1,
              "seconds": round(time.time() - start), "precision_cpu": args.prec, "tm_degree": args.degree,
              "gpu": torch.cuda.get_device_name(), "trig": "arb", "tf32": False}
    with open(args.out, "w") as f:
        json.dump(record, f, indent=1)
    if pending.shape[0]:
        np.save(args.out + ".pending.npy", pending.cpu().numpy())
    with open(args.log, "a") as f:
        f.write(f"{args.chart} done: unresolved {pending.shape[0]}\n")


if __name__ == "__main__":
    main()
