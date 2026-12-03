from flint import fmpq

SQRT3_UPPER = fmpq(17321, 10000)
TWO_PI_UPPER = fmpq(62832, 10000)
ZONE = fmpq(1, 16)

CPU_CHARTS = {
    "bulk": dict(box=[(-SQRT3_UPPER, fmpq(0)), (fmpq(0), fmpq(1)), (-SQRT3_UPPER, fmpq(0)), (fmpq(-1), fmpq(1))],
                 scales=[1, 1, 1, 1]),
    "pair_A": dict(box=[(-SQRT3_UPPER, fmpq(0)), (fmpq(0), fmpq(1)), (fmpq(0), TWO_PI_UPPER), (fmpq(0), ZONE),
                        (fmpq(0), fmpq(1))], scales=[1, 1, 4, fmpq(1, 4), 4]),
    "pair_C": dict(box=[(-SQRT3_UPPER, fmpq(0)), (fmpq(0), fmpq(1)), (fmpq(0), TWO_PI_UPPER), (fmpq(0), ZONE),
                        (fmpq(0), fmpq(1))], scales=[1, 1, 4, fmpq(1, 4), 4]),
    "pair_D": dict(box=[(-SQRT3_UPPER, fmpq(0)), (fmpq(0), fmpq(1)), (fmpq(0), TWO_PI_UPPER), (fmpq(0), ZONE),
                        (fmpq(0), fmpq(1))], scales=[1, 1, 4, fmpq(1, 4), 4]),
}

GPU_CHARTS = {
    "bulk": dict(box=[(-1.7321, 0.0), (0.0, 1.0), (-1.7321, 0.0), (-1.0, 1.0)], scales=[1, 1, 1, 1], singular={},
                 regular="plain"),
    "dominant": dict(box=[(-1.7321, 0.0), (0.0, 1.0), (0.0, 6.2832), (0.0, 1 / 16)], scales=[1, 1, 4, 1 / 4],
                     singular={3: 1 / 64}, regular="plain"),
    "p1_t": dict(box=[(0.0, 3.1416), (0.0, 6.2832), (0.0, 1 / 8), (0.0, 1 / 4)], scales=[2, 8, 1 / 8, 2],
                 singular={3: 1 / 128}, regular="blowup", pieces=8),
    "p1_s": dict(box=[(0.0, 3.1416), (0.0, 6.2832), (0.0, 1 / 16), (0.0, 4.0)], scales=[2, 4, 1 / 8, 8],
                 singular={}, regular="blowup", pieces=8),
}
