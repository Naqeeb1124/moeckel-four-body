# moeckel-four-body

Code and certificate records for the paper *Concave four-body relative equilibria are unstable, and Moeckel's conjecture holds for four bodies* (A. Alnaqeeb, 2026).

The paper proves that no concave planar four-body central configuration, for any positive masses, generates a spectrally stable relative equilibrium. With Tomar's theorem that every convex four-body central configuration is a nondegenerate minimum of the potential, this gives Moeckel's conjecture for four bodies. The proof is computer assisted: hand-proved lemmas reduce the theorem to inequalities on boxes in seven compact charts, and this code verifies them in rigorous interval and Taylor-model arithmetic (Arb through python-flint on the CPU, outward-rounded IEEE double intervals on the GPU).

Paper: [paper/moeckel_four_body.pdf](paper/moeckel_four_body.pdf), archived at [doi:10.5281/zenodo.24788415](https://doi.org/10.5281/zenodo.24788415). Appendix A maps each lemma and section to the code. This code is archived at [doi:10.5281/zenodo.24788481](https://doi.org/10.5281/zenodo.24788481).

## Requirements

- Python 3.11
- python-flint 0.9.0, PyTorch 2.11.0 (CUDA 12.8), NumPy 2.4.6, SymPy 1.14.0, pytest 9.1.1
- an NVIDIA GPU with float64 support for the GPU charts; the records were produced on an 8-core CPU and an RTX 3090
- optional: Lean 4 (v4.34.0-rc2) and Mathlib for `lean/`

```
pip install -r requirements.txt
```

## Reproduction

From the repository root, with `PYTHONPATH=.`:

```
python -m pytest -q tests
python scripts/cover_gpu.py bulk --degree 1 --log n4.log --out gpu_bulk.json
python scripts/cover_gpu.py dominant --log n4.log --out gpu_dominant.json
python scripts/cover_gpu.py p1_t --log n4.log --out gpu_p1_t.json
python scripts/cover_gpu.py p1_s --log n4.log --out gpu_p1_s.json
python scripts/cover_cpu.py pair_A --log n4.log --out cpu_pair_A.json
python scripts/cover_cpu.py pair_C --log n4.log --out cpu_pair_C.json
python scripts/cover_cpu.py pair_D --log n4.log --out cpu_pair_D.json
python scripts/cover_cpu.py bulk --initial 256 --log n4.log --out cpu_bulk.json
python scripts/certify_kites.py --prec 256 --out concave_kites.json
```

Both cover drivers take `--prec 256` for the 256-bit reruns and `--workers` for the number of CPU processes.

Each run writes a record with the number of leaf boxes per verdict and the number of unresolved boxes. Every chart must end with 0 unresolved boxes. The verdict counts should equal those in `results/certificates/n4/` and Tables 2 and 3 of the paper.

| chart | boxes | time |
|---|---:|---:|
| GPU bulk | 453,688 | 52 s |
| CPU bulk | 174,996 | 86 min |
| collision A | 14,004 | 25 min |
| collision C | 1,116 | 1 min |
| collision D | 2,306 | 2 min |
| dominant | 60,353 | 11 min |
| p1_t | 174,649 | 24 min |
| p1_s | 146,275 | 17 min |

Times are wall-clock on the hardware above. The test suite takes a few seconds.

Further checks:

```
python scripts/check_constants.py
python scripts/check_kite_limit.py
python scripts/check_gpu_containment.py --out containment.json
```

`check_constants.py` verifies the constants in the proofs of Proposition 10.9 and Theorem 10.11 by exact arithmetic in Q(sqrt 3) and Arb enclosures. `check_kite_limit.py` checks symbolically that p0 = O(eps^2) and p1 = O(eps) where the kite charts of Remark 6.4 meet the (1+3)-gons. `check_gpu_containment.py` compares GPU enclosures with Arb on random boxes.

The Lean files prove the polynomial root facts behind the instability certificate (Lemma 2.2): a monic real polynomial with a negative coefficient cannot have all roots real and nonpositive, and an even real polynomial of degree 2N that changes sign N times on the positive axis has 2N distinct real roots.

```
cd lean
lake exe cache get
lake build
```

## Layout

```
moeckel/fourbody/   charts, configurations, exclusion lemmas, linearization, Taylor models, CPU and GPU verdicts
moeckel/kite.py     quartic, discriminant and interval helpers; concave kites
moeckel/linear.py   reduced linearization (used by the kite tests)
moeckel/potential.py
scripts/            cover drivers and checks
tests/
lean/               Lean 4 proofs for the instability certificate
results/certificates/n4/            records of the seven covers and the 256-bit reruns
results/certificates/concave_kites.json
paper/              the paper
```

## License

Code: MIT (see `LICENSE`). The paper PDF is licensed under CC BY 4.0 (see `paper/LICENSE`).

## Citation

A. Alnaqeeb, *Concave four-body relative equilibria are unstable, and Moeckel's conjecture holds for four bodies*, preprint (2026), doi:10.5281/zenodo.24788415.

Code: A. Alnaqeeb, *moeckel-four-body* v1.0 (2026), doi:10.5281/zenodo.24788481. See `CITATION.cff`.
