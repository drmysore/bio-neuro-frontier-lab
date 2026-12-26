# Computational Biology & Neuromorphic AI Lab

CPU-verifiable PyTorch and NumPy reference implementations, **31 passing CPU unit tests**, and reproducible benchmarks spanning `E(n)/SE(3)`-equivariant molecular graph neural networks (`EGNN`), synthetic protein secondary-structure contact-map invariance, biophysical Hodgkin-Huxley (1952) neurons, surrogate-gradient LIF spiking neural networks, and unsupervised STDP plasticity.

> **Scope note:** All geometries, potentials, spike patterns, and SynOps/MAC ratios are **CPU synthetic simulations / analytical counts**, **not** wet-lab, DFT/PDB, or neuromorphic silicon measurements.

## Implemented Modules (2)

| Module | Technique & Scope | Headline Result (`RESULTS.md`) |
|---|---|---|
| [`se3_equivariant.py`](src/bio_neuro_lab/se3_equivariant.py) | `EGNN` (`SO(3)`/`O(3)`/`T(3)` equivariance), LJ forces & protein contact maps | `SO(3)+T(3)` force equivariance `1.41e-18`, net force `2.07e-19`; **`3,793.4×`** better OOD energy MAE (`0.0762` vs `288.9176`) |
| [`spiking_hh.py`](src/bio_neuro_lab/spiking_hh.py) | Hodgkin-Huxley RK4 ODE, LIF surrogate-gradient SNN & STDP plasticity | Rest `-64.996 mV`, AP threshold `6.915 uA/cm²`; temporal XOR `100.0%` at `96.1%` sparsity (`0.041` SynOps/MAC); STDP err `4.68e-17` |

## Docs & Reproducibility

- [`RESULTS.md`](RESULTS.md) — Generated benchmark tables across both modules.
- Research notes: [`se3_equivariant`](docs/research/se3_equivariant.md) · [`spiking_hh`](docs/research/spiking_hh.md).

```bash
pip install -e ".[dev]"
OMP_NUM_THREADS=1 pytest -q
PYTHONPATH=src OMP_NUM_THREADS=1 python -m benchmarks.run_all
```
