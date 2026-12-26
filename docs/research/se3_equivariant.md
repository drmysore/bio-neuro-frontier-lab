# E(n)/SE(3)-Equivariant Graph Neural Network (`se3_equivariant`)

**Scope disclaimer:** All experiments in this module are **CPU-only synthetic molecular ML simulations** executed with `OMP_NUM_THREADS=1` and `torch.set_num_threads(1)` (PyTorch `2.16.0+cpu`, NumPy `2.5.5`). No real DFT calculations, MD trajectories, or PDB crystal structures are used.

## Architecture Overview

[`se3_equivariant.py`](../../src/bio_neuro_lab/se3_equivariant.py) implements the E(n)-Equivariant Graph Neural Network (`EGNN`, Satorras et al., ICML 2021) alongside a parameter-matched non-equivariant raw-coordinate baseline (`BaselineRawCoordGNN`).

For each ordered pair $(i, j)$ with $i \neq j$, an `EGNNLayer` computes:

$$
m_{ij} = \phi_e\!\left(h_i^l,\, h_j^l,\, r(\|x_i^l - x_j^l\|^2),\, a_{ij}\right)
$$

$$
x_i^{l+1} = x_i^l + \frac{1}{N - 1} \sum_{j \neq i} \frac{x_i^l - x_j^l}{s_{ij}} \, \phi_x(m_{ij})
$$

$$
h_i^{l+1} = h_i^l + \phi_h\!\left(h_i^l,\, \sum_{j \neq i} m_{ij}\right)
$$

where $s_{ij} = 1$ (standard) or $s_{ij} = \sqrt{\|x_i^l - x_j^l\|^2 + \varepsilon} + 1$ (smooth normalized variant avoiding singularity at $r = 0$).

- **Global energy readout:** `EGNN.predict_energy` sums invariant node (and optionally pairwise) energy contributions over the graph, yielding a strictly E(3)-invariant scalar potential $E(h, x)$.
- **Exact conservative forces:** `EGNN.predict_energy_and_forces` differentiates the scalar energy via PyTorch autograd, $F_i = -\partial E / \partial x_i$. Because $E$ is invariant under translation and rotation, Noether's theorem enforces zero net force ($\sum_i F_i = 0$) and zero net torque ($\sum_i x_i \times F_i = 0$) automatically.
- **E(3) vs. SE(3) caveat:** Because all geometric features depend solely on pairwise squared distances $\|x_i - x_j\|^2$, the network is invariant to **both** proper rotations ($R \in \mathrm{SO}(3)$, $\det R = +1$) and improper reflections ($R \in \mathrm{O}(3) \setminus \mathrm{SO}(3)$, $\det R = -1$). It therefore cannot distinguish enantiomers (mirror-image chiral molecules) without adding pseudoscalar/cross-product features to break reflection symmetry down to $\mathrm{SE}(3)$.
- **Distance-basis extension:** For steep short-range potentials such as Lennard-Jones ($r^{-12} - r^{-6}$), `SmoothDistanceBasis` expands squared distances into smooth inverse-power and Gaussian RBF features while preserving exact E(3) invariance and differentiability at $r = 0$.
- **Metric note:** Force evaluation reports **Force RMSE** (exact $\mathrm{SO}(3)$ invariant) rather than component-wise L1 MAE (which varies under basis rotation because the $\ell_1$ ball is not rotationally symmetric).

## Reproducing Verification & Benchmarks

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 /home/antigravity/drmysore/inference-frontier-2026/.venv/bin/pytest tests/test_se3_equivariant.py -q
PYTHONPATH=src OMP_NUM_THREADS=1 /home/antigravity/drmysore/inference-frontier-2026/.venv/bin/python -c "from bio_neuro_lab.se3_equivariant import run_benchmark; print(run_benchmark())"
```

- Pytest result: `16 passed in 29.10s`.

## Benchmark Output (Verbatim)

### Environment and Scope
CPU synthetic molecular ML simulation (PyTorch 2.16.0+cpu, NumPy 2.5.5, single-threaded CPU, `torch.set_num_threads(1)`).
Total benchmark runtime: 21.39s. Note: all geometries, potentials, and backbone maps are synthetic (no real DFT or PDB datasets).

### Exact Symmetry Verification (SO(3), O(3), and R^3)
| Model | Dtype | Group | Coord Equiv Err | Node Inv Err | Energy Inv Err | Force Equiv Err |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| EGNN | float64 | SO(3) | 8.88e-16 | 4.44e-16 | 5.55e-17 | 1.84e-18 |
| Baseline | float64 | SO(3) | 3.45e-04 | 4.58e-02 | 1.06e-03 | 3.95e-04 |
| EGNN | float64 | O(3) | 8.88e-16 | 4.44e-16 | 5.55e-17 | 1.30e-18 |
| Baseline | float64 | O(3) | 3.76e-04 | 4.60e-02 | 7.77e-04 | 3.85e-04 |
| EGNN | float64 | T(3) | 3.55e-15 | 2.22e-16 | 0.00e+00 | 1.08e-18 |
| Baseline | float64 | T(3) | 4.39e-05 | 1.55e-01 | 8.02e-03 | 3.37e-04 |
| EGNN | float64 | SO(3)+T(3) | 1.78e-15 | 4.44e-16 | 5.55e-17 | 1.41e-18 |
| Baseline | float64 | SO(3)+T(3) | 3.57e-04 | 1.34e-01 | 8.69e-03 | 3.54e-04 |
| EGNN | float32 | SO(3)+T(3) | 4.77e-07 | 2.38e-07 | 5.96e-08 | 6.69e-10 |
| Baseline | float32 | SO(3)+T(3) | 3.54e-04 | 5.07e-02 | 1.90e-03 | 3.17e-04 |

### Conservative Force and Conservation Checks (float64)
| Model | Autograd vs FD Max Err | Net Force Norm `\|\|sum F_i\|\|` | Net Torque Norm `\|\|sum x_i x F_i\|\|` |
| :--- | ---: | ---: | ---: |
| EGNN | 5.40e-11 | 2.07e-19 | 9.82e-19 |
| Baseline | 6.32e-11 | 1.10e-03 | 5.70e-04 |

### Synthetic Lennard-Jones Cluster Energy and Force Regression (CPU)
Clusters: N=6 atoms, train=64 (canonical frame), test ID=32, test OOD=32 (exact held-out clusters transformed by random SO(3) + T(3)).
Models: EGNN (13010 params, 8.28s) vs BaselineRawCoordGNN (12434 params, 6.58s), 60 epochs.
| Model | ID Energy MAE | OOD Energy MAE | ID Force RMSE | OOD Force RMSE | OOD Net Force | OOD Net Torque |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| EGNN | 0.0762 | 0.0762 | 0.5208 | 0.5208 | 9.78e-07 | 7.70e-06 |
| BaselineRawCoordGNN | 0.4533 | 288.9176 | 3.8717 | 5.3490 | 3.38e+01 | 1.73e+02 |
Headline generalization gap: Baseline degrades 637.3x on Energy MAE and 1.4x on Force RMSE OOD; EGNN outperforms Baseline OOD by 3793.4x (Energy MAE) and 10.3x (Force RMSE).

### Synthetic Protein-Like Contact-Map Invariance Check (float64)
Structures: 16-residue idealized alpha-helix vs anti-parallel beta-sheet (C-alpha cutoff 8.0 A).
| Structure | Max Dist Inv Err (E(3)) | Max Contact Inv Err (E(3)) | Local (\|i-j\|=3,4) Rate | Long-Range (\|i-j\|>=6) Rate |
| :--- | ---: | ---: | ---: | ---: |
| Alpha-helix | 7.11e-15 | 0.00e+00 | 1.00 | 0.00 |
| Beta-sheet | 1.07e-14 | 0.00e+00 | 0.12 | 0.27 |
Helix vs beta-sheet distance Frobenius diff: 101.22 A; contact-map L1 diff: 76 pairs; mirror-image helix distance diff: 0.00e+00 A (E(3) ignores chirality).

## Key Takeaways

1. **Machine-precision symmetry:** `EGNN` achieves `10^-18` to `10^-15` error in `float64` and `10^-10` to `10^-7` error in `float32` across `SO(3)`, `O(3)`, `T(3)`, and combined `SO(3)+T(3)` rigid motions, while `BaselineRawCoordGNN` breaks every symmetry by orders of magnitude.
2. **Exact conservation laws:** Differentiating the invariant scalar potential produces exact conservative forces (`5.40e-11` max difference vs. central finite differences) with zero net force (`2.07e-19`) and zero net torque (`9.82e-19`). The non-equivariant baseline yields physically spurious self-forces and self-torques (`33.8` and `173.0` on OOD Lennard-Jones clusters).
3. **Zero OOD degradation under rigid transforms:** On identical held-out 6-atom Lennard-Jones clusters transformed by random `SO(3)+T(3)`, `EGNN` preserves ID accuracy verbatim (`0.0762` Energy MAE, `0.5208` Force RMSE), whereas `BaselineRawCoordGNN` collapses by `637.3x` in Energy MAE (`0.4533 -> 288.9176`).
4. **Structural contact-map invariance:** Pairwise Euclidean distance matrices and 8.0 A $C_\alpha$ contact maps separate idealized alpha-helices (local $i \to i+3,4$ rate `1.00`, long-range rate `0.00`) from anti-parallel beta-sheets (local rate `0.12`, long-range rate `0.27`) with exact $\mathrm{E}(3)$ invariance (`0.00` contact-map error). As expected for distance-only representations, right- and left-handed helices produce identical distance matrices (`0.00e+00` A diff).

## References

- V. G. Satorras, E. Hoogeboom, and M. Welling, *E(n) Equivariant Graph Neural Networks*, ICML 2021.
