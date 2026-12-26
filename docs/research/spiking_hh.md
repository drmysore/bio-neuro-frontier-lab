# Biophysical Hodgkin-Huxley, Surrogate-Gradient LIF SNN, and STDP

Implementation: [`src/bio_neuro_lab/spiking_hh.py`](../../src/bio_neuro_lab/spiking_hh.py)  
Tests: [`tests/test_spiking_hh.py`](../../tests/test_spiking_hh.py)

All experiments run on CPU (NumPy + PyTorch, `OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`).
No GPU or neuromorphic hardware is used or claimed; `SynOps` (`AC`) vs dense `MAC` ratios
are analytical event-driven counts derived from measured spike rates.

## 1. Hodgkin-Huxley (1952) Conductance-Based Neuron

The four-dimensional ODE tracks membrane potential $V$ (mV) and gating variables
$(m, h, n) \in [0, 1]^3$ using fixed-step classical 4th-order Runge-Kutta (RK4,
default `dt = 0.025 ms`):

$$C_m \frac{dV}{dt} = I_{\text{ext}}(t) - \bar{g}_{\text{Na}} m^3 h (V - E_{\text{Na}}) - \bar{g}_{\text{K}} n^4 (V - E_{\text{K}}) - \bar{g}_{L}(V - E_{L})$$

$$\frac{dx}{dt} = \alpha_x(V)(1 - x) - \beta_x(V)x, \qquad x \in \{m, h, n\}$$

Default parameters follow the `-65 mV` resting convention (`Dayan & Abbott, 2001`):
$C_m = 1.0\,\mu\text{F/cm}^2$, $\bar{g}_{\text{Na}} = 120$, $\bar{g}_{\text{K}} = 36$,
$\bar{g}_L = 0.3\,\text{mS/cm}^2$, $E_{\text{Na}} = 50$, $E_{\text{K}} = -77$,
$E_L = -54.387\,\text{mV}$.

Numerical notes:
- Removable singularities in $\alpha_m(-40\,\text{mV})$ and $\alpha_n(-55\,\text{mV})$
  use a Taylor expansion (`_vtrap_scalar` / `_vtrap`) near $|r| < 10^{-6}$, avoiding
  `0/0` NaNs and cancellation.
- The RK4 inner loop uses scalar `math.exp` / `math.expm1` with zero per-step NumPy
  array allocation, reducing runtime for the full HH benchmark from ~97 s to < 0.5 s.

Key measured dynamics (from `run_benchmark()`):
- Resting potential ($I_{\text{ext}} = 0$): **-64.996 mV** (drift 0.0072 mV over 50 ms).
- All-or-none 1.0 ms pulse threshold: **6.915 uA/cm^2** (subthreshold peak `-57.9 mV` at
  6.81 uA/cm^2 vs suprathreshold peak `+35.1 mV` at 7.01 uA/cm^2 — a 93.0 mV jump).
- Paired-pulse refractory period: absolute `<= 7.0 ms` (60 uA/cm^2 probe), relative
  `<= 12.5 ms` (15 uA/cm^2 probe).
- Type-II excitability in the $f$-$I$ curve: silent at 0–6.0 uA/cm^2, discontinuous
  jump to **55.0 Hz** at 6.5 uA/cm^2, increasing monotonically to **120.0 Hz** at
  50.0 uA/cm^2.

## 2. Surrogate-Gradient LIF Spiking Neural Network

`LIFNetwork` implements a two-layer discrete-time LIF network with soft reset
($V \leftarrow V - s V_{\text{th}}$) and a non-spiking leaky integrator readout whose
mean membrane potential over time supplies classification logits. Two custom
`torch.autograd.Function` surrogate derivatives are provided:

- **ATan** (Fang et al., 2021): $\sigma'(x) = \frac{\alpha / 2}{1 + (\frac{\pi}{2}\alpha x)^2}$
- **Fast Sigmoid** (Zenke & Ganguli, 2018): $\sigma'(x) = \frac{1}{(1 + k |x|)^2}$

Because `fc1` has no recurrent dependency across time, `self.fc1(x)` is hoisted out of
the timestep loop, preserving exact forward/backward math while reducing PyTorch
dispatch overhead.

Synthetic temporal tasks:
- `rate`: 4-class Poisson spike trains with distinct active neuron groups.
- `latency`: 2-class timing-only bursts with **exactly 16 spikes per sample** across
  both classes (rate-invariant).
- `temporal_xor`: 2-class `(EARLY/LATE, EARLY/LATE) -> bit_A XOR bit_B` with jitter
  and **exactly 16 spikes per sample** across all four quadrants.

Analytical operation accounting (`compute_synops_stats`):
- Dense synchronous baseline: $\text{MACs} = T (d_{\text{in}} d_h + d_h d_{\text{out}})$.
- Event-driven spiking estimate: $\text{SynOps (AC)} = r_{\text{in}} T d_{\text{in}} d_h + r_h T d_h d_{\text{out}}$,
  where $r_{\text{in}}, r_h$ are measured `float64` mean firing rates on the test split.

Measured results (`run_benchmark()`, 1 CPU thread):

| Task | Surrogate | Test acc | Hidden sparsity | Input rate | SynOps (AC) | Dense MACs | SynOps/MAC | Time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rate | atan | 100.0% | 90.3% | 13.3% | 1931.8 | 15360 | 0.126 | 4.29 |
| latency | atan | 100.0% | 89.9% | 4.2% | 667.3 | 13824 | 0.048 | 4.11 |
| temporal_xor | fast_sigmoid | 100.0% | 96.1% | 4.2% | 571.2 | 13824 | 0.041 | 5.11 |

Caveat: on these small synthetic datasets the high sparsity reflects both the sparse
input encoding and the light L1 firing-rate regularizer (`l1_spike_reg=0.02`); real
neuromorphic energy savings also depend on routing, membrane-state updates, memory
traffic, and spike-coding overhead not captured by SynOps/MAC ratios.

## 3. Unsupervised STDP Plasticity

`STDPParams` follows the asymmetric pair-based rule (Bi & Poo, 1998; Song, Miller &
Abbott, 2000) with slight depression dominance ($A_+ = 0.01$, $A_- = 0.0105$,
$\tau_+ = \tau_- = 20\,\text{ms}$, bounds $[0, 1]$):

$$\Delta w(\Delta t) = \begin{cases} +A_+ \exp(-\Delta t / \tau_+), & \Delta t > 0\;\text{(causal LTP)} \\ -A_- \exp(+\Delta t / \tau_-), & \Delta t < 0\;\text{(anti-causal LTD)} \\ 0, & \Delta t = 0 \end{cases}$$

where $\Delta t = t_{\text{post}} - t_{\text{pre}}$. The online exponential-trace
implementation (`simulate_stdp_trace`) updates weights using pre-update traces so strict
causal/anti-causal ordering is preserved.

Measured results (`run_benchmark()`):
- Causal LTP at `dt = +10.0 ms`: **+0.006065**
- Anti-causal LTD at `dt = -10.0 ms`: **-0.006369**
- Max `|trace - exact|` across `[-80, +80] ms`: **4.68e-17**
- Multi-synapse competition (8 causal at `-8 ms` vs 8 anti-causal at `+8 ms`,
  120 events, `w0 = 0.500`): causal mean `w = 1.000`, anti-causal mean `w = 0.000`.

## Reproduction

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 /home/antigravity/drmysore/inference-frontier-2026/.venv/bin/pytest tests/test_spiking_hh.py -q
PYTHONPATH=src OMP_NUM_THREADS=1 /home/antigravity/drmysore/inference-frontier-2026/.venv/bin/python -c "from bio_neuro_lab.spiking_hh import run_benchmark; print(run_benchmark())"
```

Total suite runtime observed: **15 passed in 36.13s**; standalone `run_benchmark()` wall
time: **18.99 s**.
