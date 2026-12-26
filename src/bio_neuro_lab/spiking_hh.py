"""Biophysical Hodgkin-Huxley ODE, surrogate-gradient LIF SNN, and STDP plasticity.

Implements three foundational computational-neuroscience and neuromorphic models
on CPU (NumPy + PyTorch, single-threaded execution):

1. Hodgkin-Huxley (1952) squid giant axon conductance-based ODE (V, m, h, n)
   integrated with classical 4th-order Runge-Kutta (RK4).
2. Leaky Integrate-and-Fire (LIF) Spiking Neural Network (SNN) trained with
   surrogate-gradient BPTT (ATan and Fast Sigmoid surrogates) on synthetic
   temporal spike-pattern classification (rate, latency, and temporal XOR),
   reporting accuracy, mean spike sparsity, and analytical event-driven
   SynOps (AC) vs dense MAC ratios.
3. Unsupervised pair-based and online trace-based Spike-Timing-Dependent
   Plasticity (STDP) demonstrating causal LTP / anti-causal LTD asymmetry.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ensure_single_thread() -> None:
    """Keep PyTorch CPU execution deterministic and single-threaded."""
    if torch.get_num_threads() != 1:
        torch.set_num_threads(1)


def _vtrap_scalar(x: float, y: float) -> float:
    """Scalar numerically stable x / (exp(x / y) - 1) near x = 0."""
    ratio = x / y
    if abs(ratio) < 1e-6:
        return y * (1.0 - 0.5 * ratio + (ratio * ratio) / 12.0)
    if ratio > 700.0:
        return 0.0
    return x / math.expm1(ratio)


def _vtrap(x: float | np.ndarray, y: float) -> float | np.ndarray:
    """Numerically stable x / (exp(x / y) - 1) near the removable singularity x = 0."""
    if np.ndim(x) == 0:
        return _vtrap_scalar(float(x), y)
    ratio = np.asarray(x, dtype=np.float64) / y
    abs_r = np.abs(ratio)
    # Taylor expansion: r / (exp(r) - 1) = 1 - r/2 + r^2/12 - r^4/720 + ...
    small = y * (1.0 - 0.5 * ratio + (ratio * ratio) / 12.0)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        exact = np.asarray(x, dtype=np.float64) / np.expm1(ratio)
    return np.where(abs_r < 1e-6, small, exact)


# ---------------------------------------------------------------------------
# 1. Biophysical Hodgkin-Huxley (1952) neuron model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HHParams:
    """Standard Hodgkin-Huxley (1952) squid giant axon parameters (mV, ms, uA/cm^2).

    Default reversal potentials follow the -65 mV resting convention
    (Dayan & Abbott, 2001) so the equilibrium sits at approximately -65.0 mV.
    """

    c_m: float = 1.0  # uF / cm^2
    g_na: float = 120.0  # mS / cm^2
    g_k: float = 36.0  # mS / cm^2
    g_l: float = 0.3  # mS / cm^2
    e_na: float = 50.0  # mV
    e_k: float = -77.0  # mV
    e_l: float = -54.387  # mV


@dataclass(frozen=True)
class HHSimulationResult:
    """Outputs of a single Hodgkin-Huxley RK4 trajectory."""

    t_ms: np.ndarray
    v_mv: np.ndarray
    m: np.ndarray
    h: np.ndarray
    n: np.ndarray
    i_na: np.ndarray
    i_k: np.ndarray
    i_l: np.ndarray
    i_ext: np.ndarray
    spike_times_ms: np.ndarray
    firing_rate_hz: float
    peak_v_mv: float
    min_v_mv: float


@dataclass(frozen=True)
class HHThresholdResult:
    """All-or-none pulse threshold characterization for Hodgkin-Huxley."""

    pulse_ms: float
    threshold_ua_cm2: float
    subthreshold_ua_cm2: float
    suprathreshold_ua_cm2: float
    subthreshold_peak_mv: float
    suprathreshold_peak_mv: float


@dataclass(frozen=True)
class HHRefractoryResult:
    """Paired-pulse absolute and relative refractory period estimates."""

    absolute_refractory_ms: float
    relative_refractory_ms: float
    isi_grid_ms: np.ndarray
    evoked_standard: np.ndarray
    evoked_strong: np.ndarray


@dataclass(frozen=True)
class HHFiCurveResult:
    """Firing-rate vs injected current (f-I) curve for Hodgkin-Huxley."""

    currents_ua_cm2: np.ndarray
    firing_rates_hz: np.ndarray
    spike_counts: np.ndarray


def hh_rates(
    v_mv: float | np.ndarray,
) -> tuple[
    float | np.ndarray,
    float | np.ndarray,
    float | np.ndarray,
    float | np.ndarray,
    float | np.ndarray,
    float | np.ndarray,
]:
    """Return (alpha_m, beta_m, alpha_h, beta_h, alpha_n, beta_n) in 1/ms."""
    if np.ndim(v_mv) == 0:
        v = float(v_mv)
        am = 0.1 * _vtrap_scalar(-(v + 40.0), 10.0)
        bm = 4.0 * math.exp(-(v + 65.0) / 18.0)
        ah = 0.07 * math.exp(-(v + 65.0) / 20.0)
        bh = 1.0 / (1.0 + math.exp(-(v + 35.0) / 10.0))
        an = 0.01 * _vtrap_scalar(-(v + 55.0), 10.0)
        bn = 0.125 * math.exp(-(v + 65.0) / 80.0)
        return am, bm, ah, bh, an, bn

    alpha_m = 0.1 * _vtrap(-(v_mv + 40.0), 10.0)
    beta_m = 4.0 * np.exp(-(v_mv + 65.0) / 18.0)
    alpha_h = 0.07 * np.exp(-(v_mv + 65.0) / 20.0)
    beta_h = 1.0 / (1.0 + np.exp(-(v_mv + 35.0) / 10.0))
    alpha_n = 0.01 * _vtrap(-(v_mv + 55.0), 10.0)
    beta_n = 0.125 * np.exp(-(v_mv + 65.0) / 80.0)
    return alpha_m, beta_m, alpha_h, beta_h, alpha_n, beta_n


def hh_steady_state(v_mv: float) -> tuple[float, float, float]:
    """Return equilibrium gating variables (m_inf, h_inf, n_inf) at voltage v_mv."""
    am, bm, ah, bh, an, bn = hh_rates(v_mv)
    return (
        float(am / (am + bm)),
        float(ah / (ah + bh)),
        float(an / (an + bn)),
    )


def hh_currents(
    v_mv: float | np.ndarray,
    m: float | np.ndarray,
    h: float | np.ndarray,
    n: float | np.ndarray,
    params: HHParams = HHParams(),
) -> tuple[float | np.ndarray, float | np.ndarray, float | np.ndarray]:
    """Return ionic membrane currents (I_Na, I_K, I_L) in uA/cm^2."""
    i_na = params.g_na * (m**3) * h * (v_mv - params.e_na)
    i_k = params.g_k * (n**4) * (v_mv - params.e_k)
    i_l = params.g_l * (v_mv - params.e_l)
    return i_na, i_k, i_l


def _hh_deriv_scalar(
    v: float,
    m: float,
    h: float,
    n: float,
    i_ext: float,
    inv_c_m: float,
    g_na: float,
    g_k: float,
    g_l: float,
    e_na: float,
    e_k: float,
    e_l: float,
) -> tuple[float, float, float, float]:
    """Allocation-free scalar HH derivative for the RK4 inner loop."""
    am = 0.1 * _vtrap_scalar(-(v + 40.0), 10.0)
    bm = 4.0 * math.exp(-(v + 65.0) / 18.0)
    ah = 0.07 * math.exp(-(v + 65.0) / 20.0)
    bh = 1.0 / (1.0 + math.exp(-(v + 35.0) / 10.0))
    an = 0.01 * _vtrap_scalar(-(v + 55.0), 10.0)
    bn = 0.125 * math.exp(-(v + 65.0) / 80.0)

    i_na = g_na * m * m * m * h * (v - e_na)
    n2 = n * n
    i_k = g_k * n2 * n2 * (v - e_k)
    i_l = g_l * (v - e_l)

    return (
        (i_ext - i_na - i_k - i_l) * inv_c_m,
        am * (1.0 - m) - bm * m,
        ah * (1.0 - h) - bh * h,
        an * (1.0 - n) - bn * n,
    )


def hh_rhs(
    state: np.ndarray,
    i_ext: float,
    params: HHParams = HHParams(),
) -> np.ndarray:
    """Compute time derivative [dV/dt, dm/dt, dh/dt, dn/dt] for HH state."""
    dv, dm, dh, dn = _hh_deriv_scalar(
        float(state[0]),
        float(state[1]),
        float(state[2]),
        float(state[3]),
        float(i_ext),
        1.0 / params.c_m,
        params.g_na,
        params.g_k,
        params.g_l,
        params.e_na,
        params.e_k,
        params.e_l,
    )
    return np.array([dv, dm, dh, dn], dtype=np.float64)


def _detect_spikes(
    t_ms: np.ndarray,
    v_mv: np.ndarray,
    threshold_mv: float = 0.0,
    min_rearm_mv: float = -20.0,
) -> np.ndarray:
    """Detect upward crossings of threshold_mv with hysteresis re-arming."""
    armed = True
    spike_times: list[float] = []
    for idx in range(1, len(v_mv)):
        v_prev = v_mv[idx - 1]
        v_curr = v_mv[idx]
        if armed and v_prev < threshold_mv and v_curr >= threshold_mv:
            frac = (threshold_mv - v_prev) / max(v_curr - v_prev, 1e-12)
            t_cross = t_ms[idx - 1] + frac * (t_ms[idx] - t_ms[idx - 1])
            spike_times.append(float(t_cross))
            armed = False
        elif not armed and v_curr < min_rearm_mv:
            armed = True
    return np.asarray(spike_times, dtype=np.float64)


def simulate_hh(
    i_ext: float | np.ndarray | Callable[[float], float],
    t_ms: float = 100.0,
    dt_ms: float = 0.025,
    params: HHParams = HHParams(),
    init_state: np.ndarray | None = None,
    spike_threshold_mv: float = 0.0,
    warmup_ms: float = 0.0,
) -> HHSimulationResult:
    """Integrate the Hodgkin-Huxley (1952) ODE using fixed-step RK4.

    Args:
        i_ext: Injected current in uA/cm^2 (scalar, array of length n_steps, or f(t_ms)).
        t_ms: Total simulation duration in milliseconds.
        dt_ms: RK4 integration step in milliseconds (0.025 ms gives high accuracy).
        params: Biophysical HHParams.
        init_state: Optional [V0, m0, h0, n0]; defaults to steady state at -65 mV.
        spike_threshold_mv: Upward crossing voltage for spike detection.
        warmup_ms: Initial transient excluded from firing_rate_hz calculation.
    """
    n_steps = int(round(t_ms / dt_ms)) + 1
    t_arr = np.linspace(0.0, dt_ms * (n_steps - 1), n_steps, dtype=np.float64)

    if callable(i_ext):
        i_fn: Callable[[float], float] = lambda t: float(i_ext(t))
        i_arr = np.array([i_fn(float(t)) for t in t_arr], dtype=np.float64)
    elif isinstance(i_ext, np.ndarray):
        if i_ext.shape != (n_steps,):
            raise ValueError(f"i_ext array must have shape ({n_steps},), got {i_ext.shape}")
        i_arr = i_ext.astype(np.float64, copy=False)

        def i_fn(t: float) -> float:
            pos = np.clip(t / dt_ms, 0.0, n_steps - 1.0)
            i0 = int(pos)
            i1 = min(i0 + 1, n_steps - 1)
            frac = pos - i0
            return float((1.0 - frac) * i_arr[i0] + frac * i_arr[i1])

    else:
        const_i = float(i_ext)
        i_arr = np.full(n_steps, const_i, dtype=np.float64)
        i_fn = lambda _t: const_i

    if init_state is None:
        v0 = -65.0
        m0, h0, n0 = hh_steady_state(v0)
        y = np.array([v0, m0, h0, n0], dtype=np.float64)
    else:
        y = np.asarray(init_state, dtype=np.float64).copy()
        if y.shape != (4,):
            raise ValueError(f"init_state must have shape (4,), got {y.shape}")

    states = np.empty((n_steps, 4), dtype=np.float64)
    states[0] = y
    half_dt = 0.5 * dt_ms
    sixth_dt = dt_ms / 6.0
    inv_c_m = 1.0 / params.c_m
    g_na = params.g_na
    g_k = params.g_k
    g_l = params.g_l
    e_na = params.e_na
    e_k = params.e_k
    e_l = params.e_l

    v, m, h, n = float(y[0]), float(y[1]), float(y[2]), float(y[3])
    for idx in range(n_steps - 1):
        t0 = float(t_arr[idx])
        i0 = i_fn(t0)
        i_mid = i_fn(t0 + half_dt)
        i1 = i_fn(t0 + dt_ms)

        k1v, k1m, k1h, k1n = _hh_deriv_scalar(
            v, m, h, n, i0, inv_c_m, g_na, g_k, g_l, e_na, e_k, e_l
        )
        k2v, k2m, k2h, k2n = _hh_deriv_scalar(
            v + half_dt * k1v,
            m + half_dt * k1m,
            h + half_dt * k1h,
            n + half_dt * k1n,
            i_mid, inv_c_m, g_na, g_k, g_l, e_na, e_k, e_l,
        )
        k3v, k3m, k3h, k3n = _hh_deriv_scalar(
            v + half_dt * k2v,
            m + half_dt * k2m,
            h + half_dt * k2h,
            n + half_dt * k2n,
            i_mid, inv_c_m, g_na, g_k, g_l, e_na, e_k, e_l,
        )
        k4v, k4m, k4h, k4n = _hh_deriv_scalar(
            v + dt_ms * k3v,
            m + dt_ms * k3m,
            h + dt_ms * k3h,
            n + dt_ms * k3n,
            i1, inv_c_m, g_na, g_k, g_l, e_na, e_k, e_l,
        )

        v += sixth_dt * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        m += sixth_dt * (k1m + 2.0 * k2m + 2.0 * k3m + k4m)
        h += sixth_dt * (k1h + 2.0 * k2h + 2.0 * k3h + k4h)
        n += sixth_dt * (k1n + 2.0 * k2n + 2.0 * k3n + k4n)

        # Keep gating variables in physical [0, 1] bounds against tiny float drift.
        m = 0.0 if m < 0.0 else (1.0 if m > 1.0 else m)
        h = 0.0 if h < 0.0 else (1.0 if h > 1.0 else h)
        n = 0.0 if n < 0.0 else (1.0 if n > 1.0 else n)

        states[idx + 1, 0] = v
        states[idx + 1, 1] = m
        states[idx + 1, 2] = h
        states[idx + 1, 3] = n

    v_arr = states[:, 0]
    m_arr = states[:, 1]
    h_arr = states[:, 2]
    n_arr = states[:, 3]
    i_na, i_k, i_l = hh_currents(v_arr, m_arr, h_arr, n_arr, params)

    spikes = _detect_spikes(t_arr, v_arr, threshold_mv=spike_threshold_mv)
    meas_spikes = spikes[spikes >= warmup_ms]
    meas_duration_s = max((t_arr[-1] - warmup_ms) * 1e-3, 1e-9)
    rate_hz = float(len(meas_spikes) / meas_duration_s)

    return HHSimulationResult(
        t_ms=t_arr,
        v_mv=v_arr,
        m=m_arr,
        h=h_arr,
        n=n_arr,
        i_na=np.asarray(i_na, dtype=np.float64),
        i_k=np.asarray(i_k, dtype=np.float64),
        i_l=np.asarray(i_l, dtype=np.float64),
        i_ext=i_arr,
        spike_times_ms=spikes,
        firing_rate_hz=rate_hz,
        peak_v_mv=float(np.max(v_arr)),
        min_v_mv=float(np.min(v_arr)),
    )


def measure_hh_threshold(
    pulse_ms: float = 1.0,
    pulse_start_ms: float = 5.0,
    total_ms: float = 25.0,
    dt_ms: float = 0.025,
    i_low: float = 0.0,
    i_high: float = 20.0,
    n_iters: int = 24,
    params: HHParams = HHParams(),
    spike_threshold_mv: float = 0.0,
) -> HHThresholdResult:
    """Binary-search the all-or-none action-potential threshold for a brief pulse."""
    lo, hi = float(i_low), float(i_high)

    def _run_pulse(amp: float) -> HHSimulationResult:
        def i_fn(t: float) -> float:
            return amp if pulse_start_ms <= t < pulse_start_ms + pulse_ms else 0.0

        return simulate_hh(
            i_fn,
            t_ms=total_ms,
            dt_ms=dt_ms,
            params=params,
            spike_threshold_mv=spike_threshold_mv,
        )

    if len(_run_pulse(hi).spike_times_ms) == 0:
        raise RuntimeError(f"i_high={hi} did not trigger an action potential")

    for _ in range(n_iters):
        mid = 0.5 * (lo + hi)
        if len(_run_pulse(mid).spike_times_ms) > 0:
            hi = mid
        else:
            lo = mid

    sub_amp = max(lo - 0.1, 0.0)
    sup_amp = hi + 0.1
    sub_res = _run_pulse(sub_amp)
    sup_res = _run_pulse(sup_amp)

    return HHThresholdResult(
        pulse_ms=pulse_ms,
        threshold_ua_cm2=hi,
        subthreshold_ua_cm2=sub_amp,
        suprathreshold_ua_cm2=sup_amp,
        subthreshold_peak_mv=sub_res.peak_v_mv,
        suprathreshold_peak_mv=sup_res.peak_v_mv,
    )


def measure_hh_refractory_period(
    pulse_ms: float = 1.0,
    first_pulse_start_ms: float = 5.0,
    standard_amp_ua_cm2: float = 15.0,
    strong_amp_ua_cm2: float = 60.0,
    isi_grid_ms: np.ndarray | None = None,
    dt_ms: float = 0.025,
    params: HHParams = HHParams(),
    spike_threshold_mv: float = 0.0,
) -> HHRefractoryResult:
    """Measure absolute and relative refractory periods with a paired-pulse protocol.

    - Absolute refractory period: largest ISI where even `strong_amp_ua_cm2`
      fails to evoke a second action potential.
    - Relative refractory period: smallest ISI where `standard_amp_ua_cm2`
      reliably evokes a second action potential again.
    """
    if isi_grid_ms is None:
        isi_grid_ms = np.arange(4.0, 22.5, 0.5, dtype=np.float64)
    else:
        isi_grid_ms = np.asarray(isi_grid_ms, dtype=np.float64)

    evoked_standard = np.zeros(len(isi_grid_ms), dtype=bool)
    evoked_strong = np.zeros(len(isi_grid_ms), dtype=bool)

    for idx, isi in enumerate(isi_grid_ms):
        t2 = first_pulse_start_ms + float(isi)
        total_ms = t2 + 15.0

        def _make_pair(amp2: float) -> Callable[[float], float]:
            def i_fn(t: float) -> float:
                if first_pulse_start_ms <= t < first_pulse_start_ms + pulse_ms:
                    return standard_amp_ua_cm2
                if t2 <= t < t2 + pulse_ms:
                    return amp2
                return 0.0

            return i_fn

        res_std = simulate_hh(
            _make_pair(standard_amp_ua_cm2),
            t_ms=total_ms,
            dt_ms=dt_ms,
            params=params,
            spike_threshold_mv=spike_threshold_mv,
        )
        res_str = simulate_hh(
            _make_pair(strong_amp_ua_cm2),
            t_ms=total_ms,
            dt_ms=dt_ms,
            params=params,
            spike_threshold_mv=spike_threshold_mv,
        )
        evoked_standard[idx] = bool(np.any(res_std.spike_times_ms >= t2 - 0.1))
        evoked_strong[idx] = bool(np.any(res_str.spike_times_ms >= t2 - 0.1))

    abs_fail = isi_grid_ms[~evoked_strong]
    abs_ref = float(abs_fail[-1]) if len(abs_fail) > 0 else 0.0

    std_pass = isi_grid_ms[evoked_standard]
    rel_ref = float(std_pass[0]) if len(std_pass) > 0 else float("inf")

    return HHRefractoryResult(
        absolute_refractory_ms=abs_ref,
        relative_refractory_ms=rel_ref,
        isi_grid_ms=isi_grid_ms,
        evoked_standard=evoked_standard,
        evoked_strong=evoked_strong,
    )


def compute_hh_fi_curve(
    currents_ua_cm2: Sequence[float] | np.ndarray | None = None,
    t_ms: float = 250.0,
    warmup_ms: float = 50.0,
    dt_ms: float = 0.025,
    params: HHParams = HHParams(),
    spike_threshold_mv: float = 0.0,
) -> HHFiCurveResult:
    """Compute steady-state firing rate (Hz) vs constant injected current."""
    if currents_ua_cm2 is None:
        currents = np.array([0.0, 2.0, 4.0, 6.0, 6.5, 7.0, 8.0, 10.0, 15.0, 20.0, 30.0, 50.0])
    else:
        currents = np.asarray(currents_ua_cm2, dtype=np.float64)

    rates = np.empty_like(currents, dtype=np.float64)
    counts = np.empty(len(currents), dtype=np.int64)
    for idx, amp in enumerate(currents):
        res = simulate_hh(
            float(amp),
            t_ms=t_ms,
            dt_ms=dt_ms,
            params=params,
            spike_threshold_mv=spike_threshold_mv,
            warmup_ms=warmup_ms,
        )
        meas = res.spike_times_ms[res.spike_times_ms >= warmup_ms]
        counts[idx] = len(meas)
        rates[idx] = res.firing_rate_hz

    return HHFiCurveResult(
        currents_ua_cm2=currents,
        firing_rates_hz=rates,
        spike_counts=counts,
    )


# ---------------------------------------------------------------------------
# 2. Surrogate-gradient LIF Spiking Neural Network (PyTorch, CPU)
# ---------------------------------------------------------------------------


class _ATanSpike(torch.autograd.Function):
    """Heaviside step forward with normalized ATan surrogate gradient (Fang et al., 2021)."""

    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.save_for_backward(x)
        ctx.alpha = alpha
        return (x >= 0.0).to(x.dtype)

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor, None]:
        (x,) = ctx.saved_tensors
        alpha = ctx.alpha
        denom = 1.0 + (0.5 * math.pi * alpha * x) ** 2
        surrogate = (0.5 * alpha) / denom
        return grad_output * surrogate, None


class _FastSigmoidSpike(torch.autograd.Function):
    """Heaviside step forward with Fast Sigmoid surrogate gradient (Zenke & Ganguli, 2018)."""

    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx, x: torch.Tensor, slope: float) -> torch.Tensor:
        ctx.save_for_backward(x)
        ctx.slope = slope
        return (x >= 0.0).to(x.dtype)

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor, None]:
        (x,) = ctx.saved_tensors
        slope = ctx.slope
        surrogate = 1.0 / (1.0 + slope * x.abs()) ** 2
        return grad_output * surrogate, None


SurrogateKind = Literal["atan", "fast_sigmoid"]


def surrogate_spike(
    x: torch.Tensor,
    kind: SurrogateKind = "atan",
    alpha: float = 2.0,
) -> torch.Tensor:
    """Apply Heaviside spike emission with the selected surrogate derivative."""
    if kind == "atan":
        return _ATanSpike.apply(x, alpha)
    if kind == "fast_sigmoid":
        return _FastSigmoidSpike.apply(x, alpha)
    raise ValueError(f"Unknown surrogate kind: {kind!r}")


class LIFNetwork(nn.Module):
    """Two-layer feedforward LIF SNN with leaky integrator readout.

    Input shape:  (T, B, n_in)  binary spike trains (or real currents)
    Output logits: (B, n_out)   mean readout membrane potential over time
    """

    def __init__(
        self,
        n_in: int,
        n_hidden: int,
        n_out: int,
        beta_mem: float = 0.85,
        beta_out: float = 0.90,
        v_th: float = 1.0,
        surrogate: SurrogateKind = "atan",
        surrogate_alpha: float = 2.0,
    ) -> None:
        super().__init__()
        self.n_in = n_in
        self.n_hidden = n_hidden
        self.n_out = n_out
        self.beta_mem = beta_mem
        self.beta_out = beta_out
        self.v_th = v_th
        self.surrogate = surrogate
        self.surrogate_alpha = surrogate_alpha

        self.fc1 = nn.Linear(n_in, n_hidden)
        self.fc2 = nn.Linear(n_hidden, n_out)
        nn.init.xavier_uniform_(self.fc1.weight, gain=1.4)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight, gain=1.0)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run unrolled discrete-time LIF dynamics.

        Returns:
            logits: (B, n_out) mean readout membrane potential over time.
            h_spikes: (T, B, n_hidden) binary hidden spike tensor.
            out_traces: (T, B, n_out) readout membrane potential trajectory.
        """
        t_steps, batch, _ = x.shape
        device = x.device
        dtype = x.dtype

        v_h = torch.zeros(batch, self.n_hidden, device=device, dtype=dtype)
        v_o = torch.zeros(batch, self.n_out, device=device, dtype=dtype)

        h_spikes = []
        o_traces = []
        cur_h_all = self.fc1(x)

        for t in range(t_steps):
            v_h = self.beta_mem * v_h + cur_h_all[t]
            s_h = surrogate_spike(v_h - self.v_th, kind=self.surrogate, alpha=self.surrogate_alpha)
            # Soft reset preserves excess depolarization above threshold.
            v_h = v_h - s_h * self.v_th

            cur_o = self.fc2(s_h)
            v_o = self.beta_out * v_o + cur_o

            h_spikes.append(s_h)
            o_traces.append(v_o)

        h_spk_tensor = torch.stack(h_spikes, dim=0)
        o_trace_tensor = torch.stack(o_traces, dim=0)
        logits = o_trace_tensor.mean(dim=0)
        return logits, h_spk_tensor, o_trace_tensor


@dataclass(frozen=True)
class SpikeEfficiencyStats:
    """Analytical event-driven SynOps (AC) vs dense MAC operation accounting."""

    n_steps: int
    mean_input_spike_rate: float
    mean_hidden_spike_rate: float
    mean_hidden_sparsity: float
    synops_fc1_per_sample: float
    synops_fc2_per_sample: float
    total_synops_per_sample: float
    dense_macs_per_sample: float
    synops_to_mac_ratio: float


def compute_synops_stats(
    model: LIFNetwork,
    x_spikes: torch.Tensor,
    h_spikes: torch.Tensor,
) -> SpikeEfficiencyStats:
    """Compute analytical SynOps (accumulate) vs dense MAC counts per sample.

    For each linear layer l with input width d_in, output width d_out over T steps:
      - Dense synchronous MACs = T * d_in * d_out
      - Event-driven SynOps (AC) = (mean presynaptic spike rate) * T * d_in * d_out
    """
    t_steps = int(x_spikes.shape[0])
    in_rate = float(x_spikes.detach().ne(0).double().mean().item())
    h_rate = float(h_spikes.detach().ne(0).double().mean().item())
    h_sparsity = 1.0 - h_rate

    macs_fc1 = float(t_steps * model.n_in * model.n_hidden)
    macs_fc2 = float(t_steps * model.n_hidden * model.n_out)
    total_macs = macs_fc1 + macs_fc2

    synops_fc1 = in_rate * macs_fc1
    synops_fc2 = h_rate * macs_fc2
    total_synops = synops_fc1 + synops_fc2
    ratio = total_synops / max(total_macs, 1e-12)

    return SpikeEfficiencyStats(
        n_steps=t_steps,
        mean_input_spike_rate=in_rate,
        mean_hidden_spike_rate=h_rate,
        mean_hidden_sparsity=h_sparsity,
        synops_fc1_per_sample=synops_fc1,
        synops_fc2_per_sample=synops_fc2,
        total_synops_per_sample=total_synops,
        dense_macs_per_sample=total_macs,
        synops_to_mac_ratio=ratio,
    )


def make_rate_spike_dataset(
    n_samples: int = 480,
    n_steps: int = 24,
    n_in: int = 16,
    n_classes: int = 4,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Synthetic rate-coded spike trains: each class activates a distinct neuron group."""
    rng = np.random.default_rng(seed)
    labels = np.arange(n_samples) % n_classes
    rng.shuffle(labels)

    group_size = n_in // n_classes
    x = np.zeros((n_steps, n_samples, n_in), dtype=np.float32)
    for idx, cls in enumerate(labels):
        probs = np.full(n_in, 0.04, dtype=np.float32)
        start = int(cls) * group_size
        end = start + group_size
        probs[start:end] = 0.42
        x[:, idx, :] = (rng.random((n_steps, n_in)) < probs[None, :]).astype(np.float32)

    return torch.from_numpy(x), torch.from_numpy(labels.astype(np.int64))


def make_latency_spike_dataset(
    n_samples: int = 480,
    n_steps: int = 24,
    n_in: int = 16,
    n_classes: int = 2,
    seed: int = 43,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Synthetic latency-coded spike trains with identical total spike counts per sample.

    Class c fires a synchronized burst across each neuron at class-specific early/late
    window timing, so a purely rate-summing classifier cannot distinguish classes.
    """
    rng = np.random.default_rng(seed)
    labels = np.arange(n_samples) % n_classes
    rng.shuffle(labels)

    x = np.zeros((n_steps, n_samples, n_in), dtype=np.float32)
    half = n_in // 2
    for idx, cls in enumerate(labels):
        # Every sample has exactly 1 spike per neuron (constant rate across classes).
        if n_classes == 2:
            t_a = 3 if cls == 0 else n_steps - 6
            t_b = n_steps - 6 if cls == 0 else 3
            for j in range(half):
                t = int(np.clip(t_a + rng.integers(-1, 2), 0, n_steps - 1))
                x[t, idx, j] = 1.0
            for j in range(half, n_in):
                t = int(np.clip(t_b + rng.integers(-1, 2), 0, n_steps - 1))
                x[t, idx, j] = 1.0
        else:
            centers = np.linspace(2, n_steps - 3, n_classes)
            center = int(round(centers[int(cls)]))
            for j in range(n_in):
                t = int(np.clip(center + rng.integers(-1, 2), 0, n_steps - 1))
                x[t, idx, j] = 1.0

    return torch.from_numpy(x), torch.from_numpy(labels.astype(np.int64))


def make_temporal_xor_dataset(
    n_samples: int = 640,
    n_steps: int = 24,
    n_in: int = 16,
    seed: int = 44,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Synthetic temporal XOR spike trains with equal total spike count in every sample.

    Channel group A (first half) and group B (second half) each emit exactly one
    jittered burst per neuron, either EARLY (0) or LATE (1).
    Target label = bit_A XOR bit_B:
      - (EARLY, EARLY) -> class 0
      - (LATE,  LATE)  -> class 0
      - (EARLY, LATE)  -> class 1
      - (LATE,  EARLY) -> class 1
    """
    rng = np.random.default_rng(seed)
    half = n_in // 2
    x = np.zeros((n_steps, n_samples, n_in), dtype=np.float32)
    labels = np.zeros(n_samples, dtype=np.int64)

    t_early = 4
    t_late = n_steps - 5

    for idx in range(n_samples):
        pattern = idx % 4
        bit_a = pattern // 2
        bit_b = pattern % 2
        labels[idx] = bit_a ^ bit_b

        ta = t_early if bit_a == 0 else t_late
        tb = t_early if bit_b == 0 else t_late
        for j in range(half):
            t = int(np.clip(ta + rng.integers(-1, 2), 0, n_steps - 1))
            x[t, idx, j] = 1.0
        for j in range(half, n_in):
            t = int(np.clip(tb + rng.integers(-1, 2), 0, n_steps - 1))
            x[t, idx, j] = 1.0

    perm = rng.permutation(n_samples)
    return torch.from_numpy(x[:, perm, :]), torch.from_numpy(labels[perm])


@dataclass(frozen=True)
class SNNTrainResult:
    """Summary of surrogate-gradient LIF SNN training and efficiency metrics."""

    task: str
    surrogate: SurrogateKind
    n_train: int
    n_test: int
    epochs: int
    train_acc: float
    test_acc: float
    loss_history: list[float]
    efficiency: SpikeEfficiencyStats
    elapsed_s: float


def train_lif_snn(
    task: Literal["rate", "latency", "temporal_xor"],
    surrogate: SurrogateKind = "atan",
    n_hidden: int = 32,
    n_steps: int = 24,
    n_in: int = 16,
    n_train: int = 400,
    n_test: int = 160,
    epochs: int = 60,
    batch_size: int = 64,
    lr: float = 2e-2,
    l1_spike_reg: float = 0.02,
    seed: int = 0,
) -> SNNTrainResult:
    """Train a 2-layer LIF SNN via surrogate-gradient BPTT on a synthetic spike task."""
    _ensure_single_thread()
    torch.manual_seed(seed)
    np.random.seed(seed)

    total = n_train + n_test
    if task == "rate":
        n_classes = 4
        x_all, y_all = make_rate_spike_dataset(total, n_steps=n_steps, n_in=n_in, n_classes=n_classes, seed=seed + 10)
    elif task == "latency":
        n_classes = 2
        x_all, y_all = make_latency_spike_dataset(total, n_steps=n_steps, n_in=n_in, n_classes=n_classes, seed=seed + 20)
    elif task == "temporal_xor":
        n_classes = 2
        x_all, y_all = make_temporal_xor_dataset(total, n_steps=n_steps, n_in=n_in, seed=seed + 30)
    else:
        raise ValueError(f"Unknown task: {task!r}")

    x_train, x_test = x_all[:, :n_train, :], x_all[:, n_train:, :]
    y_train, y_test = y_all[:n_train], y_all[n_train:]

    model = LIFNetwork(
        n_in=n_in,
        n_hidden=n_hidden,
        n_out=n_classes,
        beta_mem=0.85,
        beta_out=0.90,
        v_th=1.0,
        surrogate=surrogate,
        surrogate_alpha=2.0 if surrogate == "atan" else 10.0,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    loss_history: list[float] = []
    t0 = time.perf_counter()

    for _epoch in range(epochs):
        model.train()
        perm = torch.randperm(n_train)
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_train[:, idx, :]
            yb = y_train[idx]

            optimizer.zero_grad(set_to_none=True)
            logits, h_spk, _ = model(xb)
            ce_loss = F.cross_entropy(logits, yb)
            # Light activity penalty promotes sparse firing without sacrificing accuracy.
            spk_loss = l1_spike_reg * h_spk.mean()
            loss = ce_loss + spk_loss
            loss.backward()
            optimizer.step()

            epoch_loss += float(ce_loss.item())
            n_batches += 1
        loss_history.append(epoch_loss / max(n_batches, 1))

    elapsed_s = time.perf_counter() - t0

    model.eval()
    with torch.no_grad():
        tr_logits, _, _ = model(x_train)
        train_acc = float((tr_logits.argmax(dim=-1) == y_train).float().mean().item())

        te_logits, te_h_spk, _ = model(x_test)
        test_acc = float((te_logits.argmax(dim=-1) == y_test).float().mean().item())
        eff = compute_synops_stats(model, x_test, te_h_spk)

    return SNNTrainResult(
        task=task,
        surrogate=surrogate,
        n_train=n_train,
        n_test=n_test,
        epochs=epochs,
        train_acc=train_acc,
        test_acc=test_acc,
        loss_history=loss_history,
        efficiency=eff,
        elapsed_s=elapsed_s,
    )


# ---------------------------------------------------------------------------
# 3. Unsupervised STDP (Spike-Timing-Dependent Plasticity)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class STDPParams:
    """Asymmetric pair-based STDP parameters (Bi & Poo 1998; Song et al. 2000)."""

    a_plus: float = 0.01  # LTP amplitude (causal: pre before post, dt > 0)
    a_minus: float = 0.0105  # LTD amplitude (anti-causal: post before pre, dt < 0)
    tau_plus_ms: float = 20.0
    tau_minus_ms: float = 20.0
    w_min: float = 0.0
    w_max: float = 1.0


@dataclass(frozen=True)
class STDPCurveResult:
    """Comparison of online trace-based STDP against the exact pair-based curve."""

    delta_t_ms: np.ndarray
    dw_exact: np.ndarray
    dw_trace: np.ndarray
    max_abs_err: float


@dataclass(frozen=True)
class STDPCompetitionResult:
    """Unsupervised multi-synapse STDP competition outcome."""

    final_weights: np.ndarray
    causal_mean_w: float
    anticausal_mean_w: float
    causal_indices: np.ndarray
    anticausal_indices: np.ndarray


def stdp_delta_w(
    delta_t_ms: float | np.ndarray,
    params: STDPParams = STDPParams(),
) -> float | np.ndarray:
    """Analytical Bi & Poo STDP weight change for delta_t = t_post - t_pre (ms)."""
    dt = np.asarray(delta_t_ms, dtype=np.float64)
    dw = np.where(
        dt > 0.0,
        params.a_plus * np.exp(-dt / params.tau_plus_ms),
        np.where(
            dt < 0.0,
            -params.a_minus * np.exp(dt / params.tau_minus_ms),
            0.0,
        ),
    )
    if np.ndim(delta_t_ms) == 0:
        return float(dw)
    return dw


def simulate_stdp_trace(
    pre_spikes: np.ndarray,
    post_spikes: np.ndarray,
    dt_ms: float = 0.5,
    params: STDPParams = STDPParams(),
    w_init: float | np.ndarray = 0.5,
) -> np.ndarray:
    """Simulate online exponential-trace STDP for 1 or N presynaptic synapses.

    Args:
        pre_spikes: shape (T,) or (T, N) binary spike array.
        post_spikes: shape (T,) binary postsynaptic spike array.
        dt_ms: timestep in milliseconds.
        params: STDPParams.
        w_init: scalar or shape (N,) initial synaptic weights.

    Returns:
        Final weight array of shape (N,).
    """
    pre = np.asarray(pre_spikes, dtype=np.float64)
    if pre.ndim == 1:
        pre = pre[:, None]
    post = np.asarray(post_spikes, dtype=np.float64)
    t_steps, n_pre = pre.shape
    if post.shape != (t_steps,):
        raise ValueError(f"post_spikes shape must be ({t_steps},), got {post.shape}")

    if np.ndim(w_init) == 0:
        w = np.full(n_pre, float(w_init), dtype=np.float64)
    else:
        w = np.asarray(w_init, dtype=np.float64).copy()
        if w.shape != (n_pre,):
            raise ValueError(f"w_init shape must be ({n_pre},), got {w.shape}")

    decay_pre = math.exp(-dt_ms / params.tau_plus_ms)
    decay_post = math.exp(-dt_ms / params.tau_minus_ms)
    x_pre = np.zeros(n_pre, dtype=np.float64)
    x_post = 0.0

    for t in range(t_steps):
        x_pre *= decay_pre
        x_post *= decay_post

        s_pre = pre[t]
        s_post = post[t]

        # Update weights using traces from *prior* timesteps (strict causal/anti-causal order).
        if np.any(s_pre > 0.0):
            w -= params.a_minus * x_post * s_pre
        if s_post > 0.0:
            w += params.a_plus * x_pre * s_post

        x_pre += s_pre
        x_post += s_post
        np.clip(w, params.w_min, params.w_max, out=w)

    return w


def run_stdp_pairing_curve(
    delta_t_ms: np.ndarray | None = None,
    dt_ms: float = 0.5,
    params: STDPParams = STDPParams(),
    w_init: float = 0.5,
) -> STDPCurveResult:
    """Measure STDP asymmetry curve via online trace simulation vs closed-form rule."""
    if delta_t_ms is None:
        delta_t_ms = np.array([-80, -60, -40, -25, -15, -10, -5, -2, 0, 2, 5, 10, 15, 25, 40, 60, 80], dtype=np.float64)
    else:
        delta_t_ms = np.asarray(delta_t_ms, dtype=np.float64)

    t_anchor_ms = 100.0
    total_ms = 220.0
    t_steps = int(round(total_ms / dt_ms)) + 1

    dw_trace = np.empty_like(delta_t_ms, dtype=np.float64)
    for idx, d_t in enumerate(delta_t_ms):
        pre = np.zeros(t_steps, dtype=np.float64)
        post = np.zeros(t_steps, dtype=np.float64)
        i_pre = int(round(t_anchor_ms / dt_ms))
        i_post = int(round((t_anchor_ms + float(d_t)) / dt_ms))
        pre[i_pre] = 1.0
        post[i_post] = 1.0
        w_final = simulate_stdp_trace(pre, post, dt_ms=dt_ms, params=params, w_init=w_init)
        dw_trace[idx] = float(w_final[0] - w_init)

    dw_exact = np.asarray(stdp_delta_w(delta_t_ms, params), dtype=np.float64)
    max_err = float(np.max(np.abs(dw_trace - dw_exact)))

    return STDPCurveResult(
        delta_t_ms=delta_t_ms,
        dw_exact=dw_exact,
        dw_trace=dw_trace,
        max_abs_err=max_err,
    )


def stdp_causal_competition_demo(
    n_causal: int = 8,
    n_anticausal: int = 8,
    n_events: int = 120,
    isi_ms: float = 40.0,
    lead_lag_ms: float = 8.0,
    dt_ms: float = 0.5,
    params: STDPParams = STDPParams(),
    w_init: float = 0.5,
    seed: int = 7,
) -> STDPCompetitionResult:
    """Demonstrate unsupervised weight separation of causal vs anti-causal synapses."""
    rng = np.random.default_rng(seed)
    n_pre = n_causal + n_anticausal
    total_ms = (n_events + 2) * isi_ms
    t_steps = int(round(total_ms / dt_ms))

    pre = np.zeros((t_steps, n_pre), dtype=np.float64)
    post = np.zeros(t_steps, dtype=np.float64)

    for ev in range(1, n_events + 1):
        t_post = ev * isi_ms
        i_post = int(round(t_post / dt_ms))
        if 0 <= i_post < t_steps:
            post[i_post] = 1.0

        for j in range(n_causal):
            jitter = float(rng.uniform(-2.0, 2.0))
            i_pre = int(round((t_post - lead_lag_ms + jitter) / dt_ms))
            if 0 <= i_pre < t_steps:
                pre[i_pre, j] = 1.0

        for j in range(n_causal, n_pre):
            jitter = float(rng.uniform(-2.0, 2.0))
            i_pre = int(round((t_post + lead_lag_ms + jitter) / dt_ms))
            if 0 <= i_pre < t_steps:
                pre[i_pre, j] = 1.0

    w_final = simulate_stdp_trace(pre, post, dt_ms=dt_ms, params=params, w_init=w_init)
    causal_idx = np.arange(0, n_causal, dtype=np.int64)
    anti_idx = np.arange(n_causal, n_pre, dtype=np.int64)

    return STDPCompetitionResult(
        final_weights=w_final,
        causal_mean_w=float(np.mean(w_final[causal_idx])),
        anticausal_mean_w=float(np.mean(w_final[anti_idx])),
        causal_indices=causal_idx,
        anticausal_indices=anti_idx,
    )


# ---------------------------------------------------------------------------
# 4. Benchmark report
# ---------------------------------------------------------------------------


def run_benchmark() -> str:
    """Run CPU computational-neuroscience & neuromorphic benchmark suite."""
    _ensure_single_thread()
    t_start = time.perf_counter()

    # --- 1. Hodgkin-Huxley (1952) ---
    hh_rest = simulate_hh(0.0, t_ms=50.0, dt_ms=0.025)
    hh_thresh = measure_hh_threshold(pulse_ms=1.0, dt_ms=0.025)
    hh_ref = measure_hh_refractory_period(pulse_ms=1.0, dt_ms=0.025)
    hh_fi = compute_hh_fi_curve(
        currents_ua_cm2=[0.0, 4.0, 6.0, 6.5, 8.0, 10.0, 15.0, 20.0, 30.0, 50.0],
        t_ms=250.0,
        warmup_ms=50.0,
        dt_ms=0.025,
    )

    # --- 2. LIF SNN surrogate-gradient tasks ---
    snn_results = [
        train_lif_snn(task="rate", surrogate="atan", epochs=50, seed=0),
        train_lif_snn(task="latency", surrogate="atan", epochs=50, seed=1),
        train_lif_snn(task="temporal_xor", surrogate="fast_sigmoid", epochs=60, seed=2),
    ]

    # --- 3. Unsupervised STDP ---
    stdp_curve = run_stdp_pairing_curve()
    stdp_comp = stdp_causal_competition_demo()
    idx_pos10 = int(np.argmin(np.abs(stdp_curve.delta_t_ms - 10.0)))
    idx_neg10 = int(np.argmin(np.abs(stdp_curve.delta_t_ms - (-10.0))))
    dw_pos10 = float(stdp_curve.dw_trace[idx_pos10])
    dw_neg10 = float(stdp_curve.dw_trace[idx_neg10])

    total_s = time.perf_counter() - t_start

    lines: list[str] = [
        "### Scope & Hardware",
        "CPU-only computational-neuroscience and neuromorphic simulation (NumPy + PyTorch, `OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`).",
        "SynOps (`AC`) vs dense `MAC` ratios are analytical event-driven counts, not measurements on neuromorphic silicon.",
        f"Total benchmark wall time: {total_s:.2f} s.",
        "",
        "### Hodgkin-Huxley (1952) Biophysical Neuron (RK4, dt = 0.025 ms)",
        f"- Resting membrane potential (I_ext = 0): {hh_rest.v_mv[-1]:.3f} mV (drift: {hh_rest.peak_v_mv - hh_rest.min_v_mv:.4f} mV).",
        f"- All-or-none 1.0 ms pulse threshold: {hh_thresh.threshold_ua_cm2:.3f} uA/cm^2 "
        f"(subthreshold peak {hh_thresh.subthreshold_peak_mv:.1f} mV at {hh_thresh.subthreshold_ua_cm2:.2f} uA/cm^2 "
        f"vs suprathreshold peak {hh_thresh.suprathreshold_peak_mv:.1f} mV at {hh_thresh.suprathreshold_ua_cm2:.2f} uA/cm^2).",
        f"- Paired-pulse refractory period: absolute <= {hh_ref.absolute_refractory_ms:.1f} ms (60 uA/cm^2), "
        f"relative <= {hh_ref.relative_refractory_ms:.1f} ms (15 uA/cm^2).",
        "",
        "| I_ext (uA/cm^2) | Spikes (200 ms window) | Firing rate (Hz) |",
        "| --- | --- | --- |",
    ]
    for amp, cnt, rate in zip(hh_fi.currents_ua_cm2, hh_fi.spike_counts, hh_fi.firing_rates_hz):
        lines.append(f"| {amp:5.1f} | {int(cnt):d} | {rate:5.1f} |")

    lines.extend(
        [
            "",
            "### LIF SNN Surrogate-Gradient Classification (CPU BPTT)",
            "| Task | Surrogate | Test acc | Hidden sparsity | Input rate | SynOps (AC) | Dense MACs | SynOps/MAC | Time (s) |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for res in snn_results:
        eff = res.efficiency
        lines.append(
            f"| {res.task} | {res.surrogate} | {res.test_acc * 100:.1f}% | "
            f"{eff.mean_hidden_sparsity * 100:.1f}% | {eff.mean_input_spike_rate * 100:.1f}% | "
            f"{eff.total_synops_per_sample:.1f} | {eff.dense_macs_per_sample:.0f} | "
            f"{eff.synops_to_mac_ratio:.3f} | {res.elapsed_s:.2f} |"
        )

    lines.extend(
        [
            "",
            "### Unsupervised STDP Plasticity (Online Trace vs Pair-Based)",
            f"- Causal LTP at dt = +10.0 ms: dw = {dw_pos10:+.6f}.",
            f"- Anti-causal LTD at dt = -10.0 ms: dw = {dw_neg10:+.6f}.",
            f"- Max |trace - exact| over [-80, +80] ms grid: {stdp_curve.max_abs_err:.2e}.",
            f"- Multi-synapse competition (8 causal at -8 ms vs 8 anti-causal at +8 ms, w0 = 0.500): "
            f"causal mean w = {stdp_comp.causal_mean_w:.3f}, anti-causal mean w = {stdp_comp.anticausal_mean_w:.3f}.",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    print(run_benchmark())
