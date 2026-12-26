"""Unit and integration tests for biophysical HH, LIF SNN, and STDP."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from bio_neuro_lab.spiking_hh import (
    HHParams,
    LIFNetwork,
    STDPParams,
    compute_hh_fi_curve,
    compute_synops_stats,
    hh_rates,
    hh_steady_state,
    make_latency_spike_dataset,
    make_rate_spike_dataset,
    make_temporal_xor_dataset,
    measure_hh_refractory_period,
    measure_hh_threshold,
    run_benchmark,
    run_stdp_pairing_curve,
    simulate_hh,
    simulate_stdp_trace,
    stdp_causal_competition_demo,
    stdp_delta_w,
    surrogate_spike,
    train_lif_snn,
)


# ---------------------------------------------------------------------------
# Hodgkin-Huxley (1952) biophysical verification
# ---------------------------------------------------------------------------


def test_hh_rate_singularities_finite_and_exact() -> None:
    am_40, _, _, _, _, _ = hh_rates(-40.0)
    _, _, _, _, an_55, _ = hh_rates(-55.0)
    assert math.isfinite(am_40) and math.isclose(am_40, 1.0, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isfinite(an_55) and math.isclose(an_55, 0.1, rel_tol=1e-9, abs_tol=1e-9)

    vec_v = np.array([-40.0 - 1e-8, -40.0, -40.0 + 1e-8, -55.0])
    am, bm, ah, bh, an, bn = hh_rates(vec_v)
    for arr in (am, bm, ah, bh, an, bn):
        assert np.all(np.isfinite(arr))
        assert np.all(arr > 0.0)


def test_hh_resting_potential_and_gating_bounds() -> None:
    res = simulate_hh(0.0, t_ms=100.0, dt_ms=0.025)
    assert -65.5 < res.v_mv[-1] < -64.5
    assert abs(res.v_mv[-1] - res.v_mv[0]) < 0.05
    assert len(res.spike_times_ms) == 0
    assert res.firing_rate_hz == 0.0
    for gate in (res.m, res.h, res.n):
        assert np.all(gate >= 0.0) and np.all(gate <= 1.0)


def test_hh_all_or_none_threshold_and_ionic_currents() -> None:
    thresh = measure_hh_threshold(pulse_ms=1.0, dt_ms=0.025)
    assert 5.0 < thresh.threshold_ua_cm2 < 10.0
    # Sharp all-or-none jump between subthreshold and suprathreshold responses.
    assert thresh.subthreshold_peak_mv < -30.0
    assert thresh.suprathreshold_peak_mv > 25.0
    assert thresh.suprathreshold_peak_mv - thresh.subthreshold_peak_mv > 60.0

    # Verify Na+ inward (negative) and K+ outward (positive) peak currents during AP.
    def pulse(t: float) -> float:
        return thresh.suprathreshold_ua_cm2 if 5.0 <= t < 6.0 else 0.0

    ap = simulate_hh(pulse, t_ms=25.0, dt_ms=0.025)
    assert len(ap.spike_times_ms) == 1
    assert np.min(ap.i_na) < -400.0
    assert np.max(ap.i_k) > 200.0
    assert ap.min_v_mv < -72.0  # afterhyperpolarization (undershoot)


def test_hh_refractory_period_ordering() -> None:
    ref = measure_hh_refractory_period(pulse_ms=1.0, dt_ms=0.025)
    assert 4.0 <= ref.absolute_refractory_ms < 15.0
    assert ref.absolute_refractory_ms <= ref.relative_refractory_ms < 22.0
    assert not bool(ref.evoked_strong[0])
    assert bool(ref.evoked_standard[-1])


def test_hh_fi_curve_type_ii_excitability() -> None:
    fi = compute_hh_fi_curve(
        currents_ua_cm2=[0.0, 2.0, 4.0, 7.0, 10.0, 20.0, 40.0],
        t_ms=250.0,
        warmup_ms=50.0,
        dt_ms=0.025,
    )
    # Silent below rheobase (~6.2 uA/cm^2)
    assert fi.firing_rates_hz[0] == 0.0
    assert fi.firing_rates_hz[1] == 0.0
    assert fi.firing_rates_hz[2] == 0.0
    # Discontinuous Type-II jump above threshold and monotonic increase
    assert fi.firing_rates_hz[3] > 40.0
    assert np.all(np.diff(fi.firing_rates_hz[3:]) >= 0.0)
    assert fi.firing_rates_hz[-1] > 90.0


def test_hh_rk4_step_convergence() -> None:
    v0 = -65.0
    init = np.array([v0, *hh_steady_state(v0)], dtype=np.float64)
    ref = simulate_hh(10.0, t_ms=10.0, dt_ms=0.01, init_state=init, params=HHParams())
    coarse = simulate_hh(10.0, t_ms=10.0, dt_ms=0.04, init_state=init, params=HHParams())
    medium = simulate_hh(10.0, t_ms=10.0, dt_ms=0.02, init_state=init, params=HHParams())

    err_coarse = abs(coarse.v_mv[-1] - ref.v_mv[-1])
    err_medium = abs(medium.v_mv[-1] - ref.v_mv[-1])
    assert err_medium < 0.25 * err_coarse


# ---------------------------------------------------------------------------
# LIF SNN surrogate gradients, datasets, training & SynOps
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind,alpha", [("atan", 2.0), ("fast_sigmoid", 10.0)])
def test_surrogate_spike_forward_and_backward(kind: str, alpha: float) -> None:
    x = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0], dtype=torch.float32, requires_grad=True)
    y = surrogate_spike(x, kind=kind, alpha=alpha)  # type: ignore[arg-type]
    expected_fwd = torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0], dtype=torch.float32)
    assert torch.equal(y.detach(), expected_fwd)

    y.sum().backward()
    assert x.grad is not None
    grad = x.grad
    assert torch.all(grad > 0.0)
    # Symmetric and strictly peaked at x = 0.
    assert torch.allclose(grad[0], grad[4], atol=1e-6)
    assert torch.allclose(grad[1], grad[3], atol=1e-6)
    assert grad[2] > grad[1] > grad[0]

    if kind == "atan":
        expected_zero = 0.5 * alpha
    else:
        expected_zero = 1.0
    assert math.isclose(float(grad[2].item()), expected_zero, rel_tol=1e-6)


def test_lif_bptt_gradients_flow_to_input_weights() -> None:
    torch.manual_seed(0)
    net = LIFNetwork(n_in=8, n_hidden=12, n_out=2, surrogate="atan")
    x = (torch.rand(10, 4, 8) < 0.25).float()
    y = torch.tensor([0, 1, 0, 1], dtype=torch.long)

    logits, h_spk, _ = net(x)
    assert logits.shape == (4, 2)
    assert h_spk.shape == (10, 4, 12)
    assert set(torch.unique(h_spk).tolist()).issubset({0.0, 1.0})

    loss = torch.nn.functional.cross_entropy(logits, y)
    loss.backward()
    assert net.fc1.weight.grad is not None
    assert float(net.fc1.weight.grad.abs().sum().item()) > 0.0
    assert net.fc2.weight.grad is not None
    assert float(net.fc2.weight.grad.abs().sum().item()) > 0.0


def test_temporal_datasets_have_constant_spike_count() -> None:
    x_lat, y_lat = make_latency_spike_dataset(n_samples=64, n_steps=24, n_in=16, n_classes=2, seed=1)
    counts_lat = x_lat.sum(dim=(0, 2))
    assert torch.all(counts_lat == 16.0)
    assert set(y_lat.tolist()) == {0, 1}

    x_xor, y_xor = make_temporal_xor_dataset(n_samples=64, n_steps=24, n_in=16, seed=2)
    counts_xor = x_xor.sum(dim=(0, 2))
    assert torch.all(counts_xor == 16.0)
    assert set(y_xor.tolist()) == {0, 1}

    x_rate, y_rate = make_rate_spike_dataset(n_samples=64, n_steps=24, n_in=16, n_classes=4, seed=3)
    assert x_rate.shape == (24, 64, 16)
    assert set(y_rate.tolist()) == {0, 1, 2, 3}


def test_compute_synops_stats_exact_formula() -> None:
    net = LIFNetwork(n_in=10, n_hidden=20, n_out=4)
    x = torch.zeros(5, 2, 10)
    x[:, :, :2] = 1.0  # rate = 0.2
    h = torch.zeros(5, 2, 20)
    h[:, :, :5] = 1.0  # rate = 0.25

    stats = compute_synops_stats(net, x, h)
    expected_macs = 5 * (10 * 20 + 20 * 4)  # 1400
    expected_synops = 0.2 * (5 * 10 * 20) + 0.25 * (5 * 20 * 4)  # 200 + 100 = 300
    assert math.isclose(stats.dense_macs_per_sample, expected_macs, rel_tol=1e-9)
    assert math.isclose(stats.total_synops_per_sample, expected_synops, rel_tol=1e-9)
    assert math.isclose(stats.synops_to_mac_ratio, expected_synops / expected_macs, rel_tol=1e-9)
    assert math.isclose(stats.mean_hidden_sparsity, 0.75, rel_tol=1e-9)


def test_lif_snn_learns_rate_latency_and_temporal_xor() -> None:
    res_rate = train_lif_snn(task="rate", surrogate="atan", epochs=45, seed=0)
    assert res_rate.test_acc >= 0.95
    assert 0.2 < res_rate.efficiency.mean_hidden_sparsity < 1.0
    assert 0.0 < res_rate.efficiency.synops_to_mac_ratio < 0.7

    res_lat = train_lif_snn(task="latency", surrogate="atan", epochs=45, seed=1)
    assert res_lat.test_acc >= 0.95
    assert 0.0 < res_lat.efficiency.synops_to_mac_ratio < 0.6

    res_xor = train_lif_snn(task="temporal_xor", surrogate="fast_sigmoid", epochs=60, seed=2)
    assert res_xor.test_acc >= 0.95
    assert 0.0 < res_xor.efficiency.synops_to_mac_ratio < 0.6


# ---------------------------------------------------------------------------
# Unsupervised STDP plasticity
# ---------------------------------------------------------------------------


def test_stdp_asymmetry_and_trace_matches_exact() -> None:
    params = STDPParams(a_plus=0.01, a_minus=0.0105, tau_plus_ms=20.0, tau_minus_ms=20.0)
    assert stdp_delta_w(0.0, params) == 0.0
    assert stdp_delta_w(10.0, params) > 0.0  # causal LTP
    assert stdp_delta_w(-10.0, params) < 0.0  # anti-causal LTD
    assert math.isclose(
        stdp_delta_w(20.0, params) / params.a_plus,
        math.exp(-1.0),
        rel_tol=1e-9,
    )
    assert math.isclose(
        stdp_delta_w(-20.0, params) / (-params.a_minus),
        math.exp(-1.0),
        rel_tol=1e-9,
    )

    curve = run_stdp_pairing_curve(params=params)
    assert curve.max_abs_err < 1e-12
    assert np.all(curve.dw_trace[curve.delta_t_ms > 0] > 0.0)
    assert np.all(curve.dw_trace[curve.delta_t_ms < 0] < 0.0)


def test_stdp_weight_bounds_and_causal_competition() -> None:
    params = STDPParams(w_min=0.0, w_max=1.0)
    comp = stdp_causal_competition_demo(params=params, n_events=120, seed=7)
    assert np.all(comp.final_weights >= params.w_min)
    assert np.all(comp.final_weights <= params.w_max)
    assert comp.causal_mean_w > 0.90
    assert comp.anticausal_mean_w < 0.10

    # Direct clip test with extreme initial weights
    pre = np.zeros(20)
    post = np.zeros(20)
    pre[4] = 1.0
    post[8] = 1.0
    w_clipped = simulate_stdp_trace(pre, post, dt_ms=0.5, params=params, w_init=0.999)
    assert math.isclose(float(w_clipped[0]), 1.0, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# Benchmark report format
# ---------------------------------------------------------------------------


def test_run_benchmark_format_and_honest_labels() -> None:
    report = run_benchmark()
    heading_lines = [ln for ln in report.splitlines() if ln.startswith("#")]
    assert len(heading_lines) >= 3
    for ln in heading_lines:
        assert ln.startswith("### "), f"Unexpected non-### heading: {ln!r}"
    assert "CPU-only" in report
    assert "analytical" in report.lower()
    assert "Hodgkin-Huxley" in report
    assert "SynOps/MAC" in report
    assert "STDP" in report
