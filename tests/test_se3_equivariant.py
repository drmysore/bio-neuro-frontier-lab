"""Tests for E(n)/SE(3)-equivariant GNN (EGNN), symmetry checks, LJ benchmark, and contact maps."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from bio_neuro_lab.se3_equivariant import (
    BaselineRawCoordGNN,
    EGNN,
    apply_rigid_transform,
    check_protein_contact_invariance,
    contact_map,
    lennard_jones_energy_and_forces,
    make_synthetic_alpha_helix,
    make_synthetic_beta_sheet,
    pairwise_distance_matrix,
    random_o3_reflection,
    random_so3,
    run_lj_benchmark,
    verify_conservation_laws,
    verify_symmetry,
)


@pytest.fixture(autouse=True)
def _single_thread_cpu() -> None:
    try:
        torch.set_num_threads(1)
    except RuntimeError:
        pass


def test_so3_and_o3_group_properties() -> None:
    rng = np.random.default_rng(7)
    eye = torch.eye(3, dtype=torch.float64)
    for _ in range(16):
        r_proper = random_so3(rng, dtype=torch.float64)
        assert torch.allclose(r_proper.T @ r_proper, eye, atol=1e-13)
        assert abs(float(torch.linalg.det(r_proper).item()) - 1.0) < 1e-13

        r_reflect = random_o3_reflection(rng, dtype=torch.float64)
        assert torch.allclose(r_reflect.T @ r_reflect, eye, atol=1e-13)
        assert abs(float(torch.linalg.det(r_reflect).item()) + 1.0) < 1e-13


@pytest.mark.parametrize("group", ["SO(3)", "O(3)", "T(3)", "SO(3)+T(3)", "O(3)+T(3)"])
def test_egnn_exact_equivariance_float64(group: str) -> None:
    rng = np.random.default_rng(11)
    torch.manual_seed(11)
    x = torch.tensor(rng.normal(scale=1.5, size=(2, 6, 3)), dtype=torch.float64)
    h = torch.tensor(rng.normal(size=(2, 6, 4)), dtype=torch.float64)

    egnn = EGNN(in_node_dim=4, hidden_dim=20, num_layers=3, normalize_coord_diff=True)
    report = verify_symmetry(egnn, h, x, model_name="EGNN", group=group, num_trials=6, seed=101)

    assert report.coord_equivariance_err < 1e-12
    assert report.node_invariance_err < 1e-12
    assert report.energy_invariance_err < 1e-12
    assert report.force_equivariance_err < 1e-12


def test_egnn_rbf_pair_readout_exact_equivariance_float64() -> None:
    rng = np.random.default_rng(19)
    torch.manual_seed(19)
    x = torch.tensor(rng.normal(scale=1.4, size=(2, 6, 3)), dtype=torch.float64)
    h = torch.tensor(rng.normal(size=(2, 6, 2)), dtype=torch.float64)

    egnn = EGNN(
        in_node_dim=2,
        hidden_dim=16,
        num_layers=2,
        normalize_coord_diff=True,
        use_distance_basis=True,
        use_pair_energy_readout=True,
    )
    report = verify_symmetry(
        egnn, h, x, model_name="EGNN-RBF", group="O(3)+T(3)", num_trials=6, seed=202
    )
    assert report.coord_equivariance_err < 1e-12
    assert report.node_invariance_err < 1e-12
    assert report.energy_invariance_err < 1e-12
    assert report.force_equivariance_err < 1e-12


def test_egnn_vs_baseline_float32_symmetry() -> None:
    rng = np.random.default_rng(23)
    torch.manual_seed(23)
    x = torch.tensor(rng.normal(scale=1.5, size=(2, 6, 3)), dtype=torch.float32)
    h = torch.tensor(rng.normal(size=(2, 6, 4)), dtype=torch.float32)

    egnn = EGNN(in_node_dim=4, hidden_dim=24, num_layers=3, normalize_coord_diff=True)
    baseline = BaselineRawCoordGNN(in_node_dim=4, hidden_dim=24, num_layers=3)

    r_egnn = verify_symmetry(
        egnn, h, x, model_name="EGNN", group="SO(3)+T(3)", translation_scale=1.0, seed=303
    )
    r_base = verify_symmetry(
        baseline, h, x, model_name="Baseline", group="SO(3)+T(3)", translation_scale=1.0, seed=303
    )

    assert r_egnn.coord_equivariance_err < 2e-5
    assert r_egnn.node_invariance_err < 2e-5
    assert r_egnn.energy_invariance_err < 2e-5
    assert r_egnn.force_equivariance_err < 2e-5

    assert r_base.coord_equivariance_err > 100.0 * r_egnn.coord_equivariance_err
    assert r_base.node_invariance_err > 1e-2
    assert r_base.energy_invariance_err > 1e-4
    assert r_base.force_equivariance_err > 1e-4


@pytest.mark.parametrize("group", ["SO(3)", "O(3)", "T(3)"])
def test_baseline_breaks_symmetries_float64(group: str) -> None:
    rng = np.random.default_rng(29)
    torch.manual_seed(29)
    x = torch.tensor(rng.normal(scale=1.5, size=(2, 6, 3)), dtype=torch.float64)
    h = torch.tensor(rng.normal(size=(2, 6, 4)), dtype=torch.float64)

    baseline = BaselineRawCoordGNN(in_node_dim=4, hidden_dim=20, num_layers=3)
    report = verify_symmetry(
        baseline, h, x, model_name="Baseline", group=group, num_trials=5, seed=404
    )

    assert report.coord_equivariance_err > 1e-5
    assert report.node_invariance_err > 1e-2
    assert report.energy_invariance_err > 1e-4
    assert report.force_equivariance_err > 1e-4


def test_egnn_permutation_equivariance() -> None:
    rng = np.random.default_rng(31)
    torch.manual_seed(31)
    n_atoms = 7
    x = torch.tensor(rng.normal(size=(n_atoms, 3)), dtype=torch.float64)
    h = torch.tensor(rng.normal(size=(n_atoms, 3)), dtype=torch.float64)
    perm = torch.tensor(rng.permutation(n_atoms), dtype=torch.long)

    egnn = EGNN(in_node_dim=3, hidden_dim=16, num_layers=2, normalize_coord_diff=True).double()
    egnn.eval()

    with torch.no_grad():
        h_ref, x_ref = egnn(h, x)
        h_perm, x_perm = egnn(h[perm], x[perm])
    e_ref, f_ref = egnn.predict_energy_and_forces(h, x)
    e_perm, f_perm = egnn.predict_energy_and_forces(h[perm], x[perm])

    assert torch.allclose(h_perm, h_ref[perm], atol=1e-13)
    assert torch.allclose(x_perm, x_ref[perm], atol=1e-13)
    assert torch.allclose(e_perm, e_ref, atol=1e-13)
    assert torch.allclose(f_perm, f_ref[perm], atol=1e-13)


def test_egnn_conservative_forces_and_conservation_laws() -> None:
    rng = np.random.default_rng(37)
    torch.manual_seed(37)
    x = torch.tensor(rng.normal(scale=1.5, size=(2, 6, 3)), dtype=torch.float64)
    h = torch.tensor(rng.normal(size=(2, 6, 4)), dtype=torch.float64)

    egnn = EGNN(in_node_dim=4, hidden_dim=20, num_layers=3, normalize_coord_diff=True).double()
    baseline = BaselineRawCoordGNN(in_node_dim=4, hidden_dim=20, num_layers=3).double()

    cons_egnn = verify_conservation_laws(egnn, h, x, fd_eps=1e-6)
    cons_base = verify_conservation_laws(baseline, h, x, fd_eps=1e-6)

    assert cons_egnn["fd_force_max_err"] < 1e-7
    assert cons_egnn["net_force_norm"] < 1e-12
    assert cons_egnn["net_torque_norm"] < 1e-12

    assert cons_base["fd_force_max_err"] < 1e-7
    assert cons_base["net_force_norm"] > 1e-4
    assert cons_base["net_torque_norm"] > 1e-4


def test_lennard_jones_analytic_forces_match_autograd() -> None:
    rng = np.random.default_rng(41)
    pts = rng.normal(scale=1.0, size=(6, 3))
    pts += np.arange(6)[:, None] * 1.4
    x = torch.tensor(pts, dtype=torch.float64, requires_grad=True)

    energy, analytic_forces = lennard_jones_energy_and_forces(x, sigma=1.1, epsilon=0.8)
    autograd_forces = -torch.autograd.grad(energy, x)[0]

    assert torch.allclose(analytic_forces, autograd_forces, atol=1e-11)
    assert analytic_forces.sum(dim=0).norm().item() < 1e-12
    assert torch.linalg.cross(x.detach(), analytic_forces, dim=-1).sum(dim=0).norm().item() < 1e-12

    rot = random_o3_reflection(rng, dtype=torch.float64)
    trans = torch.tensor([5.0, -3.0, 2.5], dtype=torch.float64)
    x_tf = apply_rigid_transform(x.detach(), rot, trans)
    e_tf, f_tf = lennard_jones_energy_and_forces(x_tf, sigma=1.1, epsilon=0.8)
    assert torch.allclose(e_tf, energy.detach(), atol=1e-12)
    assert torch.allclose(f_tf, analytic_forces.detach() @ rot.T, atol=1e-12)


def test_lj_cluster_ood_generalization_gap() -> None:
    res = run_lj_benchmark(seed=7)

    # EGNN must preserve ID accuracy identically under random SO(3) + T(3) transforms.
    assert np.isfinite(res.egnn_ood_energy_mae)
    assert np.isfinite(res.egnn_ood_force_rmse)
    assert abs(res.egnn_ood_energy_mae - res.egnn_id_energy_mae) < 1e-4
    assert abs(res.egnn_ood_force_rmse - res.egnn_id_force_rmse) < 1e-4
    assert res.egnn_ood_energy_mae < res.baseline_ood_energy_mae * 0.01
    assert res.egnn_ood_force_rmse < res.baseline_ood_force_rmse * 0.25
    assert res.egnn_net_force_ood < 1e-4
    assert res.egnn_net_torque_ood < 1e-4
    assert res.baseline_net_force_ood > 1e-1
    assert res.baseline_net_torque_ood > 1e-1


def test_protein_contact_map_invariance_and_signatures() -> None:
    summary = check_protein_contact_invariance(num_residues=16, cutoff=8.0, num_trials=8, seed=42)

    assert summary["helix_dist_invariance_err"] < 1e-12
    assert summary["helix_contact_invariance_err"] == 0.0
    assert summary["sheet_dist_invariance_err"] < 1e-12
    assert summary["sheet_contact_invariance_err"] == 0.0

    # Alpha-helix has strong local i -> i+3 / i+4 contacts and no long-range contacts.
    assert summary["helix_local_contact_rate"] > 0.9
    assert summary["helix_long_contact_rate"] == 0.0
    # Anti-parallel beta-sheet exhibits long-range inter-strand contacts.
    assert summary["sheet_long_contact_rate"] > summary["helix_long_contact_rate"]
    assert summary["helix_vs_sheet_contact_l1"] > 20.0

    # Pure distance/contact matrices are E(3)-invariant, so enantiomers match exactly.
    assert summary["helix_mirror_dist_diff"] < 1e-12

    helix = make_synthetic_alpha_helix(12, dtype=torch.float64)
    sheet = make_synthetic_beta_sheet(12, dtype=torch.float64)
    assert pairwise_distance_matrix(helix).shape == (12, 12)
    assert contact_map(sheet, cutoff=8.0).diagonal().abs().max().item() == 0.0
