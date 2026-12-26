"""E(n)/SE(3)-equivariant graph neural network (EGNN) and symmetry benchmarks.

Implements the E(n)-Equivariant Graph Neural Network (Satorras et al., ICML 2021)
with invariant scalar messages over pairwise squared distances ``||x_i - x_j||^2``,
equivariant coordinate updates, invariant global energy readout, and exact
conservative forces via autograd ``F = -dE/dx``.

All benchmarks are CPU-only synthetic molecular ML simulations intended for
exact symmetry verification, physical conservation checks, and controlled OOD
generalization experiments against a non-equivariant raw-coordinate baseline GNN.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Dict, Tuple

import numpy as np
import torch
from torch import Tensor, nn


def _configure_cpu_single_thread() -> None:
    """Force single-threaded CPU execution for reproducible timings and numerics."""
    try:
        torch.set_num_threads(1)
    except RuntimeError:
        pass


def _build_mlp(
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
    *,
    act: nn.Module | None = None,
    last_gain: float | None = None,
) -> nn.Sequential:
    """Build a two-layer SiLU MLP with optional gain scaling on the final layer."""
    activation = act if act is not None else nn.SiLU()
    last = nn.Linear(hidden_dim, out_dim)
    if last_gain is not None:
        nn.init.xavier_uniform_(last.weight, gain=last_gain)
        nn.init.zeros_(last.bias)
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        activation,
        nn.Linear(hidden_dim, hidden_dim),
        nn.SiLU(),
        last,
    )


def pairwise_squared_distances(coords: Tensor) -> Tuple[Tensor, Tensor]:
    """Compute pairwise displacement vectors and squared distances.

    Args:
        coords: Tensor of shape ``(B, N, D)`` or ``(N, D)``.

    Returns:
        Tuple ``(diff, dist_sq)`` where:
            - ``diff[..., i, j, :] = coords[..., i, :] - coords[..., j, :]``
            - ``dist_sq[..., i, j, 0] = ||coords[..., i, :] - coords[..., j, :]||^2``
    """
    diff = coords.unsqueeze(-2) - coords.unsqueeze(-3)
    dist_sq = (diff * diff).sum(dim=-1, keepdim=True)
    return diff, dist_sq


def _off_diagonal_mask(num_nodes: int, dtype: torch.dtype, device: torch.device) -> Tensor:
    """Return a ``(1, N, N, 1)`` mask equal to 1 for ``i != j`` and 0 on the diagonal."""
    eye = torch.eye(num_nodes, dtype=torch.bool, device=device)
    return (~eye).to(dtype=dtype).unsqueeze(0).unsqueeze(-1)


class EGNNLayer(nn.Module):
    """Single E(n)-equivariant message passing layer (Satorras et al., ICML 2021).

    For each ordered pair ``(i, j)`` with ``i != j``:
        ``m_ij = phi_e(h_i, h_j, r_feat(||x_i - x_j||^2), a_ij)``
        ``x_i' = x_i + C * sum_{j != i} (x_i - x_j) / scale_ij * phi_x(m_ij)``
        ``h_i' = h_i + phi_h(h_i, sum_{j != i} m_ij)``

    Every term entering ``phi_e`` depends on coordinates exclusively through
    pairwise squared distances ``||x_i - x_j||^2``, guaranteeing exact E(n)
    equivariance of coordinates and exact E(n) invariance of node features.
    """

    def __init__(
        self,
        hidden_dim: int,
        edge_attr_dim: int = 0,
        *,
        distance_feature_dim: int = 1,
        normalize_coord_diff: bool = False,
        coord_update: bool = True,
        coord_tanh_clamp: float = 0.0,
        coord_init_gain: float = 0.001,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.edge_attr_dim = edge_attr_dim
        self.distance_feature_dim = distance_feature_dim
        self.normalize_coord_diff = normalize_coord_diff
        self.coord_update = coord_update
        self.coord_tanh_clamp = coord_tanh_clamp

        edge_in = 2 * hidden_dim + distance_feature_dim + edge_attr_dim
        self.edge_mlp = _build_mlp(edge_in, hidden_dim, hidden_dim)
        self.node_mlp = _build_mlp(2 * hidden_dim, hidden_dim, hidden_dim)

        if coord_update:
            self.coord_mlp: nn.Module | None = _build_mlp(
                hidden_dim, hidden_dim, 1, last_gain=coord_init_gain
            )
        else:
            self.coord_mlp = None

    def forward(
        self,
        h: Tensor,
        x: Tensor,
        edge_attr: Tensor | None = None,
        dist_features: Tensor | None = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Run one EGNN layer on batched node features and coordinates.

        Args:
            h: Node embeddings of shape ``(B, N, hidden_dim)``.
            x: Node coordinates of shape ``(B, N, D)``.
            edge_attr: Optional invariant edge features of shape ``(B, N, N, edge_attr_dim)``.
            dist_features: Optional precomputed invariant features of ``||x_i - x_j||^2``
                with shape ``(B, N, N, distance_feature_dim)``. If ``None``, raw squared
                distances ``||x_i - x_j||^2`` are used.

        Returns:
            Tuple ``(h_next, x_next, messages)``.
        """
        bsz, num_nodes, _ = h.shape
        diff, dist_sq = pairwise_squared_distances(x)
        mask = _off_diagonal_mask(num_nodes, h.dtype, h.device)

        h_i = h.unsqueeze(2).expand(bsz, num_nodes, num_nodes, self.hidden_dim)
        h_j = h.unsqueeze(1).expand(bsz, num_nodes, num_nodes, self.hidden_dim)

        d_feat = dist_sq if dist_features is None else dist_features
        inputs = [h_i, h_j, d_feat]
        if self.edge_attr_dim > 0:
            if edge_attr is None:
                raise ValueError("edge_attr is required when edge_attr_dim > 0")
            inputs.append(edge_attr)

        edge_input = torch.cat(inputs, dim=-1)
        messages = self.edge_mlp(edge_input) * mask

        if self.coord_mlp is not None:
            weights = self.coord_mlp(messages)
            if self.coord_tanh_clamp > 0.0:
                weights = self.coord_tanh_clamp * torch.tanh(weights / self.coord_tanh_clamp)
            weights = weights * mask

            if self.normalize_coord_diff:
                # Smooth norm + 1 avoids division-by-zero and keeps autograd finite at r=0.
                norm = torch.sqrt(dist_sq + 1e-12)
                direction = diff / (norm + 1.0)
            else:
                direction = diff

            denom = max(num_nodes - 1, 1)
            x_delta = (direction * weights).sum(dim=2) / denom
            x_next = x + x_delta
        else:
            x_next = x

        agg = messages.sum(dim=2)
        h_next = h + self.node_mlp(torch.cat([h, agg], dim=-1))
        return h_next, x_next, messages


class SmoothDistanceBasis(nn.Module):
    """Smooth E(n)-invariant expansion built solely from squared distances ``d^2``.

    Combines inverse-distance powers (naturally aligned with short-range molecular
    interactions such as Lennard-Jones) and Gaussian radial basis functions over
    ``d^2``. Because every operation depends only on ``||x_i - x_j||^2``, the output
    is infinitely differentiable everywhere (for ``eps > 0``) and strictly E(n)-invariant.
    """

    def __init__(
        self,
        num_rbf: int = 12,
        d_sq_min: float = 0.5,
        d_sq_max: float = 9.0,
        include_inverse_powers: bool = True,
        inv_eps: float = 0.1,
    ) -> None:
        super().__init__()
        self.include_inverse_powers = include_inverse_powers
        self.inv_eps = inv_eps
        centers = torch.linspace(d_sq_min, d_sq_max, num_rbf)
        width = (d_sq_max - d_sq_min) / max(num_rbf - 1, 1)
        gamma = 0.5 / (width * width)
        self.register_buffer("centers", centers)
        self.register_buffer("gamma", torch.tensor(gamma))

    @property
    def out_dim(self) -> int:
        return int(self.centers.numel()) + (2 if self.include_inverse_powers else 0)

    def forward(self, dist_sq: Tensor) -> Tensor:
        diff = dist_sq - self.centers.to(dtype=dist_sq.dtype, device=dist_sq.device)
        gamma = self.gamma.to(dtype=dist_sq.dtype, device=dist_sq.device)
        rbf = torch.exp(-gamma * diff * diff)
        if not self.include_inverse_powers:
            return rbf
        inv_r2 = 1.0 / (dist_sq + self.inv_eps)
        inv_r6 = inv_r2 * inv_r2 * inv_r2
        return torch.cat([inv_r2, inv_r6, rbf], dim=-1)


class EGNN(nn.Module):
    """E(n)-Equivariant Graph Neural Network with global invariant energy readout.

    Supports both coordinate-updating equivariant dynamics (``forward``) and
    scalar potential energy prediction (``predict_energy``) with exact conservative
    forces ``F = -dE/dx`` via PyTorch autograd (``predict_energy_and_forces``).
    """

    def __init__(
        self,
        in_node_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 3,
        edge_attr_dim: int = 0,
        *,
        normalize_coord_diff: bool = False,
        coord_update: bool = True,
        coord_tanh_clamp: float = 0.0,
        use_distance_basis: bool = False,
        use_pair_energy_readout: bool = False,
        basis_kwargs: Dict[str, float | int | bool] | None = None,
    ) -> None:
        super().__init__()
        self.in_node_dim = in_node_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.use_distance_basis = use_distance_basis
        self.use_pair_energy_readout = use_pair_energy_readout

        if use_distance_basis:
            kwargs = basis_kwargs or {}
            self.dist_basis: SmoothDistanceBasis | None = SmoothDistanceBasis(**kwargs)  # type: ignore[arg-type]
            dist_dim = self.dist_basis.out_dim
        else:
            self.dist_basis = None
            dist_dim = 1

        self.node_embed = nn.Linear(in_node_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [
                EGNNLayer(
                    hidden_dim,
                    edge_attr_dim=edge_attr_dim,
                    distance_feature_dim=dist_dim,
                    normalize_coord_diff=normalize_coord_diff,
                    coord_update=coord_update,
                    coord_tanh_clamp=coord_tanh_clamp,
                )
                for _ in range(num_layers)
            ]
        )
        self.node_energy_head = _build_mlp(hidden_dim, hidden_dim, 1)
        if use_pair_energy_readout:
            self.pair_energy_head: nn.Module | None = _build_mlp(
                hidden_dim + dist_dim, hidden_dim, 1
            )
        else:
            self.pair_energy_head = None

    def _compute_dist_features(self, x: Tensor) -> Tensor:
        _, dist_sq = pairwise_squared_distances(x)
        if self.dist_basis is not None:
            return self.dist_basis(dist_sq)
        return dist_sq

    def forward(
        self, h: Tensor, x: Tensor, edge_attr: Tensor | None = None
    ) -> Tuple[Tensor, Tensor]:
        """Return updated invariant node features ``h'`` and equivariant coords ``x'``."""
        squeeze = h.ndim == 2
        if squeeze:
            h = h.unsqueeze(0)
            x = x.unsqueeze(0)
            if edge_attr is not None:
                edge_attr = edge_attr.unsqueeze(0)

        h_curr = self.node_embed(h)
        x_curr = x
        for layer in self.layers:
            dist_feat = self._compute_dist_features(x_curr)
            h_curr, x_curr, _ = layer(h_curr, x_curr, edge_attr=edge_attr, dist_features=dist_feat)

        if squeeze:
            return h_curr.squeeze(0), x_curr.squeeze(0)
        return h_curr, x_curr

    def predict_energy(
        self, h: Tensor, x: Tensor, edge_attr: Tensor | None = None
    ) -> Tensor:
        """Predict strictly E(n)-invariant global potential energy per graph."""
        squeeze = h.ndim == 2
        if squeeze:
            h = h.unsqueeze(0)
            x = x.unsqueeze(0)
            if edge_attr is not None:
                edge_attr = edge_attr.unsqueeze(0)

        bsz, num_nodes, _ = h.shape
        mask = _off_diagonal_mask(num_nodes, h.dtype, h.device)

        h_curr = self.node_embed(h)
        x_curr = x
        last_messages = None
        last_dist_feat = None
        for layer in self.layers:
            last_dist_feat = self._compute_dist_features(x_curr)
            h_curr, x_curr, last_messages = layer(
                h_curr, x_curr, edge_attr=edge_attr, dist_features=last_dist_feat
            )

        node_e = self.node_energy_head(h_curr).squeeze(-1).sum(dim=-1)
        if self.pair_energy_head is not None and last_messages is not None and last_dist_feat is not None:
            pair_in = torch.cat([last_messages, last_dist_feat], dim=-1)
            pair_e = (self.pair_energy_head(pair_in) * mask).sum(dim=(1, 2, 3)) * 0.5
            energy = node_e + pair_e
        else:
            energy = node_e

        if energy.shape != (bsz,):
            energy = energy.view(bsz)
        return energy.squeeze(0) if squeeze else energy

    def predict_energy_and_forces(
        self,
        h: Tensor,
        x: Tensor,
        edge_attr: Tensor | None = None,
        *,
        create_graph: bool = False,
    ) -> Tuple[Tensor, Tensor]:
        """Predict global energy ``E`` and exact conservative forces ``F = -dE/dx``."""
        x_req = x if x.requires_grad else x.detach().requires_grad_(True)
        energy = self.predict_energy(h, x_req, edge_attr=edge_attr)
        grad_outputs = torch.ones_like(energy)
        forces = -torch.autograd.grad(
            energy,
            x_req,
            grad_outputs=grad_outputs,
            create_graph=create_graph,
            retain_graph=create_graph,
        )[0]
        return energy, forces


class BaselineRawCoordGNN(nn.Module):
    """Non-equivariant raw-coordinate message-passing GNN baseline.

    Mirrors ``EGNN`` in depth, width, and global readout, but feeds raw Cartesian
    coordinates ``(x_i, x_j)`` directly into edge messages and predicts unconstrained
    3D coordinate displacements ``phi_x(m_ij) in R^3``. It therefore breaks rotational,
    reflection, and translational symmetry.
    """

    def __init__(
        self,
        in_node_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 3,
        coord_dim: int = 3,
        *,
        coord_update: bool = True,
        use_pair_energy_readout: bool = False,
    ) -> None:
        super().__init__()
        self.in_node_dim = in_node_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.coord_dim = coord_dim
        self.coord_update = coord_update
        self.use_pair_energy_readout = use_pair_energy_readout

        self.node_embed = nn.Linear(in_node_dim, hidden_dim)
        self.edge_mlps = nn.ModuleList(
            [_build_mlp(2 * hidden_dim + 2 * coord_dim, hidden_dim, hidden_dim) for _ in range(num_layers)]
        )
        self.node_mlps = nn.ModuleList(
            [_build_mlp(2 * hidden_dim, hidden_dim, hidden_dim) for _ in range(num_layers)]
        )
        if coord_update:
            self.coord_mlps: nn.ModuleList | None = nn.ModuleList(
                [_build_mlp(hidden_dim, hidden_dim, coord_dim, last_gain=0.001) for _ in range(num_layers)]
            )
        else:
            self.coord_mlps = None
        self.node_energy_head = _build_mlp(hidden_dim, hidden_dim, 1)
        if use_pair_energy_readout:
            self.pair_energy_head: nn.Module | None = _build_mlp(
                hidden_dim + 2 * coord_dim, hidden_dim, 1
            )
        else:
            self.pair_energy_head = None

    def _run_layers(self, h: Tensor, x: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        bsz, num_nodes, _ = h.shape
        mask = _off_diagonal_mask(num_nodes, h.dtype, h.device)
        h_curr = self.node_embed(h)
        x_curr = x
        last_messages = None
        last_coord_pair = None
        for idx in range(self.num_layers):
            h_i = h_curr.unsqueeze(2).expand(bsz, num_nodes, num_nodes, self.hidden_dim)
            h_j = h_curr.unsqueeze(1).expand(bsz, num_nodes, num_nodes, self.hidden_dim)
            x_i = x_curr.unsqueeze(2).expand(bsz, num_nodes, num_nodes, self.coord_dim)
            x_j = x_curr.unsqueeze(1).expand(bsz, num_nodes, num_nodes, self.coord_dim)
            last_coord_pair = torch.cat([x_i, x_j], dim=-1)
            messages = self.edge_mlps[idx](torch.cat([h_i, h_j, last_coord_pair], dim=-1)) * mask
            if self.coord_mlps is not None:
                denom = max(num_nodes - 1, 1)
                x_curr = x_curr + (self.coord_mlps[idx](messages) * mask).sum(dim=2) / denom
            agg = messages.sum(dim=2)
            h_curr = h_curr + self.node_mlps[idx](torch.cat([h_curr, agg], dim=-1))
            last_messages = messages
        assert last_messages is not None and last_coord_pair is not None
        return h_curr, x_curr, last_messages, last_coord_pair

    def forward(self, h: Tensor, x: Tensor) -> Tuple[Tensor, Tensor]:
        squeeze = h.ndim == 2
        if squeeze:
            h = h.unsqueeze(0)
            x = x.unsqueeze(0)
        h_out, x_out, _, _ = self._run_layers(h, x)
        if squeeze:
            return h_out.squeeze(0), x_out.squeeze(0)
        return h_out, x_out

    def predict_energy(self, h: Tensor, x: Tensor) -> Tensor:
        squeeze = h.ndim == 2
        if squeeze:
            h = h.unsqueeze(0)
            x = x.unsqueeze(0)
        _, num_nodes, _ = h.shape
        mask = _off_diagonal_mask(num_nodes, h.dtype, h.device)
        h_out, _, last_messages, last_coord_pair = self._run_layers(h, x)
        node_e = self.node_energy_head(h_out).squeeze(-1).sum(dim=-1)
        if self.pair_energy_head is not None:
            pair_e = (
                self.pair_energy_head(torch.cat([last_messages, last_coord_pair], dim=-1)) * mask
            ).sum(dim=(1, 2, 3)) * 0.5
            energy = node_e + pair_e
        else:
            energy = node_e
        return energy.squeeze(0) if squeeze else energy

    def predict_energy_and_forces(
        self, h: Tensor, x: Tensor, *, create_graph: bool = False
    ) -> Tuple[Tensor, Tensor]:
        x_req = x if x.requires_grad else x.detach().requires_grad_(True)
        energy = self.predict_energy(h, x_req)
        forces = -torch.autograd.grad(
            energy,
            x_req,
            grad_outputs=torch.ones_like(energy),
            create_graph=create_graph,
            retain_graph=create_graph,
        )[0]
        return energy, forces


# ---------------------------------------------------------------------------
# Exact 3D group sampling: SO(3), O(3) reflections, and R^3 translations
# ---------------------------------------------------------------------------


def random_so3(
    rng: np.random.Generator, *, dtype: torch.dtype = torch.float64
) -> Tensor:
    """Sample a Haar-random proper 3D rotation ``R in SO(3)`` with ``det(R) = +1``."""
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    q = q * signs[np.newaxis, :]
    if np.linalg.det(q) < 0.0:
        q[:, 0] = -q[:, 0]
    return torch.tensor(q, dtype=dtype)


def random_o3_reflection(
    rng: np.random.Generator, *, dtype: torch.dtype = torch.float64
) -> Tensor:
    """Sample a random improper orthogonal matrix ``R in O(3) \\ SO(3)`` with ``det(R) = -1``."""
    r_so3 = random_so3(rng, dtype=dtype)
    flip = torch.diag(torch.tensor([-1.0, 1.0, 1.0], dtype=dtype))
    return r_so3 @ flip


def apply_rigid_transform(coords: Tensor, rotation: Tensor, translation: Tensor) -> Tensor:
    """Apply ``x' = x R^T + t`` to coordinates of shape ``(..., N, 3)``."""
    return coords @ rotation.transpose(-1, -2) + translation


@dataclass(frozen=True)
class SymmetryErrorReport:
    """Maximum absolute equivariance/invariance errors across random rigid transforms."""

    model_name: str
    dtype: str
    group: str
    num_trials: int
    coord_equivariance_err: float
    node_invariance_err: float
    energy_invariance_err: float
    force_equivariance_err: float


def verify_symmetry(
    model: nn.Module,
    h: Tensor,
    x: Tensor,
    *,
    model_name: str,
    group: str = "SO(3)+T(3)",
    num_trials: int = 8,
    translation_scale: float = 5.0,
    seed: int = 123,
) -> SymmetryErrorReport:
    """Measure exact symmetry errors of a model across random rigid transformations.

    Supported ``group`` values:
        - ``"SO(3)"``: proper rotations only (``det = +1, t = 0``)
        - ``"O(3)"``: improper reflections (``det = -1, t = 0``)
        - ``"T(3)"``: pure translations (``R = I, t != 0``)
        - ``"SO(3)+T(3)"``: full SE(3) rigid motions
        - ``"O(3)+T(3)"``: full E(3) orthogonal motions + translations
    """
    dtype = x.dtype
    rng = np.random.default_rng(seed)

    model_eval = model.to(dtype=dtype)
    model_eval.eval()

    with torch.no_grad():
        h_ref, x_ref = model_eval(h, x)
    e_ref, f_ref = model_eval.predict_energy_and_forces(h, x)
    e_ref = e_ref.detach()
    f_ref = f_ref.detach()

    coord_err = 0.0
    node_err = 0.0
    energy_err = 0.0
    force_err = 0.0

    for _ in range(num_trials):
        if group == "SO(3)":
            rot = random_so3(rng, dtype=dtype)
            trans = torch.zeros(3, dtype=dtype)
        elif group == "O(3)":
            rot = random_o3_reflection(rng, dtype=dtype)
            trans = torch.zeros(3, dtype=dtype)
        elif group == "T(3)":
            rot = torch.eye(3, dtype=dtype)
            trans = torch.tensor(
                rng.normal(scale=translation_scale, size=(3,)), dtype=dtype
            )
        elif group == "SO(3)+T(3)":
            rot = random_so3(rng, dtype=dtype)
            trans = torch.tensor(
                rng.normal(scale=translation_scale, size=(3,)), dtype=dtype
            )
        elif group == "O(3)+T(3)":
            rot = random_o3_reflection(rng, dtype=dtype)
            trans = torch.tensor(
                rng.normal(scale=translation_scale, size=(3,)), dtype=dtype
            )
        else:
            raise ValueError(f"Unsupported symmetry group: {group!r}")

        x_tf = apply_rigid_transform(x, rot, trans)
        with torch.no_grad():
            h_tf, x_out_tf = model_eval(h, x_tf)
        e_tf, f_tf = model_eval.predict_energy_and_forces(h, x_tf)

        x_expected = apply_rigid_transform(x_ref, rot, trans)
        f_expected = f_ref @ rot.transpose(-1, -2)

        coord_err = max(coord_err, float((x_out_tf - x_expected).abs().max().item()))
        node_err = max(node_err, float((h_tf - h_ref).abs().max().item()))
        energy_err = max(energy_err, float((e_tf.detach() - e_ref).abs().max().item()))
        force_err = max(force_err, float((f_tf.detach() - f_expected).abs().max().item()))

    dtype_str = "float64" if dtype == torch.float64 else "float32"
    return SymmetryErrorReport(
        model_name=model_name,
        dtype=dtype_str,
        group=group,
        num_trials=num_trials,
        coord_equivariance_err=coord_err,
        node_invariance_err=node_err,
        energy_invariance_err=energy_err,
        force_equivariance_err=force_err,
    )


def verify_conservation_laws(
    model: nn.Module,
    h: Tensor,
    x: Tensor,
    *,
    fd_eps: float = 1e-6,
) -> Dict[str, float]:
    """Verify autograd forces match central finite differences, zero net force, and zero net torque."""
    model.eval()
    energy, forces = model.predict_energy_and_forces(h, x)
    forces = forces.detach()

    # Central finite differences check on first graph (or single graph).
    x_single = x[0] if x.ndim == 3 else x
    h_single = h[0] if h.ndim == 3 else h
    f_single = forces[0] if forces.ndim == 3 else forces

    num_nodes, coord_dim = x_single.shape
    fd_forces = torch.zeros_like(x_single)
    with torch.no_grad():
        for i in range(num_nodes):
            for d in range(coord_dim):
                delta = torch.zeros_like(x_single)
                delta[i, d] = fd_eps
                e_plus = model.predict_energy(h_single, x_single + delta)
                e_minus = model.predict_energy(h_single, x_single - delta)
                fd_forces[i, d] = -(e_plus - e_minus) / (2.0 * fd_eps)

    fd_max_err = float((f_single - fd_forces).abs().max().item())

    # Translation invariance => sum_i F_i = 0 (Newton's third law).
    net_force = float(forces.sum(dim=-2).norm(dim=-1).max().item())
    # Rotation invariance => sum_i (x_i x F_i) = 0 (angular momentum conservation).
    torques = torch.linalg.cross(x, forces, dim=-1)
    net_torque = float(torques.sum(dim=-2).norm(dim=-1).max().item())

    return {
        "energy_sample": float(energy[0].item()) if energy.ndim > 0 else float(energy.item()),
        "fd_force_max_err": fd_max_err,
        "net_force_norm": net_force,
        "net_torque_norm": net_torque,
    }


# ---------------------------------------------------------------------------
# Synthetic 3D Lennard-Jones cluster energy & force benchmark
# ---------------------------------------------------------------------------


def lennard_jones_energy_and_forces(
    coords: Tensor, *, sigma: float = 1.0, epsilon: float = 1.0
) -> Tuple[Tensor, Tensor]:
    """Compute exact Lennard-Jones potential energy and analytic forces.

    ``V(x) = 4 * eps * sum_{i < j} [(sigma / r_ij)^12 - (sigma / r_ij)^6]``
    ``F_i = -dV / dx_i``
    """
    squeeze = coords.ndim == 2
    x = coords.unsqueeze(0) if squeeze else coords
    bsz, num_nodes, _ = x.shape

    diff, dist_sq = pairwise_squared_distances(x)
    mask = (~torch.eye(num_nodes, dtype=torch.bool, device=x.device)).unsqueeze(0)

    # Set diagonal distance to 1.0 safely so division produces zero after masking.
    dist_sq_2d = dist_sq.squeeze(-1)
    safe_r2 = torch.where(mask, dist_sq_2d, torch.ones_like(dist_sq_2d))
    inv_r2 = (sigma * sigma) / safe_r2
    inv_r6 = inv_r2 * inv_r2 * inv_r2
    inv_r12 = inv_r6 * inv_r6

    mask_f = mask.to(x.dtype)
    pair_energy = 4.0 * epsilon * (inv_r12 - inv_r6) * mask_f
    energy = 0.5 * pair_energy.sum(dim=(1, 2))

    # dV/dr_ij * (r_ij / r_ij) = -24 * eps * (2*inv_r12 - inv_r6) / r_ij^2 * (x_i - x_j)
    # F_i = -sum_{j!=i} dV/dx_i = +24 * eps * sum_{j!=i} (2*inv_r12 - inv_r6) * (x_i - x_j) / r_ij^2
    force_coeff = 24.0 * epsilon * (2.0 * inv_r12 - inv_r6) / safe_r2
    force_coeff = (force_coeff * mask_f).unsqueeze(-1)
    forces = (force_coeff * diff).sum(dim=2)

    if squeeze:
        return energy.squeeze(0), forces.squeeze(0)
    return energy, forces


def _canonical_lj_template(num_atoms: int, sigma: float = 1.0) -> np.ndarray:
    """Create a well-spaced 3D equilibrium-like cluster template near LJ minimum."""
    r_eq = (2.0 ** (1.0 / 6.0)) * sigma
    if num_atoms == 4:
        pts = np.array(
            [
                [1.0, 1.0, 1.0],
                [1.0, -1.0, -1.0],
                [-1.0, 1.0, -1.0],
                [-1.0, -1.0, 1.0],
            ],
            dtype=np.float64,
        )
        return pts * (r_eq / np.sqrt(8.0))
    if num_atoms == 5:
        h = np.sqrt(2.0 / 3.0) * r_eq
        pts = np.array(
            [
                [0.0, 0.0, h],
                [0.0, 0.0, -h],
                [r_eq / np.sqrt(3.0), 0.0, 0.0],
                [-r_eq / (2.0 * np.sqrt(3.0)), r_eq / 2.0, 0.0],
                [-r_eq / (2.0 * np.sqrt(3.0)), -r_eq / 2.0, 0.0],
            ],
            dtype=np.float64,
        )
        return pts
    if num_atoms == 6:
        # Regular octahedron with nearest-neighbor edge length r_eq.
        a = r_eq / np.sqrt(2.0)
        return np.array(
            [
                [a, 0.0, 0.0],
                [-a, 0.0, 0.0],
                [0.0, a, 0.0],
                [0.0, -a, 0.0],
                [0.0, 0.0, a],
                [0.0, 0.0, -a],
            ],
            dtype=np.float64,
        )
    # Generic golden-spiral spherical shell scaled so neighbors are near r_eq.
    indices = np.arange(num_atoms, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * indices / num_atoms)
    theta = np.pi * (1.0 + np.sqrt(5.0)) * indices
    radius = r_eq * (0.45 * np.sqrt(num_atoms) + 0.25)
    pts = np.stack(
        [radius * np.sin(phi) * np.cos(theta), radius * np.sin(phi) * np.sin(theta), radius * np.cos(phi)],
        axis=-1,
    )
    return pts


def generate_lj_dataset(
    num_samples: int,
    *,
    num_atoms: int = 6,
    sigma: float = 1.0,
    epsilon: float = 1.0,
    noise_std: float = 0.08,
    min_pair_dist: float = 0.96,
    random_orient: bool = False,
    translation_scale: float = 0.0,
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
) -> Dict[str, Tensor]:
    """Generate a synthetic dataset of 3D Lennard-Jones clusters with exact energies & forces."""
    rng = np.random.default_rng(seed)
    template = _canonical_lj_template(num_atoms, sigma=sigma)

    coords_list = []
    attempts = 0
    while len(coords_list) < num_samples:
        attempts += 1
        if attempts > num_samples * 50:
            raise RuntimeError("Failed to sample valid LJ cluster configurations.")
        # Mild isotropic breathing + local atomic jitter keeps clusters physically diverse.
        scale = rng.uniform(0.95, 1.35)
        pts = template * scale + rng.normal(scale=noise_std, size=template.shape)
        pts = pts - pts.mean(axis=0, keepdims=True)
        diff = pts[:, None, :] - pts[None, :, :]
        dists = np.sqrt((diff * diff).sum(axis=-1))
        np.fill_diagonal(dists, np.inf)
        if dists.min() < min_pair_dist * sigma:
            continue
        if random_orient:
            rot = random_so3(rng, dtype=torch.float64).numpy()
            pts = pts @ rot.T
        if translation_scale > 0.0:
            pts = pts + rng.normal(scale=translation_scale, size=(1, 3))
        coords_list.append(pts)

    coords_np = np.stack(coords_list, axis=0)
    coords_f64 = torch.tensor(coords_np, dtype=torch.float64)
    energies_f64, forces_f64 = lennard_jones_energy_and_forces(
        coords_f64, sigma=sigma, epsilon=epsilon
    )
    node_feats = torch.ones((num_samples, num_atoms, 1), dtype=dtype)
    return {
        "h": node_feats,
        "x": coords_f64.to(dtype=dtype),
        "energy": energies_f64.to(dtype=dtype),
        "forces": forces_f64.to(dtype=dtype),
    }


@dataclass(frozen=True)
class LJBenchmarkResult:
    """Comparison of EGNN vs raw-coordinate baseline GNN on LJ energy & force regression."""

    num_atoms: int
    num_train: int
    num_test: int
    epochs: int
    train_seconds_egnn: float
    train_seconds_baseline: float
    egnn_params: int
    baseline_params: int
    egnn_id_energy_mae: float
    egnn_id_force_rmse: float
    egnn_ood_energy_mae: float
    egnn_ood_force_rmse: float
    baseline_id_energy_mae: float
    baseline_id_force_rmse: float
    baseline_ood_energy_mae: float
    baseline_ood_force_rmse: float
    egnn_net_force_ood: float
    egnn_net_torque_ood: float
    baseline_net_force_ood: float
    baseline_net_torque_ood: float


def _train_energy_force_model(
    model: nn.Module,
    train_data: Dict[str, Tensor],
    *,
    epochs: int,
    lr: float,
    batch_size: int,
    force_weight: float,
    seed: int,
) -> float:
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    n = train_data["x"].shape[0]
    h_all = train_data["h"]
    x_all = train_data["x"]
    e_all = train_data["energy"]
    f_all = train_data["forces"]

    e_std = float(e_all.std().clamp_min(1e-6).item())
    f_std = float(f_all.std().clamp_min(1e-6).item())

    start = time.perf_counter()
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for offset in range(0, n, batch_size):
            idx = perm[offset : offset + batch_size]
            hb = h_all[idx]
            xb = x_all[idx].detach().requires_grad_(True)
            eb = e_all[idx]
            fb = f_all[idx]

            optimizer.zero_grad(set_to_none=True)
            e_pred, f_pred = model.predict_energy_and_forces(hb, xb, create_graph=True)
            loss_e = ((e_pred - eb) / e_std).pow(2).mean()
            loss_f = ((f_pred - fb) / f_std).pow(2).mean()
            loss = loss_e + force_weight * loss_f
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
        scheduler.step()
    return time.perf_counter() - start


def _evaluate_energy_force_model(
    model: nn.Module, data: Dict[str, Tensor]
) -> Tuple[float, float, float, float]:
    model.eval()
    e_pred, f_pred = model.predict_energy_and_forces(data["h"], data["x"], create_graph=False)
    e_mae = float((e_pred.detach() - data["energy"]).abs().mean().item())
    # Force RMSE is strictly SO(3)-invariant (component-wise L1 MAE depends on basis orientation).
    f_det = f_pred.detach()
    f_rmse = float((f_det - data["forces"]).pow(2).mean().sqrt().item())
    net_force = float(f_det.sum(dim=1).norm(dim=-1).mean().item())
    net_torque = float(torch.linalg.cross(data["x"], f_det, dim=-1).sum(dim=1).norm(dim=-1).mean().item())
    return e_mae, f_rmse, net_force, net_torque


def run_lj_benchmark(
    *,
    num_atoms: int = 6,
    num_train: int = 64,
    num_test: int = 32,
    epochs: int = 60,
    hidden_dim: int = 24,
    num_layers: int = 2,
    lr: float = 1e-2,
    batch_size: int = 16,
    force_weight: float = 1.0,
    ood_translation_scale: float = 6.0,
    seed: int = 7,
) -> LJBenchmarkResult:
    """Train EGNN and BaselineRawCoordGNN on canonical LJ clusters and test ID vs OOD.

    The OOD test set applies random ``SO(3)`` rotations and ``R^3`` translations to
    the exact same held-out clusters used for ID evaluation so any ID->OOD gap is
    purely attributable to broken geometric symmetry.
    """
    _configure_cpu_single_thread()
    torch.manual_seed(seed)

    train_data = generate_lj_dataset(
        num_train,
        num_atoms=num_atoms,
        random_orient=False,
        translation_scale=0.0,
        seed=seed,
    )
    test_id = generate_lj_dataset(
        num_test,
        num_atoms=num_atoms,
        random_orient=False,
        translation_scale=0.0,
        seed=seed + 100,
    )
    rng_ood = np.random.default_rng(seed + 200)
    x_ood_list = []
    f_ood_list = []
    for idx in range(num_test):
        rot = random_so3(rng_ood, dtype=test_id["x"].dtype)
        trans = torch.tensor(
            rng_ood.normal(scale=ood_translation_scale, size=(3,)),
            dtype=test_id["x"].dtype,
        )
        x_ood_list.append(apply_rigid_transform(test_id["x"][idx], rot, trans))
        f_ood_list.append(test_id["forces"][idx] @ rot.transpose(-1, -2))
    test_ood = {
        "h": test_id["h"].clone(),
        "x": torch.stack(x_ood_list, dim=0),
        "energy": test_id["energy"].clone(),
        "forces": torch.stack(f_ood_list, dim=0),
    }

    torch.manual_seed(seed)
    egnn = EGNN(
        in_node_dim=1,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        normalize_coord_diff=True,
        coord_update=False,
        use_distance_basis=True,
        use_pair_energy_readout=True,
    )
    torch.manual_seed(seed)
    baseline = BaselineRawCoordGNN(
        in_node_dim=1,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        coord_update=False,
        use_pair_energy_readout=True,
    )

    t_egnn = _train_energy_force_model(
        egnn,
        train_data,
        epochs=epochs,
        lr=lr,
        batch_size=batch_size,
        force_weight=force_weight,
        seed=seed,
    )
    t_base = _train_energy_force_model(
        baseline,
        train_data,
        epochs=epochs,
        lr=lr,
        batch_size=batch_size,
        force_weight=force_weight,
        seed=seed,
    )

    e_id_mae, f_id_rmse, _, _ = _evaluate_energy_force_model(egnn, test_id)
    e_ood_mae, f_ood_rmse, e_nf_ood, e_nt_ood = _evaluate_energy_force_model(egnn, test_ood)

    b_id_e_mae, b_id_f_rmse, _, _ = _evaluate_energy_force_model(baseline, test_id)
    b_ood_e_mae, b_ood_f_rmse, b_nf_ood, b_nt_ood = _evaluate_energy_force_model(baseline, test_ood)

    return LJBenchmarkResult(
        num_atoms=num_atoms,
        num_train=num_train,
        num_test=num_test,
        epochs=epochs,
        train_seconds_egnn=t_egnn,
        train_seconds_baseline=t_base,
        egnn_params=sum(p.numel() for p in egnn.parameters()),
        baseline_params=sum(p.numel() for p in baseline.parameters()),
        egnn_id_energy_mae=e_id_mae,
        egnn_id_force_rmse=f_id_rmse,
        egnn_ood_energy_mae=e_ood_mae,
        egnn_ood_force_rmse=f_ood_rmse,
        baseline_id_energy_mae=b_id_e_mae,
        baseline_id_force_rmse=b_id_f_rmse,
        baseline_ood_energy_mae=b_ood_e_mae,
        baseline_ood_force_rmse=b_ood_f_rmse,
        egnn_net_force_ood=e_nf_ood,
        egnn_net_torque_ood=e_nt_ood,
        baseline_net_force_ood=b_nf_ood,
        baseline_net_torque_ood=b_nt_ood,
    )


# ---------------------------------------------------------------------------
# Synthetic protein-like alpha-helix / beta-sheet contact-map invariance check
# ---------------------------------------------------------------------------


def make_synthetic_alpha_helix(
    num_residues: int = 16,
    *,
    radius: float = 2.3,
    rise_per_residue: float = 1.5,
    twist_deg: float = 100.0,
    handedness: int = 1,
    dtype: torch.dtype = torch.float64,
) -> Tensor:
    """Generate idealized C-alpha backbone coordinates for an alpha-helix (in Angstroms).

    Standard right-handed alpha-helix geometry: radius 2.3 A, rise 1.5 A/residue,
    twist 100 deg/residue (~3.6 residues/turn). Set ``handedness=-1`` for a mirror image.
    """
    idx = torch.arange(num_residues, dtype=dtype)
    theta = idx * (handedness * math.radians(twist_deg))
    x = radius * torch.cos(theta)
    y = radius * torch.sin(theta)
    z = idx * rise_per_residue
    return torch.stack([x, y, z], dim=-1)


def make_synthetic_beta_sheet(
    num_residues: int = 16,
    *,
    rise_per_residue: float = 3.3,
    pleat_amplitude: float = 0.5,
    strand_spacing: float = 4.8,
    dtype: torch.dtype = torch.float64,
) -> Tensor:
    """Generate idealized two-strand anti-parallel beta-sheet C-alpha coordinates (in Angstroms)."""
    if num_residues % 2 != 0:
        raise ValueError("num_residues must be even for a symmetric two-strand beta-sheet")
    half = num_residues // 2
    coords = torch.zeros((num_residues, 3), dtype=dtype)

    for i in range(half):
        pleat = pleat_amplitude if (i % 2 == 0) else -pleat_amplitude
        coords[i] = torch.tensor([0.0, pleat, i * rise_per_residue], dtype=dtype)

    for k in range(half):
        # Reverse z progression so strand 2 runs anti-parallel to strand 1.
        j = half - 1 - k
        pleat = pleat_amplitude if (k % 2 == 0) else -pleat_amplitude
        coords[half + k] = torch.tensor(
            [strand_spacing, pleat, j * rise_per_residue], dtype=dtype
        )
    return coords


def pairwise_distance_matrix(coords: Tensor) -> Tensor:
    """Return Euclidean pairwise distance matrix ``D_ij = ||x_i - x_j||_2``."""
    _, dist_sq = pairwise_squared_distances(coords)
    dist_sq = dist_sq.squeeze(-1)
    eye = torch.eye(coords.shape[-2], dtype=torch.bool, device=coords.device)
    safe_dist_sq = torch.where(eye, torch.zeros_like(dist_sq), dist_sq)
    return torch.sqrt(safe_dist_sq.clamp_min(0.0))


def contact_map(coords: Tensor, *, cutoff: float = 8.0) -> Tensor:
    """Return binary contact map ``C_ij = 1[||x_i - x_j||_2 < cutoff]`` (diagonal zeroed)."""
    dists = pairwise_distance_matrix(coords)
    contacts = (dists < cutoff).to(dtype=torch.float64)
    eye = torch.eye(coords.shape[-2], dtype=torch.bool, device=coords.device)
    return contacts.masked_fill(eye, 0.0)


def check_protein_contact_invariance(
    *, num_residues: int = 16, cutoff: float = 8.0, num_trials: int = 8, seed: int = 42
) -> Dict[str, float]:
    """Verify exact E(3) invariance and structural separability of synthetic backbone maps."""
    rng = np.random.default_rng(seed)
    helix = make_synthetic_alpha_helix(num_residues=num_residues, dtype=torch.float64)
    helix_mirror = make_synthetic_alpha_helix(
        num_residues=num_residues, handedness=-1, dtype=torch.float64
    )
    sheet = make_synthetic_beta_sheet(num_residues=num_residues, dtype=torch.float64)

    d_helix = pairwise_distance_matrix(helix)
    c_helix = contact_map(helix, cutoff=cutoff)
    d_sheet = pairwise_distance_matrix(sheet)
    c_sheet = contact_map(sheet, cutoff=cutoff)
    d_mirror = pairwise_distance_matrix(helix_mirror)

    helix_dist_err = 0.0
    helix_contact_err = 0.0
    sheet_dist_err = 0.0
    sheet_contact_err = 0.0

    for idx in range(num_trials):
        rot = random_so3(rng, dtype=torch.float64) if idx % 2 == 0 else random_o3_reflection(rng, dtype=torch.float64)
        trans = torch.tensor(rng.normal(scale=12.0, size=(3,)), dtype=torch.float64)
        h_tf = apply_rigid_transform(helix, rot, trans)
        s_tf = apply_rigid_transform(sheet, rot, trans)

        helix_dist_err = max(helix_dist_err, float((pairwise_distance_matrix(h_tf) - d_helix).abs().max().item()))
        helix_contact_err = max(helix_contact_err, float((contact_map(h_tf, cutoff=cutoff) - c_helix).abs().max().item()))
        sheet_dist_err = max(sheet_dist_err, float((pairwise_distance_matrix(s_tf) - d_sheet).abs().max().item()))
        sheet_contact_err = max(sheet_contact_err, float((contact_map(s_tf, cutoff=cutoff) - c_sheet).abs().max().item()))

    # Characteristic secondary-structure signatures:
    # Alpha-helix: dense i -> i+3 / i+4 local band; anti-parallel beta-sheet: anti-diagonal contacts.
    idx_i = torch.arange(num_residues)[:, None]
    idx_j = torch.arange(num_residues)[None, :]
    seq_sep = (idx_i - idx_j).abs()
    local_band = (seq_sep == 3) | (seq_sep == 4)
    long_range = seq_sep >= 6

    helix_local_rate = float(c_helix[local_band].mean().item())
    helix_long_rate = float(c_helix[long_range].mean().item())
    sheet_local_rate = float(c_sheet[local_band].mean().item())
    sheet_long_rate = float(c_sheet[long_range].mean().item())

    return {
        "num_residues": float(num_residues),
        "cutoff_angstrom": float(cutoff),
        "helix_dist_invariance_err": helix_dist_err,
        "helix_contact_invariance_err": helix_contact_err,
        "sheet_dist_invariance_err": sheet_dist_err,
        "sheet_contact_invariance_err": sheet_contact_err,
        "helix_mirror_dist_diff": float((d_mirror - d_helix).abs().max().item()),
        "helix_vs_sheet_dist_fro_diff": float((d_helix - d_sheet).norm().item()),
        "helix_vs_sheet_contact_l1": float((c_helix - c_sheet).abs().sum().item()),
        "helix_local_contact_rate": helix_local_rate,
        "helix_long_contact_rate": helix_long_rate,
        "sheet_local_contact_rate": sheet_local_rate,
        "sheet_long_contact_rate": sheet_long_rate,
    }


# ---------------------------------------------------------------------------
# Public benchmark entrypoint
# ---------------------------------------------------------------------------


def run_benchmark() -> str:
    """Run all CPU synthetic SE(3)/E(3)-equivariance benchmarks and return Markdown report."""
    _configure_cpu_single_thread()
    total_start = time.perf_counter()

    # 1. Exact symmetry checks in float32 and float64
    rng = np.random.default_rng(2026)
    torch.manual_seed(2026)
    x_base_f64 = torch.tensor(rng.normal(scale=1.5, size=(2, 6, 3)), dtype=torch.float64)
    h_base_f64 = torch.tensor(rng.normal(size=(2, 6, 4)), dtype=torch.float64)

    egnn_sym_f64 = EGNN(in_node_dim=4, hidden_dim=24, num_layers=3, normalize_coord_diff=True)
    base_sym_f64 = BaselineRawCoordGNN(in_node_dim=4, hidden_dim=24, num_layers=3)

    sym_rows = []
    for group in ("SO(3)", "O(3)", "T(3)", "SO(3)+T(3)"):
        sym_rows.append(
            verify_symmetry(egnn_sym_f64, h_base_f64, x_base_f64, model_name="EGNN", group=group)
        )
        sym_rows.append(
            verify_symmetry(base_sym_f64, h_base_f64, x_base_f64, model_name="Baseline", group=group)
        )

    egnn_sym_f32 = EGNN(in_node_dim=4, hidden_dim=24, num_layers=3, normalize_coord_diff=True)
    egnn_sym_f32.load_state_dict({k: v.float() for k, v in egnn_sym_f64.state_dict().items()})
    base_sym_f32 = BaselineRawCoordGNN(in_node_dim=4, hidden_dim=24, num_layers=3)
    base_sym_f32.load_state_dict({k: v.float() for k, v in base_sym_f64.state_dict().items()})

    sym_rows.append(
        verify_symmetry(
            egnn_sym_f32,
            h_base_f64.float(),
            x_base_f64.float(),
            model_name="EGNN",
            group="SO(3)+T(3)",
            translation_scale=1.0,
        )
    )
    sym_rows.append(
        verify_symmetry(
            base_sym_f32,
            h_base_f64.float(),
            x_base_f64.float(),
            model_name="Baseline",
            group="SO(3)+T(3)",
            translation_scale=1.0,
        )
    )

    # 2. Conservation laws on EGNN vs Baseline (float64)
    cons_egnn = verify_conservation_laws(egnn_sym_f64, h_base_f64, x_base_f64)
    cons_base = verify_conservation_laws(base_sym_f64, h_base_f64, x_base_f64)

    # 3. Synthetic Lennard-Jones cluster energy & force regression
    lj = run_lj_benchmark()

    # 4. Synthetic protein-like alpha-helix / beta-sheet contact-map invariance
    prot = check_protein_contact_invariance()

    total_time = time.perf_counter() - total_start
    e_gap_base = lj.baseline_ood_energy_mae / max(lj.baseline_id_energy_mae, 1e-12)
    f_gap_base = lj.baseline_ood_force_rmse / max(lj.baseline_id_force_rmse, 1e-12)
    e_gain_ood = lj.baseline_ood_energy_mae / max(lj.egnn_ood_energy_mae, 1e-12)
    f_gain_ood = lj.baseline_ood_force_rmse / max(lj.egnn_ood_force_rmse, 1e-12)

    lines = [
        "### Environment and Scope",
        "CPU synthetic molecular ML simulation (PyTorch "
        f"{torch.__version__}, NumPy {np.__version__}, single-threaded CPU, `torch.set_num_threads(1)`).",
        f"Total benchmark runtime: {total_time:.2f}s. Note: all geometries, potentials, and backbone maps are synthetic (no real DFT or PDB datasets).",
        "",
        "### Exact Symmetry Verification (SO(3), O(3), and R^3)",
        "| Model | Dtype | Group | Coord Equiv Err | Node Inv Err | Energy Inv Err | Force Equiv Err |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for r in sym_rows:
        lines.append(
            f"| {r.model_name} | {r.dtype} | {r.group} | {r.coord_equivariance_err:.2e} | "
            f"{r.node_invariance_err:.2e} | {r.energy_invariance_err:.2e} | {r.force_equivariance_err:.2e} |"
        )

    lines.extend(
        [
            "",
            "### Conservative Force and Conservation Checks (float64)",
            "| Model | Autograd vs FD Max Err | Net Force Norm `\\|\\|sum F_i\\|\\|` | Net Torque Norm `\\|\\|sum x_i x F_i\\|\\|` |",
            "| :--- | ---: | ---: | ---: |",
            f"| EGNN | {cons_egnn['fd_force_max_err']:.2e} | {cons_egnn['net_force_norm']:.2e} | {cons_egnn['net_torque_norm']:.2e} |",
            f"| Baseline | {cons_base['fd_force_max_err']:.2e} | {cons_base['net_force_norm']:.2e} | {cons_base['net_torque_norm']:.2e} |",
            "",
            "### Synthetic Lennard-Jones Cluster Energy and Force Regression (CPU)",
            f"Clusters: N={lj.num_atoms} atoms, train={lj.num_train} (canonical frame), test ID={lj.num_test}, test OOD={lj.num_test} (exact held-out clusters transformed by random SO(3) + T(3)).",
            f"Models: EGNN ({lj.egnn_params} params, {lj.train_seconds_egnn:.2f}s) vs BaselineRawCoordGNN ({lj.baseline_params} params, {lj.train_seconds_baseline:.2f}s), {lj.epochs} epochs.",
            "| Model | ID Energy MAE | OOD Energy MAE | ID Force RMSE | OOD Force RMSE | OOD Net Force | OOD Net Torque |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            f"| EGNN | {lj.egnn_id_energy_mae:.4f} | {lj.egnn_ood_energy_mae:.4f} | {lj.egnn_id_force_rmse:.4f} | {lj.egnn_ood_force_rmse:.4f} | {lj.egnn_net_force_ood:.2e} | {lj.egnn_net_torque_ood:.2e} |",
            f"| BaselineRawCoordGNN | {lj.baseline_id_energy_mae:.4f} | {lj.baseline_ood_energy_mae:.4f} | {lj.baseline_id_force_rmse:.4f} | {lj.baseline_ood_force_rmse:.4f} | {lj.baseline_net_force_ood:.2e} | {lj.baseline_net_torque_ood:.2e} |",
            f"Headline generalization gap: Baseline degrades {e_gap_base:.1f}x on Energy MAE and {f_gap_base:.1f}x on Force RMSE OOD; "
            f"EGNN outperforms Baseline OOD by {e_gain_ood:.1f}x (Energy MAE) and {f_gain_ood:.1f}x (Force RMSE).",
            "",
            "### Synthetic Protein-Like Contact-Map Invariance Check (float64)",
            f"Structures: {int(prot['num_residues'])}-residue idealized alpha-helix vs anti-parallel beta-sheet (C-alpha cutoff {prot['cutoff_angstrom']:.1f} A).",
            "| Structure | Max Dist Inv Err (E(3)) | Max Contact Inv Err (E(3)) | Local (\\|i-j\\|=3,4) Rate | Long-Range (\\|i-j\\|>=6) Rate |",
            "| :--- | ---: | ---: | ---: | ---: |",
            f"| Alpha-helix | {prot['helix_dist_invariance_err']:.2e} | {prot['helix_contact_invariance_err']:.2e} | {prot['helix_local_contact_rate']:.2f} | {prot['helix_long_contact_rate']:.2f} |",
            f"| Beta-sheet | {prot['sheet_dist_invariance_err']:.2e} | {prot['sheet_contact_invariance_err']:.2e} | {prot['sheet_local_contact_rate']:.2f} | {prot['sheet_long_contact_rate']:.2f} |",
            f"Helix vs beta-sheet distance Frobenius diff: {prot['helix_vs_sheet_dist_fro_diff']:.2f} A; "
            f"contact-map L1 diff: {prot['helix_vs_sheet_contact_l1']:.0f} pairs; "
            f"mirror-image helix distance diff: {prot['helix_mirror_dist_diff']:.2e} A (E(3) ignores chirality).",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    print(run_benchmark())
