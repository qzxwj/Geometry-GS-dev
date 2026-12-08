"""Smol-GS Deterministic Local Geometric Structure Extractor G(x_hat).

Extracts strictly deterministic, zero-side-information local 3D geometric
structure features from a single-octree `OctreeNeighborhood` built solely on
decoded quantized integer voxel coordinates (and optional header `SmolAABB`).

Key properties:
  - Zero side information: never accesses continuous Gaussian scales, rotations,
    colors, opacities, or abstract features.
  - Zero catastrophic cancellation & strict determinism: computes first- and
    second-order moments in voxel-local coordinates using exact `int64` sums
    and parallel-axis shifts, with fixed octant (0..7) and 27-neighbor (0..26)
    accumulation order (no atomic float `scatter_add_`).
  - Metric-invariant: optionally scales the aggregated grid-space covariance by
    the header AABB's `voxel_size_f64` (`Sigma_world = D Sigma_int D`) so
    eigenvalues, Weinmann (L, P, S), effective rank, and normals are faithful in
    anisotropic scenes.
  - Vectorized O(N + M_start) GPU/CPU execution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch

from utils.smol_geometry import SmolAABB, validate_geometry_metadata
from utils.smol_neighborhood import (
    NEIGHBOR_DIST2_27,
    NEIGHBOR_OFFSETS_27,
    OctreeNeighborhood,
    SmolNeighborhoodConfig,
    build_octree_neighborhood,
)


SUPPORTED_NEIGHBOR_WEIGHT_MODES: Tuple[str, ...] = (
    "uniform",
    "19_neighbor",
    "gaussian_dist2",
)

# Octant (x_bit, y_bit, z_bit) offsets matching `morton_encode`: (qx << 2) | (qy << 1) | qz
_OCTANT_BITS_TUPLE: Tuple[Tuple[int, int, int], ...] = tuple(
    ((cid >> 2) & 1, (cid >> 1) & 1, cid & 1) for cid in range(8)
)


def _outer_upper6(v: torch.Tensor) -> torch.Tensor:
    """Compute symmetric outer product upper-triangular 6D vector (xx, xy, xz, yy, yz, zz)."""
    vx = v[..., 0]
    vy = v[..., 1]
    vz = v[..., 2]
    return torch.stack((vx * vx, vx * vy, vx * vz, vy * vy, vy * vz, vz * vz), dim=-1)


def _shift_stats_upper6(
    w: torch.Tensor,
    s1: torch.Tensor,
    s2: torch.Tensor,
    delta: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Shift first- and second-order moments by `delta` via parallel-axis theorem.

    If `r' = r + delta`, then:
      sum(r')        = sum(r) + w * delta
      sum(r' r'^T)   = sum(r r^T) + delta sum(r)^T + sum(r) delta^T + w * delta delta^T
    """
    sx, sy, sz = s1[..., 0], s1[..., 1], s1[..., 2]
    dx, dy, dz = delta[..., 0], delta[..., 1], delta[..., 2]
    sxx, sxy, sxz, syy, syz, szz = (
        s2[..., 0],
        s2[..., 1],
        s2[..., 2],
        s2[..., 3],
        s2[..., 4],
        s2[..., 5],
    )

    s1_new = s1 + w.unsqueeze(-1) * delta
    s2_new = torch.stack(
        (
            sxx + 2 * dx * sx + w * dx * dx,
            sxy + dx * sy + dy * sx + w * dx * dy,
            sxz + dx * sz + dz * sx + w * dx * dz,
            syy + 2 * dy * sy + w * dy * dy,
            syz + dy * sz + dz * sy + w * dy * dz,
            szz + 2 * dz * sz + w * dz * dz,
        ),
        dim=-1,
    )
    return s1_new, s2_new


def _upper6_to_mat3x3(upper6: torch.Tensor) -> torch.Tensor:
    """Expand `(xx, xy, xz, yy, yz, zz)` tensor `[..., 6]` into symmetric `[..., 3, 3]`."""
    xx, xy, xz, yy, yz, zz = (
        upper6[..., 0],
        upper6[..., 1],
        upper6[..., 2],
        upper6[..., 3],
        upper6[..., 4],
        upper6[..., 5],
    )
    row0 = torch.stack((xx, xy, xz), dim=-1)
    row1 = torch.stack((xy, yy, yz), dim=-1)
    row2 = torch.stack((xz, yz, zz), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def _neighbor_weights_27(mode: str) -> Tuple[float, ...]:
    if mode == "uniform":
        return (1.0,) * 27
    if mode == "19_neighbor":
        return tuple(0.0 if d2 == 3 else 1.0 for d2 in NEIGHBOR_DIST2_27)
    if mode == "gaussian_dist2":
        return tuple(math.exp(-0.5 * float(d2)) for d2 in NEIGHBOR_DIST2_27)
    raise ValueError(
        f"Unsupported neighbor_weight_mode={mode!r}; expected one of {SUPPORTED_NEIGHBOR_WEIGHT_MODES}."
    )


def _chunked_eigh(mat: torch.Tensor, chunk_size: int = 65536) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run symmetric `linalg.eigh` in bounded chunks to avoid large cuSOLVER workspaces."""
    n = int(mat.shape[0])
    if n <= chunk_size:
        return torch.linalg.eigh(mat)
    evals_out = torch.empty((n, 3), dtype=mat.dtype, device=mat.device)
    evecs_out = torch.empty((n, 3, 3), dtype=mat.dtype, device=mat.device)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        ev, vec = torch.linalg.eigh(mat[start:end])
        evals_out[start:end] = ev
        evecs_out[start:end] = vec
    return evals_out, evecs_out


def _canonicalize_eigenvector_signs(evecs: torch.Tensor) -> torch.Tensor:
    """Deterministically fix eigenvector column signs (`[M, 3, 3]`) by dominant component."""
    if evecs.shape[0] == 0:
        return evecs
    abs_v = evecs.abs()
    max_abs = abs_v.max(dim=1, keepdim=True).values
    # Pick the earliest axis index achieving (near-)maximum magnitude so ties break deterministically.
    is_dom = abs_v >= (max_abs - 1e-12)
    axis_weights = torch.tensor([4, 2, 1], dtype=torch.int64, device=evecs.device).view(1, 3, 1)
    dom_score = is_dom.to(torch.int64) * axis_weights
    dom_axis = dom_score.argmax(dim=1, keepdim=True)  # [M, 1, 3]
    dom_vals = torch.gather(evecs, dim=1, index=dom_axis)  # [M, 1, 3]
    sign = torch.where(dom_vals < 0.0, -1.0, 1.0)
    return evecs * sign


@dataclass(frozen=True)
class SmolLocalGeometryConfig:
    """Configuration for deterministic PCA-based local geometric structure extraction."""

    eps_eig: float = 1e-12
    neighbor_weight_mode: str = "uniform"
    use_world_metric: Optional[bool] = None

    def __post_init__(self) -> None:
        if isinstance(self.eps_eig, bool) or not isinstance(self.eps_eig, (int, float)):
            raise TypeError(f"eps_eig must be a float, got {type(self.eps_eig).__name__}.")
        eps = float(self.eps_eig)
        if not math.isfinite(eps) or eps <= 0.0:
            raise ValueError(f"eps_eig must be finite and > 0, got {eps}.")
        object.__setattr__(self, "eps_eig", eps)

        if self.neighbor_weight_mode not in SUPPORTED_NEIGHBOR_WEIGHT_MODES:
            raise ValueError(
                f"neighbor_weight_mode must be one of {SUPPORTED_NEIGHBOR_WEIGHT_MODES}, "
                f"got {self.neighbor_weight_mode!r}."
            )
        if self.use_world_metric is not None and not isinstance(self.use_world_metric, bool):
            raise TypeError(
                f"use_world_metric must be bool or None, got {type(self.use_world_metric).__name__}."
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "eps_eig": float(self.eps_eig),
            "neighbor_weight_mode": str(self.neighbor_weight_mode),
            "use_world_metric": self.use_world_metric,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SmolLocalGeometryConfig":
        if not isinstance(data, dict):
            raise TypeError(
                f"Expected dict for SmolLocalGeometryConfig.from_dict, got {type(data).__name__}."
            )
        return cls(
            eps_eig=float(data.get("eps_eig", 1e-12)),
            neighbor_weight_mode=str(data.get("neighbor_weight_mode", "uniform")),
            use_world_metric=data.get("use_world_metric", None),
        )


@dataclass(frozen=True)
class LocalGeometryFeatures:
    """Local geometric descriptors extracted per unique `start_level` voxel and mapped to N points."""

    config: SmolLocalGeometryConfig
    neighborhood: OctreeNeighborhood
    use_world_metric: bool
    start_valid_mask: torch.Tensor
    start_covariance: torch.Tensor
    start_eigenvalues: torch.Tensor
    start_eigenvectors: torch.Tensor
    start_linearity: torch.Tensor
    start_planarity: torch.Tensor
    start_scattering: torch.Tensor
    start_normalized_eigenvalues: torch.Tensor
    start_effective_rank: torch.Tensor
    start_normalized_cov_upper6: torch.Tensor
    start_centroid_grid: torch.Tensor
    _point_centroid_offset_norm: torch.Tensor

    @property
    def num_points(self) -> int:
        return self.neighborhood.num_points

    @property
    def num_start_voxels(self) -> int:
        return self.neighborhood.num_start_voxels

    @property
    def valid_mask(self) -> torch.Tensor:
        return self.neighborhood.broadcast_start_voxels(self.start_valid_mask)

    @property
    def locked_level(self) -> torch.Tensor:
        return self.neighborhood.locked_level

    @property
    def eigenvalues(self) -> torch.Tensor:
        return self.neighborhood.broadcast_start_voxels(self.start_eigenvalues)

    @property
    def eigenvectors(self) -> torch.Tensor:
        return self.neighborhood.broadcast_start_voxels(self.start_eigenvectors)

    @property
    def principal_axis(self) -> torch.Tensor:
        """Largest-variance unit eigenvector `v1` `[N, 3]` (for 1D linear structures)."""
        return self.eigenvectors[:, :, 0]

    @property
    def normal(self) -> torch.Tensor:
        """Smallest-variance unit eigenvector `v3` `[N, 3]` (local surface normal)."""
        return self.eigenvectors[:, :, 2]

    @property
    def linearity(self) -> torch.Tensor:
        return self.neighborhood.broadcast_start_voxels(self.start_linearity)

    @property
    def planarity(self) -> torch.Tensor:
        return self.neighborhood.broadcast_start_voxels(self.start_planarity)

    @property
    def scattering(self) -> torch.Tensor:
        return self.neighborhood.broadcast_start_voxels(self.start_scattering)

    @property
    def pls(self) -> torch.Tensor:
        """Stacked `(L, P, S)` `[N, 3]` in float32."""
        return torch.stack((self.linearity, self.planarity, self.scattering), dim=-1)

    @property
    def normalized_eigenvalues(self) -> torch.Tensor:
        return self.neighborhood.broadcast_start_voxels(self.start_normalized_eigenvalues)

    @property
    def effective_rank(self) -> torch.Tensor:
        return self.neighborhood.broadcast_start_voxels(self.start_effective_rank)

    @property
    def normalized_cov_upper6(self) -> torch.Tensor:
        return self.neighborhood.broadcast_start_voxels(self.start_normalized_cov_upper6)

    @property
    def centroid_grid(self) -> torch.Tensor:
        return self.neighborhood.broadcast_start_voxels(self.start_centroid_grid)

    @property
    def centroid_offset_norm(self) -> torch.Tensor:
        return self._point_centroid_offset_norm

    def summary_stats(self) -> Dict[str, Any]:
        """Return compact diagnostics summarizing geometric structure distributions."""
        stats = self.neighborhood.summary_stats()
        n_pts = self.num_points
        n_vox = self.num_start_voxels
        eff_valid_vox = int(self.start_valid_mask.sum().item())
        pt_valid = self.valid_mask
        eff_valid_pts = int(pt_valid.sum().item())

        stats.update(
            {
                "use_world_metric": bool(self.use_world_metric),
                "neighbor_weight_mode": str(self.config.neighbor_weight_mode),
                "eps_eig": float(self.config.eps_eig),
                "effective_valid_voxel_count": eff_valid_vox,
                "effective_valid_voxel_ratio": float(eff_valid_vox) / float(max(1, n_vox))
                if n_vox > 0
                else 0.0,
                "effective_valid_point_count": eff_valid_pts,
                "effective_valid_point_ratio": float(eff_valid_pts) / float(max(1, n_pts))
                if n_pts > 0
                else 0.0,
            }
        )

        if eff_valid_pts > 0:
            l_val = self.linearity[pt_valid]
            p_val = self.planarity[pt_valid]
            s_val = self.scattering[pt_valid]
            er_val = self.effective_rank[pt_valid]
            off_val = self.centroid_offset_norm[pt_valid]
            stats["valid_point_metrics"] = {
                "linearity_mean": float(l_val.mean().item()),
                "linearity_median": float(l_val.median().item()),
                "planarity_mean": float(p_val.mean().item()),
                "planarity_median": float(p_val.median().item()),
                "scattering_mean": float(s_val.mean().item()),
                "scattering_median": float(s_val.median().item()),
                "effective_rank_mean": float(er_val.mean().item()),
                "effective_rank_median": float(er_val.median().item()),
                "centroid_offset_norm_mean": float(off_val.mean().item()),
                "centroid_offset_norm_median": float(off_val.median().item()),
            }
        else:
            stats["valid_point_metrics"] = None

        if self.neighborhood.aabb is not None:
            aabb = self.neighborhood.aabb
            vs_leaf = aabb.voxel_size_f64.detach().cpu().tolist()
            level_phys = {}
            for lvl in self.neighborhood.config.candidate_levels:
                scale = float(1 << (self.neighborhood.config.depth - lvl))
                vox_size = [float(v * scale) for v in vs_leaf]
                level_phys[lvl] = {
                    "voxel_size_xyz": vox_size,
                    "window_3x3x3_xyz": [float(3.0 * v) for v in vox_size],
                }
            stats["aabb_extent_xyz"] = [float(v) for v in aabb.extent_f64.detach().cpu().tolist()]
            stats["leaf_voxel_size_xyz"] = [float(v) for v in vs_leaf]
            stats["candidate_level_physical_sizes"] = level_phys

        return stats


@torch.no_grad()
def extract_local_geometry(
    neighborhood: OctreeNeighborhood,
    config: Optional[SmolLocalGeometryConfig] = None,
) -> LocalGeometryFeatures:
    """Compute deterministic local PCA geometric features from an `OctreeNeighborhood`."""
    if not isinstance(neighborhood, OctreeNeighborhood):
        raise TypeError(
            f"neighborhood must be OctreeNeighborhood, got {type(neighborhood).__name__}."
        )
    cfg = SmolLocalGeometryConfig() if config is None else config
    if not isinstance(cfg, SmolLocalGeometryConfig):
        raise TypeError(
            f"config must be SmolLocalGeometryConfig, got {type(cfg).__name__}."
        )

    use_world_metric = (
        neighborhood.config.use_world_metric
        if cfg.use_world_metric is None
        else bool(cfg.use_world_metric)
    )
    if use_world_metric:
        if neighborhood.aabb is None:
            raise ValueError(
                "use_world_metric=True requires `neighborhood.aabb` to be provided."
            )
        validate_geometry_metadata(neighborhood.aabb, depth=neighborhood.config.depth)

    dev = neighborhood.device
    nb_cfg = neighborhood.config
    num_pts = neighborhood.num_points
    num_start = neighborhood.num_start_voxels

    # Handle empty input cleanly
    if num_pts == 0 or num_start == 0:
        return LocalGeometryFeatures(
            config=cfg,
            neighborhood=neighborhood,
            use_world_metric=use_world_metric,
            start_valid_mask=torch.empty((0,), dtype=torch.bool, device=dev),
            start_covariance=torch.empty((0, 3, 3), dtype=torch.float64, device=dev),
            start_eigenvalues=torch.empty((0, 3), dtype=torch.float64, device=dev),
            start_eigenvectors=torch.empty((0, 3, 3), dtype=torch.float64, device=dev),
            start_linearity=torch.empty((0,), dtype=torch.float32, device=dev),
            start_planarity=torch.empty((0,), dtype=torch.float32, device=dev),
            start_scattering=torch.empty((0,), dtype=torch.float32, device=dev),
            start_normalized_eigenvalues=torch.empty((0, 3), dtype=torch.float32, device=dev),
            start_effective_rank=torch.empty((0,), dtype=torch.float32, device=dev),
            start_normalized_cov_upper6=torch.empty((0, 6), dtype=torch.float32, device=dev),
            start_centroid_grid=torch.empty((0, 3), dtype=torch.float64, device=dev),
            _point_centroid_offset_norm=torch.empty((0,), dtype=torch.float32, device=dev),
        )

    octant_bits = torch.tensor(_OCTANT_BITS_TUPLE, dtype=torch.int64, device=dev)  # [8, 3]
    base_level = nb_cfg.base_level
    base_lvl = neighborhood.levels[base_level]

    # Point-local integer coordinates inside `base_level` voxels -> prevents float64 cancellation
    base_morton_per_pt = neighborhood.canonical_morton_codes >> (3 * base_lvl.shift)
    pt_to_base = torch.searchsorted(base_lvl.voxel_morton, base_morton_per_pt)
    base_origins = base_lvl.voxel_coords[pt_to_base] << base_lvl.shift
    r_base = neighborhood.canonical_voxel_indices - base_origins  # int64[N, 3]

    raw_n: Dict[int, torch.Tensor] = {base_level: base_lvl.raw_point_count}
    raw_s1: Dict[int, torch.Tensor] = {
        base_level: neighborhood.segmented_sum_at_level(base_level, r_base)
    }

    level_w: Dict[int, torch.Tensor] = {}
    level_s1: Dict[int, torch.Tensor] = {}
    level_s2: Dict[int, torch.Tensor] = {}

    if not nb_cfg.dedup_by_subvoxel:
        max_local_coord = (1 << (nb_cfg.depth - nb_cfg.min_level)) - 1
        use_int64_s2 = (num_pts * max_local_coord * max_local_coord) < (1 << 61)
        s2_dtype = torch.int64 if use_int64_s2 else torch.float64

        r_base_s2 = _outer_upper6(r_base.to(s2_dtype))
        raw_s2: Dict[int, torch.Tensor] = {
            base_level: neighborhood.segmented_sum_at_level(base_level, r_base_s2)
        }
        if not use_int64_s2:
            raw_s1_acc: Dict[int, torch.Tensor] = {
                base_level: raw_s1[base_level].to(torch.float64)
            }
            raw_n_acc: Dict[int, torch.Tensor] = {
                base_level: raw_n[base_level].to(torch.float64)
            }
        else:
            raw_s1_acc = raw_s1
            raw_n_acc = raw_n

        level_w[base_level] = raw_n[base_level].to(torch.float64)
        level_s1[base_level] = raw_s1[base_level].to(torch.float64)
        level_s2[base_level] = raw_s2[base_level].to(torch.float64)

        for lvl in range(base_level - 1, nb_cfg.min_level - 1, -1):
            lvl_data = neighborhood.levels[lvl]
            assert lvl_data.children_of_parent is not None
            children = lvl_data.children_of_parent  # [M_l, 8]
            valid_child = children >= 0
            safe_children = children.clamp_min(0).long()

            c_n = raw_n_acc[lvl + 1][safe_children]
            c_s1 = raw_s1_acc[lvl + 1][safe_children]
            c_s2 = raw_s2[lvl + 1][safe_children]
            delta_c = (octant_bits * (1 << (lvl_data.shift - 1))).to(s2_dtype).unsqueeze(0)

            c_s1_sh, c_s2_sh = _shift_stats_upper6(c_n, c_s1, c_s2, delta_c)
            n_l = torch.where(valid_child, c_n, torch.zeros_like(c_n)).sum(dim=1, dtype=s2_dtype)
            s1_l = torch.where(
                valid_child.unsqueeze(-1), c_s1_sh, torch.zeros_like(c_s1_sh)
            ).sum(dim=1, dtype=s2_dtype)
            s2_l = torch.where(
                valid_child.unsqueeze(-1), c_s2_sh, torch.zeros_like(c_s2_sh)
            ).sum(dim=1, dtype=s2_dtype)

            raw_n_acc[lvl] = n_l
            raw_s1_acc[lvl] = s1_l
            raw_s2[lvl] = s2_l

            level_w[lvl] = n_l.to(torch.float64)
            level_s1[lvl] = s1_l.to(torch.float64)
            level_s2[lvl] = s2_l.to(torch.float64)
    else:
        # `dedup_by_subvoxel=True`: roll up exact int64 raw sums across sublevels l + 1,
        # then aggregate each occupied subvoxel's exact mean center with unit weight 1.
        for lvl in range(nb_cfg.start_level, nb_cfg.min_level - 1, -1):
            sub_l = lvl + 1
            lvl_data = neighborhood.levels[lvl]
            assert lvl_data.children_of_parent is not None
            children = lvl_data.children_of_parent  # [M_l, 8]
            valid_child = children >= 0
            safe_children = children.clamp_min(0).long()

            c_n = raw_n[sub_l][safe_children]  # [M_l, 8] int64
            c_s1 = raw_s1[sub_l][safe_children]  # [M_l, 8, 3] int64
            delta_c = (octant_bits * (1 << (lvl_data.shift - 1))).unsqueeze(0)  # [1, 8, 3] int64
            c_s1_sh = c_s1 + c_n.unsqueeze(-1) * delta_c

            if lvl > nb_cfg.min_level:
                raw_n[lvl] = torch.where(valid_child, c_n, torch.zeros_like(c_n)).sum(
                    dim=1, dtype=torch.int64
                )
                raw_s1[lvl] = torch.where(
                    valid_child.unsqueeze(-1), c_s1_sh, torch.zeros_like(c_s1_sh)
                ).sum(dim=1, dtype=torch.int64)

            c_n_safe_f64 = torch.where(
                valid_child,
                c_n.to(torch.float64),
                torch.ones((1, 1), dtype=torch.float64, device=dev),
            )
            r_bar = c_s1_sh.to(torch.float64) / c_n_safe_f64.unsqueeze(-1)
            r_bar = torch.where(valid_child.unsqueeze(-1), r_bar, torch.zeros_like(r_bar))

            level_w[lvl] = valid_child.sum(dim=1, dtype=torch.float64)
            level_s1[lvl] = r_bar.sum(dim=1, dtype=torch.float64)
            level_s2[lvl] = torch.where(
                valid_child.unsqueeze(-1),
                _outer_upper6(r_bar),
                torch.zeros((1, 1, 6), dtype=torch.float64, device=dev),
            ).sum(dim=1, dtype=torch.float64)

    # 3x3x3 neighborhood parallel-axis aggregation at each candidate level in fixed 0..26 order
    weights_27 = _neighbor_weights_27(cfg.neighbor_weight_mode)
    per_level_cov_upper6: Dict[int, torch.Tensor] = {}
    per_level_centroid_grid: Dict[int, torch.Tensor] = {}

    for lvl in nb_cfg.candidate_levels:
        lvl_data = neighborhood.levels[lvl]
        assert lvl_data.neighbor_ids is not None
        m_l = lvl_data.num_voxels
        vox_size_grid = float(1 << lvl_data.shift)

        w_self = level_w[lvl]
        s1_self = level_s1[lvl]
        s2_self = level_s2[lvl]

        w_nbr = torch.zeros((m_l,), dtype=torch.float64, device=dev)
        s1_nbr = torch.zeros((m_l, 3), dtype=torch.float64, device=dev)
        s2_nbr = torch.zeros((m_l, 6), dtype=torch.float64, device=dev)

        for d_idx, (dx, dy, dz) in enumerate(NEIGHBOR_OFFSETS_27):
            w_d = weights_27[d_idx]
            if w_d == 0.0:
                continue

            nbr_col = lvl_data.neighbor_ids[:, d_idx]
            valid_nbr = nbr_col >= 0
            safe_nbr = nbr_col.clamp_min(0).long()

            wn = w_self[safe_nbr]
            s1n = s1_self[safe_nbr]
            s2n = s2_self[safe_nbr]

            if dx != 0 or dy != 0 or dz != 0:
                delta_d = torch.tensor(
                    [float(dx) * vox_size_grid, float(dy) * vox_size_grid, float(dz) * vox_size_grid],
                    dtype=torch.float64,
                    device=dev,
                ).unsqueeze(0)
                s1n, s2n = _shift_stats_upper6(wn, s1n, s2n, delta_d)

            if w_d != 1.0:
                wn = wn * w_d
                s1n = s1n * w_d
                s2n = s2n * w_d

            w_nbr = w_nbr + torch.where(valid_nbr, wn, torch.zeros_like(wn))
            s1_nbr = s1_nbr + torch.where(valid_nbr.unsqueeze(-1), s1n, torch.zeros_like(s1n))
            s2_nbr = s2_nbr + torch.where(valid_nbr.unsqueeze(-1), s2n, torch.zeros_like(s2n))

        w_safe = w_nbr.clamp_min(1.0)
        mu_loc = s1_nbr / w_safe.unsqueeze(-1)
        cov_u6 = s2_nbr / w_safe.unsqueeze(-1) - _outer_upper6(mu_loc)
        mu_grid = (lvl_data.voxel_coords << lvl_data.shift).to(torch.float64) + mu_loc

        per_level_cov_upper6[lvl] = cov_u6
        per_level_centroid_grid[lvl] = mu_grid

    # Gather locked-level stats onto the M_start unique start_level voxels
    start_cov_u6_int = neighborhood.gather_locked_from_levels(per_level_cov_upper6, fill_value=0.0)
    start_centroid_grid = neighborhood.gather_locked_from_levels(
        per_level_centroid_grid, fill_value=0.0
    )

    cov_int = _upper6_to_mat3x3(start_cov_u6_int)  # float64[M_start, 3, 3]
    if use_world_metric:
        assert neighborhood.aabb is not None
        vs_f64 = neighborhood.aabb.voxel_size_f64.to(device=dev, dtype=torch.float64)
        metric_mat = vs_f64.unsqueeze(1) * vs_f64.unsqueeze(0)  # [3, 3]
        cov = cov_int * metric_mat.unsqueeze(0)
    else:
        cov = cov_int
    cov = 0.5 * (cov + cov.transpose(-1, -2))

    # Scale-normalized symmetric eigendecomposition on valid neighborhoods
    trace = cov.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    nb_valid = neighborhood.start_valid_mask
    has_trace = nb_valid & (trace > 0.0)
    scale = (trace / 3.0).clamp_min(1e-30)
    eye3 = torch.eye(3, dtype=torch.float64, device=dev).unsqueeze(0).expand(num_start, 3, 3)
    cov_normed = torch.where(
        has_trace.view(num_start, 1, 1),
        cov / scale.view(num_start, 1, 1),
        eye3,
    )

    evals_asc, evecs_asc = _chunked_eigh(cov_normed)
    evals = (evals_asc.flip(dims=(-1,)) * scale.unsqueeze(-1)).clamp_min(0.0)
    evecs = _canonicalize_eigenvector_signs(evecs_asc.flip(dims=(-1,)))

    eff_valid = nb_valid & (evals[:, 0] > cfg.eps_eig)
    zero_mat = torch.zeros((num_start, 3, 3), dtype=torch.float64, device=dev)
    zero_eval = torch.zeros((num_start, 3), dtype=torch.float64, device=dev)
    zero_centroid = torch.zeros((num_start, 3), dtype=torch.float64, device=dev)

    start_cov_out = torch.where(eff_valid.view(num_start, 1, 1), cov, zero_mat)
    start_evals_out = torch.where(eff_valid.unsqueeze(-1), evals, zero_eval)
    start_evecs_out = torch.where(eff_valid.view(num_start, 1, 1), evecs, zero_mat)
    start_centroid_out = torch.where(eff_valid.unsqueeze(-1), start_centroid_grid, zero_centroid)

    # Weinmann standard-deviation shape descriptors: L, P, S in [0, 1], L + P + S = 1
    sigma = torch.sqrt(start_evals_out)
    s1_safe = sigma[:, 0].clamp_min(1e-30)
    lin = ((sigma[:, 0] - sigma[:, 1]) / s1_safe).clamp(0.0, 1.0)
    pla = ((sigma[:, 1] - sigma[:, 2]) / s1_safe).clamp(0.0, 1.0)
    sca = (sigma[:, 2] / s1_safe).clamp(0.0, 1.0)

    lin = torch.where(eff_valid, lin, torch.zeros_like(lin)).to(torch.float32)
    pla = torch.where(eff_valid, pla, torch.zeros_like(pla)).to(torch.float32)
    sca = torch.where(eff_valid, sca, torch.zeros_like(sca)).to(torch.float32)

    # Normalized eigenvalues & spectral effective rank exp(-sum p log p) in [1, 3]
    eig_sum = start_evals_out.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    p_eig = start_evals_out / eig_sum
    p_safe = p_eig.clamp_min(1e-30)
    entropy = -(torch.where(p_eig > 0.0, p_eig * torch.log(p_safe), torch.zeros_like(p_eig))).sum(
        dim=-1
    )
    erank = torch.where(eff_valid, torch.exp(entropy), torch.zeros_like(entropy)).to(torch.float32)
    norm_eig = torch.where(eff_valid.unsqueeze(-1), p_eig, zero_eval).to(torch.float32)

    # Trace-normalized upper-6 covariance (sign-ambiguity-free descriptor for context MLPs)
    cov_u6_final = torch.stack(
        (
            start_cov_out[:, 0, 0],
            start_cov_out[:, 0, 1],
            start_cov_out[:, 0, 2],
            start_cov_out[:, 1, 1],
            start_cov_out[:, 1, 2],
            start_cov_out[:, 2, 2],
        ),
        dim=-1,
    )
    cov_trace = (start_cov_out[:, 0, 0] + start_cov_out[:, 1, 1] + start_cov_out[:, 2, 2]).clamp_min(
        1e-30
    )
    norm_cov_u6 = torch.where(
        eff_valid.unsqueeze(-1),
        cov_u6_final / cov_trace.unsqueeze(-1),
        torch.zeros_like(cov_u6_final),
    ).to(torch.float32)

    # Per-point normalized distance to locked neighborhood centroid
    orig_q = neighborhood.from_canonical_order(neighborhood.canonical_voxel_indices)
    pt_valid = neighborhood.broadcast_start_voxels(eff_valid)
    pt_centroid = neighborhood.broadcast_start_voxels(start_centroid_out)
    pt_locked_lvl = neighborhood.locked_level
    diff_grid = orig_q.to(torch.float64) - pt_centroid

    locked_shift = (nb_cfg.depth - pt_locked_lvl.clamp_min(1)).to(torch.float64)
    half_span_grid = 1.5 * torch.pow(2.0, locked_shift)
    if use_world_metric:
        assert neighborhood.aabb is not None
        vs_f64 = neighborhood.aabb.voxel_size_f64.to(device=dev, dtype=torch.float64)
        rms_vs = torch.sqrt(torch.mean(vs_f64 * vs_f64)).clamp_min(1e-30)
        dist = torch.linalg.norm(diff_grid * vs_f64.unsqueeze(0), dim=-1)
        half_span = half_span_grid * rms_vs
    else:
        dist = torch.linalg.norm(diff_grid, dim=-1)
        half_span = half_span_grid

    pt_offset_norm = torch.where(
        pt_valid,
        dist / half_span.clamp_min(1e-30),
        torch.zeros_like(dist),
    ).to(torch.float32)

    return LocalGeometryFeatures(
        config=cfg,
        neighborhood=neighborhood,
        use_world_metric=use_world_metric,
        start_valid_mask=eff_valid,
        start_covariance=start_cov_out,
        start_eigenvalues=start_evals_out,
        start_eigenvectors=start_evecs_out,
        start_linearity=lin,
        start_planarity=pla,
        start_scattering=sca,
        start_normalized_eigenvalues=norm_eig,
        start_effective_rank=erank,
        start_normalized_cov_upper6=norm_cov_u6,
        start_centroid_grid=start_centroid_out,
        _point_centroid_offset_norm=pt_offset_norm,
    )


@torch.no_grad()
def extract_local_geometry_from_voxel_indices(
    voxel_indices: Optional[torch.Tensor] = None,
    morton_codes: Optional[torch.Tensor] = None,
    neighborhood_config: Optional[SmolNeighborhoodConfig] = None,
    geometry_config: Optional[SmolLocalGeometryConfig] = None,
    aabb: Optional[SmolAABB] = None,
    validate_inputs: bool = True,
) -> LocalGeometryFeatures:
    """Convenience wrapper building `OctreeNeighborhood` and extracting `LocalGeometryFeatures`."""
    nb = build_octree_neighborhood(
        voxel_indices=voxel_indices,
        morton_codes=morton_codes,
        config=neighborhood_config,
        aabb=aabb,
        validate_inputs=validate_inputs,
    )
    return extract_local_geometry(neighborhood=nb, config=geometry_config)
