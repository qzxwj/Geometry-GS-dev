"""Smol-GS Deterministic Single-Octree Neighborhood Construction.

Builds a strictly deterministic, zero-side-information multi-level sparse octree
neighborhood index (`OctreeNeighborhood`) solely from quantized integer voxel
coordinates (or Morton codes) decoded from `geometry.smolgeo`.

Key design properties:
  - Strictly O(N) vectorized PyTorch operations (no per-point Python loops, no
    atomic float scatter_add_).
  - Exact Morton-space 3x3x3 neighborhood lookup via `torch.searchsorted` on
    canonically Morton-sorted per-level voxel arrays (never mixing Morton order
    with lexicographic keys).
  - Bottom-up integer-exact CSR segment counts & conflict-free [M_l, 8] child
    reduction tables.
  - Adaptive finite-level backtracking from `start_level` up to `max_backtrack`
    levels, supporting relative subvoxel (`l + 1`) deduplication gating with
    decoupled `(min_points, min_subvoxels)` criteria so 1D thin lines lock at
    fine levels while sparse surfaces next to dense edges resist density bias.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Dict, Optional, Tuple

import torch

from utils.smol_geometry import (
    DEFAULT_OCTREE_DEPTH,
    SmolAABB,
    _split_by_3_int64,
    _validate_depth,
    _validate_morton_code_tensor,
    _validate_voxel_index_tensor,
    morton_decode,
    morton_encode,
    validate_geometry_metadata,
)


NEIGHBOR_OFFSETS_27: Tuple[Tuple[int, int, int], ...] = tuple(
    (dx, dy, dz)
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
)
CENTER_NEIGHBOR_INDEX: int = 13  # (0, 0, 0) in lexicographic (-1, 0, 1)^3
NEIGHBOR_DIST2_27: Tuple[int, ...] = tuple(
    dx * dx + dy * dy + dz * dz for dx, dy, dz in NEIGHBOR_OFFSETS_27
)


def _validate_int_param(name: str, value: Any, min_val: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
    if value < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {value}.")
    return int(value)


@dataclass(frozen=True)
class SmolNeighborhoodConfig:
    """Configuration for single-octree 3x3x3 adaptive neighborhood construction."""

    depth: int = DEFAULT_OCTREE_DEPTH
    start_level: int = 12
    max_backtrack: int = 3
    min_points: int = 16
    min_subvoxels: int = 6
    dedup_by_subvoxel: bool = True
    use_world_metric: bool = True

    def __post_init__(self) -> None:
        resolved_depth = _validate_depth(self.depth)
        object.__setattr__(self, "depth", resolved_depth)

        if not isinstance(self.dedup_by_subvoxel, bool):
            raise TypeError(
                f"dedup_by_subvoxel must be a bool, got {type(self.dedup_by_subvoxel).__name__}."
            )
        if not isinstance(self.use_world_metric, bool):
            raise TypeError(
                f"use_world_metric must be a bool, got {type(self.use_world_metric).__name__}."
            )

        max_start = resolved_depth - 1 if self.dedup_by_subvoxel else resolved_depth
        s_lvl = _validate_int_param("start_level", self.start_level, min_val=1)
        if s_lvl > max_start:
            raise ValueError(
                f"start_level={s_lvl} exceeds max allowed {max_start} for depth={resolved_depth} "
                f"with dedup_by_subvoxel={self.dedup_by_subvoxel}."
            )
        m_bt = _validate_int_param("max_backtrack", self.max_backtrack, min_val=0)
        m_pts = _validate_int_param("min_points", self.min_points, min_val=1)
        m_sub = _validate_int_param("min_subvoxels", self.min_subvoxels, min_val=1)

        object.__setattr__(self, "start_level", s_lvl)
        object.__setattr__(self, "max_backtrack", m_bt)
        object.__setattr__(self, "min_points", m_pts)
        object.__setattr__(self, "min_subvoxels", m_sub)

    @property
    def min_level(self) -> int:
        return max(1, self.start_level - self.max_backtrack)

    @property
    def base_level(self) -> int:
        return self.start_level + 1 if self.dedup_by_subvoxel else self.start_level

    @property
    def candidate_levels(self) -> Tuple[int, ...]:
        return tuple(range(self.start_level, self.min_level - 1, -1))

    @property
    def built_levels(self) -> Tuple[int, ...]:
        return tuple(range(self.base_level, self.min_level - 1, -1))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "depth": int(self.depth),
            "start_level": int(self.start_level),
            "max_backtrack": int(self.max_backtrack),
            "min_points": int(self.min_points),
            "min_subvoxels": int(self.min_subvoxels),
            "dedup_by_subvoxel": bool(self.dedup_by_subvoxel),
            "use_world_metric": bool(self.use_world_metric),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SmolNeighborhoodConfig":
        if not isinstance(data, dict):
            raise TypeError(f"Expected dict for SmolNeighborhoodConfig.from_dict, got {type(data).__name__}.")
        return cls(
            depth=int(data.get("depth", DEFAULT_OCTREE_DEPTH)),
            start_level=int(data.get("start_level", 12)),
            max_backtrack=int(data.get("max_backtrack", 3)),
            min_points=int(data.get("min_points", 16)),
            min_subvoxels=int(data.get("min_subvoxels", 6)),
            dedup_by_subvoxel=bool(data.get("dedup_by_subvoxel", True)),
            use_world_metric=bool(data.get("use_world_metric", True)),
        )


@dataclass(frozen=True)
class OctreeLevelData:
    """Sparse octree level data in canonical Morton-ascending order."""

    level: int
    shift: int
    num_voxels: int
    voxel_morton: torch.Tensor
    voxel_coords: torch.Tensor
    point_offsets: torch.Tensor
    raw_point_count: torch.Tensor
    neighbor_ids: Optional[torch.Tensor] = None
    nbr_raw_count: Optional[torch.Tensor] = None
    children_of_parent: Optional[torch.Tensor] = None
    parent_of_voxel: Optional[torch.Tensor] = None
    subvoxel_count: Optional[torch.Tensor] = None
    nbr_subvoxel_count: Optional[torch.Tensor] = None


@dataclass(frozen=True)
class OctreeNeighborhood:
    """Reusable, deterministic single-octree neighborhood structure."""

    config: SmolNeighborhoodConfig
    num_points: int
    aabb: Optional[SmolAABB]
    device: torch.device
    is_input_canonical: bool
    sort_perm: Optional[torch.Tensor]
    inv_perm: Optional[torch.Tensor]
    canonical_voxel_indices: torch.Tensor
    canonical_morton_codes: torch.Tensor
    levels: Dict[int, OctreeLevelData]
    start_locked_level: torch.Tensor
    start_locked_voxel_id: torch.Tensor
    start_valid_mask: torch.Tensor
    start_nbr_raw_count: torch.Tensor
    start_nbr_subvoxel_count: Optional[torch.Tensor]
    point_to_start_voxel: torch.Tensor

    @property
    def num_start_voxels(self) -> int:
        return int(self.start_locked_level.shape[0])

    @property
    def locked_level(self) -> torch.Tensor:
        return self.broadcast_start_voxels(self.start_locked_level)

    @property
    def locked_voxel_id(self) -> torch.Tensor:
        return self.broadcast_start_voxels(self.start_locked_voxel_id)

    @property
    def valid_mask(self) -> torch.Tensor:
        return self.broadcast_start_voxels(self.start_valid_mask)

    @property
    def nbr_raw_count(self) -> torch.Tensor:
        return self.broadcast_start_voxels(self.start_nbr_raw_count)

    @property
    def nbr_subvoxel_count(self) -> Optional[torch.Tensor]:
        if self.start_nbr_subvoxel_count is None:
            return None
        return self.broadcast_start_voxels(self.start_nbr_subvoxel_count)

    def to_canonical_order(self, tensor: torch.Tensor) -> torch.Tensor:
        """Reorder an input-order `[N, ...]` tensor into canonical Morton order."""
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor, got {type(tensor).__name__}.")
        if tensor.ndim < 1 or tensor.shape[0] != self.num_points:
            raise ValueError(
                f"Expected leading dimension {self.num_points}, got shape {tuple(tensor.shape)}."
            )
        if self.is_input_canonical or self.sort_perm is None:
            return tensor
        return tensor[self.sort_perm]

    def from_canonical_order(self, tensor: torch.Tensor) -> torch.Tensor:
        """Restore a canonical Morton-order `[N, ...]` tensor back to original input order."""
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor, got {type(tensor).__name__}.")
        if tensor.ndim < 1 or tensor.shape[0] != self.num_points:
            raise ValueError(
                f"Expected leading dimension {self.num_points}, got shape {tuple(tensor.shape)}."
            )
        if self.is_input_canonical or self.inv_perm is None:
            return tensor
        return tensor[self.inv_perm]

    def broadcast_start_voxels(self, start_values: torch.Tensor) -> torch.Tensor:
        """Map `[M_start, ...]` voxel-level values to `[N, ...]` original-input-order points."""
        if not isinstance(start_values, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor, got {type(start_values).__name__}.")
        if start_values.ndim < 1 or start_values.shape[0] != self.num_start_voxels:
            raise ValueError(
                f"Expected leading dimension {self.num_start_voxels}, got shape {tuple(start_values.shape)}."
            )
        if self.num_points == 0:
            return torch.empty(
                (0,) + tuple(start_values.shape[1:]),
                dtype=start_values.dtype,
                device=start_values.device,
            )
        return start_values[self.point_to_start_voxel.long()]

    def gather_locked_from_levels(
        self,
        per_level_values: Dict[int, torch.Tensor],
        fill_value: float = 0.0,
    ) -> torch.Tensor:
        """Gather locked-level voxel values `[M_l, ...]` into `[M_start, ...]`."""
        tail_shape: Optional[Tuple[int, ...]] = None
        dtype: Optional[torch.dtype] = None
        dev: Optional[torch.device] = None

        for lvl in self.config.candidate_levels:
            if lvl not in per_level_values:
                raise KeyError(f"Missing candidate level {lvl} in per_level_values.")
            t = per_level_values[lvl]
            if not isinstance(t, torch.Tensor):
                raise TypeError(
                    f"per_level_values[{lvl}] must be torch.Tensor, got {type(t).__name__}."
                )
            expected_m = self.levels[lvl].num_voxels
            if t.ndim < 1 or t.shape[0] != expected_m:
                raise ValueError(
                    f"Level {lvl} value shape {tuple(t.shape)} does not match num_voxels={expected_m}."
                )
            cur_tail = tuple(t.shape[1:])
            if tail_shape is None:
                tail_shape = cur_tail
                dtype = t.dtype
                dev = t.device
            else:
                if cur_tail != tail_shape:
                    raise ValueError(
                        f"Trailing shape mismatch at level {lvl}: {cur_tail} vs {tail_shape}."
                    )
                if t.dtype != dtype:
                    raise ValueError(f"Dtype mismatch at level {lvl}: {t.dtype} vs {dtype}.")
                if t.device != dev:
                    raise ValueError(f"Device mismatch at level {lvl}: {t.device} vs {dev}.")

        assert tail_shape is not None and dtype is not None and dev is not None
        out = torch.full(
            (self.num_start_voxels,) + tail_shape,
            fill_value,
            dtype=dtype,
            device=dev,
        )
        if self.num_start_voxels == 0:
            return out

        for lvl in self.config.candidate_levels:
            mask = self.start_locked_level == lvl
            safe_vox = torch.where(
                mask,
                self.start_locked_voxel_id.long(),
                torch.zeros_like(self.start_locked_voxel_id, dtype=torch.long),
            )
            gathered = per_level_values[lvl][safe_vox]
            view_shape = (self.num_start_voxels,) + (1,) * len(tail_shape)
            out = torch.where(mask.view(view_shape), gathered, out)

        return out

    def segmented_sum_at_level(
        self,
        level: int,
        canonical_values: torch.Tensor,
    ) -> torch.Tensor:
        """Deterministically sum canonical-order `[N, ...]` values within each voxel at `level`."""
        if level not in self.levels:
            raise KeyError(
                f"Level {level} was not built (built levels: {self.config.built_levels})."
            )
        if not isinstance(canonical_values, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor, got {type(canonical_values).__name__}.")
        if canonical_values.ndim < 1 or canonical_values.shape[0] != self.num_points:
            raise ValueError(
                f"canonical_values must have leading dimension {self.num_points}, "
                f"got {tuple(canonical_values.shape)}."
            )

        lvl_data = self.levels[level]
        tail_shape = tuple(canonical_values.shape[1:])
        if lvl_data.num_voxels == 0 or self.num_points == 0:
            return torch.zeros(
                (lvl_data.num_voxels,) + tail_shape,
                dtype=canonical_values.dtype,
                device=canonical_values.device,
            )

        cs = torch.cumsum(canonical_values, dim=0)
        zero_row = torch.zeros((1,) + tail_shape, dtype=cs.dtype, device=cs.device)
        padded = torch.cat([zero_row, cs], dim=0)
        offsets = lvl_data.point_offsets.to(device=cs.device, dtype=torch.long)
        return padded[offsets[1:]] - padded[offsets[:-1]]

    @torch.no_grad()
    def get_point_neighbor_indices(
        self,
        point_idx: int,
        return_original_indices: bool = True,
    ) -> torch.Tensor:
        """Enumerate exact Gaussian indices in the locked 3x3x3 neighborhood of `point_idx`."""
        if isinstance(point_idx, bool) or not isinstance(point_idx, int):
            raise TypeError(f"point_idx must be an int, got {type(point_idx).__name__}.")
        if point_idx < 0 or point_idx >= self.num_points:
            raise IndexError(
                f"point_idx={point_idx} out of range [0, {self.num_points})."
            )

        start_v = int(self.point_to_start_voxel[point_idx].item())
        if not bool(self.start_valid_mask[start_v].item()):
            return torch.empty((0,), dtype=torch.int64, device=self.device)

        lvl = int(self.start_locked_level[start_v].item())
        vox = int(self.start_locked_voxel_id[start_v].item())
        lvl_data = self.levels[lvl]
        assert lvl_data.neighbor_ids is not None

        nbrs = lvl_data.neighbor_ids[vox].tolist()
        offsets = lvl_data.point_offsets
        chunks = [
            torch.arange(
                int(offsets[u].item()),
                int(offsets[u + 1].item()),
                dtype=torch.int64,
                device=self.device,
            )
            for u in nbrs
            if u >= 0
        ]
        if not chunks:
            return torch.empty((0,), dtype=torch.int64, device=self.device)
        canon_indices = torch.cat(chunks, dim=0)
        if return_original_indices and not self.is_input_canonical and self.sort_perm is not None:
            return self.sort_perm[canon_indices]
        return canon_indices

    def summary_stats(self) -> Dict[str, Any]:
        """Return compact diagnostics about octree sizes and adaptive locking."""
        per_level_voxels: Dict[int, int] = {
            lvl: self.levels[lvl].num_voxels for lvl in self.config.built_levels
        }
        locked_counts_voxels: Dict[int, int] = {}
        locked_counts_points: Dict[int, int] = {}
        pt_locked = self.locked_level

        for lvl in self.config.candidate_levels:
            locked_counts_voxels[lvl] = int((self.start_locked_level == lvl).sum().item())
            locked_counts_points[lvl] = int((pt_locked == lvl).sum().item())

        valid_voxels = int(self.start_valid_mask.sum().item())
        valid_points = int(self.valid_mask.sum().item())
        n_voxels = max(1, self.num_start_voxels)
        n_pts = max(1, self.num_points)
        return {
            "num_points": int(self.num_points),
            "num_start_voxels": int(self.num_start_voxels),
            "is_input_canonical": bool(self.is_input_canonical),
            "valid_start_voxel_count": valid_voxels,
            "valid_start_voxel_ratio": float(valid_voxels) / float(n_voxels) if self.num_start_voxels > 0 else 0.0,
            "valid_point_count": valid_points,
            "valid_point_ratio": float(valid_points) / float(n_pts) if self.num_points > 0 else 0.0,
            "per_level_voxels": per_level_voxels,
            "locked_voxels_by_level": locked_counts_voxels,
            "locked_points_by_level": locked_counts_points,
        }


def _build_level_neighbors_morton(
    voxel_morton: torch.Tensor,
    voxel_coords: torch.Tensor,
    raw_point_count: torch.Tensor,
    subvoxel_count: Optional[torch.Tensor],
    level: int,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Build deterministic [M_l, 27] neighbor indices directly in Morton order."""
    num_voxels = int(voxel_morton.shape[0])
    device = voxel_morton.device
    if num_voxels == 0:
        return (
            torch.empty((0, 27), dtype=torch.int32, device=device),
            torch.empty((0,), dtype=torch.int64, device=device),
            torch.empty((0,), dtype=torch.int64, device=device) if subvoxel_count is not None else None,
        )

    grid_l = 1 << level
    vx = voxel_coords[:, 0]
    vy = voxel_coords[:, 1]
    vz = voxel_coords[:, 2]

    x_valid: Dict[int, torch.Tensor] = {}
    y_valid: Dict[int, torch.Tensor] = {}
    z_valid: Dict[int, torch.Tensor] = {}
    x_dil: Dict[int, torch.Tensor] = {}
    y_dil: Dict[int, torch.Tensor] = {}
    z_dil: Dict[int, torch.Tensor] = {}

    for d in (-1, 0, 1):
        nx = vx + d
        ny = vy + d
        nz = vz + d
        x_valid[d] = (nx >= 0) & (nx < grid_l)
        y_valid[d] = (ny >= 0) & (ny < grid_l)
        z_valid[d] = (nz >= 0) & (nz < grid_l)
        # Clamp BEFORE _split_by_3_int64 so -1 never wraps around via & 0x1FFFFF.
        x_dil[d] = _split_by_3_int64(nx.clamp(0, grid_l - 1)) << 2
        y_dil[d] = _split_by_3_int64(ny.clamp(0, grid_l - 1)) << 1
        z_dil[d] = _split_by_3_int64(nz.clamp(0, grid_l - 1))

    neighbor_ids = torch.full((num_voxels, 27), -1, dtype=torch.int32, device=device)
    nbr_raw_count = torch.zeros((num_voxels,), dtype=torch.int64, device=device)
    nbr_subvoxel_count = (
        torch.zeros((num_voxels,), dtype=torch.int64, device=device)
        if subvoxel_count is not None
        else None
    )

    self_ids = torch.arange(num_voxels, dtype=torch.int32, device=device)
    neg_one = torch.full((num_voxels,), -1, dtype=torch.int32, device=device)
    zero_i64 = torch.zeros((num_voxels,), dtype=torch.int64, device=device)

    for d_idx, (dx, dy, dz) in enumerate(NEIGHBOR_OFFSETS_27):
        if d_idx == CENTER_NEIGHBOR_INDEX:
            neighbor_ids[:, d_idx] = self_ids
            nbr_raw_count = nbr_raw_count + raw_point_count
            if nbr_subvoxel_count is not None and subvoxel_count is not None:
                nbr_subvoxel_count = nbr_subvoxel_count + subvoxel_count
            continue

        in_bounds = x_valid[dx] & y_valid[dy] & z_valid[dz]
        nbr_morton = x_dil[dx] | y_dil[dy] | z_dil[dz]
        pos = torch.searchsorted(voxel_morton, nbr_morton)
        safe_pos = pos.clamp_max(num_voxels - 1)
        hit = in_bounds & (pos < num_voxels) & (voxel_morton[safe_pos] == nbr_morton)

        neighbor_ids[:, d_idx] = torch.where(hit, pos.to(torch.int32), neg_one)
        nbr_raw_count = nbr_raw_count + torch.where(hit, raw_point_count[safe_pos], zero_i64)
        if nbr_subvoxel_count is not None and subvoxel_count is not None:
            nbr_subvoxel_count = nbr_subvoxel_count + torch.where(
                hit, subvoxel_count[safe_pos], zero_i64
            )

    return neighbor_ids, nbr_raw_count, nbr_subvoxel_count


@torch.no_grad()
def build_octree_neighborhood(
    voxel_indices: Optional[torch.Tensor] = None,
    morton_codes: Optional[torch.Tensor] = None,
    config: Optional[SmolNeighborhoodConfig] = None,
    aabb: Optional[SmolAABB] = None,
    validate_inputs: bool = True,
) -> OctreeNeighborhood:
    """Build deterministic multi-level 3x3x3 neighborhoods from quantized integer coordinates."""
    cfg = SmolNeighborhoodConfig() if config is None else config
    if not isinstance(cfg, SmolNeighborhoodConfig):
        raise TypeError(
            f"config must be SmolNeighborhoodConfig, got {type(cfg).__name__}."
        )

    if voxel_indices is None and morton_codes is None:
        raise ValueError("At least one of voxel_indices or morton_codes must be provided.")

    if aabb is not None:
        validate_geometry_metadata(aabb, depth=cfg.depth)

    depth = cfg.depth
    if voxel_indices is not None:
        _validate_voxel_index_tensor(voxel_indices, depth=depth, validate_inputs=validate_inputs)
        q_i64 = voxel_indices.detach().to(torch.int64)
    else:
        q_i64 = None

    if morton_codes is not None:
        _validate_morton_code_tensor(morton_codes, depth=depth, validate_inputs=validate_inputs)
        m_i64 = morton_codes.detach()
    else:
        assert q_i64 is not None
        m_i64 = morton_encode(q_i64, depth=depth, validate_inputs=False)

    if q_i64 is None:
        q_i64 = morton_decode(m_i64, depth=depth, index_dtype=torch.int64, validate_inputs=False)
    elif validate_inputs and morton_codes is not None:
        if q_i64.device != m_i64.device:
            raise ValueError(
                f"Device mismatch between voxel_indices ({q_i64.device}) and morton_codes ({m_i64.device})."
            )
        if q_i64.shape[0] != m_i64.shape[0]:
            raise ValueError(
                f"Point count mismatch: voxel_indices has {q_i64.shape[0]}, morton_codes has {m_i64.shape[0]}."
            )
        expected_m = morton_encode(q_i64, depth=depth, validate_inputs=False)
        if not bool(torch.equal(expected_m, m_i64)):
            raise ValueError("Provided morton_codes do not match voxel_indices.")

    num_points = int(m_i64.shape[0])
    device = m_i64.device

    # Handle empty input cleanly
    if num_points == 0:
        empty_levels: Dict[int, OctreeLevelData] = {}
        for lvl in cfg.built_levels:
            is_cand = lvl <= cfg.start_level
            empty_levels[lvl] = OctreeLevelData(
                level=lvl,
                shift=depth - lvl,
                num_voxels=0,
                voxel_morton=torch.empty((0,), dtype=torch.int64, device=device),
                voxel_coords=torch.empty((0, 3), dtype=torch.int64, device=device),
                point_offsets=torch.zeros((1,), dtype=torch.int64, device=device),
                raw_point_count=torch.empty((0,), dtype=torch.int64, device=device),
                neighbor_ids=torch.empty((0, 27), dtype=torch.int32, device=device) if is_cand else None,
                nbr_raw_count=torch.empty((0,), dtype=torch.int64, device=device) if is_cand else None,
                children_of_parent=(
                    torch.empty((0, 8), dtype=torch.int32, device=device)
                    if lvl < cfg.base_level
                    else None
                ),
                parent_of_voxel=(
                    torch.empty((0,), dtype=torch.int32, device=device)
                    if lvl > cfg.min_level
                    else None
                ),
                subvoxel_count=(
                    torch.empty((0,), dtype=torch.int64, device=device)
                    if (cfg.dedup_by_subvoxel and is_cand)
                    else None
                ),
                nbr_subvoxel_count=(
                    torch.empty((0,), dtype=torch.int64, device=device)
                    if (cfg.dedup_by_subvoxel and is_cand)
                    else None
                ),
            )
        return OctreeNeighborhood(
            config=cfg,
            num_points=0,
            aabb=aabb,
            device=device,
            is_input_canonical=True,
            sort_perm=None,
            inv_perm=None,
            canonical_voxel_indices=torch.empty((0, 3), dtype=torch.int64, device=device),
            canonical_morton_codes=torch.empty((0,), dtype=torch.int64, device=device),
            levels=empty_levels,
            start_locked_level=torch.empty((0,), dtype=torch.int32, device=device),
            start_locked_voxel_id=torch.empty((0,), dtype=torch.int32, device=device),
            start_valid_mask=torch.empty((0,), dtype=torch.bool, device=device),
            start_nbr_raw_count=torch.empty((0,), dtype=torch.int64, device=device),
            start_nbr_subvoxel_count=(
                torch.empty((0,), dtype=torch.int64, device=device)
                if cfg.dedup_by_subvoxel
                else None
            ),
            point_to_start_voxel=torch.empty((0,), dtype=torch.int32, device=device),
        )

    # Canonicalize to Morton ascending order (zero-copy fast path when already sorted)
    is_input_canonical = (num_points <= 1) or bool((m_i64[1:] >= m_i64[:-1]).all().item())
    if is_input_canonical:
        sort_perm = None
        inv_perm = None
        canon_morton = m_i64.contiguous()
        canon_q = q_i64.contiguous()
    else:
        canon_morton, sort_perm = torch.sort(m_i64, stable=True)
        inv_perm = torch.empty((num_points,), dtype=torch.int64, device=device)
        inv_perm[sort_perm] = torch.arange(num_points, dtype=torch.int64, device=device)
        canon_q = q_i64[sort_perm].contiguous()

    # Build sparse octree levels bottom-up from base_level down to min_level
    levels_dict: Dict[int, OctreeLevelData] = {}
    base_level = cfg.base_level
    base_shift = depth - base_level
    base_morton_per_pt = canon_morton >> (3 * base_shift)
    base_voxel_morton, point_to_base_canon, base_counts = torch.unique_consecutive(
        base_morton_per_pt,
        return_inverse=True,
        return_counts=True,
    )
    base_counts_i64 = base_counts.to(torch.int64)
    num_base_voxels = int(base_voxel_morton.shape[0])
    base_offsets = torch.empty((num_base_voxels + 1,), dtype=torch.int64, device=device)
    base_offsets[0] = 0
    base_offsets[1:] = torch.cumsum(base_counts_i64, dim=0)
    base_coords = morton_decode(
        base_voxel_morton,
        depth=base_level,
        index_dtype=torch.int64,
        validate_inputs=False,
    )

    if not cfg.dedup_by_subvoxel:
        base_nbr_ids, base_nbr_raw, _ = _build_level_neighbors_morton(
            voxel_morton=base_voxel_morton,
            voxel_coords=base_coords,
            raw_point_count=base_counts_i64,
            subvoxel_count=None,
            level=base_level,
        )
    else:
        base_nbr_ids = None
        base_nbr_raw = None

    levels_dict[base_level] = OctreeLevelData(
        level=base_level,
        shift=base_shift,
        num_voxels=num_base_voxels,
        voxel_morton=base_voxel_morton,
        voxel_coords=base_coords,
        point_offsets=base_offsets,
        raw_point_count=base_counts_i64,
        neighbor_ids=base_nbr_ids,
        nbr_raw_count=base_nbr_raw,
        children_of_parent=None,
        parent_of_voxel=None,
        subvoxel_count=None,
        nbr_subvoxel_count=None,
    )

    canon_point_to_start: Optional[torch.Tensor] = (
        point_to_base_canon.to(torch.int32) if base_level == cfg.start_level else None
    )

    for lvl in range(base_level - 1, cfg.min_level - 1, -1):
        child_lvl = levels_dict[lvl + 1]
        child_morton = child_lvl.voxel_morton
        parent_morton_per_child = child_morton >> 3
        child_ids = child_morton & 7

        voxel_morton, parent_of_child = torch.unique_consecutive(
            parent_morton_per_child,
            return_inverse=True,
        )
        num_voxels = int(voxel_morton.shape[0])

        # Record parent pointer on child level (l + 1)
        levels_dict[lvl + 1] = replace(
            child_lvl,
            parent_of_voxel=parent_of_child.to(torch.int32),
        )

        # Conflict-free [M_l, 8] child index table
        children_of_parent = torch.full((num_voxels, 8), -1, dtype=torch.int32, device=device)
        children_of_parent[parent_of_child, child_ids] = torch.arange(
            child_lvl.num_voxels, dtype=torch.int32, device=device
        )

        # Fixed-order deterministic sum of raw point counts across 8 octants
        valid_child = children_of_parent >= 0
        safe_children = children_of_parent.clamp_min(0).long()
        child_raw = child_lvl.raw_point_count
        raw_point_count = torch.where(
            valid_child,
            child_raw[safe_children],
            torch.zeros_like(safe_children, dtype=torch.int64),
        ).sum(dim=1, dtype=torch.int64)

        point_offsets = torch.empty((num_voxels + 1,), dtype=torch.int64, device=device)
        point_offsets[0] = 0
        point_offsets[1:] = torch.cumsum(raw_point_count, dim=0)

        voxel_coords = morton_decode(
            voxel_morton,
            depth=lvl,
            index_dtype=torch.int64,
            validate_inputs=False,
        )

        subvoxel_count = (
            valid_child.sum(dim=1, dtype=torch.int64) if cfg.dedup_by_subvoxel else None
        )

        nbr_ids, nbr_raw_count, nbr_subvoxel_count = _build_level_neighbors_morton(
            voxel_morton=voxel_morton,
            voxel_coords=voxel_coords,
            raw_point_count=raw_point_count,
            subvoxel_count=subvoxel_count,
            level=lvl,
        )

        levels_dict[lvl] = OctreeLevelData(
            level=lvl,
            shift=depth - lvl,
            num_voxels=num_voxels,
            voxel_morton=voxel_morton,
            voxel_coords=voxel_coords,
            point_offsets=point_offsets,
            raw_point_count=raw_point_count,
            neighbor_ids=nbr_ids,
            nbr_raw_count=nbr_raw_count,
            children_of_parent=children_of_parent,
            parent_of_voxel=None,
            subvoxel_count=subvoxel_count,
            nbr_subvoxel_count=nbr_subvoxel_count,
        )

        if cfg.dedup_by_subvoxel and lvl == cfg.start_level:
            canon_point_to_start = parent_of_child[point_to_base_canon].to(torch.int32)

    assert canon_point_to_start is not None
    point_to_start_voxel = (
        canon_point_to_start if is_input_canonical else canon_point_to_start[inv_perm]
    )

    # Finite-level adaptive backtracking across the M_start unique start-level voxels
    num_start = levels_dict[cfg.start_level].num_voxels
    start_locked_level = torch.full((num_start,), -1, dtype=torch.int32, device=device)
    start_locked_voxel_id = torch.full((num_start,), -1, dtype=torch.int32, device=device)
    start_valid_mask = torch.zeros((num_start,), dtype=torch.bool, device=device)
    start_nbr_raw_count = torch.zeros((num_start,), dtype=torch.int64, device=device)
    start_nbr_subvoxel_count = (
        torch.zeros((num_start,), dtype=torch.int64, device=device)
        if cfg.dedup_by_subvoxel
        else None
    )

    curr_voxel_id = torch.arange(num_start, dtype=torch.int32, device=device)
    for lvl in cfg.candidate_levels:
        lvl_data = levels_dict[lvl]
        assert lvl_data.nbr_raw_count is not None
        idx_long = curr_voxel_id.long()
        raw_c = lvl_data.nbr_raw_count[idx_long]

        if cfg.dedup_by_subvoxel:
            assert lvl_data.nbr_subvoxel_count is not None
            assert start_nbr_subvoxel_count is not None
            sub_c = lvl_data.nbr_subvoxel_count[idx_long]
            meets = (raw_c >= cfg.min_points) & (sub_c >= cfg.min_subvoxels)
        else:
            sub_c = None
            meets = raw_c >= cfg.min_points

        newly_locked = (~start_valid_mask) & meets
        lvl_fill = torch.full((num_start,), lvl, dtype=torch.int32, device=device)
        start_locked_level = torch.where(newly_locked, lvl_fill, start_locked_level)
        start_locked_voxel_id = torch.where(newly_locked, curr_voxel_id, start_locked_voxel_id)
        start_nbr_raw_count = torch.where(newly_locked, raw_c, start_nbr_raw_count)
        if start_nbr_subvoxel_count is not None and sub_c is not None:
            start_nbr_subvoxel_count = torch.where(newly_locked, sub_c, start_nbr_subvoxel_count)
        start_valid_mask = start_valid_mask | newly_locked

        if lvl == cfg.min_level:
            still_invalid = ~start_valid_mask
            start_nbr_raw_count = torch.where(still_invalid, raw_c, start_nbr_raw_count)
            if start_nbr_subvoxel_count is not None and sub_c is not None:
                start_nbr_subvoxel_count = torch.where(
                    still_invalid, sub_c, start_nbr_subvoxel_count
                )
        else:
            assert lvl_data.parent_of_voxel is not None
            curr_voxel_id = lvl_data.parent_of_voxel[idx_long]

    return OctreeNeighborhood(
        config=cfg,
        num_points=num_points,
        aabb=aabb,
        device=device,
        is_input_canonical=is_input_canonical,
        sort_perm=sort_perm,
        inv_perm=inv_perm,
        canonical_voxel_indices=canon_q,
        canonical_morton_codes=canon_morton,
        levels=levels_dict,
        start_locked_level=start_locked_level,
        start_locked_voxel_id=start_locked_voxel_id,
        start_valid_mask=start_valid_mask,
        start_nbr_raw_count=start_nbr_raw_count,
        start_nbr_subvoxel_count=start_nbr_subvoxel_count,
        point_to_start_voxel=point_to_start_voxel,
    )
