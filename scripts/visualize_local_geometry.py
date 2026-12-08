"""2D Rendering Visualization & Diagnostics for Smol-GS Local Geometry Extractor G(x_hat).

Read-only visualization script for completed 35k `.zip` models (default: `room`):
  1. Checks GPU free memory before CUDA allocation (Timing A safety guard).
  2. Decodes `.zip` strictly via `decode_smol_package` and extracts local geometry
     using ONLY decoded quantized integer voxel coordinates + header `SmolAABB`.
  3. Renders 2x4 overview PNGs across evenly spaced test views:
       Row 1: Original RGB | PLS Composite (R=L, G=P, B=S) | Local Normal v3 | Locked Level
       Row 2: Linearity L  | Planarity P                  | Scattering S    | Centroid Offset
     with bright magenta (255, 0, 255) highlighting `valid_mask = False` regions.
  4. Renders two Scheme-2 comparison PNGs on a representative view:
       - `start_levels` sweep (default 9, 10, 11, 12)
       - `dedup_by_subvoxel` True (l+1) vs False (raw points)
  5. Writes `room_local_geometry_stats.json` with per-level locking breakdown,
     physical voxel/window sizes, and post-hoc alignment diagnostics against decoded
     3D Gaussian scales/rotations (strictly post-hoc; never fed into G(x_hat)).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import torch

from diff_gaussian_rasterization import GaussianRasterizer

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from arguments import ModelParams, PipelineParams
from gaussian_renderer.smol_renderer import _make_raster_settings, decode_abstract_gaussians
from utils.camera_utils import cameraList_from_camInfos
from utils.general_utils import build_rotation
from utils.smol_local_geometry import (
    LocalGeometryFeatures,
    SmolLocalGeometryConfig,
    extract_local_geometry_from_voxel_indices,
)
from utils.smol_neighborhood import SmolNeighborhoodConfig
from utils.smol_package_codec import decode_smol_package
from utils.smol_stage_entry import _load_scene_info


DEFAULT_ROOM_ZIP = (
    "/root/autodl-tmp/Geometry-GS/experiments/"
    "20261207_015210_smol_gs_mipnerf360_room_smol_base_s0_cc5d78ca/"
    "smol_model_float16.zip"
)
DEFAULT_ROOM_SOURCE = "/root/autodl-tmp/Geometry-GS/data/mipnerf360/room"
DEFAULT_OUT_DIR = os.path.join(REPO_ROOT, "outputs", "local_geometry_vis", "room")

# High-contrast discrete palette for candidate levels [start_level, start_level-1, start_level-2, start_level-3]
_LEVEL_PALETTE_RGB: Tuple[Tuple[float, float, float], ...] = (
    (0.10, 0.85, 0.55),  # start_level (finest) -> emerald/cyan-green
    (0.98, 0.85, 0.15),  # start_level - 1 -> bright yellow
    (0.98, 0.48, 0.10),  # start_level - 2 -> orange
    (0.90, 0.16, 0.16),  # start_level - 3 -> crimson red
    (0.45, 0.60, 0.95),  # fallback deeper backtrack -> blue
)
_INVALID_MAGENTA_RGB: Tuple[float, float, float] = (1.0, 0.0, 1.0)


def _check_gpu_safety(min_free_gb: float, force_gpu: bool) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for GaussianRasterizer rendering, but CUDA is unavailable.")
    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    free_gb = float(free_bytes) / (1024.0 ** 3)
    total_gb = float(total_bytes) / (1024.0 ** 3)
    print(f"[GPU Check] Free VRAM: {free_gb:.2f} GiB / Total: {total_gb:.2f} GiB (threshold: {min_free_gb:.2f} GiB)")
    if free_gb < min_free_gb and not force_gpu:
        raise RuntimeError(
            f"GPU free VRAM ({free_gb:.2f} GiB) is below --min-free-gpu-gb ({min_free_gb:.2f} GiB). "
            "Stopping safely to avoid interfering with active GPU jobs (Timing A). Pass --force-gpu to override."
        )


def _load_test_cameras(
    source_path: str,
    images: str,
    resolution: int,
    lod: int,
    white_background: bool,
    model_path_tmp: str,
) -> Tuple[List[Any], Any]:
    parser = argparse.ArgumentParser()
    mp = ModelParams(parser)
    pp = PipelineParams(parser)
    raw_args = [
        "--source_path",
        source_path,
        "--model_path",
        model_path_tmp,
        "--resolution",
        str(int(resolution)),
        "--images",
        str(images),
        "--lod",
        str(int(lod)),
        "--data_device",
        "cpu",
        "--eval",
    ]
    if white_background:
        raw_args.append("--white_background")
    parsed = parser.parse_args(raw_args)
    dataset = mp.extract(parsed)
    pipe = pp.extract(parsed)
    scene_info = _load_scene_info(dataset)
    test_cams = cameraList_from_camInfos(scene_info.test_cameras, 1.0, dataset)
    return test_cams, pipe


@torch.no_grad()
def _rasterize_per_gaussian_colors(
    cam: Any,
    decoded: Dict[str, Any],
    colors_all: torch.Tensor,
    pipe: Any,
    bg_color: torch.Tensor,
) -> torch.Tensor:
    means3d = decoded["means3D"]
    opacity = decoded["opacity"]
    scales = decoded["scales"]
    rotations = decoded["rotations"]
    num_pts = int(means3d.shape[0])
    img_h = int(cam.image_height)
    img_w = int(cam.image_width)
    if num_pts == 0:
        return bg_color[:, None, None].expand(3, img_h, img_w).contiguous()

    screenspace_pts = torch.zeros_like(means3d, dtype=torch.float32, device=means3d.device)
    raster_settings = _make_raster_settings(
        viewpoint_camera=cam,
        bg_color=bg_color,
        scaling_modifier=1.0,
        debug=bool(getattr(pipe, "debug", False)),
    )
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)
    rendered, _ = rasterizer(
        means3D=means3d,
        means2D=screenspace_pts,
        shs=None,
        colors_precomp=colors_all.to(dtype=torch.float32, device=means3d.device).contiguous(),
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=None,
    )
    return rendered


@torch.no_grad()
def _render_feature_maps_for_view(
    cam: Any,
    model: Any,
    pipe: Any,
    geom: LocalGeometryFeatures,
    decoded_cache: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Render all 8 diagnostic 2D panels for a single camera view."""
    dev = geom.neighborhood.device
    bg_black = torch.zeros((3,), dtype=torch.float32, device=dev)
    decoded = (
        decoded_cache
        if decoded_cache is not None
        else decode_abstract_gaussians(viewpoint_camera=cam, pc=model, visible_mask=None)
    )
    num_pts = int(decoded["means3D"].shape[0])

    # Pass 1: Original RGB
    rgb_img = _rasterize_per_gaussian_colors(cam, decoded, decoded["colors"], pipe, bg_black)

    # Pass 2: Linear [L, P, S] (zero for invalid points)
    valid_f = geom.valid_mask.to(dtype=torch.float32, device=dev)
    pls_cols = geom.pls.to(dtype=torch.float32, device=dev) * valid_f.unsqueeze(-1)
    pls_raw = _rasterize_per_gaussian_colors(cam, decoded, pls_cols, pipe, bg_black)

    # Pass 3: Diagnostics [alpha_ones, valid_mask, centroid_offset_norm_clamped]
    offset_clamped = geom.centroid_offset_norm.to(dtype=torch.float32, device=dev).clamp(0.0, 1.0)
    diag_cols = torch.stack(
        (
            torch.ones((num_pts,), dtype=torch.float32, device=dev),
            valid_f,
            offset_clamped * valid_f,
        ),
        dim=-1,
    )
    diag_raw = _rasterize_per_gaussian_colors(cam, decoded, diag_cols, pipe, bg_black)

    alpha_2d = diag_raw[0].clamp(0.0, 1.0)
    fg_mask = alpha_2d > 0.05
    alpha_safe = alpha_2d.clamp_min(1e-4)
    valid_frac_2d = (diag_raw[1] / alpha_safe).clamp(0.0, 1.0)
    inv_2d = fg_mask & (valid_frac_2d < 0.5)
    valid_fg = fg_mask & (~inv_2d)

    # De-premultiply scalar fields by accumulated foreground alpha
    l_2d = (pls_raw[0] / alpha_safe).clamp(0.0, 1.0)
    p_2d = (pls_raw[1] / alpha_safe).clamp(0.0, 1.0)
    s_2d = (pls_raw[2] / alpha_safe).clamp(0.0, 1.0)
    off_2d = (diag_raw[2] / alpha_safe).clamp(0.0, 1.0)

    # Re-normalize PLS on valid foreground pixels so L + P + S = 1
    pls_sum = (l_2d + p_2d + s_2d).clamp_min(1e-6)
    pls_comp = torch.zeros_like(pls_raw)
    pls_comp[0] = torch.where(valid_fg, l_2d / pls_sum, pls_comp[0])
    pls_comp[1] = torch.where(valid_fg, p_2d / pls_sum, pls_comp[1])
    pls_comp[2] = torch.where(valid_fg, s_2d / pls_sum, pls_comp[2])
    # Bright magenta for invalid regions
    magenta = torch.tensor(_INVALID_MAGENTA_RGB, dtype=torch.float32, device=dev)
    pls_comp = torch.where(inv_2d.unsqueeze(0), magenta[:, None, None], pls_comp)

    # Pass 4: Camera-facing local normal v3 -> RGB = 0.5 * (v3_cam + 1)
    cam_dir = cam.camera_center.to(device=dev, dtype=torch.float32).unsqueeze(0) - decoded["means3D"]
    v3 = geom.normal.to(device=dev, dtype=torch.float32)
    dot_cam = (v3 * cam_dir).sum(dim=-1, keepdim=True)
    v3_cam = torch.where(dot_cam < 0.0, -v3, v3)
    norm_cols = torch.where(
        geom.valid_mask.to(dev).unsqueeze(-1),
        (0.5 * (v3_cam + 1.0)).clamp(0.0, 1.0),
        torch.zeros_like(v3_cam),
    )
    norm_raw = _rasterize_per_gaussian_colors(cam, decoded, norm_cols, pipe, bg_black)
    norm_img = torch.zeros_like(norm_raw)
    norm_img = torch.where(
        valid_fg.unsqueeze(0),
        (norm_raw / alpha_safe.unsqueeze(0)).clamp(0.0, 1.0),
        norm_img,
    )
    norm_img = torch.where(inv_2d.unsqueeze(0), magenta[:, None, None], norm_img)

    # Pass 5: Discrete locked_level colors
    s_lvl = geom.neighborhood.config.start_level
    locked = geom.locked_level.to(dev)
    lvl_cols = torch.zeros((num_pts, 3), dtype=torch.float32, device=dev)
    for lvl in geom.neighborhood.config.candidate_levels:
        slot = min(s_lvl - lvl, len(_LEVEL_PALETTE_RGB) - 1)
        col = torch.tensor(_LEVEL_PALETTE_RGB[slot], dtype=torch.float32, device=dev)
        lvl_cols = torch.where((locked == lvl).unsqueeze(-1), col.unsqueeze(0), lvl_cols)
    lvl_cols = torch.where(geom.valid_mask.to(dev).unsqueeze(-1), lvl_cols, magenta.unsqueeze(0))
    lvl_raw = _rasterize_per_gaussian_colors(cam, decoded, lvl_cols, pipe, bg_black)
    lvl_img = torch.zeros_like(lvl_raw)
    lvl_img = torch.where(
        fg_mask.unsqueeze(0),
        (lvl_raw / alpha_safe.unsqueeze(0)).clamp(0.0, 1.0),
        lvl_img,
    )
    lvl_img = torch.where(inv_2d.unsqueeze(0), magenta[:, None, None], lvl_img)

    def _to_hwc_u8(chw: torch.Tensor) -> np.ndarray:
        return (chw.permute(1, 2, 0).detach().cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)

    return {
        "rgb_u8": _to_hwc_u8(rgb_img),
        "pls_u8": _to_hwc_u8(pls_comp),
        "normal_u8": _to_hwc_u8(norm_img),
        "locked_level_u8": _to_hwc_u8(lvl_img),
        "L_f32": l_2d.detach().cpu().numpy(),
        "P_f32": p_2d.detach().cpu().numpy(),
        "S_f32": s_2d.detach().cpu().numpy(),
        "offset_f32": off_2d.detach().cpu().numpy(),
        "fg_mask": fg_mask.detach().cpu().numpy(),
        "inv_mask": inv_2d.detach().cpu().numpy(),
        "valid_fg_mask": valid_fg.detach().cpu().numpy(),
    }


def _colorize_scalar_field(
    scalar_2d: np.ndarray,
    fg_mask: np.ndarray,
    inv_mask: np.ndarray,
    cmap_name: str = "inferno",
) -> np.ndarray:
    """Apply colormap to [0, 1] scalar field on valid fg, black on bg, magenta on invalid."""
    cmap = plt.get_cmap(cmap_name)
    rgba = cmap(np.clip(scalar_2d, 0.0, 1.0))
    rgb = (rgba[:, :, :3] * 255.0).round().clip(0, 255).astype(np.uint8)
    rgb[~fg_mask] = 0
    rgb[inv_mask] = np.array([255, 0, 255], dtype=np.uint8)
    return rgb


def _format_lock_summary(stats: Dict[str, Any]) -> str:
    n_pts = max(1, int(stats["num_points"]))
    locked_pts = stats["locked_points_by_level"]
    parts = [f"L{lvl}:{100.0 * locked_pts[lvl] / n_pts:.1f}%" for lvl in sorted(locked_pts.keys(), reverse=True)]
    valid_pct = 100.0 * float(stats["effective_valid_point_ratio"])
    return f"valid={valid_pct:.1f}% | " + " ".join(parts)


def _save_overview_figure(
    out_path: str,
    scene_name: str,
    view_idx: int,
    cam_name: str,
    geom: LocalGeometryFeatures,
    maps: Dict[str, Any],
) -> None:
    stats = geom.summary_stats()
    nb_cfg = geom.neighborhood.config
    s_lvl = nb_cfg.start_level

    fig, axes = plt.subplots(2, 4, figsize=(22, 10.5), dpi=150)
    fig.patch.set_facecolor("#111111")

    # Row 1: RGB | PLS Composite | Normal v3 | Locked Level
    axes[0, 0].imshow(maps["rgb_u8"])
    axes[0, 0].set_title("Original RGB", color="white", fontsize=11, pad=6)

    axes[0, 1].imshow(maps["pls_u8"])
    axes[0, 1].set_title("PLS Composite (R=L, G=P, B=S, Mag=Invalid)", color="white", fontsize=11, pad=6)
    pls_legend = [
        Patch(facecolor=(1, 0, 0), label="Linearity (L)"),
        Patch(facecolor=(0, 1, 0), label="Planarity (P)"),
        Patch(facecolor=(0, 0, 1), label="Scattering (S)"),
        Patch(facecolor=_INVALID_MAGENTA_RGB, label="Invalid"),
    ]
    axes[0, 1].legend(handles=pls_legend, loc="lower right", fontsize=7.5, framealpha=0.75)

    axes[0, 2].imshow(maps["normal_u8"])
    axes[0, 2].set_title("Local Normal v3 (Camera-Facing)", color="white", fontsize=11, pad=6)

    axes[0, 3].imshow(maps["locked_level_u8"])
    axes[0, 3].set_title("Locked Octree Level", color="white", fontsize=11, pad=6)
    lvl_legend = []
    for lvl in nb_cfg.candidate_levels:
        slot = min(s_lvl - lvl, len(_LEVEL_PALETTE_RGB) - 1)
        lvl_legend.append(Patch(facecolor=_LEVEL_PALETTE_RGB[slot], label=f"Level {lvl}"))
    lvl_legend.append(Patch(facecolor=_INVALID_MAGENTA_RGB, label="Invalid"))
    axes[0, 3].legend(handles=lvl_legend, loc="lower right", fontsize=7.5, framealpha=0.75)

    # Row 2: L | P | S | Centroid Offset
    scalar_specs = [
        (0, "Linearity L [0, 1]", maps["L_f32"], "inferno"),
        (1, "Planarity P [0, 1]", maps["P_f32"], "viridis"),
        (2, "Scattering S [0, 1]", maps["S_f32"], "plasma"),
        (3, "Centroid Offset Norm [0, 1]", maps["offset_f32"], "magma"),
    ]
    for col_idx, title, field, cmap_name in scalar_specs:
        ax = axes[1, col_idx]
        col_img = _colorize_scalar_field(field, maps["fg_mask"], maps["inv_mask"], cmap_name=cmap_name)
        ax.imshow(col_img)
        ax.set_title(title, color="white", fontsize=11, pad=6)
        sm = plt.cm.ScalarMappable(cmap=plt.get_cmap(cmap_name), norm=plt.Normalize(vmin=0.0, vmax=1.0))
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.03)
        cbar.ax.tick_params(colors="white", labelsize=8)

    for ax_row in axes:
        for ax in ax_row:
            ax.set_xticks([])
            ax.set_yticks([])

    vm = stats.get("valid_point_metrics") or {}
    mean_str = (
        f"mean(L={vm.get('linearity_mean', 0):.3f}, P={vm.get('planarity_mean', 0):.3f}, "
        f"S={vm.get('scattering_mean', 0):.3f}, erank={vm.get('effective_rank_mean', 0):.2f})"
        if vm
        else "no valid points"
    )
    fig.suptitle(
        f"{scene_name} | view {view_idx} ({cam_name}) | start={s_lvl}, bt={nb_cfg.max_backtrack}, "
        f"min_pts={nb_cfg.min_points}, min_sub={nb_cfg.min_subvoxels}, dedup={nb_cfg.dedup_by_subvoxel}\n"
        f"{_format_lock_summary(stats)} | {mean_str}",
        color="white",
        fontsize=12.5,
        y=0.98,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    fig.savefig(out_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def _save_start_levels_comparison(
    out_path: str,
    scene_name: str,
    view_idx: int,
    cam_name: str,
    sweep_results: List[Tuple[int, Dict[str, Any], Tuple[int, ...], Dict[str, Any]]],
) -> None:
    ncols = len(sweep_results)
    fig, axes = plt.subplots(3, ncols, figsize=(5.2 * ncols, 12.2), dpi=150)
    fig.patch.set_facecolor("#111111")
    if ncols == 1:
        axes = axes[:, None]

    row_names = ["PLS Composite", "Planarity P [0, 1]", "Locked Level"]
    for c_idx, (s_lvl, stats, candidate_levels, maps) in enumerate(sweep_results):
        phys_info = stats.get("candidate_level_physical_sizes", {}).get(s_lvl, {})
        win_xyz = phys_info.get("window_3x3x3_xyz")
        win_str = (
            f"3x3x3=[{win_xyz[0]:.3f}, {win_xyz[1]:.3f}, {win_xyz[2]:.3f}]m"
            if win_xyz
            else ""
        )
        col_title = f"start_level={s_lvl}\n{win_str}\n{_format_lock_summary(stats)}"

        axes[0, c_idx].imshow(maps["pls_u8"])
        axes[0, c_idx].set_title(col_title, color="white", fontsize=9.5, pad=6)

        p_img = _colorize_scalar_field(maps["P_f32"], maps["fg_mask"], maps["inv_mask"], cmap_name="viridis")
        axes[1, c_idx].imshow(p_img)

        axes[2, c_idx].imshow(maps["locked_level_u8"])
        lvl_legend = [
            Patch(
                facecolor=_LEVEL_PALETTE_RGB[min(s_lvl - lvl, len(_LEVEL_PALETTE_RGB) - 1)],
                label=f"L{lvl}",
            )
            for lvl in candidate_levels
        ] + [Patch(facecolor=_INVALID_MAGENTA_RGB, label="Inv")]
        axes[2, c_idx].legend(handles=lvl_legend, loc="lower right", fontsize=7, framealpha=0.75)

        for r_idx in range(3):
            ax = axes[r_idx, c_idx]
            ax.set_xticks([])
            ax.set_yticks([])
            if c_idx == 0:
                ax.set_ylabel(row_names[r_idx], color="white", fontsize=11, labelpad=8)

    fig.suptitle(
        f"{scene_name} | view {view_idx} ({cam_name}) | Start-Level Scale Sweep (bt=3, dedup=True)",
        color="white",
        fontsize=13,
        y=0.99,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(out_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def _save_dedup_comparison(
    out_path: str,
    scene_name: str,
    view_idx: int,
    cam_name: str,
    dedup_res: Tuple[Dict[str, Any], Dict[str, Any]],
    raw_res: Tuple[Dict[str, Any], Dict[str, Any]],
) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(21, 10.2), dpi=150)
    fig.patch.set_facecolor("#111111")

    rows = [
        ("dedup_by_subvoxel=True (relative l+1)", dedup_res[0], dedup_res[1]),
        ("dedup_by_subvoxel=False (raw points)", raw_res[0], raw_res[1]),
    ]
    col_titles = [
        "PLS Composite (R=L, G=P, B=S)",
        "Local Normal v3 (Camera-Facing)",
        "Planarity P [0, 1]",
        "Locked Octree Level",
    ]

    for r_idx, (label, stats, maps) in enumerate(rows):
        vm = stats.get("valid_point_metrics") or {}
        row_label = (
            f"{label}\n{_format_lock_summary(stats)}\n"
            f"mean(L={vm.get('linearity_mean', 0):.3f}, P={vm.get('planarity_mean', 0):.3f}, S={vm.get('scattering_mean', 0):.3f})"
        )
        axes[r_idx, 0].imshow(maps["pls_u8"])
        axes[r_idx, 1].imshow(maps["normal_u8"])
        p_img = _colorize_scalar_field(maps["P_f32"], maps["fg_mask"], maps["inv_mask"], cmap_name="viridis")
        axes[r_idx, 2].imshow(p_img)
        axes[r_idx, 3].imshow(maps["locked_level_u8"])

        axes[r_idx, 0].set_ylabel(row_label, color="white", fontsize=9.5, labelpad=8)
        for c_idx in range(4):
            ax = axes[r_idx, c_idx]
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], color="white", fontsize=11, pad=6)

    fig.suptitle(
        f"{scene_name} | view {view_idx} ({cam_name}) | Subvoxel Deduplication A/B Comparison",
        color="white",
        fontsize=13,
        y=0.98,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    fig.savefig(out_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def _posthoc_gaussian_alignment(
    geom: LocalGeometryFeatures,
    decoded_sample: Dict[str, Any],
) -> Dict[str, Any]:
    """Post-hoc diagnostic comparing G(x_hat) against decoded 3D Gaussian scales/rotations.

    Strictly diagnostic only: `G(x_hat)` never accesses these decoded Gaussian attributes.
    """
    scales = decoded_sample["scales"]  # [N, 3]
    rots = decoded_sample["rotations"]  # [N, 4]
    valid = geom.valid_mask.to(scales.device)
    if not bool(valid.any().item()):
        return {"valid_count": 0}

    s_sorted, s_order = torch.sort(scales, dim=-1)  # ascending: s_min, s_mid, s_max
    flat_ratio = s_sorted[:, 0] / s_sorted[:, 1].clamp_min(1e-12)
    rot_mats = build_rotation(rots)  # [N, 3, 3]
    min_idx = s_order[:, 0].view(-1, 1, 1).expand(-1, 3, 1)
    g_short_axis = torch.gather(rot_mats, dim=2, index=min_idx).squeeze(-1)  # [N, 3]
    v3 = geom.normal.to(device=scales.device, dtype=torch.float32)
    cos_v3_short = torch.abs((v3 * g_short_axis).sum(dim=-1)).clamp(0.0, 1.0)

    p_vals = geom.planarity.to(scales.device)
    planar_high = valid & (p_vals > 0.70)
    planar_mid = valid & (p_vals > 0.50)

    def _stats_for_mask(mask: torch.Tensor) -> Optional[Dict[str, Any]]:
        cnt = int(mask.sum().item())
        if cnt == 0:
            return None
        return {
            "count": cnt,
            "gaussian_min_mid_scale_ratio_median": float(flat_ratio[mask].median().item()),
            "gaussian_min_mid_scale_ratio_mean": float(flat_ratio[mask].mean().item()),
            "abs_cos_v3_vs_gaussian_short_axis_median": float(cos_v3_short[mask].median().item()),
            "abs_cos_v3_vs_gaussian_short_axis_mean": float(cos_v3_short[mask].mean().item()),
        }

    return {
        "all_valid": _stats_for_mask(valid),
        "planarity_gt_0.50": _stats_for_mask(planar_mid),
        "planarity_gt_0.70": _stats_for_mask(planar_high),
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize Smol-GS G(x_hat) local geometry predictions via 2D rendering PNGs."
    )
    parser.add_argument("--scene", default="room")
    parser.add_argument("--zip-path", default=DEFAULT_ROOM_ZIP)
    parser.add_argument("--source-path", default=DEFAULT_ROOM_SOURCE)
    parser.add_argument("--images", default="images_2")
    parser.add_argument("--resolution", type=int, default=1)
    parser.add_argument("--lod", type=int, default=0)
    parser.add_argument("--white-background", action="store_true", default=False)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--num-views", type=int, default=4)
    parser.add_argument("--view-indices", default=None, help="Optional comma-separated test view indices.")
    parser.add_argument("--compare-view-idx", type=int, default=-1, help="Index in selected views (if <0 uses view #1).")
    parser.add_argument("--start-level", type=int, default=12)
    parser.add_argument("--start-levels", default="9,10,11,12")
    parser.add_argument("--max-backtrack", type=int, default=3)
    parser.add_argument("--min-points", type=int, default=16)
    parser.add_argument("--min-subvoxels", type=int, default=6)
    parser.add_argument("--min-free-gpu-gb", type=float, default=6.0)
    parser.add_argument("--force-gpu", action="store_true", default=False)
    return parser.parse_args(argv)


@torch.no_grad()
def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    _check_gpu_safety(min_free_gb=float(args.min_free_gpu_gb), force_gpu=bool(args.force_gpu))

    os.makedirs(args.out_dir, exist_ok=True)
    dev = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(dev)

    t0 = time.perf_counter()
    print(f"[1/4] Decoding package: {args.zip_path}")
    dec_out = decode_smol_package(
        zip_path=args.zip_path,
        device=dev,
        verify_integrity=True,
        return_int_cdf_hashes=False,
    )
    model = dec_out["model"]
    voxel_indices = dec_out["voxel_indices"]
    morton_codes = dec_out["morton_codes"]
    aabb = dec_out["geometry"].aabb
    del dec_out
    torch.cuda.empty_cache()
    print(f"      Decoded N={model.num_gaussians} Gaussians, depth={aabb.depth}")

    print(f"[2/4] Loading test cameras from: {args.source_path} ({args.images})")
    test_cams, pipe = _load_test_cameras(
        source_path=args.source_path,
        images=args.images,
        resolution=args.resolution,
        lod=args.lod,
        white_background=args.white_background,
        model_path_tmp=args.out_dir,
    )
    total_views = len(test_cams)
    if args.view_indices:
        sel_indices = [int(x.strip()) for x in args.view_indices.split(",") if x.strip()]
    else:
        n_sel = min(max(1, int(args.num_views)), total_views)
        sel_indices = sorted(
            {int(v) for v in np.linspace(0, total_views - 1, n_sel, dtype=int).tolist()}
        )
    compare_view_idx = sel_indices[min(1, len(sel_indices) - 1)] if args.compare_view_idx < 0 else int(args.compare_view_idx)
    print(f"      Total test views={total_views}, selected={sel_indices}, compare_view={compare_view_idx}")

    # Default config: Scheme 2 primary run
    default_nb_cfg = SmolNeighborhoodConfig(
        depth=int(aabb.depth),
        start_level=int(args.start_level),
        max_backtrack=int(args.max_backtrack),
        min_points=int(args.min_points),
        min_subvoxels=int(args.min_subvoxels),
        dedup_by_subvoxel=True,
        use_world_metric=True,
    )
    default_geo_cfg = SmolLocalGeometryConfig(neighbor_weight_mode="uniform", use_world_metric=True)

    torch.cuda.synchronize(dev)
    t_ext0 = time.perf_counter()
    geom_default = extract_local_geometry_from_voxel_indices(
        voxel_indices=voxel_indices,
        morton_codes=morton_codes,
        neighborhood_config=default_nb_cfg,
        geometry_config=default_geo_cfg,
        aabb=aabb,
        validate_inputs=True,
    )
    torch.cuda.synchronize(dev)
    extract_ms = (time.perf_counter() - t_ext0) * 1000.0
    print(f"[3/4] Extracted default G(x_hat) in {extract_ms:.2f} ms")

    comp_decoded: Optional[Dict[str, Any]] = None
    overview_files: List[str] = []
    for v_idx in sel_indices:
        cam = test_cams[v_idx]
        cam_name = str(getattr(cam, "image_name", f"view_{v_idx:03d}")).replace("/", "_")
        cur_decoded = decode_abstract_gaussians(viewpoint_camera=cam, pc=model, visible_mask=None)
        maps = _render_feature_maps_for_view(
            cam=cam, model=model, pipe=pipe, geom=geom_default, decoded_cache=cur_decoded
        )
        out_png = os.path.join(args.out_dir, f"overview_view{v_idx:03d}_{cam_name}.png")
        _save_overview_figure(out_png, args.scene, v_idx, cam_name, geom_default, maps)
        overview_files.append(out_png)
        print(f"      Saved overview: {out_png}")
        if v_idx == compare_view_idx:
            comp_decoded = cur_decoded
        else:
            del cur_decoded, maps
            torch.cuda.empty_cache()

    # Comparison 1: start_level sweep on compare_view_idx
    comp_cam = test_cams[compare_view_idx]
    comp_name = str(getattr(comp_cam, "image_name", f"view_{compare_view_idx:03d}")).replace("/", "_")
    if comp_decoded is None:
        comp_decoded = decode_abstract_gaussians(
            viewpoint_camera=comp_cam, pc=model, visible_mask=None
        )

    # Compute post-hoc diagnostic alignment while geom_default is alive, then free GPU tensors cleanly
    posthoc = _posthoc_gaussian_alignment(geom_default, comp_decoded)
    default_summary = geom_default.summary_stats()

    sweep_levels = [int(x.strip()) for x in args.start_levels.split(",") if x.strip()]
    sweep_results: List[Tuple[int, Dict[str, Any], Tuple[int, ...], Dict[str, Any]]] = []
    sweep_stats: Dict[str, Any] = {}
    maps_dedup: Optional[Dict[str, Any]] = None
    for s_lvl in sweep_levels:
        if s_lvl == int(args.start_level):
            g_cur = geom_default
            g_stats = default_summary
        else:
            nb_c = SmolNeighborhoodConfig(
                depth=int(aabb.depth),
                start_level=s_lvl,
                max_backtrack=int(args.max_backtrack),
                min_points=int(args.min_points),
                min_subvoxels=int(args.min_subvoxels),
                dedup_by_subvoxel=True,
                use_world_metric=True,
            )
            g_cur = extract_local_geometry_from_voxel_indices(
                voxel_indices=voxel_indices,
                morton_codes=morton_codes,
                neighborhood_config=nb_c,
                geometry_config=default_geo_cfg,
                aabb=aabb,
                validate_inputs=False,
            )
            g_stats = g_cur.summary_stats()
        cand_lvls = g_cur.neighborhood.config.candidate_levels
        m_cur = _render_feature_maps_for_view(
            cam=comp_cam, model=model, pipe=pipe, geom=g_cur, decoded_cache=comp_decoded
        )
        sweep_results.append((s_lvl, g_stats, cand_lvls, m_cur))
        sweep_stats[f"start_level_{s_lvl}"] = g_stats
        if s_lvl == int(args.start_level):
            maps_dedup = m_cur
        if g_cur is not geom_default:
            del g_cur
            torch.cuda.empty_cache()

    if maps_dedup is None:
        maps_dedup = _render_feature_maps_for_view(
            cam=comp_cam, model=model, pipe=pipe, geom=geom_default, decoded_cache=comp_decoded
        )

    del geom_default
    torch.cuda.empty_cache()

    sweep_png = os.path.join(args.out_dir, f"compare_start_levels_view{compare_view_idx:03d}_{comp_name}.png")
    _save_start_levels_comparison(sweep_png, args.scene, compare_view_idx, comp_name, sweep_results)
    print(f"      Saved start_levels comparison: {sweep_png}")
    del sweep_results

    # Comparison 2: dedup_by_subvoxel True vs False on compare_view_idx
    nb_raw_cfg = SmolNeighborhoodConfig(
        depth=int(aabb.depth),
        start_level=int(args.start_level),
        max_backtrack=int(args.max_backtrack),
        min_points=int(args.min_points),
        min_subvoxels=int(args.min_subvoxels),
        dedup_by_subvoxel=False,
        use_world_metric=True,
    )
    geom_raw = extract_local_geometry_from_voxel_indices(
        voxel_indices=voxel_indices,
        morton_codes=morton_codes,
        neighborhood_config=nb_raw_cfg,
        geometry_config=default_geo_cfg,
        aabb=aabb,
        validate_inputs=False,
    )
    raw_summary = geom_raw.summary_stats()
    maps_raw = _render_feature_maps_for_view(
        cam=comp_cam, model=model, pipe=pipe, geom=geom_raw, decoded_cache=comp_decoded
    )
    del geom_raw
    torch.cuda.empty_cache()

    dedup_png = os.path.join(args.out_dir, f"compare_dedup_view{compare_view_idx:03d}_{comp_name}.png")
    _save_dedup_comparison(
        dedup_png,
        args.scene,
        compare_view_idx,
        comp_name,
        dedup_res=(default_summary, maps_dedup),
        raw_res=(raw_summary, maps_raw),
    )
    print(f"      Saved dedup A/B comparison: {dedup_png}")

    peak_gpu_mb = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 2)
    stats_payload = {
        "scene": args.scene,
        "zip_path": os.path.abspath(args.zip_path),
        "selected_view_indices": sel_indices,
        "compare_view_index": int(compare_view_idx),
        "compare_view_name": comp_name,
        "extract_default_ms": float(extract_ms),
        "peak_gpu_allocated_mb": peak_gpu_mb,
        "total_elapsed_s": float(time.perf_counter() - t0),
        "default_summary": default_summary,
        "raw_dedup_false_summary": raw_summary,
        "start_level_sweep_summaries": sweep_stats,
        "posthoc_gaussian_alignment": posthoc,
        "generated_files": {
            "overviews": overview_files,
            "start_levels_comparison": sweep_png,
            "dedup_comparison": dedup_png,
        },
    }
    stats_path = os.path.join(args.out_dir, f"{args.scene}_local_geometry_stats.json")
    with open(stats_path, "w", encoding="utf-8") as handle:
        json.dump(stats_payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(f"[4/4] Done! Peak GPU VRAM: {peak_gpu_mb:.1f} MiB | Stats JSON: {stats_path}")


if __name__ == "__main__":
    main()
