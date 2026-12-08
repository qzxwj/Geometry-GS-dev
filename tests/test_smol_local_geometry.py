import math
import os
import sys
import unittest
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from utils.smol_geometry import SmolAABB, compute_aabb, quantize_xyz
from utils.smol_local_geometry import (
    LocalGeometryFeatures,
    SmolLocalGeometryConfig,
    extract_local_geometry,
    extract_local_geometry_from_voxel_indices,
)
from utils.smol_neighborhood import (
    NEIGHBOR_DIST2_27,
    SmolNeighborhoodConfig,
    build_octree_neighborhood,
)
from utils.smol_octree_codec import decode_geometry_bytes, encode_morton_codes


def _available_devices() -> List[str]:
    devs = ["cpu"]
    if os.environ.get("SMOL_TEST_CUDA") == "1" and torch.cuda.is_available():
        devs.append("cuda")
    return devs


def _bruteforce_point_geometry_oracle(
    q_np: np.ndarray,
    aabb: SmolAABB,
    nb_cfg: SmolNeighborhoodConfig,
    geo_cfg: SmolLocalGeometryConfig,
) -> Dict[str, np.ndarray]:
    """Naive Python/NumPy exact reference for locked neighborhood covariances & PLS."""
    n = q_np.shape[0]
    depth = nb_cfg.depth
    use_world = nb_cfg.use_world_metric if geo_cfg.use_world_metric is None else bool(geo_cfg.use_world_metric)
    vs = aabb.voxel_size_f64.detach().cpu().numpy() if use_world else np.ones(3, dtype=np.float64)

    # Precompute level buckets
    level_buckets: Dict[int, Dict[Tuple[int, int, int], np.ndarray]] = {}
    for lvl in nb_cfg.built_levels:
        shift = depth - lvl
        coords_l = q_np >> shift
        buckets: Dict[Tuple[int, int, int], List[int]] = defaultdict(list)
        for i in range(n):
            key = (int(coords_l[i, 0]), int(coords_l[i, 1]), int(coords_l[i, 2]))
            buckets[key].append(i)
        level_buckets[lvl] = {k: np.asarray(v, dtype=np.int64) for k, v in buckets.items()}

    out_valid = np.zeros((n,), dtype=bool)
    out_locked = np.full((n,), -1, dtype=np.int32)
    out_cov = np.zeros((n, 3, 3), dtype=np.float64)
    out_evals = np.zeros((n, 3), dtype=np.float64)
    out_v3 = np.zeros((n, 3), dtype=np.float64)
    out_lps = np.zeros((n, 3), dtype=np.float32)
    out_erank = np.zeros((n,), dtype=np.float32)
    out_centroid = np.zeros((n, 3), dtype=np.float64)

    for i in range(n):
        locked_lvl = -1
        for lvl in nb_cfg.candidate_levels:
            shift = depth - lvl
            grid_l = 1 << lvl
            vc = q_np[i] >> shift
            raw_cnt = 0
            sub_cnt = 0
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        nx, ny, nz = int(vc[0]) + dx, int(vc[1]) + dy, int(vc[2]) + dz
                        if 0 <= nx < grid_l and 0 <= ny < grid_l and 0 <= nz < grid_l:
                            pts = level_buckets[lvl].get((nx, ny, nz))
                            if pts is not None:
                                raw_cnt += len(pts)
                                if nb_cfg.dedup_by_subvoxel:
                                    sub_coords = q_np[pts] >> (shift - 1)
                                    sub_cnt += len({(int(c[0]), int(c[1]), int(c[2])) for c in sub_coords})
            meets = (raw_cnt >= nb_cfg.min_points) and (
                (not nb_cfg.dedup_by_subvoxel) or (sub_cnt >= nb_cfg.min_subvoxels)
            )
            if meets:
                locked_lvl = lvl
                break

        if locked_lvl < 0:
            continue

        shift = depth - locked_lvl
        grid_l = 1 << locked_lvl
        vc = q_np[i] >> shift

        samples_list: List[np.ndarray] = []
        weights_list: List[float] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    d2 = dx * dx + dy * dy + dz * dz
                    if geo_cfg.neighbor_weight_mode == "uniform":
                        wd = 1.0
                    elif geo_cfg.neighbor_weight_mode == "19_neighbor":
                        wd = 0.0 if d2 == 3 else 1.0
                    else:
                        wd = math.exp(-0.5 * float(d2))
                    if wd == 0.0:
                        continue
                    nx, ny, nz = int(vc[0]) + dx, int(vc[1]) + dy, int(vc[2]) + dz
                    if 0 <= nx < grid_l and 0 <= ny < grid_l and 0 <= nz < grid_l:
                        pts = level_buckets[locked_lvl].get((nx, ny, nz))
                        if pts is None:
                            continue
                        if not nb_cfg.dedup_by_subvoxel:
                            for p_idx in pts:
                                samples_list.append(q_np[p_idx].astype(np.float64))
                                weights_list.append(wd)
                        else:
                            sub_map: Dict[Tuple[int, int, int], List[int]] = defaultdict(list)
                            for p_idx in pts:
                                sc = q_np[p_idx] >> (shift - 1)
                                sub_map[(int(sc[0]), int(sc[1]), int(sc[2]))].append(int(p_idx))
                            for sub_pts in sub_map.values():
                                samples_list.append(q_np[sub_pts].astype(np.float64).mean(axis=0))
                                weights_list.append(wd)

        samples = np.stack(samples_list, axis=0)
        weights = np.asarray(weights_list, dtype=np.float64)
        w_sum = weights.sum()
        mu = (weights[:, None] * samples).sum(axis=0) / w_sum
        centered = (samples - mu[None, :]) * vs[None, :]
        cov = (centered * weights[:, None]).T @ centered / w_sum
        cov = 0.5 * (cov + cov.T)

        evals_asc, evecs_asc = np.linalg.eigh(cov)
        evals = np.maximum(evals_asc[::-1], 0.0)
        evecs = evecs_asc[:, ::-1]
        if evals[0] <= geo_cfg.eps_eig:
            continue

        sigma = np.sqrt(evals)
        l_val = (sigma[0] - sigma[1]) / sigma[0]
        p_val = (sigma[1] - sigma[2]) / sigma[0]
        s_val = sigma[2] / sigma[0]
        p_eig = evals / evals.sum()
        ent = -sum(float(pk * math.log(pk)) for pk in p_eig if pk > 0.0)
        erank = math.exp(ent)

        out_valid[i] = True
        out_locked[i] = locked_lvl
        out_cov[i] = cov
        out_evals[i] = evals
        out_v3[i] = evecs[:, 2]
        out_lps[i] = np.asarray([l_val, p_val, s_val], dtype=np.float32)
        out_erank[i] = float(erank)
        out_centroid[i] = mu

    return {
        "valid": out_valid,
        "locked": out_locked,
        "cov": out_cov,
        "evals": out_evals,
        "v3": out_v3,
        "lps": out_lps,
        "erank": out_erank,
        "centroid": out_centroid,
    }


def _assert_local_geom_equal(
    tc: unittest.TestCase,
    a: LocalGeometryFeatures,
    b: LocalGeometryFeatures,
) -> None:
    tc.assertEqual(a.config, b.config)
    tc.assertEqual(a.use_world_metric, b.use_world_metric)
    tc.assertEqual(a.num_points, b.num_points)
    tc.assertTrue(torch.equal(a.start_valid_mask.cpu(), b.start_valid_mask.cpu()))
    tc.assertTrue(torch.equal(a.start_covariance.cpu(), b.start_covariance.cpu()))
    tc.assertTrue(torch.equal(a.start_eigenvalues.cpu(), b.start_eigenvalues.cpu()))
    tc.assertTrue(torch.equal(a.start_eigenvectors.cpu(), b.start_eigenvectors.cpu()))
    tc.assertTrue(torch.equal(a.start_linearity.cpu(), b.start_linearity.cpu()))
    tc.assertTrue(torch.equal(a.start_planarity.cpu(), b.start_planarity.cpu()))
    tc.assertTrue(torch.equal(a.start_scattering.cpu(), b.start_scattering.cpu()))
    tc.assertTrue(torch.equal(a.start_effective_rank.cpu(), b.start_effective_rank.cpu()))
    tc.assertTrue(torch.equal(a.start_normalized_cov_upper6.cpu(), b.start_normalized_cov_upper6.cpu()))
    tc.assertTrue(torch.equal(a.start_centroid_grid.cpu(), b.start_centroid_grid.cpu()))


class TestSmolLocalGeometry(unittest.TestCase):
    def test_config_validation_and_empty_cloud(self):
        with self.assertRaises(ValueError):
            SmolLocalGeometryConfig(eps_eig=0.0)
        with self.assertRaises(ValueError):
            SmolLocalGeometryConfig(eps_eig=-1e-6)
        with self.assertRaises(TypeError):
            SmolLocalGeometryConfig(eps_eig=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            SmolLocalGeometryConfig(neighbor_weight_mode="invalid")
        with self.assertRaises(TypeError):
            SmolLocalGeometryConfig(use_world_metric="yes")  # type: ignore[arg-type]

        cfg = SmolLocalGeometryConfig(eps_eig=1e-10, neighbor_weight_mode="gaussian_dist2", use_world_metric=True)
        self.assertEqual(SmolLocalGeometryConfig.from_dict(cfg.to_dict()), cfg)

        for dev in _available_devices():
            nb_no_aabb = build_octree_neighborhood(
                voxel_indices=torch.zeros((0, 3), dtype=torch.int64, device=dev),
                config=SmolNeighborhoodConfig(depth=8, start_level=6, use_world_metric=False),
            )
            with self.assertRaises(ValueError):
                extract_local_geometry(
                    nb_no_aabb,
                    SmolLocalGeometryConfig(use_world_metric=True),
                )

            aabb = SmolAABB(
                xyz_min=torch.zeros(3, device=dev),
                xyz_max=torch.tensor([1.0, 2.0, 4.0], device=dev),
                depth=8,
            )
            nb_empty = build_octree_neighborhood(
                voxel_indices=torch.zeros((0, 3), dtype=torch.int64, device=dev),
                config=SmolNeighborhoodConfig(depth=8, start_level=6, use_world_metric=True),
                aabb=aabb,
            )
            feat = extract_local_geometry(nb_empty)
            self.assertEqual(feat.num_points, 0)
            self.assertEqual(feat.num_start_voxels, 0)
            self.assertEqual(tuple(feat.pls.shape), (0, 3))
            self.assertEqual(tuple(feat.normal.shape), (0, 3))
            self.assertEqual(tuple(feat.centroid_offset_norm.shape), (0,))
            self.assertEqual(feat.summary_stats()["effective_valid_point_count"], 0)

    def test_bruteforce_oracle_across_modes(self):
        rng = np.random.default_rng(2026)
        depth = 8  # grid 256
        # Build mixed structure: dense plane + sparse plane + 1D line + 3D cluster + outliers
        gx, gy = np.meshgrid(np.arange(60, 140, 4), np.arange(60, 140, 4), indexing="ij")
        plane = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, 128) + (gx.ravel() % 3)], axis=1)
        line = np.stack([np.arange(10, 90, 2), np.full(40, 200), np.full(40, 40)], axis=1)
        cluster = rng.integers(170, 205, size=(120, 3))
        outliers = np.array([[5, 5, 5], [250, 10, 250]], dtype=np.int64)
        q_np = np.concatenate([plane, line, cluster, outliers], axis=0).astype(np.int64)

        for dedup in (True, False):
            for use_world in (True, False):
                for weight_mode in ("uniform", "19_neighbor", "gaussian_dist2"):
                    nb_cfg = SmolNeighborhoodConfig(
                        depth=depth,
                        start_level=5,
                        max_backtrack=2,
                        min_points=10,
                        min_subvoxels=4,
                        dedup_by_subvoxel=dedup,
                        use_world_metric=use_world,
                    )
                    geo_cfg = SmolLocalGeometryConfig(
                        eps_eig=1e-12,
                        neighbor_weight_mode=weight_mode,
                        use_world_metric=use_world,
                    )
                    aabb = SmolAABB(
                        xyz_min=torch.tensor([-2.0, -1.0, 0.0], dtype=torch.float32),
                        xyz_max=torch.tensor([6.0, 3.0, 1.0], dtype=torch.float32),
                        depth=depth,
                    )
                    oracle = _bruteforce_point_geometry_oracle(q_np, aabb, nb_cfg, geo_cfg)

                    for dev in _available_devices():
                        q_t = torch.from_numpy(q_np).to(dev)
                        aabb_dev = aabb.to(device=dev)
                        feat = extract_local_geometry_from_voxel_indices(
                            voxel_indices=q_t,
                            neighborhood_config=nb_cfg,
                            geometry_config=geo_cfg,
                            aabb=aabb_dev,
                        )
                        valid_got = feat.valid_mask.cpu().numpy()
                        self.assertTrue(np.array_equal(valid_got, oracle["valid"]))
                        self.assertTrue(np.array_equal(feat.locked_level.cpu().numpy(), oracle["locked"]))

                        cov_got = feat.neighborhood.broadcast_start_voxels(feat.start_covariance).cpu().numpy()
                        evals_got = feat.eigenvalues.cpu().numpy()
                        lps_got = feat.pls.cpu().numpy()
                        erank_got = feat.effective_rank.cpu().numpy()
                        cent_got = feat.centroid_grid.cpu().numpy()
                        v3_got = feat.normal.cpu().numpy()

                        np.testing.assert_allclose(cov_got, oracle["cov"], rtol=1e-10, atol=1e-10)
                        np.testing.assert_allclose(evals_got, oracle["evals"], rtol=1e-10, atol=1e-10)
                        np.testing.assert_allclose(lps_got, oracle["lps"], rtol=1e-5, atol=1e-6)
                        np.testing.assert_allclose(erank_got, oracle["erank"], rtol=1e-5, atol=1e-5)
                        np.testing.assert_allclose(cent_got[valid_got], oracle["centroid"][valid_got], rtol=1e-10, atol=1e-10)

                        # Check normal alignment where lambda_2 > lambda_3
                        distinct = valid_got & ((oracle["evals"][:, 1] - oracle["evals"][:, 2]) > 1e-6)
                        dots = np.abs((v3_got[distinct] * oracle["v3"][distinct]).sum(axis=1))
                        self.assertTrue(np.all(dots > 0.999999))

    def test_canonical_geometric_primitives(self):
        depth = 16
        aabb = SmolAABB(
            xyz_min=torch.tensor([-5.0, -5.0, -5.0], dtype=torch.float32),
            xyz_max=torch.tensor([5.0, 5.0, 5.0], dtype=torch.float32),
            depth=depth,
        )
        nb_cfg = SmolNeighborhoodConfig(
            depth=depth,
            start_level=12,  # voxel width = 16, 3x3x3 = 48
            max_backtrack=2,
            min_points=12,
            min_subvoxels=5,
            dedup_by_subvoxel=True,
            use_world_metric=True,
        )

        # 1. Tilted 2D plane passing through origin with true normal (1, 1, 1) / sqrt(3)
        # Spacing ~ 0.0078 m so level-10 (window ~0.029 m) / level-11 (window ~0.015 m) easily captures >= 12 points.
        u = torch.linspace(-0.5, 0.5, 129)
        v = torch.linspace(-0.5, 0.5, 129)
        gu, gv = torch.meshgrid(u, v, indexing="ij")
        e1 = torch.tensor([1.0, -1.0, 0.0]) / math.sqrt(2.0)
        e2 = torch.tensor([1.0, 1.0, -2.0]) / math.sqrt(6.0)
        true_normal = torch.tensor([1.0, 1.0, 1.0]) / math.sqrt(3.0)
        plane_xyz = gu.reshape(-1, 1) * e1 + gv.reshape(-1, 1) * e2
        q_plane = quantize_xyz(plane_xyz, aabb=aabb, depth=depth)

        # 2. 1D thin line crossing octree split boundary 32767 | 32768 along (1, 1, 0) / sqrt(2)
        t = torch.arange(-120, 121, 3, dtype=torch.int64)
        q_line = torch.stack([32768 + t, 32768 + t, torch.full_like(t, 16384)], dim=1)
        true_dir = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float64) / math.sqrt(2.0)

        # 3. 3D isotropic grid cube near (-2, 2, -2) (spacing ~ 0.004 m inside level-12 window ~0.0073 m)
        g3 = torch.linspace(-0.012, 0.012, 7)
        gx, gy, gz = torch.meshgrid(g3, g3, g3, indexing="ij")
        cube_xyz = torch.stack([gx.reshape(-1) - 2.0, gy.reshape(-1) + 2.0, gz.reshape(-1) - 2.0], dim=1)
        q_cube = quantize_xyz(cube_xyz, aabb=aabb, depth=depth)

        # 4. Isolated single point
        q_iso = torch.tensor([[58000, 58000, 58000]], dtype=torch.int64)

        for dev in _available_devices():
            aabb_dev = aabb.to(device=dev)

            # Plane check (interior points away from sheet edges)
            feat_p = extract_local_geometry_from_voxel_indices(
                voxel_indices=q_plane.to(dev),
                neighborhood_config=nb_cfg,
                aabb=aabb_dev,
            )
            interior = (gu.reshape(-1).abs() < 0.35) & (gv.reshape(-1).abs() < 0.35)
            self.assertTrue(bool(torch.all(feat_p.valid_mask.cpu()[interior]).item()))
            self.assertGreater(float(feat_p.planarity.cpu()[interior].mean().item()), 0.85)
            self.assertGreater(float(feat_p.planarity.cpu()[interior].min().item()), 0.65)
            self.assertLess(float(feat_p.scattering.cpu()[interior].max().item()), 0.08)
            dots_n = torch.abs((feat_p.normal.cpu()[interior] * true_normal.to(torch.float64)).sum(dim=-1))
            self.assertGreater(float(dots_n.min().item()), 0.999)
            er_p = feat_p.effective_rank.cpu()[interior]
            self.assertTrue(bool(torch.all((er_p > 1.9) & (er_p < 2.1)).item()))

            # 1D line check (middle points crossing 32767 | 32768)
            feat_l = extract_local_geometry_from_voxel_indices(
                voxel_indices=q_line.to(dev),
                neighborhood_config=nb_cfg,
                aabb=aabb_dev,
            )
            mid_l = slice(len(t) // 3, 2 * len(t) // 3)
            self.assertTrue(bool(torch.all(feat_l.valid_mask.cpu()[mid_l]).item()))
            self.assertTrue(bool(torch.all(feat_l.locked_level.cpu()[mid_l] == 12).item()))
            self.assertGreater(float(feat_l.linearity.cpu()[mid_l].min().item()), 0.90)
            self.assertLess(float(feat_l.planarity.cpu()[mid_l].max().item()), 0.05)
            dots_d = torch.abs((feat_l.principal_axis.cpu()[mid_l] * true_dir).sum(dim=-1))
            self.assertGreater(float(dots_d.min().item()), 0.999)
            er_l = feat_l.effective_rank.cpu()[mid_l]
            self.assertTrue(bool(torch.all((er_l >= 0.99) & (er_l < 1.05)).item()))

            # 3D isotropic cube check
            feat_c = extract_local_geometry_from_voxel_indices(
                voxel_indices=q_cube.to(dev),
                neighborhood_config=nb_cfg,
                aabb=aabb_dev,
            )
            self.assertTrue(bool(torch.all(feat_c.valid_mask.cpu()).item()))
            self.assertGreater(float(feat_c.scattering.cpu().mean().item()), 0.70)
            self.assertGreater(float(feat_c.effective_rank.cpu().mean().item()), 2.70)

            # Isolated point check
            feat_i = extract_local_geometry_from_voxel_indices(
                voxel_indices=q_iso.to(dev),
                neighborhood_config=nb_cfg,
                aabb=aabb_dev,
            )
            self.assertFalse(bool(feat_i.valid_mask.cpu()[0].item()))
            self.assertEqual(float(feat_i.pls.cpu().abs().sum().item()), 0.0)
            self.assertEqual(float(feat_i.centroid_offset_norm.cpu()[0].item()), 0.0)

    def test_anisotropic_aabb_world_metric_invariance(self):
        # Extreme anisotropic AABB: extent = [40.0, 4.0, 2.0]
        depth = 16
        aabb = SmolAABB(
            xyz_min=torch.tensor([-20.0, -2.0, -1.0], dtype=torch.float32),
            xyz_max=torch.tensor([20.0, 2.0, 1.0], dtype=torch.float32),
            depth=depth,
        )
        # Dense world-space tilted plane inside [-0.25, 0.25]^2 with true world normal (1, 1, 1)/sqrt(3).
        # At level 6 (shift=10), window_z = 3 * 2.0 / 64 = 0.09375 m, window_x = 3 * 40 / 64 = 1.875 m.
        # Spacing 0.01 m guarantees >= 12 points and >= 5 subvoxels at level 7..6.
        u = torch.linspace(-0.25, 0.25, 51)
        v = torch.linspace(-0.25, 0.25, 51)
        gu, gv = torch.meshgrid(u, v, indexing="ij")
        e1 = torch.tensor([1.0, -1.0, 0.0]) / math.sqrt(2.0)
        e2 = torch.tensor([1.0, 1.0, -2.0]) / math.sqrt(6.0)
        true_normal = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64) / math.sqrt(3.0)
        plane_xyz = gu.reshape(-1, 1) * e1 + gv.reshape(-1, 1) * e2
        q_plane = quantize_xyz(plane_xyz, aabb=aabb, depth=depth)

        nb_cfg_world = SmolNeighborhoodConfig(
            depth=depth,
            start_level=8,
            max_backtrack=2,
            min_points=12,
            min_subvoxels=5,
            dedup_by_subvoxel=True,
            use_world_metric=True,
        )
        nb_cfg_grid = SmolNeighborhoodConfig(
            depth=depth,
            start_level=8,
            max_backtrack=2,
            min_points=12,
            min_subvoxels=5,
            dedup_by_subvoxel=True,
            use_world_metric=False,
        )

        interior = (gu.reshape(-1).abs() < 0.12) & (gv.reshape(-1).abs() < 0.12)
        for dev in _available_devices():
            feat_w = extract_local_geometry_from_voxel_indices(
                voxel_indices=q_plane.to(dev),
                neighborhood_config=nb_cfg_world,
                aabb=aabb.to(dev),
            )
            feat_g = extract_local_geometry_from_voxel_indices(
                voxel_indices=q_plane.to(dev),
                neighborhood_config=nb_cfg_grid,
                aabb=aabb.to(dev),
            )
            cos_w = torch.abs((feat_w.normal.cpu()[interior] * true_normal).sum(dim=-1)).mean().item()
            cos_g = torch.abs((feat_g.normal.cpu()[interior] * true_normal).sum(dim=-1)).mean().item()
            self.assertGreater(cos_w, 0.999)
            self.assertLess(cos_g, 0.75)

    def test_dedup_by_subvoxel_anti_hijacking(self):
        # Sparse horizontal plane (z = 16384) across level-12 voxels, plus a dense vertical column
        # (160 points packed into only 2 level-13 subvoxels) on the right edge.
        depth = 16
        gx, gy = np.meshgrid(np.arange(16360, 16416, 8), np.arange(16360, 16416, 8), indexing="ij")
        plane_pts = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, 16384)], axis=1)

        # Dense vertical bar of 320 unique points packed inside just 2 level-13 subvoxels:
        # [16408..16415, 16384..16391, 16384..16391] and [16408..16415, 16384..16391, 16392..16399]
        col_pts = np.asarray(
            [
                [x, y, z]
                for x in range(16408, 16413)
                for y in range(16384, 16388)
                for z in range(16384, 16400)
            ],
            dtype=np.int64,
        )

        all_pts = torch.from_numpy(np.concatenate([plane_pts, col_pts], axis=0))
        aabb = SmolAABB(xyz_min=torch.zeros(3), xyz_max=torch.ones(3), depth=depth)

        cfg_dedup = SmolLocalGeometryConfig(use_world_metric=True)
        nb_dedup = build_octree_neighborhood(
            voxel_indices=all_pts,
            config=SmolNeighborhoodConfig(
                depth=depth, start_level=12, max_backtrack=2, min_points=12, min_subvoxels=6, dedup_by_subvoxel=True
            ),
            aabb=aabb,
        )
        nb_raw = build_octree_neighborhood(
            voxel_indices=all_pts,
            config=SmolNeighborhoodConfig(
                depth=depth, start_level=12, max_backtrack=2, min_points=12, min_subvoxels=6, dedup_by_subvoxel=False
            ),
            aabb=aabb,
        )
        feat_dedup = extract_local_geometry(nb_dedup, cfg_dedup)
        feat_raw = extract_local_geometry(nb_raw, cfg_dedup)

        # Inspect sparse plane point at (16392, 16384, 16384) whose 3x3x3 level-12 neighborhood includes col_pts
        probe_mask = (all_pts[:, 0] == 16392) & (all_pts[:, 1] == 16384) & (all_pts[:, 2] == 16384)
        nz_dedup = feat_dedup.normal[probe_mask][:, 2].abs().mean().item()
        nz_raw = feat_raw.normal[probe_mask][:, 2].abs().mean().item()
        p_dedup = feat_dedup.planarity[probe_mask].mean().item()
        p_raw = feat_raw.planarity[probe_mask].mean().item()

        self.assertGreater(nz_dedup, 0.95)
        self.assertGreater(p_dedup, 0.55)
        # Without subvoxel dedup, the 320-point dense column hijacks the covariance into a blob/cigar (P collapses)
        self.assertLess(p_raw, 0.15)
        self.assertGreater(p_dedup, p_raw + 0.40)
        self.assertLess(p_raw, 0.35)

    def test_determinism_permutation_invariance_and_codec_roundtrip(self):
        rng = np.random.default_rng(77)
        depth = 16
        # Generate unique quantized coordinates from mixed geometry
        pts_a = rng.integers(10000, 10200, size=(300, 3), dtype=np.int64)
        gx, gy = np.meshgrid(np.arange(20000, 20200, 10), np.arange(20000, 20200, 10), indexing="ij")
        pts_b = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, 20050)], axis=1)
        q_raw = torch.from_numpy(np.unique(np.concatenate([pts_a, pts_b], axis=0), axis=0))
        aabb = SmolAABB(
            xyz_min=torch.tensor([-3.0, -1.5, -2.0], dtype=torch.float32),
            xyz_max=torch.tensor([4.5, 2.5, 3.0], dtype=torch.float32),
            depth=depth,
        )

        from utils.smol_geometry import morton_encode

        m_orig = morton_encode(q_raw, depth=depth)
        m_canon, sort_idx = torch.sort(m_orig)
        q_canon = q_raw[sort_idx]

        enc = encode_morton_codes(m_canon, aabb=aabb, depth=depth)
        dec = decode_geometry_bytes(enc.bitstream, device="cpu")
        self.assertTrue(torch.equal(dec.voxel_indices, q_canon))

        nb_cfg = SmolNeighborhoodConfig(
            depth=depth,
            start_level=12,
            max_backtrack=3,
            min_points=12,
            min_subvoxels=5,
            dedup_by_subvoxel=True,
            use_world_metric=True,
        )
        geo_cfg = SmolLocalGeometryConfig(neighbor_weight_mode="uniform")

        prev_det = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            for dev in _available_devices():
                feat_dec = extract_local_geometry_from_voxel_indices(
                    voxel_indices=dec.voxel_indices.to(dev),
                    morton_codes=dec.morton_codes.to(dev),
                    neighborhood_config=nb_cfg,
                    geometry_config=geo_cfg,
                    aabb=dec.aabb.to(dev),
                )
                perm = torch.randperm(q_canon.shape[0])
                feat_perm = extract_local_geometry_from_voxel_indices(
                    voxel_indices=q_canon[perm].to(dev),
                    neighborhood_config=nb_cfg,
                    geometry_config=geo_cfg,
                    aabb=aabb.to(dev),
                )
                _assert_local_geom_equal(self, feat_dec, feat_perm)

                # Point-order outputs mapped back via permutation must match
                inv_perm = torch.argsort(perm)
                self.assertTrue(
                    torch.equal(feat_dec.pls.cpu(), feat_perm.pls.cpu()[inv_perm])
                )
                self.assertTrue(
                    torch.equal(
                        feat_dec.centroid_offset_norm.cpu(),
                        feat_perm.centroid_offset_norm.cpu()[inv_perm],
                    )
                )
        finally:
            torch.use_deterministic_algorithms(prev_det)


if __name__ == "__main__":
    unittest.main()
