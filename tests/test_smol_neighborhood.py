import os
import sys
import unittest
from collections import defaultdict
from typing import Dict, List, Tuple

import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from utils.smol_geometry import SmolAABB, compute_aabb, morton_encode
from utils.smol_neighborhood import (
    CENTER_NEIGHBOR_INDEX,
    NEIGHBOR_DIST2_27,
    NEIGHBOR_OFFSETS_27,
    OctreeNeighborhood,
    SmolNeighborhoodConfig,
    build_octree_neighborhood,
)
from utils.smol_octree_codec import decode_geometry_bytes, encode_morton_codes


def _available_devices() -> List[str]:
    devs = ["cpu"]
    if os.environ.get("SMOL_TEST_CUDA") == "1" and torch.cuda.is_available():
        devs.append("cuda")
    return devs


def _assert_neighborhoods_equal(
    tc: unittest.TestCase,
    a: OctreeNeighborhood,
    b: OctreeNeighborhood,
) -> None:
    tc.assertEqual(a.config, b.config)
    tc.assertEqual(a.num_points, b.num_points)
    tc.assertTrue(torch.equal(a.canonical_voxel_indices.cpu(), b.canonical_voxel_indices.cpu()))
    tc.assertTrue(torch.equal(a.canonical_morton_codes.cpu(), b.canonical_morton_codes.cpu()))
    tc.assertTrue(torch.equal(a.start_locked_level.cpu(), b.start_locked_level.cpu()))
    tc.assertTrue(torch.equal(a.start_locked_voxel_id.cpu(), b.start_locked_voxel_id.cpu()))
    tc.assertTrue(torch.equal(a.start_valid_mask.cpu(), b.start_valid_mask.cpu()))
    tc.assertTrue(torch.equal(a.start_nbr_raw_count.cpu(), b.start_nbr_raw_count.cpu()))
    if a.start_nbr_subvoxel_count is None:
        tc.assertIsNone(b.start_nbr_subvoxel_count)
    else:
        tc.assertIsNotNone(b.start_nbr_subvoxel_count)
        tc.assertTrue(torch.equal(a.start_nbr_subvoxel_count.cpu(), b.start_nbr_subvoxel_count.cpu()))

    tc.assertEqual(set(a.levels.keys()), set(b.levels.keys()))
    for lvl in a.config.built_levels:
        la = a.levels[lvl]
        lb = b.levels[lvl]
        tc.assertEqual(la.num_voxels, lb.num_voxels)
        tc.assertTrue(torch.equal(la.voxel_morton.cpu(), lb.voxel_morton.cpu()))
        tc.assertTrue(torch.equal(la.voxel_coords.cpu(), lb.voxel_coords.cpu()))
        tc.assertTrue(torch.equal(la.point_offsets.cpu(), lb.point_offsets.cpu()))
        tc.assertTrue(torch.equal(la.raw_point_count.cpu(), lb.raw_point_count.cpu()))
        for attr in (
            "neighbor_ids",
            "nbr_raw_count",
            "children_of_parent",
            "parent_of_voxel",
            "subvoxel_count",
            "nbr_subvoxel_count",
        ):
            va = getattr(la, attr)
            vb = getattr(lb, attr)
            if va is None:
                tc.assertIsNone(vb)
            else:
                tc.assertIsNotNone(vb)
                tc.assertTrue(torch.equal(va.cpu(), vb.cpu()))


class TestSmolNeighborhood(unittest.TestCase):
    def test_config_and_input_validation_and_empty_cloud(self):
        # dedup_by_subvoxel=True requires start_level <= depth - 1
        with self.assertRaises(ValueError):
            SmolNeighborhoodConfig(depth=16, start_level=16, dedup_by_subvoxel=True)
        cfg_ok_true = SmolNeighborhoodConfig(depth=16, start_level=15, dedup_by_subvoxel=True)
        self.assertEqual(cfg_ok_true.base_level, 16)
        self.assertEqual(cfg_ok_true.candidate_levels, (15, 14, 13, 12))
        self.assertEqual(cfg_ok_true.built_levels, (16, 15, 14, 13, 12))

        # dedup_by_subvoxel=False allows start_level == depth
        cfg_ok_false = SmolNeighborhoodConfig(depth=16, start_level=16, dedup_by_subvoxel=False)
        self.assertEqual(cfg_ok_false.base_level, 16)
        self.assertEqual(cfg_ok_false.built_levels, (16, 15, 14, 13))

        # Clamp min_level at 1 when max_backtrack exceeds start_level - 1
        cfg_clamp = SmolNeighborhoodConfig(depth=8, start_level=2, max_backtrack=5, dedup_by_subvoxel=True)
        self.assertEqual(cfg_clamp.min_level, 1)
        self.assertEqual(cfg_clamp.candidate_levels, (2, 1))

        # Reject invalid parameter types / bounds
        with self.assertRaises(TypeError):
            SmolNeighborhoodConfig(start_level=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            SmolNeighborhoodConfig(max_backtrack=-1)
        with self.assertRaises(ValueError):
            SmolNeighborhoodConfig(min_points=0)
        with self.assertRaises(ValueError):
            SmolNeighborhoodConfig(min_subvoxels=0)

        # Round-trip config dict
        self.assertEqual(SmolNeighborhoodConfig.from_dict(cfg_ok_true.to_dict()), cfg_ok_true)

        # Constants sanity
        self.assertEqual(len(NEIGHBOR_OFFSETS_27), 27)
        self.assertEqual(NEIGHBOR_OFFSETS_27[CENTER_NEIGHBOR_INDEX], (0, 0, 0))
        self.assertEqual(NEIGHBOR_DIST2_27[CENTER_NEIGHBOR_INDEX], 0)

        for dev in _available_devices():
            with self.assertRaises(ValueError):
                build_octree_neighborhood(config=cfg_ok_true)

            bad_aabb = SmolAABB(
                xyz_min=torch.zeros(3, device=dev),
                xyz_max=torch.ones(3, device=dev),
                depth=12,
            )
            q_sample = torch.tensor([[1, 2, 3]], dtype=torch.int64, device=dev)
            with self.assertRaises(ValueError):
                build_octree_neighborhood(voxel_indices=q_sample, config=cfg_ok_true, aabb=bad_aabb)

            with self.assertRaises(ValueError):
                build_octree_neighborhood(
                    voxel_indices=torch.tensor([[1 << 16, 0, 0]], dtype=torch.int64, device=dev),
                    config=cfg_ok_true,
                )

            with self.assertRaises(ValueError):
                build_octree_neighborhood(
                    voxel_indices=q_sample,
                    morton_codes=torch.tensor([999999], dtype=torch.int64, device=dev),
                    config=cfg_ok_true,
                )

            # Empty point cloud N == 0 under both dedup modes
            for dedup in (True, False):
                cfg_empty = SmolNeighborhoodConfig(
                    depth=8, start_level=6, max_backtrack=2, dedup_by_subvoxel=dedup
                )
                empty_q = torch.empty((0, 3), dtype=torch.int64, device=dev)
                nb = build_octree_neighborhood(voxel_indices=empty_q, config=cfg_empty)
                self.assertEqual(nb.num_points, 0)
                self.assertEqual(nb.num_start_voxels, 0)
                self.assertEqual(tuple(nb.locked_level.shape), (0,))
                self.assertEqual(tuple(nb.valid_mask.shape), (0,))
                self.assertEqual(
                    tuple(nb.segmented_sum_at_level(6, torch.empty((0, 3), dtype=torch.float64, device=dev)).shape),
                    (0, 3),
                )
                per_lvl = {
                    lvl: torch.empty((0, 2), dtype=torch.float64, device=dev)
                    for lvl in cfg_empty.candidate_levels
                }
                self.assertEqual(tuple(nb.gather_locked_from_levels(per_lvl).shape), (0, 2))
                self.assertEqual(nb.summary_stats()["valid_point_count"], 0)

    def test_bruteforce_oracle_all_levels_and_morton_vs_lex_order(self):
        rng = torch.Generator(device="cpu").manual_seed(20261207)
        depth = 8  # Grid [0, 255]^3 -> split plane at 127 | 128
        rand_pts = torch.randint(0, 1 << depth, (240, 3), generator=rng, dtype=torch.int64)
        # Add corner boundaries, cross-octree-split points (127/128), and duplicates
        special_pts = torch.tensor(
            [
                [0, 0, 0],
                [0, 0, 1],
                [255, 255, 255],
                [255, 255, 254],
                [127, 127, 127],
                [128, 128, 128],
                [127, 128, 127],
                [128, 127, 128],
                [127, 127, 127],  # duplicate leaf
                [128, 128, 128],  # duplicate leaf
            ],
            dtype=torch.int64,
        )
        all_pts = torch.cat([rand_pts, special_pts], dim=0)
        perm = torch.randperm(all_pts.shape[0], generator=rng)
        all_pts = all_pts[perm]

        cfg = SmolNeighborhoodConfig(
            depth=depth,
            start_level=6,
            max_backtrack=2,
            min_points=6,
            min_subvoxels=3,
            dedup_by_subvoxel=True,
        )

        for dev in _available_devices():
            nb = build_octree_neighborhood(voxel_indices=all_pts.to(dev), config=cfg)
            canon_q = nb.canonical_voxel_indices.cpu()
            canon_m = nb.canonical_morton_codes.cpu()
            self.assertEqual(canon_q.shape[0], all_pts.shape[0])
            self.assertTrue(torch.all(canon_m[1:] >= canon_m[:-1]))

            # Verify Morton order != lexicographic order at candidate level
            start_coords = nb.levels[cfg.start_level].voxel_coords.cpu()
            lex_keys = (start_coords[:, 0] << 40) | (start_coords[:, 1] << 20) | start_coords[:, 2]
            self.assertFalse(
                bool(torch.all(lex_keys[1:] >= lex_keys[:-1]).item()),
                "Test fixture must exercise non-lexicographic Morton ordering.",
            )

            # Brute-force reference per level
            canon_q_list = [tuple(row) for row in canon_q.tolist()]
            oracle_voxels: Dict[int, Dict[Tuple[int, int, int], int]] = {}
            oracle_pts_in_vox: Dict[int, Dict[int, List[int]]] = {}

            for lvl in cfg.built_levels:
                shift = depth - lvl
                lvl_data = nb.levels[lvl]
                vox_list = [tuple(row) for row in lvl_data.voxel_coords.cpu().tolist()]
                coord_to_id = {c: idx for idx, c in enumerate(vox_list)}
                oracle_voxels[lvl] = coord_to_id

                # Check voxel_morton matches morton_encode(voxel_coords) & strictly ascending
                expected_m = morton_encode(lvl_data.voxel_coords.cpu(), depth=lvl)
                self.assertTrue(torch.equal(lvl_data.voxel_morton.cpu(), expected_m))
                self.assertTrue(torch.all(expected_m[1:] > expected_m[:-1]))

                # Group canonical points by voxel coord
                grouped: Dict[int, List[int]] = defaultdict(list)
                for pt_idx, (qx, qy, qz) in enumerate(canon_q_list):
                    vc = (qx >> shift, qy >> shift, qz >> shift)
                    self.assertIn(vc, coord_to_id)
                    grouped[coord_to_id[vc]].append(pt_idx)
                oracle_pts_in_vox[lvl] = grouped

                # Verify CSR point_offsets & raw_point_count
                offsets = lvl_data.point_offsets.cpu().tolist()
                raw_cnt = lvl_data.raw_point_count.cpu().tolist()
                cursor = 0
                for vid in range(lvl_data.num_voxels):
                    expected_slice = list(range(cursor, cursor + len(grouped[vid])))
                    self.assertEqual(grouped[vid], expected_slice)
                    self.assertEqual(offsets[vid], cursor)
                    self.assertEqual(raw_cnt[vid], len(grouped[vid]))
                    cursor += len(grouped[vid])
                self.assertEqual(offsets[-1], len(canon_q_list))

            # Verify parent_of_voxel, children_of_parent, subvoxel_count, and 3x3x3 neighbors
            for lvl in cfg.candidate_levels:
                lvl_data = nb.levels[lvl]
                child_lvl = nb.levels[lvl + 1]
                parent_map = child_lvl.parent_of_voxel.cpu().tolist()
                children_tbl = lvl_data.children_of_parent.cpu().tolist()
                sub_cnt = lvl_data.subvoxel_count.cpu().tolist()

                expected_children: Dict[int, List[int]] = {v: [-1] * 8 for v in range(lvl_data.num_voxels)}
                for cid, (cx, cy, cz) in enumerate(child_lvl.voxel_coords.cpu().tolist()):
                    p_coord = (cx >> 1, cy >> 1, cz >> 1)
                    pid = oracle_voxels[lvl][p_coord]
                    self.assertEqual(parent_map[cid], pid)
                    octant = ((cx & 1) << 2) | ((cy & 1) << 1) | (cz & 1)
                    expected_children[pid][octant] = cid

                for pid in range(lvl_data.num_voxels):
                    self.assertEqual(children_tbl[pid], expected_children[pid])
                    self.assertEqual(sub_cnt[pid], sum(1 for c in expected_children[pid] if c >= 0))

                grid_l = 1 << lvl
                nbr_tbl = lvl_data.neighbor_ids.cpu().tolist()
                nbr_raw = lvl_data.nbr_raw_count.cpu().tolist()
                nbr_sub = lvl_data.nbr_subvoxel_count.cpu().tolist()
                coord_to_id = oracle_voxels[lvl]

                for vid, (vx, vy, vz) in enumerate(lvl_data.voxel_coords.cpu().tolist()):
                    exp_row: List[int] = []
                    exp_raw_sum = 0
                    exp_sub_sum = 0
                    for d_idx, (dx, dy, dz) in enumerate(NEIGHBOR_OFFSETS_27):
                        nx, ny, nz = vx + dx, vy + dy, vz + dz
                        if 0 <= nx < grid_l and 0 <= ny < grid_l and 0 <= nz < grid_l:
                            nid = coord_to_id.get((nx, ny, nz), -1)
                        else:
                            nid = -1
                        exp_row.append(nid)
                        if nid >= 0:
                            exp_raw_sum += int(lvl_data.raw_point_count[nid].item())
                            exp_sub_sum += int(lvl_data.subvoxel_count[nid].item())
                    self.assertEqual(exp_row[CENTER_NEIGHBOR_INDEX], vid)
                    self.assertEqual(nbr_tbl[vid], exp_row)
                    self.assertEqual(nbr_raw[vid], exp_raw_sum)
                    self.assertEqual(nbr_sub[vid], exp_sub_sum)

            # Verify get_point_neighbor_indices for every point against brute-force window
            valid_mask_cpu = nb.valid_mask.cpu().tolist()
            locked_lvl_cpu = nb.locked_level.cpu().tolist()
            orig_pts_list = [tuple(row) for row in all_pts.tolist()]

            for pt_i in range(nb.num_points):
                got_nbrs = nb.get_point_neighbor_indices(pt_i, return_original_indices=True).cpu().tolist()
                if not valid_mask_cpu[pt_i]:
                    self.assertEqual(got_nbrs, [])
                    continue
                l_lock = locked_lvl_cpu[pt_i]
                shift = depth - l_lock
                px, py, pz = orig_pts_list[pt_i]
                pvx, pvy, pvz = px >> shift, py >> shift, pz >> shift
                exp_pts = [
                    j
                    for j, (qx, qy, qz) in enumerate(orig_pts_list)
                    if abs((qx >> shift) - pvx) <= 1
                    and abs((qy >> shift) - pvy) <= 1
                    and abs((qz >> shift) - pvz) <= 1
                ]
                self.assertEqual(sorted(got_nbrs), sorted(exp_pts))

    def test_permutation_invariance_determinism_and_codec_roundtrip(self):
        rng = torch.Generator(device="cpu").manual_seed(99)
        depth = 16
        # Non-canonical unsorted points with duplicates
        base_pts = torch.randint(1000, 2000, (120, 3), generator=rng, dtype=torch.int64)
        base_pts = torch.cat([base_pts, base_pts[:15]], dim=0)
        cfg = SmolNeighborhoodConfig(
            depth=depth, start_level=13, max_backtrack=3, min_points=10, min_subvoxels=4, dedup_by_subvoxel=True
        )

        prev_det = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            for dev in _available_devices():
                q_orig = base_pts.to(dev)
                m_orig = morton_encode(q_orig, depth=depth)

                nb_q = build_octree_neighborhood(voxel_indices=q_orig, config=cfg)
                nb_m = build_octree_neighborhood(morton_codes=m_orig, config=cfg)
                nb_both = build_octree_neighborhood(voxel_indices=q_orig, morton_codes=m_orig, config=cfg)
                _assert_neighborhoods_equal(self, nb_q, nb_m)
                _assert_neighborhoods_equal(self, nb_q, nb_both)

                # Random permutation must yield bit-identical per-point outputs after unpermuting
                perm = torch.randperm(q_orig.shape[0], generator=rng).to(dev)
                nb_perm = build_octree_neighborhood(voxel_indices=q_orig[perm], config=cfg)
                _assert_neighborhoods_equal(self, nb_q, nb_perm)
                self.assertTrue(torch.equal(nb_q.locked_level[perm], nb_perm.locked_level))
                self.assertTrue(torch.equal(nb_q.locked_voxel_id[perm], nb_perm.locked_voxel_id))
                self.assertTrue(torch.equal(nb_q.valid_mask[perm], nb_perm.valid_mask))
                self.assertTrue(torch.equal(nb_q.nbr_raw_count[perm], nb_perm.nbr_raw_count))
                self.assertTrue(torch.equal(nb_q.nbr_subvoxel_count[perm], nb_perm.nbr_subvoxel_count))

            # Full SMOLGEO1 encoder -> decoder round-trip consistency
            unique_m = torch.unique(morton_encode(base_pts, depth=depth), sorted=True)
            aabb = compute_aabb(
                torch.tensor([[-1.5, -0.5, -2.0], [2.5, 1.5, 4.0]], dtype=torch.float32),
                depth=depth,
                is_frozen=True,
            )
            geo_enc = encode_morton_codes(morton_codes=unique_m, aabb=aabb, depth=depth)
            for dev in _available_devices():
                geo_dec = decode_geometry_bytes(geo_enc.bitstream, device=dev)
                nb_enc = build_octree_neighborhood(
                    morton_codes=unique_m.to(dev), config=cfg, aabb=aabb.to(dev)
                )
                nb_dec = build_octree_neighborhood(
                    voxel_indices=geo_dec.voxel_indices, config=cfg, aabb=geo_dec.aabb
                )
                self.assertTrue(nb_enc.is_input_canonical)
                self.assertTrue(nb_dec.is_input_canonical)
                _assert_neighborhoods_equal(self, nb_enc, nb_dec)
                self.assertTrue(torch.equal(nb_enc.point_to_start_voxel, nb_dec.point_to_start_voxel))
        finally:
            torch.use_deterministic_algorithms(prev_det)

    def test_backtracking_thin_line_cluster_sparse_plane_outlier_and_anti_hijack(self):
        depth = 16
        # At level 12, shift = 4 (voxel width = 16). At sublevel 13, shift = 3 (subvoxel width = 8).
        cfg = SmolNeighborhoodConfig(
            depth=depth,
            start_level=12,
            max_backtrack=3,  # candidates: 12, 11, 10, 9
            min_points=15,
            min_subvoxels=6,
            dedup_by_subvoxel=True,
        )

        # 1. 1D thin line crossing octree split boundary 32767 | 32768 (16 points across 8 level-13 subvoxels)
        # x in [32736..32799] -> spans level-12 voxels 2046, 2047, 2048, 2049
        # Middle points around 32767/32768 see 3 level-12 voxels -> 6 level-13 subvoxels -> 12+ points;
        # use spacing 4 so 16 points sit in [32736..32796], middle points see >= 15 points and >= 6 subvoxels.
        line_x = torch.arange(32736, 32736 + 24 * 3, 3, dtype=torch.int64)  # 24 points
        line_pts = torch.stack(
            [
                line_x,
                torch.full_like(line_x, 32768),
                torch.full_like(line_x, 32768),
            ],
            dim=1,
        )

        # 2. Tightly clustered noise: 20 points inside only 2 level-13 subvoxels at (1024, 1024, 1024)
        cluster_a = torch.tensor([[1024 + i, 1024, 1024] for i in range(8)] + [[1024, 1024 + i, 1024] for i in range(2)], dtype=torch.int64)
        cluster_b = torch.tensor([[1032 + i, 1024, 1024] for i in range(8)] + [[1032, 1024 + i, 1024] for i in range(2)], dtype=torch.int64)
        cluster_pts = torch.cat([cluster_a, cluster_b], dim=0)  # 20 points, 2 level-13 subvoxels

        # 3. Sparse wall/plane: spacing = 24 (> 16 so level 12 sees at most 2x2=4 pts), locks at level 11 (width 32, 3x3x3=96)
        grid_1d = torch.arange(16384, 16384 + 6 * 24, 24, dtype=torch.int64)
        gx, gy = torch.meshgrid(grid_1d, grid_1d, indexing="ij")
        plane_pts = torch.stack([gx.reshape(-1), gy.reshape(-1), torch.full((36,), 16384, dtype=torch.int64)], dim=1)

        # 4. Isolated single outlier
        outlier_pt = torch.tensor([[50000, 50000, 50000]], dtype=torch.int64)

        all_pts = torch.cat([line_pts, cluster_pts, plane_pts, outlier_pt], dim=0)
        n_line = line_pts.shape[0]
        n_cluster = cluster_pts.shape[0]
        n_plane = plane_pts.shape[0]

        for dev in _available_devices():
            nb = build_octree_neighborhood(voxel_indices=all_pts.to(dev), config=cfg)
            locked = nb.locked_level.cpu()
            valid = nb.valid_mask.cpu()
            nbr_raw = nb.nbr_raw_count.cpu()
            nbr_sub = nb.nbr_subvoxel_count.cpu()

            # Line center points near 32767 | 32768 lock immediately at start_level = 12
            mid_line = slice(n_line // 3, 2 * n_line // 3)
            self.assertTrue(bool(torch.all(valid[mid_line]).item()))
            self.assertTrue(bool(torch.all(locked[mid_line] == 12).item()))

            # Clustered noise (20 points in 2 level-13 subvoxels) fails min_subvoxels=6 at start_level=12
            # and remains invalid down to min_level=9 (where all 20 points fall into 1 level-10 subvoxel)
            sl_cluster = slice(n_line, n_line + n_cluster)
            cluster_start_vox = nb.point_to_start_voxel[sl_cluster].long()
            self.assertTrue(bool(torch.all(nb.levels[12].nbr_subvoxel_count[cluster_start_vox].cpu() == 2).item()))
            self.assertTrue(bool(torch.all(~valid[sl_cluster]).item()))
            self.assertTrue(bool(torch.all(locked[sl_cluster] == -1).item()))
            self.assertTrue(bool(torch.all(nbr_raw[sl_cluster] == 20).item()))
            self.assertTrue(bool(torch.all(nbr_sub[sl_cluster] == 1).item()))

            # Sparse plane center points backtrack past 12 and lock at coarser level (11 or 10)
            sl_plane = slice(n_line + n_cluster, n_line + n_cluster + n_plane)
            self.assertTrue(bool(torch.any(valid[sl_plane]).item()))
            self.assertTrue(bool(torch.all(locked[sl_plane][valid[sl_plane]] < 12).item()))

            # Isolated outlier invalid
            self.assertFalse(bool(valid[-1].item()))
            self.assertEqual(int(locked[-1].item()), -1)
            self.assertEqual(int(nb.locked_voxel_id[-1].item()), -1)
            self.assertEqual(int(nbr_raw[-1].item()), 1)
            self.assertEqual(int(nbr_sub[-1].item()), 1)

        # 5. Anti-hijack subvoxel cap: dense edge (300 pts in 2 subvoxels) next to sparse wall (20 subvoxels, 1 pt each)
        dense_edge = torch.cat(
            [
                torch.tensor([[8000 + (i % 8), 8000 + ((i // 8) % 8), 8000 + (i // 64)] for i in range(150)], dtype=torch.int64),
                torch.tensor([[8008 + (i % 8), 8000 + ((i // 8) % 8), 8000 + (i // 64)] for i in range(150)], dtype=torch.int64),
            ],
            dim=0,
        )
        wall_sub = torch.tensor([[8016 + 8 * k, 8000 + 8 * m, 8000] for k in range(5) for m in range(4)], dtype=torch.int64)
        hijack_pts = torch.cat([dense_edge, wall_sub], dim=0)
        cfg_hijack = SmolNeighborhoodConfig(
            depth=depth, start_level=12, max_backtrack=2, min_points=15, min_subvoxels=6, dedup_by_subvoxel=True
        )
        nb_h = build_octree_neighborhood(voxel_indices=hijack_pts, config=cfg_hijack)
        self.assertTrue(bool(torch.all(nb_h.nbr_subvoxel_count <= 216).item()))
        self.assertGreater(int(nb_h.nbr_raw_count[-1].item()), 300)
        self.assertLessEqual(int(nb_h.nbr_subvoxel_count[-1].item()), 22)

    def test_deterministic_aggregation_helpers(self):
        rng = torch.Generator(device="cpu").manual_seed(777)
        depth = 10
        q = torch.randint(0, 1 << depth, (80, 3), generator=rng, dtype=torch.int64)
        # Add guaranteed isolated outlier so invalid fill_value path is exercised
        q = torch.cat([q, torch.tensor([[1023, 1023, 1023]], dtype=torch.int64)], dim=0)
        cfg = SmolNeighborhoodConfig(
            depth=depth, start_level=7, max_backtrack=2, min_points=6, min_subvoxels=3, dedup_by_subvoxel=True
        )

        vals_i64 = torch.randint(-100, 100, (q.shape[0],), generator=rng, dtype=torch.int64)
        vals_f64 = torch.randn((q.shape[0], 6), generator=rng, dtype=torch.float64)

        prev_det = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            for dev in _available_devices():
                nb = build_octree_neighborhood(voxel_indices=q.to(dev), config=cfg)
                v_i64_dev = vals_i64.to(dev)
                v_f64_dev = vals_f64.to(dev)

                canon_i64 = nb.to_canonical_order(v_i64_dev)
                canon_f64 = nb.to_canonical_order(v_f64_dev)
                self.assertTrue(torch.equal(nb.from_canonical_order(canon_i64), v_i64_dev))
                self.assertTrue(torch.equal(nb.from_canonical_order(canon_f64), v_f64_dev))

                per_lvl_f64: Dict[int, torch.Tensor] = {}
                for lvl in cfg.built_levels:
                    seg_i64 = nb.segmented_sum_at_level(lvl, canon_i64).cpu()
                    seg_f64 = nb.segmented_sum_at_level(lvl, canon_f64).cpu()
                    lvl_data = nb.levels[lvl]
                    offsets = lvl_data.point_offsets.cpu().tolist()
                    c_i64_cpu = canon_i64.cpu()
                    c_f64_cpu = canon_f64.cpu()

                    for vid in range(lvl_data.num_voxels):
                        s, e = offsets[vid], offsets[vid + 1]
                        self.assertEqual(int(seg_i64[vid].item()), int(c_i64_cpu[s:e].sum().item()))
                        self.assertTrue(torch.allclose(seg_f64[vid], c_f64_cpu[s:e].sum(dim=0), atol=1e-12, rtol=1e-12))

                    if lvl in cfg.candidate_levels:
                        per_lvl_f64[lvl] = seg_f64.to(dev)

                gathered = nb.gather_locked_from_levels(per_lvl_f64, fill_value=-999.0)
                pt_vals = nb.broadcast_start_voxels(gathered).cpu()
                self.assertEqual(tuple(pt_vals.shape), (q.shape[0], 6))

                # Check valid and invalid points
                for pt_i in range(nb.num_points):
                    if not bool(nb.valid_mask[pt_i].item()):
                        self.assertTrue(torch.all(pt_vals[pt_i] == -999.0))
                    else:
                        l_lock = int(nb.locked_level[pt_i].item())
                        v_lock = int(nb.locked_voxel_id[pt_i].item())
                        self.assertTrue(torch.equal(pt_vals[pt_i], per_lvl_f64[l_lock][v_lock].cpu()))
        finally:
            torch.use_deterministic_algorithms(prev_det)


if __name__ == "__main__":
    unittest.main()
