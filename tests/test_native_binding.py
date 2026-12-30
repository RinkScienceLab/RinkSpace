"""Unit tests for native entity binding, unified exposure clock, and differentiable CameraModels."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from ice.binding import (
    ArtifactIntegrityError,
    ENTITY_SCHEMA_VERSION,
    MissingGearError,
    OverlappingRevisionError,
    ProgramIdentityMismatchError,
    ROCKER_POINT_NAMES,
    SEGMENT_NAMES,
    SegmentCompensationError,
    WrongAthleteError,
    compute_appearance_hash,
    compute_binding_digest,
    compute_body_geometry_hash,
    compute_gear_geometry_hash,
    derive_model_net_height_m,
    load_project_binding,
    resolve_program_binding,
    stamp_npz_provenance,
    verify_npz_provenance,
)
from ice.camera_model import (
    AnkaraZF6PubCameraModel,
    CameraSession,
    ChongqingSP26CameraModel,
    LegacyPTZCameraModel,
    MediaSource,
    PixelMapping,
    VenueRevision,
    load_ankara_zf6pub_model,
    load_camera_model_from_archive,
    load_chongqing_sp26_model,
    save_camera_archive,
)
from ice.cameras import Cameras, read as read_cameras
from ice.clocking import Clock, safe_index
from ice.ptz import basis as ptz_basis, plane as ptz_plane, project as ptz_project, ray as ptz_ray
from ice.rig import Rig
from ice.skeleton import BOOT_SECTIONS, LENGTHS, boot_clearance, foot_shape, gear_kwargs
from ice.timeline import make_timeline


def _make_synthetic_registry(
    *,
    program_key: str = "prog_alpha",
    athlete_id: str = "ath_01",
    event_id: str = "evt_2026",
    segment_id: str = "women_sp",
    clip_sha: str = "a" * 64,
    ankle_back_m: float = 0.038597509,
) -> dict:
    scale = 0.955414
    segs = {k: round(float(LENGTHS[k] * scale), 9) for k in SEGMENT_NAMES}
    bare_ankle = 0.068789815
    ear_to_vertex = 0.119426764
    endpoints = {
        "femur": {"direction": "proximal_to_distal", "left": ["L_hip", "L_knee"], "right": ["R_hip", "R_knee"]},
        "tibia": {"direction": "proximal_to_distal", "left": ["L_knee", "L_ankle"], "right": ["R_knee", "R_ankle"]},
        "trunk": {"direction": "caudal_to_cranial", "pair": ["hip_center", "shoulder_center"]},
        "upper": {"direction": "proximal_to_distal", "left": ["L_shoulder", "L_elbow"], "right": ["R_shoulder", "R_elbow"]},
        "fore": {"direction": "proximal_to_distal", "left": ["L_elbow", "L_wrist"], "right": ["R_elbow", "R_wrist"]},
        "shoulder": {"direction": "left_to_right", "pair": ["L_shoulder", "R_shoulder"]},
        "hip": {"direction": "left_to_right", "pair": ["L_hip", "R_hip"]},
        "neck": {"direction": "caudal_to_cranial", "pair": ["shoulder_center", "ear_center"]},
        "ears": {"direction": "left_to_right", "pair": ["L_ear", "R_ear"]},
        "nose": {"direction": "posterior_to_anterior", "pair": ["ear_center", "nose"]},
        "palm": {"direction": "proximal_to_distal", "left": ["L_wrist", "L_palm"], "right": ["R_wrist", "R_palm"]},
    }
    chain = {
        "femur_m": segs["femur"],
        "tibia_m": segs["tibia"],
        "trunk_neutral_m": segs["trunk"],
        "upper_m": segs["upper"],
        "fore_m": segs["fore"],
        "shoulder_width_m": segs["shoulder"],
        "pelvis_width_m": segs["hip"],
        "neck_neutral_m": segs["neck"],
        "ears_m": segs["ears"],
        "nose_m": segs["nose"],
        "palm_m": segs["palm"],
    }
    net_h = derive_model_net_height_m(segs, bare_ankle, ear_to_vertex)
    body_hash = compute_body_geometry_hash(
        units="m",
        segments_m=segs,
        bare_ankle_m=bare_ankle,
        ear_to_vertex_m=ear_to_vertex,
        segment_endpoints=endpoints,
    )

    rail = 0.2541
    ankle_up = 0.135091266
    tip_lift = 0.006432917
    tail_lift = 0.005360765
    gear_scale = rail / 0.237
    gear_m = {
        "rail": rail,
        "ankle_up": ankle_up,
        "ankle_back": ankle_back_m,
        "tip_lift": tip_lift,
        "tail_lift": tail_lift,
    }
    rocker = {
        "tail": [-0.5 * rail, tail_lift],
        "rear": [-0.068 * gear_scale, 0.001 * gear_scale],
        "mid": [0.0, 0.0],
        "fore": [0.065 * gear_scale, 0.001 * gear_scale],
        "pick": [0.5 * rail, tip_lift],
    }
    boot_sec = [[round(float(x * gear_scale), 9) for x in row] for row in BOOT_SECTIONS]
    gear_hash = compute_gear_geometry_hash(
        units="m",
        gear_scale=gear_scale,
        gear_m=gear_m,
        rocker_5pt_local_m=rocker,
        boot_sections_m=boot_sec,
    )

    app = {
        "appearance_id": f"app_{program_key}",
        "program_key": program_key,
        "athlete_id": athlete_id,
        "cover_mode": "uncovered_boot",
        "exterior_color": "white",
        "exposed_white_region": "full_boot",
        "costume_brief": "navy dress",
        "boot_tape_detail": "none",
        "appearance_confidence": "high",
    }
    app_hash = compute_appearance_hash(app)
    app["appearance_hash"] = app_hash

    body_rev_id = f"body_{athlete_id}_r1"
    gear_rev_id = f"gear_{athlete_id}_r1"
    rel_res = f"events/{event_id}/{segment_id}/{program_key}"
    digest = compute_binding_digest(
        program_key=program_key,
        event_id=event_id,
        segment_id=segment_id,
        relative_results=rel_res,
        delivery_clip_sha256=clip_sha,
        athlete_id=athlete_id,
        body_revision_id=body_rev_id,
        body_geometry_hash=body_hash,
        gear_revision_id=gear_rev_id,
        gear_geometry_hash=gear_hash,
        appearance_id=app["appearance_id"],
        appearance_hash=app_hash,
    )

    return {
        "schema_version": ENTITY_SCHEMA_VERSION,
        "athletes": {
            athlete_id: {"athlete_id": athlete_id, "display_name": "Synthetic Skater"},
            "ath_other": {"athlete_id": "ath_other", "display_name": "Other Skater"},
        },
        "body_revisions": {
            body_rev_id: {
                "body_revision_id": body_rev_id,
                "athlete_id": athlete_id,
                "status": "active",
                "units": "m",
                "scale": scale,
                "segments_m": segs,
                "bare_ankle_m": bare_ankle,
                "ear_to_vertex_m": ear_to_vertex,
                "model_net_height_m": net_h,
                "segment_endpoints": endpoints,
                "neutral_torso_chain": chain,
                "effective_window": {"mode": "event_set", "bound_event_ids": [event_id]},
                "body_geometry_hash": body_hash,
            }
        },
        "gear_revisions": {
            gear_rev_id: {
                "gear_revision_id": gear_rev_id,
                "athlete_id": athlete_id,
                "status": "active",
                "units": "m",
                "gear_scale": gear_scale,
                "gear_m": gear_m,
                "rocker_5pt_local_m": rocker,
                "boot_sections_m": boot_sec,
                "mounting_coords_m": {
                    "ankle_in_rail_frame_FLu": [-ankle_back_m, 0.0, ankle_up],
                    "rail_mid_from_ankle_FLu": [ankle_back_m, 0.0, -ankle_up],
                },
                "gear_geometry_hash": gear_hash,
            }
        },
        "appearances": {app["appearance_id"]: app},
        "program_bindings": {
            program_key: {
                "program_key": program_key,
                "event_id": event_id,
                "segment_id": segment_id,
                "relative_results": rel_res,
                "delivery_clip_sha256": clip_sha,
                "program_date": "2026-12-05",
                "hz": 50.0,
                "athlete_id": athlete_id,
                "body_revision_id": body_rev_id,
                "body_geometry_hash": body_hash,
                "gear_revision_id": gear_rev_id,
                "gear_geometry_hash": gear_hash,
                "appearance_id": app["appearance_id"],
                "appearance_hash": app_hash,
                "derived_boot_lift_m": ankle_up - bare_ankle,
                "derived_skating_height_m": net_h + (ankle_up - bare_ankle),
                "binding_digest": digest,
            }
        },
    }


class TestNativeEntityBinding(unittest.TestCase):
    def test_independent_gear_and_11_fixed_segments_in_rig(self) -> None:
        reg = _make_synthetic_registry()
        b = resolve_program_binding(reg, "prog_alpha")
        self.assertEqual(set(b.segments_m), set(SEGMENT_NAMES))
        self.assertEqual(len(b.segments_m), 11)

        tensor = lambda a: torch.as_tensor(a, dtype=torch.float64)
        gkw = gear_kwargs(b)
        # Varying body scale `s` must NOT alter independent bound segments or skate gear!
        rig_a = Rig(0.82, tensor, b.leg_ratio, segments=b.segments_m, **gkw)
        rig_b = Rig(1.18, tensor, b.leg_ratio, segments=b.segments_m, **gkw)
        np.testing.assert_allclose(rig_a.dist.numpy(), rig_b.dist.numpy(), atol=1e-12)
        self.assertAlmostEqual(rig_a.trunk, b.segments_m["trunk"], places=12)
        self.assertAlmostEqual(rig_a.neck, b.segments_m["neck"], places=12)
        self.assertAlmostEqual(rig_a.ears_m, b.segments_m["ears"], places=12)
        self.assertAlmostEqual(rig_a.nose_m, b.segments_m["nose"], places=12)
        self.assertAlmostEqual(rig_a.rail_m, 0.2541, places=12)
        self.assertAlmostEqual(rig_a.ankle_back_m, 0.038597509, places=12)
        self.assertAlmostEqual(rig_a.ankle_up_m, 0.135091266, places=12)

        # +5 mm ankle_back gear revision shifts rail mid & endpoints by exact +5 mm along F
        reg_plus5 = _make_synthetic_registry(ankle_back_m=0.043597509)
        b_plus5 = resolve_program_binding(reg_plus5, "prog_alpha")
        self.assertNotEqual(b.gear_geometry_hash, b_plus5.gear_geometry_hash)
        self.assertEqual(b.body_geometry_hash, b_plus5.body_geometry_hash)

        ankle = np.array([[[0.0, 0.0, 0.14], [0.2, 0.0, 0.14]]])
        f_ax = np.array([[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
        u_ax = np.array([[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]])
        _, end0, rk0 = foot_shape(ankle, f_ax, u_ax, scale=0.80, **gear_kwargs(b))
        _, end1, rk1 = foot_shape(ankle, f_ax, u_ax, scale=1.25, **gear_kwargs(b_plus5))
        np.testing.assert_allclose(rk1[..., 2, :] - rk0[..., 2, :], np.broadcast_to([0.005, 0.0, 0.0], (1, 2, 3)), atol=1e-12)
        np.testing.assert_allclose(end1 - end0, np.broadcast_to([0.005, 0.0, 0.0], (1, 2, 2, 3)), atol=1e-12)

        clr_a = boot_clearance(rk0[..., 2, :], f_ax, u_ax, scale=0.70, boot_sections=b.boot_sections_array())
        clr_b = boot_clearance(rk0[..., 2, :], f_ax, u_ax, scale=1.30, boot_sections=b.boot_sections_array())
        np.testing.assert_allclose(clr_a, clr_b, atol=1e-12)

    def test_binding_guards_and_provenance_interception(self) -> None:
        reg = _make_synthetic_registry()

        # 1. Equal-and-opposite femur/tibia compensation (+20 mm / -20 mm) -> SegmentCompensationError
        bad_comp = deepcopy(reg)
        br = bad_comp["body_revisions"]["body_ath_01_r1"]
        br["segments_m"]["femur"] += 0.020
        br["segments_m"]["tibia"] -= 0.020
        with self.assertRaises(SegmentCompensationError):
            resolve_program_binding(bad_comp, "prog_alpha")

        # 2. Overlapping active BodyRevisions -> OverlappingRevisionError
        bad_ov = deepcopy(reg)
        dup_rev = deepcopy(bad_ov["body_revisions"]["body_ath_01_r1"])
        dup_rev["body_revision_id"] = "body_ath_01_r2"
        bad_ov["body_revisions"]["body_ath_01_r2"] = dup_rev
        with self.assertRaises(OverlappingRevisionError):
            resolve_program_binding(bad_ov, "prog_alpha")

        # 3. Missing gear revision -> MissingGearError (never falls back to body scale)
        bad_gear = deepcopy(reg)
        bad_gear["gear_revisions"].clear()
        with self.assertRaises(MissingGearError):
            resolve_program_binding(bad_gear, "prog_alpha")

        # 4. Wrong athlete on gear revision -> WrongAthleteError
        bad_ath = deepcopy(reg)
        bad_ath["gear_revisions"]["gear_ath_01_r1"]["athlete_id"] = "ath_other"
        with self.assertRaises(WrongAthleteError):
            resolve_program_binding(bad_ath, "prog_alpha")

        # 5. Wrong clip SHA-256 -> ProgramIdentityMismatchError
        with self.assertRaises(ProgramIdentityMismatchError):
            resolve_program_binding(reg, "prog_alpha", expected_clip_sha256="b" * 64)

        # 6. Provenance stamp & swapped-clip / camera-digest rejection
        b_alpha = resolve_program_binding(reg, "prog_alpha")
        reg_beta = _make_synthetic_registry(program_key="prog_beta", clip_sha="c" * 64)
        b_beta = resolve_program_binding(reg_beta, "prog_beta")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "solution.npz"
            np.savez(p, xyz=np.zeros((4, 25, 3)), **stamp_npz_provenance(b_alpha, camera_digest="cam_v1", step_name="test"))
            info = verify_npz_provenance(p, binding=b_alpha, expected_camera_digest="cam_v1")
            self.assertEqual(info["provenance"]["camera_digest"], "cam_v1")
            with self.assertRaises(ProgramIdentityMismatchError):
                verify_npz_provenance(p, binding=b_beta, expected_camera_digest="cam_v1")
            with self.assertRaises(ArtifactIntegrityError):
                verify_npz_provenance(p, binding=b_alpha, expected_camera_digest="cam_v2")


class TestUnifiedExposureClock(unittest.TestCase):
    def test_multi_shot_overlap_missing_sentinel_and_repeats(self) -> None:
        # 7 decoded frames: f=2 is a repeat of f=1 -> 6 exposures j=0..5
        pts = np.arange(7, dtype=np.float64) * 0.02
        dup = np.array([False, False, True, False, False, False, False])
        T = make_timeline(
            pts,
            dup=dup,
            rate=50.0,
            time_base=(1, 1000),
            native_pts=np.arange(7, dtype=np.int64) * 20,
            master_f=1433 + np.arange(7, dtype=np.int64),
            source_frame_offset=1433,
        )
        self.assertEqual(len(T.frames), 6)
        np.testing.assert_array_equal(T.frames, [0, 1, 3, 4, 5, 6])
        np.testing.assert_array_equal(T.idx, [0, 1, 1, 2, 3, 4, 5])

        # j=0->u0, j=1->u1, j=2(cut missing u2)->u3, j=3(S20_left)->u4, j=4(S21_right)->u4, j=5->u5
        v2c = np.array([0, 1, 3, 4, 4, 5], dtype=np.int64)
        venue = VenueRevision("v", "1", "nominal", 60.0, 30.0, (8.5, 8.5, 8.5, 8.5))
        media = MediaSource("a" * 64)
        sessions = (
            CameraSession("s20", "left", "fixed", "l0", (0, 4)),
            CameraSession("s21", "right", "fixed", "l1", (4, 6)),
        )
        model = LegacyPTZCameraModel(
            cam=np.tile([0.0, 0.2, 0.0, np.log(3800.0), -0.02], (6, 1)),
            center=np.tile([0.0, -18.0, 4.0], (6, 1)),
            venue=venue,
            media=media,
            sessions=sessions,
            ids=T.frames,
            valid=np.array([True, True, True, True, True, False]),
            dissolve=np.zeros(6, dtype=bool),
            shot=np.array([20, 20, 20, 20, 21, 21], dtype=np.int64),
            label=np.array(["left", "left", "left", "left", "right", "closeup"], dtype="<U24"),
        )
        C = Cameras.from_model(model)
        K = Clock.from_view_to_capture(v2c, 50.0, C=C, T=T)

        # Missing u=2: explicit -1 sentinel, None primary_record, and safe_index blocks -1!
        np.testing.assert_array_equal(K.missing, [2])
        self.assertEqual(int(K.primary_j[2]), -1)
        self.assertEqual(int(K.primary_f[2]), -1)
        self.assertIsNone(K.primary_record(2))
        self.assertEqual(K.exposures_for_u(2), ())
        with self.assertRaises(IndexError):
            safe_index(T.pts, -1)
        with self.assertRaises(IndexError):
            safe_index(C.ids, K.primary_j)

        # Multi-shot u=4: preserves primary (j=3, f=4, S20_left) AND secondary (j=4, f=5, S21_right)
        recs = K.exposures_for_u(4)
        self.assertEqual(len(recs), 2)
        self.assertTrue(recs[0].is_primary)
        self.assertEqual((recs[0].j, recs[0].f, recs[0].shot_label), (3, 4, "S20_left"))
        self.assertFalse(recs[1].is_primary)
        self.assertEqual((recs[1].j, recs[1].f, recs[1].shot_label), (4, 5, "S21_right"))

        # Uncalibrated j=5 never borrows j=4 camera parameters
        self.assertTrue(np.all(np.isnan(C.center[5])))
        self.assertTrue(np.all(np.isnan(C.cam[5])))


class TestUnifiedCameraModels(unittest.TestCase):
    def _tensor64(self, a):
        return torch.as_tensor(a, dtype=torch.float64)

    def test_pixel_mapping_roundtrip(self) -> None:
        pm = PixelMapping(
            native_size_px=(1920, 1080),
            working_size_px=(1280, 768),
            crop_xy=(120.0, 40.0),
            scale_xy=(0.75, 0.75),
            pad_xy=(16.0, 24.0),
        )
        uv_nat = np.array([[200.0, 150.0], [960.0, 540.0], [1650.5, 920.25]])
        uv_work = pm.from_native(uv_nat)
        np.testing.assert_allclose(pm.to_native(uv_work), uv_nat, atol=1e-12)
        uv_work_t = pm.from_native_torch(torch.tensor(uv_nat, dtype=torch.float64)).numpy()
        np.testing.assert_allclose(uv_work_t, uv_work, atol=1e-12)

    def test_legacy_ptz_parity_archive_and_autograd(self) -> None:
        cam = np.array(
            [
                [0.12, 0.24, -0.02, np.log(4100.0), -0.035],
                [-0.18, 0.21, 0.01, np.log(3600.0), -0.020],
            ],
            dtype=np.float64,
        )
        center = np.array([[0.5, -19.0, 5.2], [-1.2, -18.5, 4.8]], dtype=np.float64)
        venue = VenueRevision("legacy", "v1", "nominal", 60.0, 30.0, (8.5, 8.5, 8.5, 8.5))
        pm = PixelMapping.from_resize(1280, 720, 1920, 1080)
        media = MediaSource("d" * 64, pixel_mapping=pm)
        sessions = (CameraSession("s0", "main", "moving", "ptz", (0, 2)),)
        model = LegacyPTZCameraModel(
            cam=cam,
            center=center,
            venue=venue,
            media=media,
            sessions=sessions,
            ids=np.array([0, 1], dtype=np.int64),
            valid=np.array([True, True]),
            dissolve=np.array([False, False]),
            shot=np.array([0, 0], dtype=np.int64),
            label=np.array(["main", "main"], dtype="<U24"),
        )
        pts = np.array(
            [
                [[1.2, 2.5, 0.8], [-2.0, -1.0, 0.0], [0.0, 4.0, 1.4]],
                [[-1.5, 1.0, 0.6], [2.2, -2.5, 0.0], [0.4, 3.2, 1.1]],
            ],
            dtype=np.float64,
        )
        uv_nat = model.project(pts, working_coords=False)
        uv_ref = np.stack([ptz_project(pts[i], cam[i], center[i]) for i in range(2)], axis=0)
        np.testing.assert_allclose(uv_nat, uv_ref, atol=1e-11)

        # Static shutter is invariant to velocity
        uv_vel = model.project(pts, velocity=np.full_like(pts, 4.5), working_coords=False)
        np.testing.assert_allclose(uv_vel, uv_nat, atol=1e-12)

        # Working coords -> plane(z=0) roundtrip on ice points
        uv_work = model.project(pts, working_coords=True)
        ice_hit = model.plane(uv_work[:, 1, :], z=0.0, working_coords=True)
        np.testing.assert_allclose(ice_hit, pts[:, 1, :], atol=1e-9)

        # Autograd vs central finite differences
        tm = model.to_torch(self._tensor64)
        x_t = torch.tensor(pts, dtype=torch.float64, requires_grad=True)
        weights = torch.linspace(0.3, 1.7, x_t.numel() // 3 * 2, dtype=torch.float64).reshape(2, 3, 2)
        loss = (tm.project(x_t) * weights).sum()
        loss.backward()
        ag = x_t.grad.detach().numpy()
        eps = 1e-6
        fd = np.zeros_like(pts)
        for idx in np.ndindex(pts.shape):
            p_hi, p_lo = pts.copy(), pts.copy()
            p_hi[idx] += eps
            p_lo[idx] -= eps
            l_hi = float((tm.project(torch.tensor(p_hi, dtype=torch.float64)).numpy() * weights.numpy()).sum())
            l_lo = float((tm.project(torch.tensor(p_lo, dtype=torch.float64)).numpy() * weights.numpy()).sum())
            fd[idx] = (l_hi - l_lo) / (2.0 * eps)
        np.testing.assert_allclose(ag, fd, atol=1e-6, rtol=1e-6)

        with tempfile.TemporaryDirectory() as tmp:
            arc = Path(tmp) / "cameras.npz"
            save_camera_archive(arc, model)
            reloaded = read_cameras(arc)
            np.testing.assert_allclose(reloaded.project(pts), uv_work, atol=1e-11)

    def test_chongqing_sp26_print_refraction_ground_info_2nd_cam_guard_and_autograd(self) -> None:
        pan_low = float(np.arctan2(16.0 - (-26.0), 6.0 - (-13.0)))
        R0 = ptz_basis(np.array([[0.05, 0.28, -0.01, np.log(4300.0), 0.0], [pan_low, 0.03, 0.0, np.log(3200.0), 0.0]]))
        C0 = np.array([[0.4, -21.0, 7.5], [-26.0, -13.0, 1.45]], dtype=np.float64)
        venue = VenueRevision("cq_sp26", "SP26.1", "60m length", 60.0, 29.38, (8.39, 8.36, 8.32, 8.37))
        media = MediaSource("e" * 64)
        sessions = (
            CameraSession("s0", "main", "moving", "sp26", (0, 1)),
            CameraSession("s1", "low", "moving", "sp26", (1, 2)),
        )
        model = ChongqingSP26CameraModel(
            C=C0,
            R=R0,
            focal_px=np.array([4350.0, 3250.0]),
            pp_px=np.array([[976.4, 524.8], [948.2, 551.5]]),
            k1=np.array([-0.042, -0.055]),
            k2=np.array([0.014, 0.019]),
            quality=np.array(["supported", "conditional"]),
            flags_str=np.array(["", "low_far"]),
            master_f=np.array([68100, 68101], dtype=np.int64),
            master_pts=np.array([21792000, 21792320], dtype=np.int64),
            effective_print_depth_m=0.04358379,
            refraction_index=1.311,
            venue=venue,
            media=media,
            sessions=sessions,
            ids=np.array([0, 1], dtype=np.int64),
            valid=np.array([True, True]),
            dissolve=np.array([False, False]),
            shot=np.array([0, 1], dtype=np.int64),
            label=np.array(["main", "low"], dtype="<U24"),
        )

        # Ray <-> project & undistort_normalized roundtrip (both (J, 2) and (J, P, 2))
        pts = np.array([[[2.0, 1.5, 0.9], [-1.0, -3.0, 0.0]], [[14.0, 6.0, 0.0], [18.0, 8.0, 0.0]]], dtype=np.float64)
        uv = model.project(pts)
        self.assertEqual(model.undistort_normalized(uv[:, 0, :]).shape, (2, 2))
        self.assertEqual(model.undistort_normalized(uv).shape, (2, 2, 2))
        ray_res = model.ray(uv)
        recon_dir = (pts - C0[:, None, :]) / np.linalg.norm(pts - C0[:, None, :], axis=-1, keepdims=True)
        np.testing.assert_allclose(ray_res.direction, recon_dir, atol=1e-10)

        # ice_xy (Z=0 blade contact) vs backproject_print (sub-ice ink refraction) must differ & roundtrip!
        uv_ice = model.project(np.array([[3.5, 2.0, 0.0]]), j=0)
        xy_blade = model.ice_xy(uv_ice, j=0)
        xy_print = model.backproject_print(uv_ice, j=0)
        np.testing.assert_allclose(xy_blade, [[3.5, 2.0]], atol=1e-10)
        self.assertGreater(float(np.linalg.norm(xy_print - xy_blade)), 0.015)
        np.testing.assert_allclose(model.project_print(xy_print, j=0), uv_ice, atol=1e-8)

        # ground_info: far low-camera landing point (>= 36 m) gets quality='weak' and 0 < depth_trust < 0.5
        far_pt = np.array([[16.0, 6.0, 0.0]])  # > 45 m from C0[1] = [-26, -13, 1.45]
        uv_far = model.project(far_pt, j=1)
        gi = model.ground_info(uv_far, j=1)
        self.assertEqual(str(gi["quality"][0]), "weak")
        self.assertGreater(float(gi["depth_trust"][0]), 0.0)
        self.assertLess(float(gi["depth_trust"][0]), 0.5)

        # Diagnostic rinkside 2nd camera session MUST be rejected for human observations!
        with self.assertRaises(ValueError):
            ChongqingSP26CameraModel(
                C=C0[:1],
                R=R0[:1],
                focal_px=np.array([4350.0]),
                pp_px=np.array([[976.4, 524.8]]),
                k1=np.array([-0.042]),
                k2=np.array([0.014]),
                quality=np.array(["supported"]),
                flags_str=np.array([""]),
                master_f=np.array([68100], dtype=np.int64),
                master_pts=np.array([21792000], dtype=np.int64),
                effective_print_depth_m=0.04358379,
                refraction_index=1.311,
                venue=venue,
                media=media,
                sessions=(CameraSession("diag2", "side_rink_2", "fixed", "iso", (0, 1), allow_human_observations=False),),
                ids=np.array([0], dtype=np.int64),
                valid=np.array([True]),
                dissolve=np.array([False]),
                shot=np.array([0], dtype=np.int64),
                label=np.array(["side_rink_2"], dtype="<U24"),
            )

        # Autograd vs central FD
        tm = model.to_torch(self._tensor64)
        x_t = torch.tensor(pts, dtype=torch.float64, requires_grad=True)
        w = torch.tensor([[[0.7, -0.4], [1.1, 0.5]], [[-0.6, 0.9], [0.3, -0.8]]], dtype=torch.float64)
        (tm.project(x_t) * w).sum().backward()
        ag = x_t.grad.detach().numpy()
        eps = 1e-6
        fd = np.zeros_like(pts)
        for idx in np.ndindex(pts.shape):
            p_hi, p_lo = pts.copy(), pts.copy()
            p_hi[idx] += eps
            p_lo[idx] -= eps
            l_hi = float((model.project(p_hi) * w.numpy()).sum())
            l_lo = float((model.project(p_lo) * w.numpy()).sum())
            fd[idx] = (l_hi - l_lo) / (2.0 * eps)
        np.testing.assert_allclose(ag, fd, atol=1e-6, rtol=1e-6)

    def test_ankara_zf6pub_rolling_shutter_unmapped_guard_and_autograd(self) -> None:
        R0 = ptz_basis(np.array([[0.08, 0.22, -0.01, np.log(4800.0), 0.0], [0.0, 0.2, 0.0, np.log(4800.0), 0.0]]))
        rig = np.tile([0.2, -18.5, 4.6, 0.14, 0.03, 0.012, 0.28, 0.06, 0.01, -0.005], (2, 1))
        venue = VenueRevision("ank_zf6pub", "A3-2/zf6pub", "nominal 60x30", 60.0, 30.0, (8.5, 8.5, 8.5, 8.5))
        media = MediaSource("f" * 64, added_end_frames=1)
        sessions = (
            CameraSession("s0", "main", "moving", "zf6pub", (0, 1)),
            CameraSession("s1", "closeup", "closeup", "none", (1, 2)),
        )
        # Exposure j=0 is calibrated; j=1 is unmapped end-padded frame (cal_frame=-1, valid=False)
        model = AnkaraZF6PubCameraModel(
            R=R0,
            f=np.array([4850.0, np.nan]),
            k=np.array([-0.032, np.nan]),
            ex=np.array([[14.5, -11.2, 0.0018, 0.0085, 0.0004, -0.0003], [np.nan] * 6]),
            tw=np.array([[0.0025, -0.0042, 0.0008, 0.0015], [np.nan] * 4]),
            rig=rig,
            readout_s=np.array([0.01685, np.nan]),
            coverage=np.array([1, -1], dtype=np.int32),
            extrapolated=np.array([False, False]),
            cal_frame=np.array([100, -1], dtype=np.int64),
            sec=np.array([2.0, np.nan]),
            anchor_id=np.array([4907, -1], dtype=np.int64),
            venue=venue,
            media=media,
            sessions=sessions,
            ids=np.array([100, 101], dtype=np.int64),
            valid=np.array([True, False]),
            dissolve=np.array([False, False]),
            shot=np.array([0, 1], dtype=np.int64),
            label=np.array(["main", "closeup"], dtype="<U24"),
        )

        # Unmapped j=1 must have NaN center/rotation and raise on strict_valid or -1 indexing
        self.assertEqual(int(model.cal_frame[1]), -1)
        self.assertFalse(bool(model.valid[1]))
        self.assertTrue(np.all(np.isnan(model.optical_centers(1))))
        with self.assertRaises(IndexError):
            model.optical_centers(-1)
        with self.assertRaises(ValueError):
            model.project(np.zeros((1, 3)), j=1, strict_valid=True)

        # Static vs rolling-shutter moving point at non-center row
        pts = np.array([[[1.8, -4.5, 0.15], [-2.2, 5.0, 1.35]], [[0.0, 0.0, 0.5], [1.0, 1.0, 0.5]]], dtype=np.float64)
        vel = np.array([[[6.5, -1.2, 0.4], [-5.0, 2.0, -0.3]], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]], dtype=np.float64)
        uv_static = model.project(pts[0], j=0)
        uv_moving = model.project(pts[0], j=0, velocity=vel[0])
        # Non-center rows (v != 540) must shift under rolling-shutter readout * velocity
        self.assertGreater(float(np.linalg.norm(uv_moving - uv_static)), 0.05)

        # Single-pass compensation guard: passing velocity when motion_compensated=True must fail!
        with self.assertRaises(ValueError):
            model.project(pts, velocity=vel, motion_compensated=True)

        # Ray <-> static project consistency
        ray_0 = model.ray(uv_static, j=0)
        # Along `origin + t * direction`, projecting statically lands back on `uv_static`
        pts_on_ray = ray_0.origin_m + 15.0 * ray_0.direction
        np.testing.assert_allclose(model.project(pts_on_ray, j=0), uv_static, atol=1e-7)

        # Torch parity + autograd wrt BOTH x and velocity (masked by valid=[1, 0])
        tm = model.to_torch(self._tensor64)
        x_t = torch.tensor(pts, dtype=torch.float64, requires_grad=True)
        v_t = torch.tensor(vel, dtype=torch.float64, requires_grad=True)
        val_mask = torch.tensor([[1.0], [0.0]], dtype=torch.float64).unsqueeze(-1)
        w = torch.tensor([[[0.8, -0.5], [-0.3, 1.2]], [[0.9, 0.9], [0.9, 0.9]]], dtype=torch.float64)
        uv_t = tm.project(x_t, velocity=v_t)
        np.testing.assert_allclose(uv_t[0].detach().numpy(), uv_moving, atol=1e-8)
        loss = (uv_t * val_mask * w).sum()
        loss.backward()
        ag_x = x_t.grad.detach().numpy()
        ag_v = v_t.grad.detach().numpy()
        # Uncalibrated exposure j=1 contributes zero gradient
        np.testing.assert_allclose(ag_x[1], 0.0, atol=1e-12)
        np.testing.assert_allclose(ag_v[1], 0.0, atol=1e-12)

        eps = 1e-6
        fd_x = np.zeros_like(pts[0])
        fd_v = np.zeros_like(vel[0])
        for idx in np.ndindex(pts[0].shape):
            p_hi, p_lo = pts[0].copy(), pts[0].copy()
            p_hi[idx] += eps
            p_lo[idx] -= eps
            l_hi = float((model.project(p_hi, j=0, velocity=vel[0]) * w[0].numpy()).sum())
            l_lo = float((model.project(p_lo, j=0, velocity=vel[0]) * w[0].numpy()).sum())
            fd_x[idx] = (l_hi - l_lo) / (2.0 * eps)

            v_hi, v_lo = vel[0].copy(), vel[0].copy()
            v_hi[idx] += eps
            v_lo[idx] -= eps
            lv_hi = float((model.project(pts[0], j=0, velocity=v_hi) * w[0].numpy()).sum())
            lv_lo = float((model.project(pts[0], j=0, velocity=v_lo) * w[0].numpy()).sum())
            fd_v[idx] = (lv_hi - lv_lo) / (2.0 * eps)

        np.testing.assert_allclose(ag_x[0], fd_x, atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(ag_v[0], fd_v, atol=1e-6, rtol=1e-6)


class TestPipelineStepAttribution(unittest.TestCase):
    def test_phase_events_and_reconcile_step_outputs(self) -> None:
        from ice.batch import sha
        from ice.batch.pipeline import _step_depends_on, _step_output_files, _verify_completed_steps

        self.assertEqual(_step_output_files("ice.phase"), ["work/phase.npz"])
        self.assertEqual(_step_output_files("ice.flights"), ["work/flight_signal.npz"])
        self.assertEqual(
            _step_output_files("ice.events"),
            ["work/flight_signal.npz", "work/events.json", "work/motion.npz"],
        )
        self.assertIn("camera", _step_depends_on("ice.events"))
        self.assertNotIn("binding", _step_depends_on("ice.events"))
        self.assertIn("binding", _step_depends_on("ice.body"))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "work").mkdir()
            for fn, content in (
                ("work/phase.npz", b"phase-v2"),
                ("work/flight_signal.npz", b"flight-v2"),
                ("work/events.json", b'{"ok":true}'),
                ("work/motion.npz", b"motion-v2"),
                ("work/fit9.npz", b"fit9-reconciled"),
            ):
                (root / fn).write_bytes(content)

            completed = [
                {
                    "step": "ice.phase",
                    "seconds": 0.1,
                    "outputs_sha256": {"work/phase.npz": sha(root / "work/phase.npz")},
                },
                {
                    "step": "ice.events",
                    "seconds": 0.1,
                    "outputs_sha256": {
                        "work/flight_signal.npz": sha(root / "work/flight_signal.npz"),
                        "work/events.json": sha(root / "work/events.json"),
                        "work/motion.npz": sha(root / "work/motion.npz"),
                    },
                },
                {
                    "step": "ice.fit --init start9 --evidence ev8 --tag fit9 --calibrated",
                    "seconds": 0.2,
                    "outputs_sha256": {"work/fit9.npz": "0" * 64},
                },
                {
                    "step": "ice.reconcile --calibrated",
                    "seconds": 0.1,
                    "outputs_sha256": {"work/fit9.npz": sha(root / "work/fit9.npz")},
                },
            ]
            self.assertEqual(_verify_completed_steps(root, completed, None, None), 4)
            # Prefix slice before `ice.reconcile` still detects changed `work/fit9.npz` at step 2
            self.assertEqual(_verify_completed_steps(root, completed[:3], None, None), 2)
            # Tampering `work/flight_signal.npz` invalidates `ice.events` (step 1), not `ice.phase` (step 0)
            (root / "work/flight_signal.npz").write_bytes(b"tampered")
            self.assertEqual(_verify_completed_steps(root, completed, None, None), 1)


class TestRigidSegmentsAndSameBodyReuse(unittest.TestCase):
    def test_rig_fk_enforces_exact_rigid_segments_with_free_spine_and_girdle(self) -> None:
        from ice.rig import Rig
        from ice.skeleton import enforce_rigid_segments_np

        segs = {
            "femur": 0.370691656,
            "tibia": 0.348205216,
            "trunk": 0.452516259,
            "upper": 0.242437150,
            "fore": 0.214764472,
            "shoulder": 0.266331643,
            "hip": 0.171381720,
            "neck": 0.167827866,
            "ears": 0.134797370,
            "nose": 0.104618854,
            "palm": 0.087517695,
        }
        gear = {"rail": 0.2541, "ankle_up": 0.135091, "ankle_back": 0.0385975, "tip_lift": 0.006433, "tail_lift": 0.005361}
        t64 = lambda a: torch.as_tensor(a, dtype=torch.float64)
        rig = Rig(1.00595, t64, segments=segs, gear=gear, gear_scale=1.07215)

        rng = np.random.default_rng(42)
        raw_np = rng.normal(scale=0.35, size=(6, 21, 3))
        root_np = rng.normal(scale=2.0, size=(6, 3))
        raw_t = torch.tensor(raw_np, dtype=torch.float64, requires_grad=True)
        root_t = torch.tensor(root_np, dtype=torch.float64, requires_grad=True)
        x = rig(raw_t, root_t)
        loss = (x * torch.linspace(0.1, 1.3, 25, dtype=torch.float64)[None, :, None]).sum() + rig.lengths()
        loss.backward()
        self.assertTrue(torch.isfinite(raw_t.grad).all())

        X = x.detach().numpy()
        ear_mid = 0.5 * (X[:, 3] + X[:, 4])
        sh_mid = 0.5 * (X[:, 5] + X[:, 6])
        hip_mid = 0.5 * (X[:, 11] + X[:, 12])
        for name, a, b in (
            ("femur", X[:, 11:13], X[:, 13:15]),
            ("tibia", X[:, 13:15], X[:, 15:17]),
            ("upper", X[:, 5:7], X[:, 7:9]),
            ("fore", X[:, 7:9], X[:, 9:11]),
            ("palm", X[:, 9:11], X[:, 23:25]),
            ("hip", X[:, 11], X[:, 12]),
            ("shoulder", X[:, 5], X[:, 6]),
            ("ears", X[:, 3], X[:, 4]),
            ("nose", X[:, 0], ear_mid),
        ):
            d = np.linalg.norm(a - b, axis=-1)
            np.testing.assert_allclose(d, segs[name], atol=1e-14, rtol=0.0)
        # Physiological spine and neck remain free to vary across frames
        self.assertGreater(np.ptp(np.linalg.norm(sh_mid - hip_mid, axis=-1)), 0.05)
        self.assertGreater(np.ptp(np.linalg.norm(ear_mid - sh_mid, axis=-1)), 0.05)

        # NumPy projection helper matches exact rigid lengths too
        X_noisy = X + rng.normal(scale=0.04, size=X.shape)
        X_proj = enforce_rigid_segments_np(X_noisy, segs, scale=1.00595)
        np.testing.assert_allclose(np.linalg.norm(X_proj[:, 13:15] - X_proj[:, 15:17], axis=-1), segs["tibia"], atol=1e-14)
        np.testing.assert_allclose(np.linalg.norm(X_proj[:, 0] - 0.5 * (X_proj[:, 3] + X_proj[:, 4]), axis=-1), segs["nose"], atol=1e-14)

    def test_bind_new_program_same_body_and_block_unbound_known_athlete(self) -> None:
        from ice.binding import MissingProfileError, bind_program_to_existing_athlete, load_project_binding

        reg = _make_synthetic_registry()
        # Bind a second same-period program at confirmed event `evt_2026` reusing existing BodyRevision
        reg2, b_new = bind_program_to_existing_athlete(
            reg,
            program_key="prog_alpha_fs",
            athlete_id="ath_01",
            event_id="evt_2026",
            segment_id="women_fs",
            relative_results="events/evt_2026/women_fs/prog_alpha_fs",
            delivery_clip_sha256="c" * 64,
            hz=50.0,
            gear_revision_id="gear_ath_01_fs_v1",
            gear_scale=1.05,
            gear_m={"rail": 0.250, "ankle_up": 0.133, "ankle_back": 0.038, "tip_lift": 0.006, "tail_lift": 0.005},
            rocker_5pt_local_m={
                "tail": [-0.125, 0.005],
                "rear": [-0.070, 0.001],
                "mid": [0.0, 0.0],
                "fore": [0.068, 0.001],
                "pick": [0.125, 0.006],
            },
            boot_sections_m=[[0.042, 0.031, 0.053, 0.060]],
            appearance_id="app_prog_alpha_fs",
            appearance_fields={"cover_mode": "uncovered_boot", "exterior_color": "white"},
        )
        self.assertEqual(len(reg2["body_revisions"]), 1)
        self.assertEqual(b_new.body_revision_id, "body_ath_01_r1")
        self.assertEqual(b_new.body_geometry_hash, reg["body_revisions"]["body_ath_01_r1"]["body_geometry_hash"])

        # Out-of-window event when program_date is unknown must fail (no cross-period growth guessing)
        with self.assertRaises(MissingProfileError):
            bind_program_to_existing_athlete(
                reg,
                program_key="prog_future",
                athlete_id="ath_01",
                event_id="unconfirmed_event_2027",
                segment_id="women_sp",
                relative_results="events/unconfirmed_event_2027/women_sp/prog_future",
                delivery_clip_sha256="e" * 64,
                hz=50.0,
                gear_revision_id="gear_ath_01_r1",
                appearance_id="app_prog_future",
                appearance_fields={"cover_mode": "uncovered_boot", "exterior_color": "white"},
            )

        # Unbound project for known athlete `ath_01` must fail instead of falling back to `ice/body.py`
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp)
            reg_path = pdir / "reg.json"
            reg_path.write_text(json.dumps(reg2), encoding="utf-8")
            (pdir / "ice-project.json").write_text(
                json.dumps({"schema": 1, "recipe": "venue", "entity_registry": reg_path.as_posix(), "source_sha256": "f" * 64}),
                encoding="utf-8",
            )
            (pdir / "meta.json").write_text(json.dumps({"athlete_id": "ath_01"}), encoding="utf-8")
            with self.assertRaises(MissingProfileError):
                load_project_binding(pdir, require=False)


if __name__ == "__main__":
    unittest.main()
