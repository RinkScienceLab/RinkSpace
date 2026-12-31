"""Offline synthetic regression tests for research package reading and verification."""
from __future__ import annotations

import csv
import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from examples.analyze import analyze
from tests import dataset, scene


def _sha256(path: Path) -> str:
    with path.open('rb') as fh:
        return hashlib.file_digest(fh, 'sha256').hexdigest()


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf8', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf8')


def _make_base_results(root: Path) -> tuple[dict, dict, dict, dict[str, np.ndarray], list[str]]:
    """Create a self-consistent 6-frame / 5-exposure / 5-capture synthetic v2 export."""
    root.mkdir(parents=True, exist_ok=True)
    # 6 source frames at 30 fps with 1 repeat at f=1 -> J=5 exposures -> U=5 capture instants at 25 Hz.
    F, J, U = 6, 5, 5
    hz = 25.0
    fps = 30.0
    pts = np.arange(F, dtype=np.float64) / fps
    repeat = np.array([False, True, False, False, False, False])
    source_flags = np.where(repeat, 4096, 0).astype(np.int32)
    source_to_view = np.array([0, 0, 1, 2, 3, 4], dtype=np.int32)
    view_to_source = np.array([0, 2, 3, 4, 5], dtype=np.int32)
    view_to_capture = np.arange(J, dtype=np.int32)
    primary_source = view_to_source.copy()
    time_u = np.arange(U, dtype=np.float64) / hz

    view_count = np.ones(U, dtype=np.int32)
    camera_count = np.ones(U, dtype=np.int32)
    capture_ok = np.ones(U, dtype=bool)
    pose_available = np.ones(U, dtype=bool)
    capture_flags = np.zeros(U, dtype=np.int32)
    camera_ok = np.ones(J, dtype=bool)
    camera_name = np.array(['main'] * J, dtype='<U24')
    shot = np.zeros(J, dtype=np.int32)

    # Simple standing skater translating along +X at 2.0 m/s.
    point_names = [
        'nose', 'L_eye', 'R_eye', 'L_ear', 'R_ear', 'L_shoulder', 'R_shoulder',
        'L_elbow', 'R_elbow', 'L_wrist', 'R_wrist', 'L_hip', 'R_hip',
        'L_knee', 'R_knee', 'L_ankle', 'R_ankle', 'L_toe_in', 'L_toe_out',
        'L_heel', 'R_toe_in', 'R_toe_out', 'R_heel', 'L_palm', 'R_palm',
    ]
    finger_names = ['wrist'] + [f'{n}{k}' for n in ('thumb', 'index', 'middle', 'ring', 'little') for k in range(1, 5)]
    weights = np.array(
        [0., 0., 0., .041, .041, .1025, .1025, .022, .022, .014, .014, .1775, .1775, .088, .088, .055, .055],
        dtype=np.float64,
    )
    x_pos = 2.0 * time_u
    base_body = np.zeros((25, 3), dtype=np.float64)
    base_body[0] = [0.10, 0.0, 1.46]
    base_body[1:3] = [[0.08, 0.03, 1.48], [0.08, -0.03, 1.48]]
    base_body[3:5] = [[0.0, 0.07, 1.46], [0.0, -0.07, 1.46]]
    base_body[5:7] = [[0.0, 0.16, 1.30], [0.0, -0.16, 1.30]]
    base_body[7:9] = [[0.02, 0.22, 1.04], [0.02, -0.22, 1.04]]
    base_body[9:11] = [[0.06, 0.26, 0.80], [0.06, -0.26, 0.80]]
    base_body[11:13] = [[0.0, 0.09, 0.88], [0.0, -0.09, 0.88]]
    base_body[13:15] = [[0.02, 0.09, 0.50], [0.02, -0.09, 0.50]]
    base_body[15:17] = [[0.0, 0.09, 0.135], [0.0, -0.09, 0.135]]
    base_body[17:20] = [[0.09, 0.07, 0.06], [0.09, 0.11, 0.06], [-0.05, 0.09, 0.06]]
    base_body[20:23] = [[0.09, -0.11, 0.06], [0.09, -0.07, 0.06], [-0.05, -0.09, 0.06]]
    base_body[23:25] = [[0.09, 0.28, 0.74], [0.09, -0.28, 0.74]]

    body = (base_body[None, :, :] + np.stack([x_pos, np.zeros(U), np.zeros(U)], axis=-1)[:, None, :]).astype(np.float32)
    centre = np.einsum('nki,k->ni', body[:, :17].astype(np.float64), weights).astype(np.float32)
    hand = np.repeat(body[:, 9:11, None, :], 21, axis=2).astype(np.float32)
    hand[:, :, 9, :] = body[:, 23:25, :]
    for k in range(1, 21):
        if k != 9:
            hand[:, :, k, 0] += 0.01 * ((k % 4) + 1)
            hand[:, :, k, 2] += 0.01

    dims_boot = dict(rail=0.24, ankle_up=0.13, ankle_back=0.035, tip_lift=0.006, tail_lift=0.005)
    sections = [
        [0.044, 0.032, 0.055, 0.060],
        [0.058, 0.040, 0.080, 0.044],
        [0.095, 0.043, 0.088, -0.004],
    ]
    forward = np.broadcast_to(np.array([1.0, 0.0, 0.0], dtype=np.float32), (U, 2, 3)).copy()
    up = np.broadcast_to(np.array([0.0, 0.0, 1.0], dtype=np.float32), (U, 2, 3)).copy()
    mid = body[:, 15:17].astype(np.float64) + dims_boot['ankle_back'] * forward - dims_boot['ankle_up'] * up
    tail = mid - 0.5 * dims_boot['rail'] * forward + dims_boot['tail_lift'] * up
    rear = mid - 0.065 * forward + 0.001 * up
    fore = mid + 0.065 * forward + 0.001 * up
    pick = mid + 0.5 * dims_boot['rail'] * forward + dims_boot['tip_lift'] * up
    rocker = np.stack([tail, rear, mid, fore, pick], axis=2).astype(np.float32)
    blade = np.stack([tail, pick], axis=2).astype(np.float32)

    trajectory = centre[:, :2].copy()
    traj64 = trajectory.astype(np.float64)
    velocity = (np.gradient(traj64, axis=0) * hz).astype(np.float32)
    speed = np.linalg.norm(velocity.astype(np.float64), axis=1).astype(np.float32)
    ds = np.r_[0.0, np.linalg.norm(np.diff(traj64, axis=0), axis=1)]
    distance = np.cumsum(ds).astype(np.float32)
    acceleration = np.zeros((U, 2), dtype=np.float32)
    blade_velocity = np.broadcast_to(np.array([2.0, 0.0, 0.0], dtype=np.float32), (U, 2, 3)).copy()

    # Legacy PTZ camera looking along +Y from (0, -20, 4).
    cam_C = np.tile(np.array([0.0, -20.0, 4.0], dtype=np.float64), (J, 1))
    cam_R = np.tile(np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64), (J, 1, 1))
    cam_f = np.full(J, 1500.0, dtype=np.float64)
    cam_k = np.zeros(J, dtype=np.float64)
    pp = np.array([960.0, 540.0], dtype=np.float64)

    def _proj(arr_u: np.ndarray) -> np.ndarray:
        w = arr_u[view_to_capture].reshape(J, -1, 3).astype(np.float64)
        rel = w - cam_C[:, None, :]
        pc = np.einsum('nij,npj->npi', cam_R, rel)
        uv = (pc[..., :2] / pc[..., 2:]) * cam_f[:, None, None] + pp
        return uv.astype(np.float32).reshape((J,) + arr_u.shape[1:-1] + (2,))

    body_uv = _proj(body)
    hand_uv = _proj(hand)
    blade_uv = _proj(blade)
    image_obs = body_uv.copy()
    image_weight = np.full((J, 25), 0.9, dtype=np.float32)

    contact = np.tile(np.array([[True, False]]), (U, 1))
    edge = np.tile(np.array([[1, 0]], dtype=np.int32), (U, 1))
    support = np.ones(U, dtype=np.int32)
    phase = np.ones(U, dtype=np.int32)

    arrays = dict(
        pts=pts,
        repeat=repeat,
        source_to_view=source_to_view,
        source_flags=source_flags,
        view_to_source=view_to_source,
        view_to_capture=view_to_capture,
        camera_name=camera_name,
        shot=shot,
        camera_ok=camera_ok,
        camera_centre=cam_C,
        camera_R=cam_R,
        camera_focal=cam_f,
        camera_distortion=cam_k,
        body_uv=body_uv,
        hand_uv=hand_uv,
        blade_uv=blade_uv,
        image_observation=image_obs,
        image_weight=image_weight,
        view_count=view_count,
        camera_count=camera_count,
        pose_available=pose_available,
        primary_source=primary_source,
        time=time_u,
        capture_flags=capture_flags,
        capture_ok=capture_ok,
        body=body,
        hand=hand,
        centre=centre,
        forward=forward,
        up=up,
        rocker=rocker,
        blade=blade,
        blade_velocity=blade_velocity,
        contact_index=np.tile(np.array([[0.95, 0.05]], dtype=np.float32), (U, 1)),
        edge_index=np.tile(np.array([[0.90, 0.10]], dtype=np.float32), (U, 1)),
        contact=contact,
        edge=edge,
        phase=phase,
        support=support,
        axis_foot=np.zeros(U, dtype=np.int32),
        knee_ice=np.zeros((U, 2), dtype=bool),
        roll=np.tile(np.array([[10.0, 0.0]], dtype=np.float32), (U, 1)),
        pitch=np.zeros((U, 2), dtype=np.float32),
        heading=np.zeros((U, 2), dtype=np.float32),
        knee=np.tile(np.array([[12.5, 18.0]], dtype=np.float32), (U, 1)),
        speed=speed,
        distance=distance,
        trajectory=trajectory,
        velocity=velocity,
        acceleration=acceleration,
        yaw_unwrapped=np.zeros(U, dtype=np.float32),
        rps=np.zeros(U, dtype=np.float32),
        clearance=np.tile(np.array([[0.005, 0.05]], dtype=np.float32), (U, 1)),
    )
    np.savez(root / 'pose.npz', **arrays)

    axis_map = {
        'pts': 'f', 'repeat': 'f', 'source_to_view': 'f', 'source_flags': 'f',
        'view_to_source': 'j', 'view_to_capture': 'j', 'camera_name': 'j', 'shot': 'j',
        'camera_ok': 'j', 'camera_centre': 'j xyz', 'camera_R': 'j a b', 'camera_focal': 'j',
        'camera_distortion': 'j', 'body_uv': 'j p uv', 'hand_uv': 'j s f uv',
        'blade_uv': 'j s tp uv', 'image_observation': 'j p uv', 'image_weight': 'j p',
    }
    mask_u = {
        'speed', 'trajectory', 'distance', 'velocity', 'acceleration', 'blade_velocity',
        'roll', 'pitch', 'heading', 'knee', 'yaw_unwrapped', 'rps', 'contact_index', 'edge_index',
    }
    mask_vis = {'body', 'hand', 'centre', 'forward', 'up', 'rocker', 'blade', 'clearance'}
    mask_cam = {'camera_centre', 'camera_R', 'camera_focal', 'camera_distortion', 'blade_uv'}
    schema_arrays = {}
    for k, arr in arrays.items():
        spec = dict(axes=axis_map.get(k, 'u'), shape=list(arr.shape), dtype=str(arr.dtype))
        if k in mask_u:
            spec['mask'] = 'capture_ok'
        elif k in mask_vis:
            spec['mask'] = 'pose_available'
        elif k in mask_cam:
            spec['mask'] = 'camera_ok'
        schema_arrays[k] = spec

    clip_sha = 'a' * 64
    disp_win = dict(
        clip_sha256=clip_sha,
        clip_frames=[0, F - 1],
        source_frames=[100, 100 + F - 1],
        u=[0, U - 1],
        u_display_start=0,
        u_display_end=U - 1,
        first_motion_u=0,
        finish_u=U - 1,
        continuations=[],
    )
    schema = dict(
        version=2,
        source_sha256=clip_sha,
        uniform_hz=hz,
        display_window=disp_win,
        rink_length_width_radius_m=[60.0, 30.0, 8.5],
        wall_top_m=1.1,
        camera_principal_px=[960.0, 540.0],
        camera_model=dict(
            kind='legacy_ptz',
            media=dict(source_frame_interval=[100, 100 + F]),
        ),
        body_centre_weights=weights.tolist(),
        boot_dimensions_m=dims_boot,
        boot_sections_m=dict(sections=sections),
        gap_lift_m={},
        interpolation='grid',
        support=['unknown', 'L', 'R', 'both', 'flight', 'L_knee', 'R_knee', 'both_knees', 'hands', 'seated'],
        support_zh=['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'],
        edge=['n/a', 'outside', 'inside', 'near_flat', 'toe', 'unclear', 'lifted', 'heel'],
        dimensions=dict(point=point_names, side=['L', 'R'], finger=finger_names),
        entity_binding=dict(programme_id='synthetic-prog-2026-sp'),
        arrays=schema_arrays,
    )
    sp_vals = speed.astype(float)
    pcts = np.percentile(sp_vals, [50, 90, 95, 99]).tolist()
    zero_stat = dict(n=J * 17, median=0.0, p90=0.0, p95=0.0, p99=0.0)
    summary = dict(
        programme='synthetic-prog-2026-sp',
        body_scale=1.0,
        source=dict(fps=fps, sha256=clip_sha, master_sha256='b' * 64),
        display_window=disp_win,
        rink_length_width_radius_m=[60.0, 30.0, 8.5],
        wall_top_m=1.1,
        camera_model=schema['camera_model'],
        metrics=dict(
            source_frames=F,
            effective_samples=J,
            capture_instants=U,
            rate_hz=hz,
            missing_capture_instants=[],
            continued_instants=0,
            metric_observed=U,
            duration_metric_s=(U - 1) / hz,
            horizontal_path_m=float(distance[-1]),
            speed_mean_mps=float(distance[-1] / ((U - 1) / hz)),
            peak_speed_mps=float(sp_vals.max()),
            speed_mps=dict(n=U, median=pcts[0], p90=pcts[1], p95=pcts[2], p99=pcts[3]),
            source_view_errors_px=zero_stat,
            view_diagnostics=dict(main=dict(image_fit_residual_px=zero_stat)),
        ),
    )
    events = dict(
        flights=[],
        spins=[],
        glides=[],
        steps=dict(
            sequence=dict(
                u0=0, u1=U - 1, u=2, start_frame=0, end_frame=F - 1, focus_frame=3,
                start_pts_s=float(pts[0]), end_pts_s=float(pts[-1]), focus_pts_s=float(pts[3]),
                duration_s=(U - 1) / hz, category='sequence', code='StSq',
            ),
            candidates=[
                dict(
                    id='S1', u0=1, u1=3, u=2, start_frame=2, end_frame=4, focus_frame=3,
                    start_pts_s=float(pts[2]), end_pts_s=float(pts[4]), focus_pts_s=float(pts[3]),
                    duration_s=2.0 / hz, category='turn',
                )
            ],
        ),
    )

    _write_csv(
        root / 'source_frames.csv',
        ['f', 'j', 'u', 'pts_s', 'repeat', 'speed_mps', 'centre_x_m'],
        [
            dict(
                f=fi, j=int(source_to_view[fi]), u=int(view_to_capture[source_to_view[fi]]),
                pts_s=f'{pts[fi]:.8f}', repeat=int(repeat[fi]),
                speed_mps=f'{speed[view_to_capture[source_to_view[fi]]]:.6f}',
                centre_x_m=f'{centre[view_to_capture[source_to_view[fi]], 0]:.6f}',
            )
            for fi in range(F)
        ],
    )
    _write_csv(
        root / 'cameras.csv',
        ['j'],
        [dict(j=ji) for ji in range(J)],
    )
    _write_csv(
        root / 'capture.csv',
        ['u', 'primary_f', 'interpolated', 'camera_count', 'continued', 'speed_mps', 'centre_x_m'],
        [
            dict(
                u=ui, primary_f=int(primary_source[ui]), interpolated=0, camera_count=1,
                continued=0, speed_mps=f'{speed[ui]:.6f}', centre_x_m=f'{centre[ui, 0]:.6f}',
            )
            for ui in range(U)
        ],
    )
    _write_csv(root / 'body.csv', ['u'], [dict(u=ui) for ui in range(U)])
    _write_csv(
        root / 'hands.csv',
        ['u', 'side', 'hand_index', 'wrist_x_m', 'middle1_y_m'],
        [
            dict(
                u=ui, side='LR'[si], hand_index='0.9',
                wrist_x_m=f'{hand[ui, si, 0, 0]:.6f}',
                middle1_y_m=f'{hand[ui, si, 9, 1]:.6f}',
            )
            for ui in range(U)
            for si in range(2)
        ],
    )
    _write_csv(
        root / 'skates.csv',
        ['u', 'side', 'roll_out_deg', 'edge'],
        [
            dict(u=ui, side='LR'[si], roll_out_deg=f'{arrays["roll"][ui, si]:.4f}', edge=schema['edge'][edge[ui, si]])
            for ui in range(U)
            for si in range(2)
        ],
    )
    _write_csv(root / 'jumps.csv', ['code'], [])
    _write_csv(root / 'spins.csv', ['code'], [])
    _write_csv(root / 'glides.csv', ['u0'], [])
    _write_csv(root / 'steps.csv', ['id'], [dict(id='S1')])

    # TRC + markers.json
    markers = ['centre', 'hip_centre', 'shoulder_mid'] + point_names
    for si, pfx in enumerate(('L', 'R')):
        for k, fn in enumerate(finger_names):
            if fn not in ('wrist', 'middle1'):
                markers.append(f'{pfx}_{fn}')
        for rname in ('tail', 'rear_rocker', 'mid_rail', 'fore_rocker', 'pick'):
            markers.append(f'{pfx}_{rname}')

    pts_map = {nm: body[:, idx].astype(float) for idx, nm in enumerate(point_names)}
    pts_map['centre'] = centre.astype(float)
    pts_map['hip_centre'] = 0.5 * (pts_map['L_hip'] + pts_map['R_hip'])
    pts_map['shoulder_mid'] = 0.5 * (pts_map['L_shoulder'] + pts_map['R_shoulder'])
    for si, pfx in enumerate(('L', 'R')):
        for k, fn in enumerate(finger_names):
            if fn not in ('wrist', 'middle1'):
                pts_map[f'{pfx}_{fn}'] = hand[:, si, k].astype(float)
        for k, rname in enumerate(('tail', 'rear_rocker', 'mid_rail', 'fore_rocker', 'pick')):
            pts_map[f'{pfx}_{rname}'] = rocker[:, si, k].astype(float)
    trc_xyz = np.stack([pts_map[m] for m in markers], axis=1)

    trc_lines = [
        'PathFileType\t4\t(X/Y/Z)\tmotion.trc',
        'DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\tOrigDataStartFrame\tOrigNumFrames',
        f'{hz}\t{hz}\t{U}\t{len(markers)}\tm\t{hz}\t1\t{U}',
        'Frame#\tTime\t' + '\t'.join(s for nm in markers for s in (nm, '', '')),
        '\t\t' + '\t'.join(f'{ax}{i + 1}' for i in range(len(markers)) for ax in 'XYZ'),
        '',
    ]
    for ui in range(U):
        vals = '\t'.join(f'{v:.6f}' for v in trc_xyz[ui].flat)
        trc_lines.append(f'{ui + 1}\t{ui / hz:.8f}\t{vals}')
    (root / 'motion.trc').write_text('\n'.join(trc_lines) + '\n', encoding='ascii')

    _write_json(
        root / 'markers.json',
        dict(
            first_u=0, last_u=U - 1, rows=U, missing_rows=[], non_metric_rows=[], closeup_rows=[],
            display_window=disp_win, markers=markers, rate_hz=hz, trc_units='m', frame_number_origin=1,
        ),
    )

    # Edge observability
    eo_rows = []
    for ji in range(J):
        for si, side in enumerate(('L', 'R')):
            ui = int(view_to_capture[ji])
            is_cls = int(edge[ui, si] in (1, 2))
            row = dict(j=ji, u=ui, source_frame=int(view_to_source[ji]), side=side, classified=is_cls)
            for lm_idx, lm in enumerate(('tail', 'pick', 'boot', 'ankle')):
                if is_cls:
                    uv0 = blade_uv[ji, si, lm_idx] if lm in ('tail', 'pick') else body_uv[ji, 15 + si]
                    uv1 = uv0 + np.array([4.0, 0.0], dtype=np.float32)
                    row[f'{lm}_original_x_px'] = f'{float(uv0[0]):.6f}'
                    row[f'{lm}_original_y_px'] = f'{float(uv0[1]):.6f}'
                    row[f'{lm}_mirror_x_px'] = f'{float(uv1[0]):.6f}'
                    row[f'{lm}_mirror_y_px'] = f'{float(uv1[1]):.6f}'
                    row[f'{lm}_shift_px'] = '4.000000'
                else:
                    for k in ('original_x_px', 'original_y_px', 'mirror_x_px', 'mirror_y_px', 'shift_px'):
                        row[f'{lm}_{k}'] = ''
            row['steeldiff_px'] = '4.000000' if is_cls else ''
            eo_rows.append(row)
    _write_csv(root / 'edge_observability.csv', list(eo_rows[0].keys()), eo_rows)
    _write_json(root / 'validation/edge_observability.json', dict(view_foot_rows=J))

    _write_json(root / 'schema.json', schema)
    _write_json(root / 'summary.json', summary)
    _write_json(root / 'events.json', events)
    return schema, summary, events, arrays, markers


def _baseline_selection_rows(U: int, hz: float, primary_source: np.ndarray) -> list[dict]:
    rows = []
    for ui in range(U):
        row = dict(
            u=ui,
            seconds=f'{ui / hz:.6f}',
            primary_source=int(primary_source[ui]),
            flags=0,
            camera_count=1,
            observed=1,
            single_view_clear_of_cut=1,
            full_velocity_window=int(ui == 2),
            pose_screen=1,
            velocity_screen=int(ui == 2),
            reviewed_support=0,
        )
        for side in ('L', 'R'):
            cls = int(side == 'L')
            for nm in (
                'foot_screen', 'steady_contact', 'boot_evidence', 'ankle_evidence',
                'boot_prefers_fit', 'ankle_prefers_fit', 'shift_gt_residual',
                'forward_stable', 'edge_evidence', 'stress_stable', 'edge_screen', 'glide_screen',
            ):
                row[f'{side}_{nm}'] = 0
            row[f'{side}_classified'] = cls
        rows.append(row)
    return rows


def _baseline_selection_def(clip_sha: str, U: int) -> dict:
    return dict(
        sha256=clip_sha,
        derivative_radius_samples=2,
        stance_radius_samples=1,
        stress_available=False,
        usage='Synthetic baseline screen.',
        single_view_clear_of_cut='1',
        velocity_screen='1',
        pose_screen='1',
        foot_screen='1',
        steady_contact='1',
        edge_evidence='1',
        edge_screen='1',
        glide_screen='1',
        summary=dict(
            observed=U, pose=U, whole_speed_window=1, velocity=1,
            classified=U, foot=0, steady_contact=0, edge_evidence=0,
            edge_screen=0, glide_screen=0, glide_outside=0, glide_inside=0,
            glide_without_explicit_support=0,
        ),
    )


def _build_rotating_parent_glb(folder: Path, markers: list[str], arrays: dict, schema: dict) -> None:
    """Write a minimal valid motion.glb + scene.json whose Tracked athlete parent rotates around Y."""
    # Read TRC coordinates back so world transforms match TRC within float32 precision.
    trc_rows = (folder / 'motion.trc').read_text(encoding='ascii').splitlines()[6:]
    xyz = np.array([[float(v) for v in r.split('\t')[2:]] for r in trc_rows], dtype=np.float64).reshape(len(trc_rows), -1, 3)
    n = len(xyz)
    hz = float(schema['uniform_hz'])
    times = (np.arange(n, dtype=np.float32) / hz).astype(np.float64)
    cloud = xyz[:, :, [0, 2, 1]] * np.array([1.0, 1.0, -1.0])

    # Non-trivial animated yaw rotation on Tracked athlete across all samples!
    angles = np.linspace(0.0, 1.2, n)
    pq = np.column_stack([np.zeros(n), np.sin(0.5 * angles), np.zeros(n), np.cos(0.5 * angles)])
    pq_inv = scene.qconj(pq)
    pt = cloud[:, 0]

    buf = bytearray()
    buffer_views = []
    accessors = []

    def push_acc(arr: np.ndarray) -> int:
        a = np.ascontiguousarray(arr, dtype='<f4')
        off = len(buf)
        buf.extend(a.tobytes())
        bv_idx = len(buffer_views)
        buffer_views.append(dict(buffer=0, byteOffset=off, byteLength=a.nbytes))
        acc_idx = len(accessors)
        typ = 'SCALAR' if a.ndim == 1 else f'VEC{a.shape[-1]}'
        accessors.append(dict(bufferView=bv_idx, componentType=5126, count=len(a), type=typ))
        return acc_idx

    t_acc = push_acc(times)
    nodes = []
    samplers = []
    channels = []

    def anim(node_idx: int, path: str, vals: np.ndarray, interp: str = 'LINEAR') -> None:
        s_idx = len(samplers)
        samplers.append(dict(input=t_acc, output=push_acc(vals), interpolation=interp))
        channels.append(dict(sampler=s_idx, target=dict(node=node_idx, path=path)))

    parent_idx = 0
    nodes.append(dict(name='Tracked athlete', children=[], scale=[1.0, 1.0, 1.0]))
    anim(parent_idx, 'translation', pt)
    anim(parent_idx, 'rotation', pq)

    P = {nm: cloud[:, k] for k, nm in enumerate(markers)}
    for k, nm in enumerate(markers):
        c_idx = len(nodes)
        nodes[parent_idx]['children'].append(c_idx)
        local_t = scene.rotated(pq_inv, P[nm] - pt)
        nodes.append(dict(name=nm, extras=dict(markerIndex=k)))
        anim(c_idx, 'translation', local_t)

    # One segment link (L_hip -> L_knee) in parent-local coordinates
    seg_idx = len(nodes)
    nodes[parent_idx]['children'].append(seg_idx)
    vec_w = P['L_knee'] - P['L_hip']
    seg_len = np.linalg.norm(vec_w, axis=1)
    y_w = vec_w / seg_len[:, None]
    # Since y_w = [~0.05, -1, 0], build orthonormal world frame with column 1 = y_w
    z_w = np.broadcast_to(np.array([0.0, 0.0, 1.0]), y_w.shape).copy()
    x_w = np.cross(y_w, z_w)
    x_w /= np.linalg.norm(x_w, axis=1, keepdims=True)
    z_w = np.cross(x_w, y_w)
    # Quaternion from rotation matrix [x_w, y_w, z_w]
    wq_seg = np.zeros((n, 4))
    for i in range(n):
        M = np.column_stack([x_w[i], y_w[i], z_w[i]])
        tr = np.trace(M)
        S = np.sqrt(tr + 1.0) * 2.0
        wq_seg[i] = [(M[2, 1] - M[1, 2]) / S, (M[0, 2] - M[2, 0]) / S, (M[1, 0] - M[0, 1]) / S, 0.25 * S]
    lq_seg = scene.qmul(pq_inv, wq_seg)
    lt_seg = scene.rotated(pq_inv, P['L_hip'] - pt)
    nodes.append(dict(name='L_hip to L_knee', extras=dict(segment=['L_hip', 'L_knee'])))
    anim(seg_idx, 'translation', lt_seg)
    anim(seg_idx, 'rotation', lq_seg)
    anim(seg_idx, 'scale', np.column_stack([np.full(n, 0.03), seg_len, np.full(n, 0.03)]))

    # Shoe and cuff meshes (with exact 5 rocker contact vertices in shoe local X-forward, Y-up, Z-right)
    # In our fixture, forward=[1,0,0], up=[0,1,0] in glTF space -> world shoe rotation = identity -> local = pq_inv!
    shoe_verts = np.array(
        [
            [-0.12, 0.005, 0.0],
            [-0.065, 0.001, 0.0],
            [0.0, 0.0, 0.0],
            [0.065, 0.001, 0.0],
            [0.12, 0.006, 0.0],
            [0.0, 0.04, 0.02],
        ],
        dtype=np.float64,
    )
    cuff_verts = np.array([[0.0, 0.02, 0.02], [0.0, 0.08, -0.02]], dtype=np.float64)
    meshes = [
        dict(name='skate', primitives=[dict(attributes=dict(POSITION=push_acc(shoe_verts)))]),
        dict(name='cuff', primitives=[dict(attributes=dict(POSITION=push_acc(cuff_verts)))]),
    ]

    for leg, side in enumerate(('L', 'R')):
        sh_idx = len(nodes)
        nodes[parent_idx]['children'].append(sh_idx)
        nodes.append(dict(name=f'{side}_shoe', mesh=0, scale=[1.0, 1.0, 1.0]))
        lt_shoe = scene.rotated(pq_inv, P[f'{side}_mid_rail'] - pt)
        # Exercise CUBICSPLINE translation under rotating parent on L_shoe!
        if side == 'L':
            dt = np.diff(times)[:, None]
            spd = np.diff(lt_shoe, axis=0) / dt
            keys = np.zeros((n, 3, 3), dtype=np.float64)
            keys[:, 1] = lt_shoe
            lift = np.full((n - 1, 1), 0.0004)
            extra = np.hstack([np.zeros((n - 1, 1)), lift / dt, np.zeros((n - 1, 1))])
            keys[:-1, 2] = spd + extra
            keys[1:, 0] = spd - extra
            anim(sh_idx, 'translation', keys.reshape(3 * n, 3), interp='CUBICSPLINE')
        else:
            anim(sh_idx, 'translation', lt_shoe)
        anim(sh_idx, 'rotation', pq_inv)

        cf_idx = len(nodes)
        nodes[parent_idx]['children'].append(cf_idx)
        nodes.append(dict(name=f'{side}_cuff', mesh=1, scale=[1.0, 1.0, 1.0]))
        shin_vec = P[f'{side}_knee'] - P[f'{side}_ankle']
        shin_y = shin_vec / np.linalg.norm(shin_vec, axis=1, keepdims=True)
        sz = np.broadcast_to(np.array([0.0, 0.0, 1.0]), shin_y.shape).copy()
        sx = np.cross(shin_y, sz)
        sx /= np.linalg.norm(sx, axis=1, keepdims=True)
        sz = np.cross(sx, shin_y)
        wq_cuff = np.zeros((n, 4))
        for i in range(n):
            M = np.column_stack([sx[i], shin_y[i], sz[i]])
            tr = np.trace(M)
            S = np.sqrt(tr + 1.0) * 2.0
            wq_cuff[i] = [(M[2, 1] - M[1, 2]) / S, (M[0, 2] - M[2, 0]) / S, (M[1, 0] - M[0, 1]) / S, 0.25 * S]
        anim(cf_idx, 'translation', scene.rotated(pq_inv, P[f'{side}_ankle'] - pt))
        anim(cf_idx, 'rotation', scene.qmul(pq_inv, wq_cuff))

    # Head orientation node
    ear = 0.5 * (P['L_ear'] + P['R_ear'])
    # nose=[0.10, 1.46, 0], L_ear=[0, 1.46, -0.07], R_ear=[0, 1.46, +0.07] -> normal = +Y = [0, 1, 0]
    head_idx = len(nodes)
    nodes[parent_idx]['children'].append(head_idx)
    nodes.append(dict(name='Head orientation', scale=[0.064, 0.120, 0.080]))
    anim(head_idx, 'translation', scene.rotated(pq_inv, ear - pt))
    anim(head_idx, 'rotation', pq_inv)

    # Follow and Overview cameras looking along -Z from z=+18 m
    cameras = [
        dict(name='Follow', type='perspective', perspective=dict(yfov=0.9, znear=0.05, zfar=190.0, aspectRatio=16 / 9)),
        dict(name='Overview', type='perspective', perspective=dict(yfov=0.9, znear=0.05, zfar=190.0, aspectRatio=16 / 9)),
    ]
    f_cam_idx = len(nodes)
    nodes.append(dict(name='Follow', camera=0, translation=[0.1, 1.0, 12.0], rotation=[0.0, 0.0, 0.0, 1.0]))
    o_cam_idx = len(nodes)
    nodes.append(dict(name='Overview', camera=1, translation=[0.1, 1.0, 15.0], rotation=[0.0, 0.0, 0.0, 1.0]))

    extras = dict(
        source_sha256=schema['source_sha256'],
        display_window=schema['display_window'],
        wall_top_m=schema['wall_top_m'],
        rink_length_width_radius_m=schema['rink_length_width_radius_m'],
    )
    gltf = dict(
        asset=dict(version='2.0', extras=extras),
        scene=0,
        scenes=[dict(name='Synthetic scene', nodes=[parent_idx, f_cam_idx, o_cam_idx])],
        nodes=nodes,
        meshes=meshes,
        cameras=cameras,
        animations=[dict(samplers=samplers, channels=channels)],
        buffers=[dict(byteLength=len(buf))],
        bufferViews=buffer_views,
        accessors=accessors,
    )
    hdr = json.dumps(gltf, separators=(',', ':')).encode('utf8')
    hdr += b' ' * ((-len(hdr)) % 4)
    glb_bytes = (
        struct.pack('<4sIII4s', b'glTF', 2, 28 + len(hdr) + len(buf), len(hdr), b'JSON')
        + hdr
        + struct.pack('<I4s', len(buf), b'BIN\0')
        + bytes(buf)
    )
    (folder / 'motion.glb').write_bytes(glb_bytes)
    _write_json(
        folder / 'scene.json',
        dict(
            source_sha256=schema['source_sha256'],
            bytes=len(glb_bytes),
            marker_names=markers,
            first_u=0,
            rate_hz=hz,
            samples=n,
            display_window=schema['display_window'],
            wall_top_m=schema['wall_top_m'],
            rink_length_width_radius_m=schema['rink_length_width_radius_m'],
            hidden_u=[],
            non_metric_u=[],
            closeup_u=[],
        ),
    )


class TestResearchCompat(unittest.TestCase):
    def test_legacy_format_preserved_without_research_bindings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'results'
            schema, _, _, arrays, _ = _make_base_results(root)
            rows = _baseline_selection_rows(len(arrays['time']), schema['uniform_hz'], arrays['primary_source'])
            _write_csv(root / 'research_selection.csv', list(rows[0].keys()), rows)
            _write_json(root / 'validation/selection.json', _baseline_selection_def(schema['source_sha256'], len(rows)))

            out = analyze(root, frame=3)
            self.assertEqual(out['selection_format'], 'legacy_illustrative_masks_only')
            self.assertFalse(out['research']['available'])
            self.assertIsNone(out['research']['sample'])
            self.assertEqual(out['clock']['f'], 3)
            self.assertEqual(out['clock']['view_sample'], 2)
            self.assertEqual(out['clock']['capture_sample'], 2)

            ver = dataset.check(str(root), source='')
            self.assertTrue(ver['ok'])
            self.assertNotIn('research_selection_binding', ver)

    def test_research_scope_and_approved_footwork_table_and_rejections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'results'
            schema, summary, events, arrays, _ = _make_base_results(root)
            U = len(arrays['time'])
            pose_sha = _sha256(root / 'pose.npz')
            base_rows = _baseline_selection_rows(U, schema['uniform_hz'], arrays['primary_source'])
            for ui, r in enumerate(base_rows):
                r['pose_sha12'] = pose_sha[:12]
                r['shot_id'] = '0'
                r['calibration'] = 'supported'
                r['use_centre'] = '1'
                r['why_centre'] = ''
                r['centre_x_m'] = f'{float(arrays["centre"][ui, 0]):.6f}'
                r['centre_y_m'] = '0.0'
                r['centre_z_m'] = f'{float(arrays["centre"][ui, 2]):.6f}'
                is_vel = ui == 2
                r['use_velocity'] = '1' if is_vel else '0'
                r['why_velocity'] = '' if is_vel else 'stencil'
                r['speed_mps'] = '2.0' if is_vel else ''
                r['L_rail_input'] = '1'
                r['L_near_ice'] = '1' if is_vel else ''
                r['use_L_contact'] = '1' if is_vel else '0'
                r['why_L_contact'] = '' if is_vel else 'stencil'
                r['L_tendency'] = ''
                r['use_L_edge'] = '0'
                r['why_L_edge'] = 'edge'
                r['R_rail_input'] = '0'
                r['R_near_ice'] = ''
                r['use_R_contact'] = '0'
                r['why_R_contact'] = 'foot'
                r['R_tendency'] = ''
                r['use_R_edge'] = '0'
                r['why_R_edge'] = 'foot'
            _write_csv(root / 'research_selection.csv', list(base_rows[0].keys()), base_rows)

            sdef = _baseline_selection_def(schema['source_sha256'], U)
            sdef.update(
                captures=U,
                version='SYNTH.25.1',
                pose_sha256=pose_sha,
                selection_sha256=_sha256(root / 'research_selection.csv'),
                quantities=dict(
                    centre=dict(fields=['centre_x_m', 'centre_y_m', 'centre_z_m']),
                    velocity=dict(fields=['speed_mps']),
                    L_contact=dict(fields=['L_near_ice']),
                    L_edge=dict(fields=['L_tendency']),
                    R_contact=dict(fields=['R_near_ice']),
                    R_edge=dict(fields=['R_tendency']),
                ),
                counts=dict(centre=U, velocity=1, L_contact=1, L_edge=0, R_contact=0, R_edge=0),
                stencils=dict(velocity=['centre', 2]),
                stencils_special=dict(contact=['rail_input', 1], edge=['rail_input', 2, 'velocity', 'contact']),
                interval_evidence=[
                    dict(
                        code='2A', u=[1, 3], f=[2, 4], timing_reviewed=True,
                        hypothesis_bracket_s=[0.04, 0.12], use_statistic=False,
                        reason='Localization only.',
                    )
                ],
            )
            _write_json(root / 'validation/selection.json', sdef)

            rscope = dict(
                scope='Screened per-quantity values only.',
                selection='research_selection.csv',
                selection_sha256=_sha256(root / 'research_selection.csv'),
                definitions='validation/selection.json',
                definitions_sha256=_sha256(root / 'validation/selection.json'),
                pose_sha256=pose_sha,
            )
            schema['research_scope'] = rscope
            summary['research_scope'] = rscope
            _write_json(root / 'schema.json', schema)

            # Replace steps.candidates / steps.csv with steps.approved_footwork_table -> footwork/events.json
            (root / 'steps.csv').unlink()
            fw_doc = dict(
                schema='rinkspace.footwork-layered-revision.v1',
                programme='synthetic-prog-2026-sp',
                version=pose_sha[:12],
                source_binding=dict(
                    source_result_sha256=pose_sha,
                    filters_sha256=rscope['selection_sha256'],
                    source_frames_sha256=_sha256(root / 'source_frames.csv'),
                    skates_sha256=_sha256(root / 'skates.csv'),
                    source_sha256=schema['source_sha256'],
                    motion_hz=25,
                    source_frame_offset=100,
                    step_window_u=[0, U - 1],
                    selection_version='SYNTH.25.1',
                ),
                events=[
                    dict(
                        identity='three_turn', kind='three_turn', layer='main', is_basic_step=False,
                        in_registered_step_sequence=True, start_frame=0, frame=2, end_frame=3,
                        start_source_frame=100, source_frame=102, end_source_frame=103,
                        start_u=0, u=1, end_u=2, t_start_s=0.0, t_prog_s=0.04, t_end_s=0.08,
                        start_pts=1000, source_pts=1040, end_pts=1080, duration_s=0.08,
                        foot='L', direction='CCW', speed_kmh=7.2, xy_m=[0.08, 0.0],
                        execution=dict(grade='clear'), track_reading=dict(status='clear'), video_reading=dict(status='clear'),
                    ),
                    dict(
                        identity='forward_one_foot_glide', kind='forward_one_foot_glide', layer='basic', is_basic_step=True,
                        in_registered_step_sequence=True, start_frame=3, frame=4, end_frame=5,
                        start_source_frame=103, source_frame=104, end_source_frame=105,
                        start_u=2, u=3, end_u=4, t_start_s=0.08, t_prog_s=0.12, t_end_s=0.16,
                        start_pts=1080, source_pts=1120, end_pts=1160, duration_s=0.08,
                        foot='L', direction='CCW', speed_kmh=None, xy_m=None,
                        execution=dict(grade='clear'), track_reading=dict(status='clear'), video_reading=dict(status='clear'),
                    ),
                    dict(
                        identity='observation', kind='observation', layer='main', review_only=True, is_basic_step=False,
                        in_registered_step_sequence=False, start_frame=0, frame=1, end_frame=2,
                        start_source_frame=100, source_frame=101, end_source_frame=102,
                        start_u=0, u=0, end_u=1, t_start_s=0.0, t_prog_s=0.0, t_end_s=0.04,
                        start_pts=1000, source_pts=1000, end_pts=1040, duration_s=0.04,
                        foot='unknown', direction='unknown', speed_kmh=None, xy_m=None,
                        observation_zh='观察记录', observation_en='Observation note',
                        execution=dict(grade='limited'), track_reading=dict(status='uncertain'), video_reading=dict(status='uncertain'),
                    ),
                ],
                one_foot_sequences=[
                    dict(foot='L', u_range=[0, 2], start_pts=1000, source_pts=[1000, 1080], end_pts=1080, mean_kmh=7.2)
                ],
            )
            _write_json(root / 'footwork/events.json', fw_doc)
            fw_sha = _sha256(root / 'footwork/events.json')
            events['steps'] = dict(
                sequence=events['steps']['sequence'],
                approved_footwork_table='footwork/events.json',
                approved_footwork_sha256=fw_sha,
            )
            events['research_scope'] = rscope
            summary['step_window'] = dict(
                events['steps']['sequence'],
                approved_footwork_table='footwork/events.json',
                approved_footwork_sha256=fw_sha,
            )
            _write_json(root / 'summary.json', summary)
            _write_json(root / 'events.json', events)

            # Frame f=1 is a repeated frame of j=0 -> u=0 (closed velocity); f=3 -> j=2 -> u=2 (open velocity=2.0).
            r_closed = analyze(root, frame=1)
            self.assertEqual(r_closed['clock']['capture_sample'], 0)
            self.assertIsNone(r_closed['research']['sample']['values']['speed_mps'])
            self.assertEqual(r_closed['research']['sample']['quantities']['velocity']['why'], ['stencil'])
            self.assertEqual(r_closed['research']['intervals']['approved'], [])
            self.assertEqual(len(r_closed['research']['intervals']['event_localization']), 1)

            r_open = analyze(root, frame=3)
            self.assertEqual(r_open['clock']['capture_sample'], 2)
            self.assertAlmostEqual(r_open['research']['sample']['values']['speed_mps'], 2.0)

            ver = dataset.check(str(root), source='')
            self.assertEqual(ver['approved_footwork'], dict(table='footwork/events.json', sha256=fw_sha, total=3, main=1, basic=1, observation=1))

            # Out-of-range frame/time rejected
            with self.assertRaises(ValueError):
                analyze(root, frame=99)
            with self.assertRaises(ValueError):
                analyze(root, time=-0.1)

            # Tampered footwork table rejected
            fw_bad = dict(fw_doc, version='000000000000')
            _write_json(root / 'footwork/events.json', fw_bad)
            with self.assertRaises(AssertionError):
                dataset.check(str(root), source='')
            _write_json(root / 'footwork/events.json', fw_doc)

            # Path escape rejected
            events_escape = dict(events, steps=dict(events['steps'], approved_footwork_table='../outside.json'))
            _write_json(root / 'events.json', events_escape)
            with self.assertRaises(AssertionError):
                dataset.check(str(root), source='')
            _write_json(root / 'events.json', events)

            # Conflicting list-form interval_evidence (use_statistic=False alongside use_interval=True) rejected
            sdef_conflict = dict(
                sdef,
                interval_evidence=[
                    dict(
                        sdef['interval_evidence'][0],
                        use_interval=True,
                        elapsed_s=0.08,
                    )
                ],
            )
            _write_json(root / 'validation/selection.json', sdef_conflict)
            rscope_conflict = dict(rscope, definitions_sha256=_sha256(root / 'validation/selection.json'))
            _write_json(root / 'schema.json', dict(schema, research_scope=rscope_conflict))
            _write_json(root / 'summary.json', dict(summary, research_scope=rscope_conflict))
            _write_json(root / 'events.json', dict(events, research_scope=rscope_conflict))
            with self.assertRaises(ValueError):
                analyze(root, frame=3)
            with self.assertRaises(AssertionError):
                dataset.check(str(root), source='')
            _write_json(root / 'validation/selection.json', sdef)
            _write_json(root / 'schema.json', schema)
            _write_json(root / 'summary.json', summary)
            _write_json(root / 'events.json', events)

            # Missing schema.research_scope rejected (no silent downgrade to legacy!)
            schema_missing = dict(schema)
            del schema_missing['research_scope']
            summary_missing = dict(summary)
            del summary_missing['research_scope']
            events_missing = dict(events)
            del events_missing['research_scope']
            _write_json(root / 'schema.json', schema_missing)
            _write_json(root / 'summary.json', summary_missing)
            _write_json(root / 'events.json', events_missing)
            with self.assertRaises(ValueError):
                analyze(root, frame=3)
            with self.assertRaises(AssertionError):
                dataset.check(str(root), source='')

    def test_research_usage_values_and_rotating_parent_glb(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'results'
            schema, summary, _, arrays, markers = _make_base_results(root)
            _build_rotating_parent_glb(root, markers, arrays, schema)

            U = len(arrays['time'])
            pose_sha = _sha256(root / 'pose.npz')
            sel_rows = _baseline_selection_rows(U, schema['uniform_hz'], arrays['primary_source'])
            val_rows = []
            for ui, r in enumerate(sel_rows):
                r['display_k'] = str(ui)
                r['master_A'] = str(1000 + ui)
                r['shot'] = '0'
                r['display_s'] = f'{ui / schema["uniform_hz"]:.2f}'
                r['L_elbow_screen'] = '0'
                r['R_steady_contact'] = '1' if ui == 2 else '0'
                val_rows.append(
                    dict(
                        u=ui,
                        display_k=str(ui),
                        master_A=str(1000 + ui),
                        shot='0',
                        seconds=r['seconds'],
                        display_s=r['display_s'],
                        speed_mps='2.000000' if r['velocity_screen'] == 1 else '',
                        L_elbow_deg='',
                        R_steady_contact='1' if ui == 2 else '',
                    )
                )
            _write_csv(root / 'research_selection.csv', list(sel_rows[0].keys()), sel_rows)
            _write_json(root / 'validation/selection.json', _baseline_selection_def(schema['source_sha256'], U))
            _write_csv(root / 'validation/research_values.csv', list(val_rows[0].keys()), val_rows)
            _write_csv(
                root / 'validation/research_runs.csv',
                ['metric', 'u0', 'u1', 'n', 'elapsed_s', 'mean', 'minimum', 'maximum'],
                [dict(metric='speed_mps', u0=2, u1=2, n=1, elapsed_s='0.00', mean='2.0', minimum='2.0', maximum='2.0')],
            )
            _write_csv(
                root / 'validation/research_events.csv',
                ['family', 'id', 'u0', 'u1', 'n', 'speed_mps_n', 'speed_mps_mean'],
                [
                    dict(family='sequence', id='ChSq1', u0=1, u1=3, n=3, speed_mps_n=1, speed_mps_mean=''),
                    dict(family='flights', id='1A', u0=2, u1=2, n=1, speed_mps_n=1, speed_mps_mean='2.0'),
                ],
            )
            usage = dict(
                program='synthetic-prog-2026-sp',
                version=pose_sha[:12],
                source=summary['source']['master_sha256'],
                pose_sha256=pose_sha,
                selection_sha256=_sha256(root / 'research_selection.csv'),
                definitions_sha256=_sha256(root / 'validation/selection.json'),
                values_sha256=_sha256(root / 'validation/research_values.csv'),
                runs_sha256=_sha256(root / 'validation/research_runs.csv'),
                events_sha256=_sha256(root / 'validation/research_events.csv'),
                map_value_to_screen=dict(
                    speed_mps='velocity_screen',
                    L_elbow_deg='L_elbow_screen',
                    R_steady_contact='R_steady_contact',
                ),
                counts=dict(speed_mps=1, L_elbow_deg=0, R_steady_contact=1),
                aggregates='Runs and full-coverage events kept separate.',
            )
            _write_json(root / 'validation/research_usage.json', usage)

            # Frame f=3 maps via f->j->u to u=2 (f != u because f=1 was a repeat!).
            res = analyze(root, frame=3)
            self.assertEqual(res['selection_format'], 'research_usage_v2')
            self.assertEqual(res['clock']['capture_sample'], 2)
            self.assertAlmostEqual(res['research']['sample']['values']['speed_mps'], 2.0)
            self.assertIsNone(res['research']['sample']['values']['L_elbow_deg'])
            self.assertEqual(res['research']['sample']['values']['R_steady_contact'], 1)

            ver = dataset.check(str(root), source='')
            self.assertTrue(ver['ok'])
            self.assertLess(ver['glb']['max_marker_component_m'], 5.0e-6)
            self.assertTrue(ver['glb']['footwear']['L_shoe']['sweep']['passed'])

            # Missing research_usage.json must reject, never downgrade to legacy!
            (root / 'validation/research_usage.json').unlink()
            with self.assertRaises(ValueError):
                analyze(root, frame=3)
            with self.assertRaises(AssertionError):
                dataset.check(str(root), source='')
            _write_json(root / 'validation/research_usage.json', usage)

            # Mismatched research_values.csv rejected by both analyze.py and dataset.py
            bad_vals = [dict(r) for r in val_rows]
            bad_vals[2]['speed_mps'] = '2.500000'
            _write_csv(root / 'validation/research_values.csv', list(bad_vals[0].keys()), bad_vals)
            with self.assertRaises(ValueError):
                analyze(root, frame=3)
            with self.assertRaises(AssertionError):
                dataset.check(str(root), source='')


if __name__ == '__main__':
    unittest.main()
