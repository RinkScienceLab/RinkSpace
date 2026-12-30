"""Read-only NumPy research and diagnostic reader for an exported results/ folder.

Run from any working directory (Python 3.11 + NumPy only):
    python examples/analyze.py --results <program>/results --frame 450
    python examples/analyze.py --results <program>/results --frame 5748
    python examples/analyze.py --results <program>/results --time 9.0 --json sample.json

Maps source frame f -> exposure j -> capture instant u via the exported clock, verifies
version correspondence across schema.json, pose.npz, research_selection.csv and
validation/selection.json, returns per-quantity research values strictly where use_<qty> == 1
(null with why_<qty> codes when closed) and interval timings strictly where use_interval is
true with a finite elapsed_s, and keeps full-model replay diagnostics separate.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np

DEFAULT = Path(__file__).resolve().parents[1] / 'results'
_INT_CODE_SUFFIXES = ('_near_ice', '_edge_code')


def _sha256(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _safe_rel(folder: Path, rel: str) -> Path:
    p = Path(rel)
    if p.is_absolute() or '..' in p.parts:
        raise ValueError(f'Unsafe relative path in schema.research: {rel!r}')
    return folder / p


def _parse_research_cell(col: str, raw: str):
    if raw == '':
        raise ValueError(f'Open research field {col!r} cannot be blank')
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f'Non-finite research value in {col!r}: {raw!r}')
    if col.endswith(_INT_CODE_SUFFIXES):
        ival = int(raw)
        if float(ival) != val:
            raise ValueError(f'Expected integer code in {col!r}, got {raw!r}')
        return ival
    return val


def analyze(folder, frame=None, time=None):
    folder = Path(folder)
    schema = json.loads((folder / 'schema.json').read_text(encoding='utf-8-sig'))
    events = json.loads((folder / 'events.json').read_text(encoding='utf-8-sig'))
    pose_path = folder / 'pose.npz'
    pose_sha256 = _sha256(pose_path)

    with np.load(pose_path, allow_pickle=False) as z:
        a = {
            k: z[k]
            for k in (
                'pts', 'source_to_view', 'view_to_capture', 'view_to_source', 'repeat',
                'capture_ok', 'primary_source', 'camera_count', 'camera_name', 'camera_ok',
                'time', 'trajectory', 'centre', 'blade', 'edge', 'speed', 'knee',
            )
        }

    U = len(a['time'])
    observed = a['capture_ok'] & (a['camera_count'] > 0)

    has_research_key = 'research' in schema
    research_meta = schema.get('research')
    if has_research_key and (not isinstance(research_meta, dict) or not research_meta):
        raise ValueError('schema.research must be a non-empty dictionary binding pose, selection and definitions')
    sel_rel = research_meta.get('selection', 'research_selection.csv') if isinstance(research_meta, dict) else 'research_selection.csv'
    def_rel = research_meta.get('definitions', 'validation/selection.json') if isinstance(research_meta, dict) else 'validation/selection.json'
    if not isinstance(sel_rel, str) or not sel_rel or not isinstance(def_rel, str) or not def_rel:
        raise ValueError('schema.research selection and definitions paths must be non-empty relative strings')
    sel_path = _safe_rel(folder, sel_rel)
    def_path = _safe_rel(folder, def_rel)
    if not sel_path.is_file():
        raise FileNotFoundError(f'Missing research selection table: {sel_path}')
    sel_sha256 = _sha256(sel_path)

    definitions = None
    def_sha256 = None
    if def_path.is_file():
        def_sha256 = _sha256(def_path)
        definitions = json.loads(def_path.read_text(encoding='utf-8-sig'))

    if research_meta is not None:
        if research_meta.get('pose_sha256') != pose_sha256:
            raise ValueError('pose.npz SHA-256 does not match schema.research.pose_sha256')
        if research_meta.get('selection_sha256') != sel_sha256:
            raise ValueError('research_selection.csv SHA-256 does not match schema.research.selection_sha256')
        if definitions is None or research_meta.get('definitions_sha256') != def_sha256:
            raise ValueError('validation/selection.json SHA-256 does not match schema.research.definitions_sha256')

    if definitions is not None:
        if 'sha256' in definitions and definitions['sha256'] != schema['source_sha256']:
            raise ValueError('validation/selection.json source sha256 does not match schema.source_sha256')
        if 'pose_sha256' in definitions and definitions['pose_sha256'] != pose_sha256:
            raise ValueError('validation/selection.json pose_sha256 does not match pose.npz')
        if 'selection_sha256' in definitions and definitions['selection_sha256'] != sel_sha256:
            raise ValueError('validation/selection.json selection_sha256 does not match research_selection.csv')

    with sel_path.open(encoding='utf-8-sig', newline='') as f:
        select = list(csv.DictReader(f))
    if len(select) != U or not np.array_equal([int(row['u']) for row in select], np.arange(U)):
        raise ValueError('research_selection.csv capture clock u does not match pose.npz')

    has_pose_sha12 = bool(select and 'pose_sha12' in select[0])
    pose_sha12 = pose_sha256[:12]
    for u_idx, row in enumerate(select):
        if has_pose_sha12 and row['pose_sha12'] != pose_sha12:
            raise ValueError(f'Row u={u_idx} pose_sha12={row["pose_sha12"]!r} does not match pose.npz {pose_sha12!r}')
        if int(row['observed']) != int(observed[u_idx]):
            raise ValueError(f'Row u={u_idx} observed flag does not match pose.npz')
        row_prim = int(row['primary_source']) if row.get('primary_source', '') != '' else -1
        if row_prim != int(a['primary_source'][u_idx]):
            raise ValueError(f'Row u={u_idx} primary_source does not match pose.npz')
        if 'seconds' in row and abs(float(row['seconds']) - float(a['time'][u_idx])) > 1.0e-6:
            raise ValueError(f'Row u={u_idx} seconds does not match pose.npz time')

    has_use_cols = bool(select and any(k.startswith(('use_', 'why_')) for k in select[0]))
    has_quantities = bool(definitions is not None and isinstance(definitions.get('quantities'), dict))
    has_per_quantity_artifacts = bool(
        has_use_cols
        or has_quantities
        or has_pose_sha12
        or (
            definitions is not None
            and any(k in definitions for k in ('counts', 'interval_evidence', 'pose_sha256', 'selection_sha256'))
        )
    )
    if has_per_quantity_artifacts and research_meta is None:
        raise ValueError(
            'Missing schema.research binding for per-quantity research selection table or definitions; '
            'refusing unverified research extraction'
        )
    if research_meta is not None and not (has_use_cols and has_quantities):
        raise ValueError('schema.research is present but per-quantity use_* columns or definitions.quantities are missing')
    if has_use_cols != has_quantities:
        raise ValueError('Mismatch between research_selection.csv use_* columns and validation/selection.json quantities')
    per_quantity = research_meta is not None and has_use_cols and has_quantities

    open_counts = {}
    if per_quantity:
        quantities = definitions['quantities']
        use_keys = {k[4:] for k in select[0] if k.startswith('use_')}
        if use_keys != set(quantities):
            raise ValueError('research_selection.csv use_* groups do not match validation/selection.json quantities')
        field_owners = {}
        for q_name, q_spec in quantities.items():
            for col in q_spec['fields']:
                if col in field_owners:
                    raise ValueError(f'Duplicate research output column {col!r}')
                field_owners[col] = q_name
            open_counts[q_name] = 0

        for u_idx, row in enumerate(select):
            ready = bool(
                observed[u_idx]
                and int(a['camera_count'][u_idx]) == 1
                and int(a['primary_source'][u_idx]) >= 0
                and row.get('pose_screen') == '1'
            )
            for q_name, q_spec in quantities.items():
                flag = row['use_' + q_name]
                why_str = row.get('why_' + q_name, '')
                if flag not in ('0', '1') or bool(why_str) != (flag == '0'):
                    raise ValueError(f'Invalid use_/why_ pairing at u={u_idx} for {q_name!r}')
                if flag == '1':
                    if not ready:
                        raise ValueError(f'Unmeasured or non-unique instant u={u_idx} cannot open {q_name!r}')
                    open_counts[q_name] += 1
                    for col in q_spec['fields']:
                        _parse_research_cell(col, row[col])
                else:
                    for col in q_spec['fields']:
                        if row[col] != '':
                            raise ValueError(f'Closed quantity {q_name!r} has non-empty field {col!r} at u={u_idx}')

        if 'counts' in definitions and definitions['counts'] != open_counts:
            raise ValueError('Per-quantity open sample counts do not match validation/selection.json counts')

    # Locate source frame f and map f -> j -> u along the physical exposure clock.
    if time is not None:
        if time < 0 or time > float(a['pts'][-1]):
            raise ValueError('Choose seconds between the first and last PTS')
        frame = int(np.argmin(np.abs(a['pts'] - time)))
    if frame is None:
        chosen_f = None
        if per_quantity and 'velocity' in definitions['quantities'] and open_counts.get('velocity', 0) > 0:
            best_u = max(
                (u_i for u_i, r in enumerate(select) if r['use_velocity'] == '1' and int(a['primary_source'][u_i]) >= 0),
                key=lambda u_i: float(select[u_i]['speed_mps']),
                default=None,
            )
            if best_u is not None:
                chosen_f = int(a['primary_source'][best_u])
        if chosen_f is None:
            valid_u = np.flatnonzero(observed & (a['primary_source'] >= 0))
            chosen_f = int(a['primary_source'][int(valid_u[0])]) if len(valid_u) else 0
        frame = chosen_f
    if not 0 <= frame < len(a['pts']):
        raise ValueError('Source frame out of range')

    j = int(a['source_to_view'][frame])
    u = int(a['view_to_capture'][j])
    prim_f = int(a['primary_source'][u])

    clock_info = dict(
        f=frame,
        pts_s=float(a['pts'][frame]),
        repeated=bool(a['repeat'][frame]),
        view_sample=j,
        capture_sample=u,
        motion_s=float(a['time'][u]),
        primary_source_f=(prim_f if prim_f >= 0 else None),
        other_views_or_repeats=np.flatnonzero(a['view_to_capture'][a['source_to_view']] == u).tolist(),
        camera=str(a['camera_name'][j]),
        camera_calibrated=bool(a['camera_ok'][j]),
        capture_ok=bool(a['capture_ok'][u]),
        camera_count=int(a['camera_count'][u]),
    )

    if per_quantity:
        quantities = definitions['quantities']
        sep = definitions.get('field_separator', '|')
        row = select[u]
        sample_values = {}
        sample_quantities = {}
        for q_name, q_spec in quantities.items():
            is_open = row['use_' + q_name] == '1'
            why_codes = [] if is_open else [w for w in row['why_' + q_name].split(sep) if w]
            q_fields = {}
            for col in q_spec['fields']:
                val = _parse_research_cell(col, row[col]) if is_open else None
                q_fields[col] = val
                sample_values[col] = val
            q_item = dict(use=is_open, why=why_codes, fields=q_fields)
            if q_name in ('L_edge', 'R_edge'):
                code = q_fields[q_name[0] + '_edge_code']
                q_item['edge_label'] = (
                    schema['edge'][code] if (is_open and code is not None and 0 <= code < len(schema['edge'])) else None
                )
            sample_quantities[q_name] = q_item

        ie = (definitions.get('interval_evidence') or {}) if definitions else {}
        intervals_out = dict(scope=ie.get('scope'))
        for key, items in ie.items():
            if isinstance(items, list):
                approved = [
                    item
                    for item in items
                    if item.get('use_interval') is True
                    and item.get('elapsed_s') is not None
                    and math.isfinite(float(item['elapsed_s']))
                ]
                intervals_out[key] = approved
                intervals_out[key + '_excluded_count'] = len(items) - len(approved)

        research_out = dict(
            available=True,
            binding_verified=True,
            selection_version=definitions.get('version'),
            scope=(research_meta or {}).get('scope') or definitions.get('usage'),
            open_sample_counts=open_counts,
            sample=dict(
                f=frame,
                j=j,
                u=u,
                pts_s=float(a['pts'][frame]),
                motion_s=float(a['time'][u]),
                values=sample_values,
                quantities=sample_quantities,
            ),
            intervals=intervals_out,
        )
    else:
        research_out = dict(
            available=False,
            binding_verified=False,
            limitation=(
                'Legacy results format lacks schema.research and per-quantity use_*/why_* columns in '
                'research_selection.csv (only illustrative whole-program screens such as velocity_screen or '
                '*_glide_screen are present). No per-quantity research values or interval timings are returned; '
                'do not substitute raw pose.npz fields, illustrative screens or adjacent frames as research values.'
            ),
            sample=None,
            intervals=None,
        )

    # Keep original neighbours. Never join samples across gaps after filtering.
    delta = np.linalg.norm(np.diff(a['trajectory'].astype(float), axis=0), axis=1)
    adjacent = observed[1:] & observed[:-1]
    path_seen = float(delta[adjacent].sum())

    raw_sample = None
    if bool(a['camera_ok'][j]) and bool(a['capture_ok'][u]):
        raw_sample = dict(
            centre_xyz_m=a['centre'][u].tolist(),
            raw_speed_mps=float(a['speed'][u]),
            L=dict(
                blade_tail_pick_m=a['blade'][u, 0].tolist(),
                raw_knee_deg=float(a['knee'][u, 0]),
                raw_edge_enum=schema['edge'][int(a['edge'][u, 0])],
            ),
            R=dict(
                blade_tail_pick_m=a['blade'][u, 1].tolist(),
                raw_knee_deg=float(a['knee'][u, 1]),
                raw_edge_enum=schema['edge'][int(a['edge'][u, 1])],
            ),
        )

    diagnostics_out = dict(
        warning=(
            'Reconstruction and replay diagnostics only (includes unscreened or modelled states). '
            'Do not treat diagnostic fields as research measurements, and never infer edge-use ratios, '
            'blade skid or forces from whole-program replay telemetry.'
        ),
        observed_capture_instants=int(observed.sum()),
        adjacent_observed_path_m=path_seen,
        sample_raw_model=raw_sample,
        model_flights_unscreened=[
            dict(
                name=r['code'],
                f0=r['start_frame'],
                f1=r['end_frame'],
                u0=r['u0'],
                u1=r['u1'],
                duration_s=r['duration_s'],
                centre_gain_m=r['center_rise_from_launch_m'],
                torso_turns=r['rotation_turns'],
            )
            for r in events.get('flights', [])
        ],
    )

    return dict(
        source_sha256=schema['source_sha256'],
        pose_sha256=pose_sha256,
        selection_format=('per_quantity_v2' if per_quantity else 'legacy_illustrative_masks_only'),
        clock=clock_info,
        research=research_out,
        diagnostics=diagnostics_out,
    )


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--results', type=Path, default=DEFAULT)
    when = cli.add_mutually_exclusive_group()
    when.add_argument('--frame', type=int)
    when.add_argument('--time', type=float)
    cli.add_argument('--json', type=Path)
    args = cli.parse_args()
    out = analyze(args.results, args.frame, args.time)
    text = json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False)
    if args.json:
        args.json.write_text(text + '\n', encoding='utf8')
    print(text)
