"""Read-only NumPy research and diagnostic reader for an exported results/ folder.

Run from any working directory (Python 3.11 + NumPy only):
    python examples/analyze.py --results <program>/results --frame 450
    python examples/analyze.py --results <program>/results --frame 5748
    python examples/analyze.py --results <program>/results --time 9.0 --json sample.json

Maps source frame f -> exposure j -> capture instant u via the exported clock, verifies
cryptographic research bindings (schema.research, schema.research_scope, or
validation/research_usage.json), returns strictly approved per-quantity research values
(null when closed, with exclusion codes where defined) and approved interval/event records
without inventing summary statistics, and keeps full-model replay diagnostics separate.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np

DEFAULT = Path(__file__).resolve().parents[1] / 'results'
_INT_CODE_SUFFIXES = ('_near_ice', '_edge_code', '_tendency', '_steady_contact', '_edge_sign')
_LEGACY_SELECTION_COLS = frozenset({
    'u', 'seconds', 'primary_source', 'flags', 'camera_count', 'observed',
    'single_view_clear_of_cut', 'full_velocity_window', 'pose_screen',
    'velocity_screen', 'reviewed_support',
    *(
        f'{side}_{name}'
        for side in ('L', 'R')
        for name in (
            'foot_screen', 'steady_contact', 'classified', 'boot_evidence',
            'ankle_evidence', 'boot_prefers_fit', 'ankle_prefers_fit',
            'shift_gt_residual', 'forward_stable', 'edge_evidence',
            'stress_stable', 'edge_screen', 'glide_screen',
        )
    ),
})
_LEGACY_DEFINITION_KEYS = frozenset({
    'sha256', 'derivative_radius_samples', 'stance_radius_samples',
    'stress_available', 'usage', 'single_view_clear_of_cut',
    'velocity_screen', 'pose_screen', 'foot_screen', 'steady_contact',
    'edge_evidence', 'edge_screen', 'glide_screen', 'summary',
})
_VALUES_CLOCK_COLS = ('u', 'display_k', 'master_A', 'shot', 'seconds', 'display_s')


def _sha256(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _safe_rel(folder: Path, rel: str, label: str = 'research binding') -> Path:
    if not isinstance(rel, str) or not rel:
        raise ValueError(f'Empty or non-string relative path in {label}: {rel!r}')
    p = Path(rel)
    if p.is_absolute() or '..' in p.parts or not p.parts:
        raise ValueError(f'Unsafe relative path in {label}: {rel!r}')
    root_res = folder.resolve()
    target = (folder / p).resolve()
    if not target.is_relative_to(root_res) or target == root_res:
        raise ValueError(f'Path escapes results directory in {label}: {rel!r}')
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


def _programme_id_from_metadata(schema: dict, summary: dict | None) -> str | None:
    candidates = []
    if isinstance(schema.get('entity_binding'), dict) and schema['entity_binding'].get('programme_id'):
        candidates.append(schema['entity_binding']['programme_id'])
    if isinstance(schema.get('cq_resolution'), dict) and schema['cq_resolution'].get('programme'):
        candidates.append(schema['cq_resolution']['programme'])
    if isinstance(summary, dict):
        if summary.get('programme'):
            candidates.append(summary['programme'])
        if isinstance(summary.get('entity_binding'), dict) and summary['entity_binding'].get('programme_id'):
            candidates.append(summary['entity_binding']['programme_id'])
    if not candidates:
        return None
    if len(set(candidates)) != 1:
        raise ValueError(f'Conflicting programme identifiers across package metadata: {candidates!r}')
    return str(candidates[0])


def _resolve_schema_research_binding(schema: dict, summary: dict | None, events: dict) -> dict | None:
    primary = None
    primary_key = None
    for key in ('research', 'research_scope'):
        if key in schema:
            val = schema[key]
            if not isinstance(val, dict) or not val:
                raise ValueError(f'schema.{key} must be a non-empty dictionary binding pose, selection and definitions')
            if primary is None:
                primary = val
                primary_key = key
            else:
                for check_k in ('pose_sha256', 'selection_sha256', 'definitions_sha256', 'selection', 'definitions'):
                    if val.get(check_k) != primary.get(check_k):
                        raise ValueError(f'Conflicting schema.research and schema.research_scope field {check_k!r}')

    secondary_dicts = []
    if isinstance(summary, dict):
        for key in ('research', 'research_scope'):
            if key in summary:
                sval = summary[key]
                if not isinstance(sval, dict) or not sval:
                    raise ValueError(f'summary.{key} must be a non-empty dictionary')
                secondary_dicts.append((f'summary.{key}', sval))
    for key in ('research', 'research_scope'):
        if key in events and not (key == 'research_scope' and isinstance(events[key], str)):
            eval_ = events[key]
            if not isinstance(eval_, dict) or not eval_:
                raise ValueError(f'events.{key} must be a non-empty dictionary when used as a binding')
            secondary_dicts.append((f'events.{key}', eval_))

    if primary is None and secondary_dicts:
        names = ', '.join(label for label, _ in secondary_dicts)
        raise ValueError(f'Missing schema.research / schema.research_scope binding while {names} is present')

    if primary is not None:
        for label, sdict in secondary_dicts:
            for check_k in (
                'pose_sha256', 'selection_sha256', 'definitions_sha256',
                'capture_sha256', 'skates_sha256', 'frame_map_sha256', 'camera_sha256',
            ):
                if check_k in primary or check_k in sdict:
                    if sdict.get(check_k) != primary.get(check_k):
                        raise ValueError(f'{label}.{check_k} does not match schema.{primary_key}.{check_k}')
            for path_k in ('selection', 'definitions', 'capture', 'skates', 'frame_map', 'camera'):
                if path_k in sdict and path_k in primary and sdict[path_k] != primary[path_k]:
                    raise ValueError(f'{label}.{path_k} does not match schema.{primary_key}.{path_k}')
    return primary


def _verify_select_clock(select: list[dict[str, str]], U: int, observed: np.ndarray, a: dict, pose_sha256: str) -> bool:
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
    return has_pose_sha12


def _verify_per_quantity_stencils(select: list[dict[str, str]], quantities: dict, definitions: dict, U: int) -> None:
    win_cfg = definitions.get('windows') or definitions.get('stencils') or {}
    spec_cfg = definitions.get('stencils_special') or win_cfg
    for derived, parent, default_r in (
        ('velocity', 'centre', 19),
        ('vertical_velocity', 'centre', 10),
        ('acceleration', 'centre', 28),
        ('rps', 'heading', 14),
    ):
        if derived not in quantities or parent not in quantities:
            continue
        rad = int(win_cfg[derived][1]) if derived in win_cfg else default_r
        for n, row in enumerate(select):
            if row['use_' + derived] == '1':
                if n < rad or n + rad >= U:
                    raise ValueError(f'Open {derived!r} at u={n} violates stencil boundary radius {rad}')
                sid = row.get('shot_id')
                if not all(
                    select[t]['use_' + parent] == '1' and select[t].get('shot_id') == sid
                    for t in range(n - rad, n + rad + 1)
                ):
                    raise ValueError(f'Open {derived!r} at u={n} lacks complete same-shot {parent!r} stencil')

    c_rad = int(spec_cfg['contact'][1]) if 'contact' in spec_cfg else 2
    e_rad = int(spec_cfg['edge'][1]) if 'edge' in spec_cfg else 7
    for side in ('L', 'R'):
        c_key = f'{side}_contact'
        e_key = f'{side}_edge'
        e_col = quantities[e_key]['fields'][0] if e_key in quantities else f'{side}_edge_code'
        for n, row in enumerate(select):
            if c_key in quantities and row.get('use_' + c_key) == '1':
                if n < c_rad or n + c_rad >= U or not all(
                    select[t].get(f'{side}_rail_input') == '1' for t in range(n - c_rad, n + c_rad + 1)
                ):
                    raise ValueError(f'Open {c_key!r} at u={n} violates rail_input stencil')
            if e_key in quantities and row.get('use_' + e_key) == '1':
                sid = row.get('shot_id')
                if not (
                    row.get('use_velocity') == '1'
                    and row.get(f'{side}_near_ice') == '1'
                    and row.get(e_col) in ('1', '2')
                ):
                    raise ValueError(f'Open {e_key!r} at u={n} lacks velocity/near_ice/tendency prerequisites')
                if n < e_rad or n + e_rad >= U or not all(
                    select[t].get(f'{side}_rail_input') == '1' and select[t].get('shot_id') == sid
                    for t in range(n - e_rad, n + e_rad + 1)
                ):
                    raise ValueError(f'Open {e_key!r} at u={n} violates same-shot rail_input window')


def _validate_and_extract_intervals(definitions: dict, U: int, F: int, hz: float) -> dict:
    if 'interval_evidence' not in definitions or definitions['interval_evidence'] is None:
        return dict(scope=None)
    ie = definitions['interval_evidence']
    if isinstance(ie, dict):
        intervals_out = dict(scope=ie.get('scope'))
        for key, items in ie.items():
            if isinstance(items, list):
                approved = []
                for item in items:
                    u0, u1 = item['u']
                    f0, f1 = item['f']
                    if not (0 <= int(u0) < int(u1) < U and 0 <= int(f0) < int(f1) < F):
                        raise ValueError(f'Interval bounds out of range in interval_evidence.{key}: {item!r}')
                    if item.get('use_interval') is True:
                        el = item.get('elapsed_s')
                        if el is None or not math.isfinite(float(el)) or float(el) <= 0.0:
                            raise ValueError(f'Open interval in {key} requires positive finite elapsed_s')
                        if abs((int(u1) - int(u0)) / hz - float(el)) > 1.0e-6 or item.get('why'):
                            raise ValueError(f'Inconsistent elapsed_s or why on open interval in {key}: {item!r}')
                        approved.append(item)
                    else:
                        if item.get('elapsed_s') is not None or not item.get('why'):
                            raise ValueError(f'Excluded interval in {key} must have null elapsed_s and non-empty why')
                intervals_out[key] = approved
                intervals_out[key + '_excluded_count'] = len(items) - len(approved)
        return intervals_out

    if isinstance(ie, list):
        localization_only = []
        for idx, item in enumerate(ie):
            if not isinstance(item, dict):
                raise ValueError(f'interval_evidence[{idx}] must be a dictionary')
            u0, u1 = item['u']
            f0, f1 = item['f']
            if not (0 <= int(u0) < int(u1) < U and 0 <= int(f0) < int(f1) < F):
                raise ValueError(f'Interval bounds out of range in interval_evidence[{idx}]: {item!r}')
            if 'hypothesis_bracket_s' in item:
                b0, b1 = item['hypothesis_bracket_s']
                if not (math.isfinite(float(b0)) and math.isfinite(float(b1)) and 0.0 <= float(b0) <= float(b1)):
                    raise ValueError(f'Invalid hypothesis_bracket_s in interval_evidence[{idx}]')
            extra_perm = [k for k in item if k != 'use_statistic' and (k.startswith('use_') or k == 'approved')]
            if extra_perm or item.get('use_statistic') is not False:
                raise ValueError(
                    f'Conflicting or unsupported interval permission in list-form interval_evidence[{idx}]: {item!r}'
                )
            if item.get('elapsed_s') is not None or not isinstance(item.get('reason'), str) or not item['reason']:
                raise ValueError(f'Localization-only interval_evidence[{idx}] must omit elapsed_s and state reason')
            localization_only.append(item)
        return dict(
            scope=(
                'Event localization only (all items have use_statistic=false); not approved for duration statistics.'
                if localization_only
                else None
            ),
            approved=[],
            excluded_count=len(ie),
            event_localization=localization_only,
        )

    raise ValueError(f'Unsupported interval_evidence type: {type(ie).__name__}')


def _load_and_verify_usage_bundle(
    folder: Path,
    schema: dict,
    summary: dict | None,
    pose_sha256: str,
    a: dict,
    observed: np.ndarray,
):
    usage_path = _safe_rel(folder, 'validation/research_usage.json', 'research_usage')
    sel_path = _safe_rel(folder, 'research_selection.csv', 'research_usage')
    def_path = _safe_rel(folder, 'validation/selection.json', 'research_usage')
    val_path = _safe_rel(folder, 'validation/research_values.csv', 'research_usage')
    runs_path = _safe_rel(folder, 'validation/research_runs.csv', 'research_usage')
    evs_path = _safe_rel(folder, 'validation/research_events.csv', 'research_usage')
    for req in (usage_path, sel_path, def_path, val_path, runs_path, evs_path):
        if not req.is_file():
            raise FileNotFoundError(f'Missing required research_usage file: {req}')

    usage = json.loads(usage_path.read_text(encoding='utf-8-sig'))
    if not isinstance(usage, dict) or not usage:
        raise ValueError('validation/research_usage.json must be a non-empty dictionary')

    prog_expected = _programme_id_from_metadata(schema, summary)
    prog_actual = usage.get('program')
    if not isinstance(prog_actual, str) or not prog_actual:
        raise ValueError('validation/research_usage.json missing non-empty program identifier')
    if prog_expected is None or prog_actual != prog_expected:
        raise ValueError(
            f'validation/research_usage.json program {prog_actual!r} does not match package programme {prog_expected!r}'
        )

    ver_actual = usage.get('version')
    if not isinstance(ver_actual, str) or len(ver_actual) < 6 or not pose_sha256.startswith(ver_actual):
        raise ValueError(
            f'validation/research_usage.json version {ver_actual!r} does not match pose.npz {pose_sha256[:12]!r}'
        )
    if isinstance(summary, dict) and isinstance(summary.get('reconstruction'), dict):
        rver = summary['reconstruction'].get('version')
        if rver and rver != ver_actual:
            raise ValueError(f'validation/research_usage.json version {ver_actual!r} != summary.reconstruction.version {rver!r}')
    if isinstance(summary, dict) and isinstance(summary.get('source'), dict):
        master_sha = summary['source'].get('master_sha256')
        if master_sha and 'source' in usage and usage['source'] != master_sha:
            raise ValueError('validation/research_usage.json source digest does not match summary.source.master_sha256')

    sel_sha256 = _sha256(sel_path)
    def_sha256 = _sha256(def_path)
    val_sha256 = _sha256(val_path)
    runs_sha256 = _sha256(runs_path)
    evs_sha256 = _sha256(evs_path)
    for key, actual, label in (
        ('pose_sha256', pose_sha256, 'pose.npz'),
        ('selection_sha256', sel_sha256, 'research_selection.csv'),
        ('definitions_sha256', def_sha256, 'validation/selection.json'),
        ('values_sha256', val_sha256, 'validation/research_values.csv'),
        ('runs_sha256', runs_sha256, 'validation/research_runs.csv'),
        ('events_sha256', evs_sha256, 'validation/research_events.csv'),
    ):
        if usage.get(key) != actual:
            raise ValueError(f'{label} SHA-256 does not match validation/research_usage.json {key}')

    definitions = json.loads(def_path.read_text(encoding='utf-8-sig'))
    if 'sha256' in definitions and definitions['sha256'] != schema['source_sha256']:
        raise ValueError('validation/selection.json source sha256 does not match schema.source_sha256')

    U = len(a['time'])
    hz = float(schema['uniform_hz'])
    with sel_path.open(encoding='utf-8-sig', newline='') as fh:
        sel_reader = csv.DictReader(fh)
        sel_fields = list(sel_reader.fieldnames or ())
        select = list(sel_reader)
    _verify_select_clock(select, U, observed, a, pose_sha256)

    with val_path.open(encoding='utf-8-sig', newline='') as fh:
        val_reader = csv.DictReader(fh)
        val_fields = list(val_reader.fieldnames or ())
        val_rows = list(val_reader)
    if 'u' not in val_fields or len(val_rows) != U:
        raise ValueError('validation/research_values.csv row count or u column does not match pose.npz')

    mvs = usage.get('map_value_to_screen')
    if not isinstance(mvs, dict) or not mvs:
        raise ValueError('validation/research_usage.json map_value_to_screen must be a non-empty dictionary')
    val_metric_cols = [c for c in val_fields if c not in _VALUES_CLOCK_COLS]
    if set(val_metric_cols) != set(mvs.keys()):
        raise ValueError('validation/research_values.csv metric columns do not match map_value_to_screen keys')
    missing_screens = [scr for scr in mvs.values() if scr not in sel_fields]
    if missing_screens:
        raise ValueError(f'research_selection.csv missing screen columns referenced by map_value_to_screen: {missing_screens!r}')

    values_by_u = {}
    for row_idx, vrow in enumerate(val_rows):
        u_val = int(vrow['u'])
        if u_val != row_idx or u_val in values_by_u or not (0 <= u_val < U):
            raise ValueError(f'validation/research_values.csv u column out of order or out of bounds at row {row_idx}: u={u_val}')
        if 'seconds' in vrow and abs(float(vrow['seconds']) - float(a['time'][u_val])) > 1.0e-6:
            raise ValueError(f'validation/research_values.csv seconds mismatch at u={u_val}')
        srow = select[u_val]
        for shared_k in ('display_k', 'master_A', 'shot', 'display_s'):
            if shared_k in vrow and shared_k in srow and vrow[shared_k] != srow[shared_k]:
                raise ValueError(f'validation/research_values.csv {shared_k!r} mismatch with research_selection.csv at u={u_val}')
        values_by_u[u_val] = vrow

    open_counts = {col: 0 for col in mvs}
    for u_idx in range(U):
        srow = select[u_idx]
        vrow = values_by_u[u_idx]
        ready = bool(
            observed[u_idx]
            and int(a['camera_count'][u_idx]) == 1
            and int(a['primary_source'][u_idx]) >= 0
        )
        for val_col, screen_col in mvs.items():
            s_flag = srow[screen_col]
            if s_flag not in ('0', '1'):
                raise ValueError(f'Invalid screen flag {screen_col}={s_flag!r} at u={u_idx}')
            cell = vrow[val_col]
            if s_flag == '1':
                if not ready:
                    raise ValueError(f'Unmeasured or non-unique instant u={u_idx} cannot open {val_col!r}')
                _parse_research_cell(val_col, cell)
                open_counts[val_col] += 1
            else:
                if cell != '':
                    raise ValueError(f'Closed screen {screen_col!r} has non-empty value in {val_col!r} at u={u_idx}')

    if 'counts' in usage and usage['counts'] != open_counts:
        raise ValueError('Open value counts in validation/research_values.csv do not match validation/research_usage.json counts')

    with runs_path.open(encoding='utf-8-sig', newline='') as fh:
        run_rows = list(csv.DictReader(fh))
    for r_idx, rrow in enumerate(run_rows):
        mcol = rrow['metric']
        if mcol not in mvs:
            raise ValueError(f'Unknown metric {mcol!r} in validation/research_runs.csv row {r_idx}')
        scr = mvs[mcol]
        u0, u1, n = int(rrow['u0']), int(rrow['u1']), int(rrow['n'])
        if not (0 <= u0 <= u1 < U and n == u1 - u0 + 1):
            raise ValueError(f'Invalid u bounds in validation/research_runs.csv row {r_idx}')
        if abs(float(rrow['elapsed_s']) - (u1 - u0) / hz) > 1.0e-6:
            raise ValueError(f'Invalid elapsed_s in validation/research_runs.csv row {r_idx}')
        shot0 = select[u0].get('shot')
        vals = []
        for uu in range(u0, u1 + 1):
            if select[uu][scr] != '1' or select[uu].get('shot') != shot0:
                raise ValueError(f'Run row {r_idx} ({mcol} u={u0}..{u1}) spans closed sample or shot boundary at u={uu}')
            vals.append(float(values_by_u[uu][mcol]))
        if (
            abs(float(rrow['mean']) - float(np.mean(vals))) > 1.0e-4
            or abs(float(rrow['minimum']) - float(np.min(vals))) > 1.0e-4
            or abs(float(rrow['maximum']) - float(np.max(vals))) > 1.0e-4
        ):
            raise ValueError(f'Run summary mismatch in validation/research_runs.csv row {r_idx}')

    with evs_path.open(encoding='utf-8-sig', newline='') as fh:
        ev_reader = csv.DictReader(fh)
        ev_fields = list(ev_reader.fieldnames or ())
        ev_rows = list(ev_reader)
    ev_prefixes = [c[:-2] for c in ev_fields if c.endswith('_n')]
    for e_idx, erow in enumerate(ev_rows):
        u0, u1, n = int(erow['u0']), int(erow['u1']), int(erow['n'])
        if not (0 <= u0 <= u1 < U and n == u1 - u0 + 1):
            raise ValueError(f'Invalid u bounds in validation/research_events.csv row {e_idx}')
        for pfx in ev_prefixes:
            if pfx not in mvs:
                raise ValueError(f'Unknown metric prefix {pfx!r} in validation/research_events.csv')
            k_n = int(erow[pfx + '_n'])
            actual_n = sum(1 for uu in range(u0, u1 + 1) if values_by_u[uu][pfx] != '')
            if k_n != actual_n:
                raise ValueError(f'Coverage mismatch in validation/research_events.csv row {e_idx} ({pfx})')
            mean_col = pfx + '_mean'
            if mean_col in erow:
                if k_n == n and n > 0:
                    if erow[mean_col] == '' or not math.isfinite(float(erow[mean_col])):
                        raise ValueError(f'Missing full-coverage mean in validation/research_events.csv row {e_idx} ({pfx})')
                elif erow[mean_col] != '':
                    raise ValueError(f'Imputed partial-coverage statistic in validation/research_events.csv row {e_idx} ({pfx})')

    return usage, definitions, select, values_by_u, open_counts, run_rows, ev_rows


def _parse_optional_table_row(row: dict[str, str], int_keys: tuple[str, ...]) -> dict:
    out = {}
    for k, v in row.items():
        if v == '':
            out[k] = None
        elif k in int_keys or k.endswith('_n'):
            out[k] = int(v)
        elif k in ('metric', 'family', 'id'):
            out[k] = v
        else:
            out[k] = float(v)
    return out


_FS_STRING_COLS = frozenset({'support', 'phase', 'L_edge', 'R_edge', 'edge'})
_FS_INT_COLS = frozenset({'flight_id', 'L_contact', 'R_contact', 'contact', 'travel_direction', 'knee_ice'})
_FS_DEPENDENCY_WINDOWS = (
    ('trajectory', ('pose',), 9),
    ('velocity', ('pose',), 10),
    ('acceleration', ('pose',), 15),
    ('vertical_velocity', ('pose',), 6),
    ('speed', ('velocity',), 0),
    ('curvature', ('velocity', 'acceleration'), 0),
    ('torso_rpm', ('torso_heading',), 8),
    ('clock_rps', ('torso_heading',), 6),
    ('support', ('L_contact', 'R_contact'), 0),
    ('flight', ('L_contact', 'R_contact'), 0),
    *(
        item
        for side in ('L', 'R')
        for item in (
            (f'{side}_blade_velocity', (f'{side}_foot',), 4),
            (f'{side}_yaw_rate', (f'{side}_heading',), 5),
            (f'{side}_contact', (f'{side}_foot',), 0),
            (f'{side}_travel', (f'{side}_blade_velocity', f'{side}_heading'), 0),
            (f'{side}_lateral_velocity', (f'{side}_travel',), 0),
            (f'{side}_lateral_velocity', (f'{side}_contact', f'{side}_heading'), 4),
            (f'{side}_edge', (f'{side}_contact', f'{side}_heading'), 4),
            (f'{side}_edge', (f'{side}_roll', f'{side}_blade_velocity'), 0),
            (f'{side}_roll', (f'{side}_ankle', f'{side}_foot', f'{side}_pitch', f'{side}_heading'), 0),
            (f'{side}_glide', (f'{side}_edge', f'{side}_lateral_velocity', 'speed'), 0),
        )
    ),
)


def _parse_fs_cell(col: str, raw: str):
    if raw == '':
        raise ValueError(f'Missing screened input {col!r}')
    if col in _FS_STRING_COLS:
        if col in ('L_edge', 'R_edge', 'edge') and raw not in ('inside', 'outside'):
            raise ValueError(f'Invalid screened edge value in {col!r}: {raw!r}')
        return raw
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f'Non-finite numeric value in {col!r}: {raw!r}')
    if col in _FS_INT_COLS:
        ival = int(raw)
        if float(ival) != val:
            raise ValueError(f'Expected integer code in {col!r}, got {raw!r}')
        return ival
    return val


def _load_and_verify_screened_tables_bundle(
    folder: Path,
    schema: dict,
    summary: dict | None,
    research_meta: dict,
    definitions: dict,
    select: list[dict[str, str]],
    sel_fields: list[str],
    U: int,
):
    if definitions.get('trial') is not False or definitions.get('stress_available') is not True:
        raise ValueError('Not a completed screened_tables selection')
    if not isinstance(definitions.get('stress_cases'), dict) or len(definitions['stress_cases']) != 12:
        raise ValueError('Incomplete stress_cases in validation/selection.json')
    if int(definitions.get('rows', -1)) != U or (
        'columns' in definitions and len(sel_fields) != int(definitions['columns'])
    ):
        raise ValueError('Row or column count mismatch in screened_tables selection')
    prog_expected = _programme_id_from_metadata(schema, summary)
    if 'programme' in definitions and prog_expected is not None and definitions['programme'] != prog_expected:
        raise ValueError(
            f"validation/selection.json programme {definitions['programme']!r} != package programme {prog_expected!r}"
        )

    cap_path = _safe_rel(folder, research_meta.get('capture', 'capture.csv'), 'schema.research')
    sk_path = _safe_rel(folder, research_meta.get('skates', 'skates.csv'), 'schema.research')
    fm_path = _safe_rel(folder, research_meta.get('frame_map', 'source_frames.csv'), 'schema.research')
    cm_path = _safe_rel(folder, research_meta.get('camera', 'cameras.csv'), 'schema.research')
    for req_p in (cap_path, sk_path, fm_path, cm_path):
        if not req_p.is_file():
            raise FileNotFoundError(f'Missing required screened_tables file: {req_p}')
    for dkey, fpath, label in (
        ('capture_sha256', cap_path, 'capture.csv'),
        ('skates_sha256', sk_path, 'skates.csv'),
        ('frame_map_sha256', fm_path, 'source_frames.csv'),
        ('camera_sha256', cm_path, 'cameras.csv'),
    ):
        actual = _sha256(fpath)
        if research_meta.get(dkey) != actual or definitions.get(dkey) != actual:
            raise ValueError(f'{label} SHA-256 mismatch against research binding ({dkey})')

    with cap_path.open(encoding='utf-8-sig', newline='') as fh:
        cap_rows = list(csv.DictReader(fh))
    with sk_path.open(encoding='utf-8-sig', newline='') as fh:
        sk_rows = list(csv.DictReader(fh))
    if len(cap_rows) != U or len(sk_rows) != 2 * U:
        raise ValueError('Row mismatch across research_selection.csv, capture.csv, and skates.csv')

    for u_idx, (cap_r, sel_r) in enumerate(zip(cap_rows, select)):
        sk_l, sk_r = sk_rows[2 * u_idx], sk_rows[2 * u_idx + 1]
        if (
            int(sel_r['u']) != u_idx
            or cap_r['u'] != sel_r['u']
            or sk_l['u'] != cap_r['u']
            or sk_r['u'] != cap_r['u']
            or (sk_l['side'], sk_r['side']) != ('L', 'R')
            or cap_r['motion_s'] != sel_r['seconds']
            or sel_r['flags'] != cap_r['flags']
            or sel_r['camera_count'] != cap_r['camera_count']
            or int(cap_r['primary_f'] or -1) != int(sel_r['primary_source'])
        ):
            raise ValueError(f'Mismatched u={u_idx} across selection, capture, and skates tables')

    screen_tags = [c[:-7] for c in sel_fields if c.endswith('_screen')]
    if not screen_tags:
        raise ValueError('No *_screen columns found in research_selection.csv')
    masks = {}
    screen_counts = {}
    summary_counts = definitions.get('summary') or {}
    for tag in screen_tags:
        sc_col, st_col, why_col = f'{tag}_screen', f'{tag}_state', f'{tag}_why'
        if st_col not in select[0] or why_col not in select[0]:
            raise ValueError(f'Missing _state or _why companion column for screen {tag!r}')
        arr = np.empty(U, dtype=bool)
        for u_idx, r in enumerate(select):
            fl = r[sc_col]
            if fl not in ('0', '1') or (fl == '1') != (r[st_col] == 'observed') or (fl == '1') != (not r[why_col]):
                raise ValueError(f'Inconsistent screen/state/why for {tag!r} at u={u_idx}')
            arr[u_idx] = fl == '1'
        masks[tag] = arr
        cnt = int(arr.sum())
        screen_counts[tag] = cnt
        if tag in summary_counts and cnt != int(summary_counts[tag]):
            raise ValueError(f'Screen {tag!r} open count {cnt} != validation/selection.json summary {summary_counts[tag]}')

    shots = [r['shot'] for r in select]
    rad_cfg = definitions.get('complete_same_shot_radius') or {}
    for child, parents, def_r in _FS_DEPENDENCY_WINDOWS:
        if child not in masks or any(p not in masks for p in parents):
            continue
        rad = int(rad_cfg.get(child, def_r)) if def_r > 0 else 0
        for u_idx in np.flatnonzero(masks[child]):
            u_idx = int(u_idx)
            if u_idx < rad or u_idx + rad >= U:
                raise ValueError(f'Open {child!r} at u={u_idx} violates stencil boundary radius {rad}')
            sh0 = shots[u_idx]
            if not all(shots[t] == sh0 and all(masks[p][t] for p in parents) for t in range(u_idx - rad, u_idx + rad + 1)):
                raise ValueError(f'Open {child!r} at u={u_idx} lacks complete same-shot dependency window')

    fcc = definitions['filtered_capture_columns']
    fsc = definitions['filtered_skate_columns']
    checked_cap = {}
    for col, tag in fcc.items():
        use = masks[tag]
        seq = [None] * U
        for u_idx in np.flatnonzero(use):
            u_idx = int(u_idx)
            rec = cap_rows[u_idx]
            if rec['calibrated'] != '1' or rec['observations'] != '1' or rec['camera_count'] != '1':
                raise ValueError(f'Unready capture row opened for {col!r} at u={u_idx}')
            seq[u_idx] = _parse_fs_cell(col, rec[col])
        checked_cap[col] = seq

    checked_sk = {'L': {}, 'R': {}}
    for s_i, side in enumerate(('L', 'R')):
        srecs = sk_rows[s_i::2]
        for col, btag in fsc.items():
            tag = btag if btag == 'cumulative_distance' else f'{side}_{btag}'
            use = masks[tag]
            seq = [None] * U
            for u_idx in np.flatnonzero(use):
                u_idx = int(u_idx)
                rec = srecs[u_idx]
                if rec['calibrated'] != '1' or rec['observations'] != '1' or rec['camera_count'] != '1':
                    raise ValueError(f'Unready skates[{side}] row opened for {col!r} at u={u_idx}')
                seq[u_idx] = _parse_fs_cell(col, rec[col])
            checked_sk[side][col] = seq

    return screen_tags, masks, screen_counts, checked_cap, checked_sk


def analyze(folder, frame=None, time=None, u_query=None, interval_spec=None):
    folder = Path(folder)
    schema = json.loads((folder / 'schema.json').read_text(encoding='utf-8-sig'))
    summary = (
        json.loads((folder / 'summary.json').read_text(encoding='utf-8-sig'))
        if (folder / 'summary.json').is_file()
        else None
    )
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

    F = len(a['pts'])
    J = len(a['view_to_capture'])
    U = len(a['time'])
    hz = float(schema['uniform_hz'])
    observed = a['capture_ok'] & (a['camera_count'] > 0)

    research_meta = _resolve_schema_research_binding(schema, summary, events)
    usage_file = folder / 'validation/research_usage.json'
    has_usage_artifacts = any(
        (folder / rel).exists()
        for rel in (
            'validation/research_usage.json',
            'validation/research_values.csv',
            'validation/research_runs.csv',
            'validation/research_events.csv',
        )
    )
    if research_meta is not None and has_usage_artifacts:
        raise ValueError(
            'Conflicting research bindings: schema research/research_scope and validation/research_usage* cannot coexist'
        )
    if has_usage_artifacts and not usage_file.is_file():
        raise ValueError(
            'Missing validation/research_usage.json binding for validation/research_*.csv tables; '
            'refusing unverified research extraction'
        )

    mode = 'legacy'
    usage_meta = None
    definitions = None
    select = []
    values_by_u = {}
    open_counts = {}
    run_rows = []
    ev_rows = []
    fs_screen_tags = []
    fs_masks = {}
    fs_checked_cap = {}
    fs_checked_sk = {}

    if usage_file.is_file():
        mode = 'research_usage'
        usage_meta, definitions, select, values_by_u, open_counts, run_rows, ev_rows = _load_and_verify_usage_bundle(
            folder, schema, summary, pose_sha256, a, observed
        )
    else:
        sel_rel = research_meta.get('selection', 'research_selection.csv') if isinstance(research_meta, dict) else 'research_selection.csv'
        def_rel = research_meta.get('definitions', 'validation/selection.json') if isinstance(research_meta, dict) else 'validation/selection.json'
        sel_path = _safe_rel(folder, sel_rel, 'schema.research')
        def_path = _safe_rel(folder, def_rel, 'schema.research')
        if not sel_path.is_file():
            raise FileNotFoundError(f'Missing research selection table: {sel_path}')
        sel_sha256 = _sha256(sel_path)

        def_sha256 = None
        if def_path.is_file():
            def_sha256 = _sha256(def_path)
            definitions = json.loads(def_path.read_text(encoding='utf-8-sig'))

        if research_meta is not None:
            if research_meta.get('pose_sha256') != pose_sha256:
                raise ValueError('pose.npz SHA-256 does not match schema research pose_sha256')
            if research_meta.get('selection_sha256') != sel_sha256:
                raise ValueError('research_selection.csv SHA-256 does not match schema research selection_sha256')
            if definitions is None or research_meta.get('definitions_sha256') != def_sha256:
                raise ValueError('validation/selection.json SHA-256 does not match schema research definitions_sha256')

        if definitions is not None:
            if 'sha256' in definitions and definitions['sha256'] != schema['source_sha256']:
                raise ValueError('validation/selection.json source sha256 does not match schema.source_sha256')
            if 'pose_sha256' in definitions and definitions['pose_sha256'] != pose_sha256:
                raise ValueError('validation/selection.json pose_sha256 does not match pose.npz')
            if 'selection_sha256' in definitions and definitions['selection_sha256'] != sel_sha256:
                raise ValueError('validation/selection.json selection_sha256 does not match research_selection.csv')
            if 'captures' in definitions and int(definitions['captures']) != U:
                raise ValueError('validation/selection.json captures does not match pose.npz')
            if 'rows' in definitions and int(definitions['rows']) != U:
                raise ValueError('validation/selection.json rows does not match pose.npz')

        with sel_path.open(encoding='utf-8-sig', newline='') as fh:
            sel_reader = csv.DictReader(fh)
            sel_fields = list(sel_reader.fieldnames or ())
            select = list(sel_reader)
        has_pose_sha12 = _verify_select_clock(select, U, observed, a, pose_sha256)

        has_use_cols = bool(sel_fields and any(k.startswith(('use_', 'why_')) for k in sel_fields))
        has_quantities = bool(definitions is not None and isinstance(definitions.get('quantities'), dict))
        has_filtered_tables = bool(
            definitions is not None
            and isinstance(definitions.get('filtered_capture_columns'), dict)
            and definitions['filtered_capture_columns']
            and isinstance(definitions.get('filtered_skate_columns'), dict)
            and definitions['filtered_skate_columns']
        )
        extra_sel_cols = set(sel_fields) - _LEGACY_SELECTION_COLS
        extra_def_keys = (set(definitions.keys()) - _LEGACY_DEFINITION_KEYS) if definitions is not None else set()
        has_non_legacy_artifacts = bool(
            has_use_cols or has_quantities or has_filtered_tables or has_pose_sha12 or extra_sel_cols or extra_def_keys
        )

        if has_non_legacy_artifacts and research_meta is None:
            raise ValueError(
                'Missing research binding (schema.research, schema.research_scope, or validation/research_usage.json) '
                'for non-legacy research selection table or definitions; refusing unverified research extraction'
            )
        if has_filtered_tables and not has_use_cols and not has_quantities:
            if research_meta is None:
                raise ValueError('Missing research binding for screened_tables selection artifacts')
            mode = 'screened_tables'
            fs_screen_tags, fs_masks, open_counts, fs_checked_cap, fs_checked_sk = _load_and_verify_screened_tables_bundle(
                folder, schema, summary, research_meta, definitions, select, sel_fields, U
            )
        else:
            if research_meta is not None and not (has_use_cols and has_quantities):
                raise ValueError('schema research binding is present but per-quantity use_* columns or definitions.quantities are missing')
            if has_use_cols != has_quantities:
                raise ValueError('Mismatch between research_selection.csv use_* columns and validation/selection.json quantities')
            if research_meta is not None and has_use_cols and has_quantities:
                mode = 'per_quantity'

    if mode == 'per_quantity':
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

        has_cal_col = bool(select and 'calibration' in select[0])
        for u_idx, row in enumerate(select):
            ready = bool(
                observed[u_idx]
                and int(a['camera_count'][u_idx]) == 1
                and int(a['primary_source'][u_idx]) >= 0
                and row.get('pose_screen') == '1'
                and (not has_cal_col or row['calibration'] in ('supported', 'conditional'))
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
        _verify_per_quantity_stencils(select, quantities, definitions, U)
        intervals_checked = _validate_and_extract_intervals(definitions, U, F, hz)
    else:
        intervals_checked = None

    if interval_spec is not None:
        if mode != 'screened_tables':
            raise ValueError('--interval is only supported on screened_tables bundles')
        i_field, i_first, i_last, i_side = interval_spec
        if not 0 <= i_first <= i_last < U:
            raise ValueError('Invalid u bounds')
        if i_side:
            if i_side not in ('L', 'R'):
                raise ValueError('Use L or R')
            if i_field not in fs_checked_sk[i_side]:
                raise KeyError(i_field)
            seq_slice = fs_checked_sk[i_side][i_field][i_first : i_last + 1]
        else:
            if i_field not in fs_checked_cap:
                raise KeyError(i_field)
            seq_slice = fs_checked_cap[i_field][i_first : i_last + 1]
        if i_field in _FS_STRING_COLS:
            raise ValueError(f'Numeric interval statistics unavailable for categorical field {i_field!r}')
        if any(v is None for v in seq_slice) or len({select[t]['shot'] for t in range(i_first, i_last + 1)}) != 1:
            raise ValueError('Unusable input to complete interval')
        arr_f = np.asarray(seq_slice, dtype=float)
        return dict(
            source_sha256=schema['source_sha256'],
            pose_sha256=pose_sha256,
            selection_format='screened_tables_v2',
            interval_query=dict(
                field=i_field,
                side=i_side or None,
                u_range=[i_first, i_last],
                count=int(arr_f.size),
                shot=select[i_first]['shot'],
                complete=True,
                values=arr_f.tolist(),
                mean=float(np.mean(arr_f)),
                min=float(np.min(arr_f)),
                max=float(np.max(arr_f)),
            ),
        )

    # Locate delivery clip frame f and map f -> j -> u along the physical exposure clock.
    if u_query is not None:
        if not 0 <= u_query < U:
            raise ValueError(f'Capture sample u={u_query} out of range [0, {U - 1}]')
        u = int(u_query)
        prim_cand = int(a['primary_source'][u])
        if prim_cand >= 0:
            frame = prim_cand
            j = int(a['source_to_view'][frame])
        else:
            matches_j = np.flatnonzero(a['view_to_capture'] == u)
            j = int(matches_j[0]) if len(matches_j) else -1
            frame = int(a['view_to_source'][j]) if j >= 0 else -1
    else:
        if time is not None:
            if not math.isfinite(time) or time < 0 or time > float(a['pts'][-1]):
                raise ValueError('Choose seconds between the first and last PTS')
            frame = int(np.argmin(np.abs(a['pts'] - time)))
        if frame is None:
            chosen_f = None
            if mode == 'per_quantity' and 'velocity' in definitions['quantities'] and open_counts.get('velocity', 0) > 0:
                best_u = max(
                    (u_i for u_i, r in enumerate(select) if r['use_velocity'] == '1' and int(a['primary_source'][u_i]) >= 0),
                    key=lambda u_i: float(select[u_i]['speed_mps']),
                    default=None,
                )
                if best_u is not None:
                    chosen_f = int(a['primary_source'][best_u])
            elif mode == 'research_usage' and open_counts.get('speed_mps', 0) > 0:
                scr = usage_meta['map_value_to_screen']['speed_mps']
                best_u = max(
                    (
                        u_i
                        for u_i in range(U)
                        if select[u_i][scr] == '1'
                        and values_by_u[u_i]['speed_mps'] != ''
                        and int(a['primary_source'][u_i]) >= 0
                    ),
                    key=lambda u_i: float(values_by_u[u_i]['speed_mps']),
                    default=None,
                )
                if best_u is not None:
                    chosen_f = int(a['primary_source'][best_u])
            elif mode == 'screened_tables' and open_counts.get('speed', 0) > 0:
                best_u = max(
                    (
                        u_i
                        for u_i in range(U)
                        if fs_checked_cap['speed_mps'][u_i] is not None and int(a['primary_source'][u_i]) >= 0
                    ),
                    key=lambda u_i: float(fs_checked_cap['speed_mps'][u_i]),
                    default=None,
                )
                if best_u is not None:
                    chosen_f = int(a['primary_source'][best_u])
            if chosen_f is None:
                valid_u = np.flatnonzero(observed & (a['primary_source'] >= 0))
                chosen_f = int(a['primary_source'][int(valid_u[0])]) if len(valid_u) else 0
            frame = chosen_f
        if not 0 <= frame < F:
            raise ValueError('Source frame out of range')

        j = int(a['source_to_view'][frame])
        if not 0 <= j < J:
            raise ValueError(f'Invalid exposure index j={j} mapped from frame f={frame}')
        u = int(a['view_to_capture'][j])
        if not 0 <= u < U:
            raise ValueError(f'Invalid capture instant u={u} mapped from exposure j={j}')
    prim_f = int(a['primary_source'][u])

    clock_info = dict(
        f=(frame if frame >= 0 else None),
        pts_s=(float(a['pts'][frame]) if frame >= 0 else None),
        repeated=(bool(a['repeat'][frame]) if frame >= 0 else False),
        view_sample=(j if j >= 0 else None),
        capture_sample=u,
        motion_s=float(a['time'][u]),
        primary_source_f=(prim_f if prim_f >= 0 else None),
        other_views_or_repeats=np.flatnonzero(a['view_to_capture'][a['source_to_view']] == u).tolist(),
        camera=(str(a['camera_name'][j]) if j >= 0 else None),
        camera_calibrated=(bool(a['camera_ok'][j]) if j >= 0 else False),
        capture_ok=bool(a['capture_ok'][u]),
        camera_count=int(a['camera_count'][u]),
    )

    if mode == 'per_quantity':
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
                edge_col = q_spec['fields'][0]
                code = q_fields[edge_col]
                q_item['edge_label'] = (
                    schema['edge'][code] if (is_open and code is not None and 0 <= code < len(schema['edge'])) else None
                )
            sample_quantities[q_name] = q_item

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
            intervals=intervals_checked,
        )
        selection_format = 'per_quantity_v2'
    elif mode == 'research_usage':
        mvs = usage_meta['map_value_to_screen']
        srow = select[u]
        vrow = values_by_u[u]
        sample_values = {}
        screen_groups = {}
        for val_col, screen_col in mvs.items():
            is_open = srow[screen_col] == '1' and vrow[val_col] != ''
            val = _parse_research_cell(val_col, vrow[val_col]) if is_open else None
            sample_values[val_col] = val
            grp = screen_groups.setdefault(
                screen_col,
                dict(use=(srow[screen_col] == '1'), screen=screen_col, fields={}),
            )
            grp['fields'][val_col] = val

        runs_covering_u = [
            _parse_optional_table_row(r, ('u0', 'u1', 'n'))
            for r in run_rows
            if int(r['u0']) <= u <= int(r['u1'])
        ]
        events_covering_u = [
            _parse_optional_table_row(r, ('u0', 'u1', 'n'))
            for r in ev_rows
            if int(r['u0']) <= u <= int(r['u1'])
        ]
        research_out = dict(
            available=True,
            binding_verified=True,
            program=usage_meta['program'],
            selection_version=f"{usage_meta['program']}.{usage_meta['version']}",
            scope=usage_meta.get('note', '').strip() or definitions.get('usage'),
            open_sample_counts=open_counts,
            sample=dict(
                f=frame,
                j=j,
                u=u,
                pts_s=float(a['pts'][frame]),
                motion_s=float(a['time'][u]),
                values=sample_values,
                quantities=screen_groups,
            ),
            intervals=dict(
                scope=usage_meta.get('aggregates'),
                contiguous_runs=dict(
                    table='validation/research_runs.csv',
                    row_count=len(run_rows),
                    covering_u=runs_covering_u,
                ),
                event_aggregates=dict(
                    table='validation/research_events.csv',
                    row_count=len(ev_rows),
                    covering_u=events_covering_u,
                ),
            ),
        )
        selection_format = 'research_usage_v2'
    elif mode == 'screened_tables':
        srow = select[u]
        fcc = definitions['filtered_capture_columns']
        fsc = definitions['filtered_skate_columns']
        cap_values = {col: fs_checked_cap[col][u] for col in fcc}
        sk_values = {
            side: {col: fs_checked_sk[side][col][u] for col in fsc}
            for side in ('L', 'R')
        }
        flat_values = dict(cap_values)
        for side in ('L', 'R'):
            for col, val in sk_values[side].items():
                flat_values[f'{side}_skate_{col}'] = val
        screen_groups = {}
        for tag in fs_screen_tags:
            is_open = bool(fs_masks[tag][u])
            raw_why = srow[f'{tag}_why']
            why_codes = [] if is_open else [w for w in raw_why.replace(';', '|').split('|') if w]
            screen_groups[tag] = dict(
                use=is_open,
                state=srow[f'{tag}_state'],
                why=why_codes,
                fields={},
            )
        for col, tag in fcc.items():
            screen_groups[tag]['fields'][col] = cap_values[col]
        for side in ('L', 'R'):
            for col, btag in fsc.items():
                tag = btag if btag == 'cumulative_distance' else f'{side}_{btag}'
                screen_groups[tag]['fields'][f'{side}_skate_{col}'] = sk_values[side][col]
        src_why_raw = srow.get('source_why', '')
        src_why = [w for w in src_why_raw.replace(';', '|').split('|') if w]
        research_out = dict(
            available=True,
            binding_verified=True,
            program=definitions.get('programme') or _programme_id_from_metadata(schema, summary),
            selection_version=definitions.get('version', 'screened_tables_v2'),
            scope=(research_meta or {}).get('scope') or definitions.get('usage'),
            open_sample_counts=open_counts,
            sample=dict(
                f=(frame if frame >= 0 else None),
                j=(j if j >= 0 else None),
                u=u,
                pts_s=(float(a['pts'][frame]) if frame >= 0 else None),
                motion_s=float(a['time'][u]),
                source_why=src_why,
                values=flat_values,
                capture=cap_values,
                skates=sk_values,
                quantities=screen_groups,
            ),
            intervals=dict(
                scope=definitions.get('no_inference_as_observation') or definitions.get('usage'),
                complete_same_shot_radius=definitions.get('complete_same_shot_radius'),
                whole_episode_requires_complete_single_shot=True,
            ),
        )
        selection_format = 'screened_tables_v2'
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
        selection_format = 'legacy_illustrative_masks_only'

    # Keep original neighbours. Never join samples across gaps after filtering.
    delta = np.linalg.norm(np.diff(a['trajectory'].astype(float), axis=0), axis=1)
    adjacent = observed[1:] & observed[:-1]
    path_seen = float(delta[adjacent].sum())

    raw_sample = None
    if j >= 0 and bool(a['camera_ok'][j]) and bool(a['capture_ok'][u]):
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
        selection_format=selection_format,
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
    when.add_argument('--u', type=int)
    when.add_argument('--interval', nargs=3, metavar=('FIELD', 'FIRST_U', 'LAST_U'))
    cli.add_argument('--side', choices=('L', 'R'), default=None)
    cli.add_argument('--json', type=Path)
    args = cli.parse_args()
    ispec = None
    if args.interval is not None:
        ispec = (args.interval[0], int(args.interval[1]), int(args.interval[2]), args.side or '')
    out = analyze(args.results, args.frame, args.time, u_query=args.u, interval_spec=ispec)
    text = json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False)
    if args.json:
        args.json.write_text(text + '\n', encoding='utf8')
    print(text)
