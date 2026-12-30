"""Tiered work-directory cache lifecycle management for completed library programs.

Only files strictly under <program>/work/ are ever considered for removal.
Deliverables, source media, annotations, logs, replay bundles, venues and
archives remain untouched.
"""
from collections import Counter
from pathlib import Path
import re
from . import load, slug
import ice.batch as _batch

_FROZEN_EXACT = {
    # Timeline & boxes needed by Program() / refresh
    'probe.json': 'timeline_boxes',
    'time.npz': 'timeline_boxes',
    'cadence.json': 'timeline_boxes',
    'boxes.npy': 'timeline_boxes',
    # Camera tracks & diagnostics copied during export
    'cameras.npz': 'camera_registration',
    'camera_test.json': 'camera_registration',
    'camera_stats.json': 'camera_registration',
    'clock_report.json': 'camera_registration',
    'sync_audit.json': 'camera_registration',
    # Minimal frozen solver & refresh re-export closed-loop states
    'motion.npz': 'solver_export',
    'events.json': 'solver_export',
    'event_check.json': 'solver_export',
    'body_scale.json': 'solver_export',
    'track.npz': 'solver_export',
    'ev8.npz': 'solver_export',
    'posture_review.json': 'solver_export',
    'support_report.json': 'solver_export',
    'ground.json': 'solver_export',
    'solution.npz': 'solver_export',
    'hands.npz': 'solver_export',
    'fingers.npz': 'solver_export',
    'hand_report.json': 'solver_export',
    'no_steel.npz': 'solver_export',
    'ablation.npz': 'solver_export',
    'curvature_inputs.npz': 'solver_export',
    'spot_report.json': 'solver_export',
    'spot_errors.json': 'solver_export',
    'contact_checks.json': 'solver_export',
}

_PERCEPTION_EXACT = {
    **_FROZEN_EXACT,
    # Detection
    'det.npz': 'timeline_boxes',
    # Compact camera & same-venue re-registration inputs
    'background.json': 'camera_registration',
    'keys.npy': 'camera_registration',
    'edge.npy': 'camera_registration',
    'rail.npy': 'camera_registration',
    # Neural perception & TTA caches
    'seg.npz': 'perception',
    'contours.npz': 'perception',
    'measure.npz': 'perception',
    'blade_choice.json': 'perception',
    'blade_transfer.json': 'perception',
    'instep_test.json': 'perception',
    'boot_instep.npz': 'perception',
    'boot_instep.json': 'perception',
    'appearance.npz': 'perception',
    'bootviews.npz': 'perception',
    'hmr_labels.json': 'perception',
    # Motion, body & solver observations
    'phase.npz': 'solver_export',
    'flight_signal.npz': 'solver_export',
    'flight_candidates.json': 'solver_export',
    'body.npz': 'solver_export',
    'orbit.npz': 'solver_export',
    'observations.npz': 'solver_export',
    'edge_test.npz': 'solver_export',
}

_RUN_LOG_RE = re.compile(r'^run_[a-z0-9_]+\.json$')
_CAMERA_PATTERNS = (
    re.compile(r'^fixed_\d+\.(?:npz|json)$'),
    re.compile(r'^moving_\d+\.(?:npz|json)$'),
    re.compile(r'^moving_\d+_matches\.npy$'),
    re.compile(r'^side_\d+\.npz$'),
    re.compile(r'^anchor_[a-z0-9_]+\.npz$'),
    re.compile(r'^lk_[a-z0-9_]+\.npz$'),
    re.compile(r'^(?:multi|near|long)_[a-z0-9_]+\.npy$'),
)
_ATLAS_RE = re.compile(r'^atlas_[a-z0-9_]+\.npz$')
_PERCEPTION_PATTERNS = (
    re.compile(r'^(?:rtm|vit|hmr)(?:_flip|_rot|_rot2|_ax-?\d+)?\.npz$'),
    re.compile(r'^blade(?:_[a-z0-9_]+)?\.npz$'),
)


def classify_work_file(rel_posix, mode='keep-perception', registration=None):
    """Return retention category name if whitelisted in work/, else None."""
    if mode not in ('keep-perception', 'frozen-only'):
        raise ValueError(f'Unknown slim mode {mode!r}')
    if '/' in rel_posix or '\\' in rel_posix:
        return None
    if rel_posix == 'partial.npz' or rel_posix.endswith('_partial.npz'):
        return None
    if _RUN_LOG_RE.match(rel_posix):
        return 'solver_export'
    if mode == 'frozen-only':
        return _FROZEN_EXACT.get(rel_posix)
    cat = _PERCEPTION_EXACT.get(rel_posix)
    if cat is not None:
        return cat
    if registration != 'surveyed_ptz' and _ATLAS_RE.match(rel_posix):
        return 'camera_registration'
    if any(p.match(rel_posix) for p in _CAMERA_PATTERNS):
        return 'camera_registration'
    if any(p.match(rel_posix) for p in _PERCEPTION_PATTERNS):
        return 'perception'
    return None


def _venue_registration(folder, library_root):
    rec = folder / 'ice-project.json'
    if not rec.is_file():
        return None
    venue_id = load(rec).get('venue_id')
    if not venue_id:
        return None
    venue_file = library_root / 'venues' / slug(venue_id) / 'venue.json'
    if not venue_file.is_file():
        return None
    return load(venue_file).get('registration')


def _format_bytes(num_bytes):
    if num_bytes >= 1024 ** 3:
        return f'{num_bytes / (1024 ** 3):.3f} GiB'
    if num_bytes >= 1024 ** 2:
        return f'{num_bytes / (1024 ** 2):.2f} MiB'
    if num_bytes >= 1024:
        return f'{num_bytes / 1024:.1f} KiB'
    return f'{num_bytes} B'


def discover_programs(event=None, segment=None, selected=(), *, library=None):
    lib = (Path(library) if library is not None else _batch.LIBRARY).resolve()
    events_root = lib / 'events'
    if not events_root.is_dir():
        raise ValueError(f'Missing events directory under {lib}')
    if event is not None:
        ev_slug = slug(event)
        ev_dir = events_root / ev_slug
        if not ev_dir.is_dir():
            raise KeyError(f'Unknown event {ev_slug!r}')
        event_dirs = [ev_dir]
    else:
        event_dirs = [d for d in sorted(events_root.iterdir()) if d.is_dir()]
    seg_slug = slug(segment) if segment is not None else None
    segment_dirs = []
    for ev_dir in event_dirs:
        if seg_slug is not None:
            cand = ev_dir / seg_slug
            if cand.is_dir():
                segment_dirs.append(cand)
        else:
            registry = ev_dir / 'event.json'
            if registry.is_file():
                seen = []
                for s in load(registry).get('segments', []):
                    cand = ev_dir / slug(s['id'])
                    if cand.is_dir():
                        seen.append(cand)
                for d in sorted(ev_dir.iterdir()):
                    if d.is_dir() and d not in seen:
                        seen.append(d)
                segment_dirs.extend(seen)
            else:
                segment_dirs.extend(d for d in sorted(ev_dir.iterdir()) if d.is_dir())
    if seg_slug is not None and not segment_dirs:
        raise KeyError(f'Unknown segment {seg_slug!r}')
    wanted = {slug(n) for n in selected} if selected else None
    folders = []
    for seg_dir in segment_dirs:
        candidates = [f.parent for f in seg_dir.glob('*/meta.json')]
        def order_key(p):
            m = load(p / 'meta.json')
            return m.get('order', m.get('source_slice_s', [0])[0]), p.name
        for f in sorted(candidates, key=order_key):
            m = load(f / 'meta.json')
            if [m['event_id'], m['segment_id'], m['slug']] != [seg_dir.parent.name, seg_dir.name, f.name]:
                raise ValueError('Invalid program directory ' + str(f))
            if wanted is None or f.name in wanted:
                folders.append(f.resolve())
    if wanted is not None:
        missing = wanted - {f.name for f in folders}
        if missing:
            raise KeyError(f'Unknown projects {missing}')
    if not folders:
        raise ValueError('No applicable projects')
    return folders, lib


def slim(event=None, segment=None, programs=(), *, mode='keep-perception',
         dry_run=False, force=False, library=None):
    if mode not in ('keep-perception', 'frozen-only'):
        raise ValueError(f'Unknown slim mode {mode!r}')
    folders, lib = discover_programs(event, segment, programs, library=library)
    events_root = (lib / 'events').resolve()

    # Preflight status check across all target programs before deleting anything.
    inspected = []
    for folder in folders:
        if not folder.is_relative_to(events_root) or len(folder.relative_to(lib).parts) != 4:
            raise ValueError(f'Expected library/events/<event>/<segment>/<program>: {folder}')
        meta = load(folder / 'meta.json')
        rec_path = folder / 'ice-project.json'
        rec = load(rec_path) if rec_path.is_file() else {}
        is_mirror = bool(rec.get('mirror')) or meta.get('status') == 'mirror'
        work = folder / 'work'
        entries = []
        if work.is_dir() and not work.is_symlink():
            work_resolved = work.resolve()
            for item in sorted(work.rglob('*')):
                if item.is_symlink() or item.is_file():
                    if not item.parent.resolve().is_relative_to(work_resolved):
                        raise ValueError(f'Unsafe path inside work/: {item}')
                    entries.append(item)
        status = meta.get('status')
        if is_mirror and not entries:
            inspected.append((folder, meta, True, work, entries))
            continue
        if status != 'complete' and not force:
            label = f"{meta['event_id']}/{meta['segment_id']}/{folder.name}"
            raise ValueError(
                f'Refusing to slim incomplete program {label} (status={status!r}); pass --force to override'
            )
        inspected.append((folder, meta, is_mirror, work, entries))

    tag = '[DRY-RUN] ' if dry_run else ''
    records = []
    total_del_files = 0
    total_del_bytes = 0
    total_kept_files = 0
    total_kept_bytes = 0
    total_categories = Counter()

    for folder, meta, is_mirror, work, entries in inspected:
        label = f"{meta['event_id']}/{meta['segment_id']}/{folder.name}"
        if is_mirror and not entries:
            print(f'{tag}{label} [mirror]: 0 deleted (0 B), 0 kept (0 B)', flush=True)
            records.append(dict(
                program=label, slug=folder.name, status=meta.get('status'), mirror=True,
                deleted_files=0, deleted_bytes=0, kept_files=0, kept_bytes=0, whitelist={}
            ))
            continue
        reg = _venue_registration(folder, lib)
        to_delete = []
        kept_files = 0
        kept_bytes = 0
        del_bytes = 0
        cats = Counter()
        for item in entries:
            rel = item.relative_to(work).as_posix()
            sz = 0 if item.is_symlink() else item.stat().st_size
            category = None if item.is_symlink() else classify_work_file(rel, mode=mode, registration=reg)
            if category is not None:
                kept_files += 1
                kept_bytes += sz
                cats[category] += 1
            else:
                to_delete.append(item)
                del_bytes += sz

        if not dry_run:
            work_resolved = work.resolve()
            for item in to_delete:
                if not item.parent.resolve().is_relative_to(work_resolved):
                    raise ValueError(f'Refusing to unlink outside work/: {item}')
                item.unlink()
            if work.is_dir():
                subdirs = sorted(
                    (d for d in work.rglob('*') if d.is_dir() and not d.is_symlink()),
                    key=lambda p: len(p.parts),
                    reverse=True,
                )
                for d in subdirs:
                    try:
                        if not any(d.iterdir()):
                            d.rmdir()
                    except OSError:
                        pass

        cat_summary = ', '.join(f'{k}={cats[k]}' for k in sorted(cats)) or 'none'
        print(
            f'{tag}{label} ({mode}): delete {len(to_delete)} files ({_format_bytes(del_bytes)}), '
            f'keep {kept_files} files ({_format_bytes(kept_bytes)}) [{cat_summary}]',
            flush=True,
        )
        total_del_files += len(to_delete)
        total_del_bytes += del_bytes
        total_kept_files += kept_files
        total_kept_bytes += kept_bytes
        total_categories.update(cats)
        records.append(dict(
            program=label,
            slug=folder.name,
            status=meta.get('status'),
            mirror=is_mirror,
            deleted_files=len(to_delete),
            deleted_bytes=del_bytes,
            kept_files=kept_files,
            kept_bytes=kept_bytes,
            whitelist=dict(sorted(cats.items())),
        ))

    cat_totals = ', '.join(f'{k}={total_categories[k]}' for k in sorted(total_categories)) or 'none'
    print(
        f'{tag}SUMMARY ({mode}, {len(records)} programs): '
        f'delete {total_del_files} files ({_format_bytes(total_del_bytes)}), '
        f'keep {total_kept_files} files ({_format_bytes(total_kept_bytes)}) [{cat_totals}]',
        flush=True,
    )
    return dict(
        mode=mode,
        dry_run=bool(dry_run),
        programs=records,
        deleted_files=total_del_files,
        deleted_bytes=total_del_bytes,
        kept_files=total_kept_files,
        kept_bytes=total_kept_bytes,
        whitelist=dict(sorted(total_categories.items())),
    )
