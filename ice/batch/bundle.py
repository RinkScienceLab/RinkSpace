"""Publish or byte-check a verified event's numerical motion distribution."""
import argparse
import hashlib
import json
import shutil
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from . import LIBRARY, load, sha, slug
from .catalog import is_verified

NAME = 'motion_bundle'
MANIFEST = NAME+'.json'
README = """# 赛事运动数据 · v2

在 motion_bundle.json 的 programs 中按 slug 和 segment_id 选择节目。每项文件的 path
从清单所在目录起算。bytes 和 sha256 供解压后复核。每套包含原始数值导出、动作复核标注、
采样率检查、相机留出验证和几何不变量。quality 中的间距检查使用骨架、靴和钢刃的代理几何。
视频、回放、对照图和工作缓存保留在完整节目库。

## 读取第一个节目

```python
import json
from pathlib import Path
import numpy as np

root = Path(".")
item = json.loads((root / "motion_bundle.json").read_text(encoding="utf-8"))["programs"][0]
with np.load(root / item["files"]["results/pose.npz"]["path"], allow_pickle=False) as d:
    frame_to_capture = d["view_to_capture"][d["source_to_view"]]
    measured = d["capture_ok"] & (d["camera_count"] > 0)
    time_s, body_m = d["time"][measured], d["body"][measured]
    start, end = item["display_window"]["u"]
    playback_m = d["body"][start:end + 1]
```

## 两种时间轴

- 原始切片 source_slice_s、source_frame_interval 为半开区间。切片帧 f 从 0 开始，
  画面时刻为 pts[f]，原视频帧号为 source_frame_interval[0] + f。标注使用切片帧号。
- 通过 source_to_view 和 view_to_capture 转到采集时刻 u。相邻镜头可能重叠或缺帧。
  采集钟 time[u] 以秒计。primary_source 为 −1 表示没有对应画面。
- display_window 的源帧、切片帧和 u 均含首尾。pose_available 表示可显示。
  camera_count 为 0 的时刻只用于回放。capture_flags 的 65536 位标记未标定特写续接。
  研究统计限于实测时刻。路程只累计两端均为实测的相邻步长，保留原采集时间轴。
- 每套的 results/schema.json 解释字段、单位、有效性和支撑代码。events.json 的 u0、u1
  是动作端点。技术跳按起落区间计，其他腾空单独计数。

## 坐标和交换

- body 为 25 个标记，hand 每侧 21 个点，rocker 每刀 5 个点。左右以运动员自身为准。
  米制原点位于冰场中央冰面，X 沿长边，Y 远离主机位，Z 向上。画面坐标以像素计，向右向下为正。
- rink_length_width_radius_m 依次为场地长、宽和圆角半径，wall_top_m 为上沿相对冰面的标高。
- GLB 使用米，将 (X,Y,Z) 变换为 (X,Z,−Y)。TRC 使用米，C3D 使用毫米。
  交换文件覆盖展示窗。TRC 的第 r 帧对应 u = first_u + r − 1。
  查阅 markers.json 的 non_metric_rows、closeup_rows 和 scene.json 解读标记和续接。
"""


def program(folder, meta):
    results = folder/'results'
    if meta['status'] != 'complete' or not is_verified(folder, meta):
        raise ValueError('Unverified program '+folder.name)
    summary = load(results/'summary.json')
    verify = load(folder/'logs/verification.json')
    camera = load(results/'validation/camera_test.json')
    invariants = load(results/'validation/invariants.json')
    markers = load(results/'markers.json')
    window = summary['display_window']
    if (not invariants['ok'] or window != markers['display_window']
            or window != load(results/'schema.json')['display_window']
            or window['clip_sha256'] != meta['clip_sha256']
            or window['u'] != [markers['first_u'], markers['last_u']]):
        raise ValueError('Stale exchange files in '+folder.name)
    fields = ('slug', 'segment_id', 'skater_name', 'clip_sha256',
              'source_frame_interval', 'source_slice_s', 'source_broadcast', 'source_audio')
    row = {k: meta[k] for k in fields}
    row['aliases'] = meta.get('aliases', [])
    metrics = summary['metrics'].copy()
    geometry = verify['geometry']
    grips = geometry['grips']
    # Keep the original coverage fields (world coordinates include gap poses).
    covered = geometry['metric_instants']+geometry['interpolated']
    metrics.update(world_coordinates=covered, interpolated=geometry['interpolated'],
                   no_world_coordinates=metrics['capture_instants']-covered)
    metrics.update({k: summary[k] for k in ('rotational_jumps', 'other_flights', 'spins')})
    quality = dict(heldout_rays_px=camera['heldout_rays_px'],
                   heldout_ice_normal_px=camera['heldout_ice_normal_px'],
                   rink_boundary_m=verify['finite']['rink_boundary_m'], invariants_passed=invariants['ok'],
                   valid_scalar_errors=verify['finite']['invalid_in_valid'],
                   interframe_groups=len(geometry['interframe']), separation_below=geometry['below'],
                   unresolved=geometry['unresolved'], grip_windows=len(grips),
                   grip_samples=sum(g['n'] for g in grips),
                   grip_max_mm=max((g['maximum_mm'] for g in grips), default=None),
                   reviewed_endpoints=geometry['contacts']['reviewed_endpoints'],
                   footwear=dict(glb=verify['checks']['scene']['footwear'],replay=verify['replay']['footwear']),
                   axial=verify['axial'], proportions=verify['proportions'], display=verify['display'])
    exchange = dict(first_u=markers['first_u'], last_u=markers['last_u'], samples=markers['rows'],
                    hidden=len(markers['missing_rows']), non_metric=len(markers['non_metric_rows']),
                    closeup=len(markers['closeup_rows']), marker_count=len(markers['markers']),
                    c3d_units=markers['c3d_units'], trc_units=markers['trc_units'], glb_units='m')
    files = {}
    paths = ['annotations/review.json'] + ['results/'+name for name in (
        'validation/cadence.json', 'validation/camera_test.json', 'validation/invariants.json',
        'pose.npz', 'motion.glb', 'motion.trc', 'motion.c3d', 'schema.json', 'markers.json', 'scene.json',
        'events.json', *sorted(verify['csv_sha256']))]
    for key in paths:
        source = folder/key
        files[key] = dict(path=source.relative_to(folder.parent.parent).as_posix(),
                          bytes=source.stat().st_size, sha256=sha(source))
    return dict(**row, display_window=window, wall_top_m=summary['wall_top_m'],
                rink_length_width_radius_m=summary['rink_length_width_radius_m'],
                metrics=metrics, quality=quality, exchange=exchange, files=files)


def inventory(event):
    rows = []
    for segment in load(event/'event.json')['segments']:
        base = event/slug(segment['id'])
        projects = [(p.parent, load(p)) for p in base.glob('*/meta.json')]
        for folder, meta in sorted(projects, key=lambda x: x[1]['order']):
            # Exclude locked earlier-delivery programs from incremental event bundles
            # even when all projects use the same data-only verification protocol.
            if meta.get('validation_scope') == 'data' and folder.name not in segment.get('locked_metadata', {}):
                rows.append(program(folder, meta))
    files = [v for row in rows for v in row['files'].values()]
    if not files:
        raise ValueError('No data projects')
    return dict(version=2, event_id=event.name,
                units='m, s, px unless otherwise specified in each schema. C3D uses mm.',
                path_base='Directory containing this manifest. All file paths use forward slashes.',
                program_count=len(rows), data_files=len(files),
                data_bytes=sum(v['bytes'] for v in files), programs=rows)


def check(path, data):
    payloads = {f['path']: f for p in data['programs'] for f in p['files'].values()}
    with ZipFile(path) as archive:
        if (archive.namelist() != [MANIFEST, 'README.md', *payloads]
                or archive.read(MANIFEST) != encoded(data) or archive.read('README.md') != README.encode()):
            raise ValueError('Stale archive inventory')
        for name, row in payloads.items():
            with archive.open(name) as stream:
                if (archive.getinfo(name).file_size != row['bytes']
                        or hashlib.file_digest(stream, 'sha256').hexdigest() != row['sha256']):
                    raise ValueError('Archive payload differs from '+name)


def encoded(data):
    return (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode()


def publish(event, verify=False):
    data = inventory(event)
    zip_path, manifest = event/(NAME+'.zip'), event/MANIFEST
    if verify:
        if manifest.read_bytes() != encoded(data):
            raise ValueError('Manifest differs from verified results')
        check(zip_path, data)
    else:
        # Stable member ordering and dates keep a second build reproducible.
        tmp = zip_path.with_suffix('.zip.new')
        pending = manifest.with_suffix('.json.new')
        pending.write_bytes(encoded(data))
        with ZipFile(tmp, 'w', compression=ZIP_DEFLATED) as archive:
            for name, raw in [(MANIFEST, encoded(data)), ('README.md', README.encode())]:
                archive.writestr(ZipInfo(name), raw, compress_type=ZIP_DEFLATED)
            for row in data['programs']:
                for item in row['files'].values():
                    info = ZipInfo(item['path'])
                    info.compress_type = ZIP_DEFLATED
                    with (event/info.filename).open('rb') as source, archive.open(info, 'w') as target:
                        shutil.copyfileobj(source, target, length=1024*1024)
        check(tmp, data)
        tmp.replace(zip_path)
        pending.replace(manifest)
    print('PASS', event.name, data['program_count'], 'programs', data['data_files'], 'files', sha(zip_path))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--event', type=slug, required=True)
    parser.add_argument('--verify', action='store_true', help='compare every entry with the current library')
    args = parser.parse_args()
    publish(LIBRARY/'events'/args.event, args.verify)
