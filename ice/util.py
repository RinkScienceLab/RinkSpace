import atexit
import json
import threading
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import cv2
import numpy as np

cv2.setNumThreads(1)

_IMREAD_EXT = {
    1: cv2.IMREAD_GRAYSCALE,
    2: cv2.IMREAD_REDUCED_GRAYSCALE_2,
    4: cv2.IMREAD_REDUCED_GRAYSCALE_4,
    8: cv2.IMREAD_REDUCED_GRAYSCALE_8,
}
_FORWARD_STREAM_LIMIT = 48
_CACHE_CAPACITY = 32
_MAX_CURSORS = 4


class _Cursor:
    def __init__(self, path):
        import av
        self.path = path
        self.container = av.open(str(path))
        self.stream = self.container.streams.video[0]
        self.stream.thread_type = 'AUTO'
        self.frames = self.container.decode(self.stream)
        self.next_idx = 0
        self.busy = False
        self.stream_start = -1
        self.target_idx = -1

    def reopen(self):
        import av
        self.close()
        self.container = av.open(str(self.path))
        self.stream = self.container.streams.video[0]
        self.stream.thread_type = 'AUTO'
        self.frames = self.container.decode(self.stream)
        self.next_idx = 0

    def close(self):
        if self.container is not None:
            try:
                self.container.close()
            except Exception:
                pass
            self.container = None
            self.stream = None
            self.frames = None
            self.next_idx = -1


class _VideoReader:
    def __init__(self, path, key, target_wh):
        import av
        self.path = path
        self.key = key
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise RuntimeError('No video stream in input.mp4')
            stream = container.streams.video[0]
            self.width, self.height = target_wh or (stream.width, stream.height)
            packets = []
            for pkt in container.demux(stream):
                if pkt.pts is not None:
                    dts = pkt.dts if pkt.dts is not None else pkt.pts
                    packets.append((int(pkt.pts), int(dts), bool(pkt.is_keyframe)))
        self.pts = np.array(sorted(p[0] for p in packets), dtype=np.int64)
        self.num_frames = len(self.pts)
        kf_min, kf_seek = [], []
        if packets:
            n_pkt = len(packets)
            suffix_min = [0] * n_pkt
            cur = packets[-1][0]
            for k in range(n_pkt - 1, -1, -1):
                if packets[k][0] < cur:
                    cur = packets[k][0]
                suffix_min[k] = cur
            for k, (pts, dts, is_kf) in enumerate(packets):
                if is_kf or k == 0:
                    if not kf_min or suffix_min[k] >= kf_min[-1]:
                        kf_min.append(suffix_min[k])
                        kf_seek.append(min(pts, dts))
        self.kf_min_pts = np.array(kf_min, dtype=np.int64)
        self.kf_seek_ts = np.array(kf_seek, dtype=np.int64)
        self._cond = threading.Condition()
        self._cache = OrderedDict()
        self._cursors = []
        self._retired = False

    def _normalize_bgr(self, frame):
        im = frame.to_ndarray(format='bgr24')
        if im.shape[:2] != (self.height, self.width):
            interp = cv2.INTER_AREA if im.shape[1] > self.width else cv2.INTER_CUBIC
            im = cv2.resize(im, (self.width, self.height), interpolation=interp)
        return im

    def _stash(self, idx, bgr):
        bgr.flags.writeable = False
        self._cache[idx] = bgr
        self._cache.move_to_end(idx)
        while len(self._cache) > _CACHE_CAPACITY:
            self._cache.popitem(last=False)

    def _acquire_cursor(self, idx):
        while True:
            if idx in self._cache:
                self._cache.move_to_end(idx)
                return None, self._cache[idx], False
            covering = any(
                c.busy and (
                    (0 <= c.stream_start <= idx <= c.target_idx)
                    or (0 < idx - c.target_idx <= _FORWARD_STREAM_LIMIT)
                )
                for c in self._cursors
            )
            best = None
            best_dist = _FORWARD_STREAM_LIMIT + 1
            idle_any = None
            for c in self._cursors:
                if not c.busy:
                    if idle_any is None:
                        idle_any = c
                    dist = idx - c.next_idx
                    if 0 <= dist < best_dist:
                        best = c
                        best_dist = dist
            if best is not None:
                best.busy = True
                best.stream_start = best.next_idx
                best.target_idx = idx
                return best, None, True
            if covering:
                self._cond.wait()
                continue
            if len(self._cursors) < _MAX_CURSORS:
                c = _Cursor(self.path)
                stream_mode = 0 <= idx <= _FORWARD_STREAM_LIMIT
                c.busy = True
                c.stream_start = 0 if stream_mode else -1
                c.target_idx = idx
                self._cursors.append(c)
                return c, None, stream_mode
            if idle_any is not None:
                idle_any.busy = True
                idle_any.stream_start = -1
                idle_any.target_idx = idx
                return idle_any, None, False
            self._cond.wait()

    def _decode_with_cursor(self, cursor, idx, stream_mode):
        target_pts = int(self.pts[idx])
        if not stream_mode or cursor.next_idx < 0 or idx < cursor.next_idx:
            kf = max(0, int(np.searchsorted(self.kf_min_pts, target_pts, side='right')) - 1)
            while True:
                if kf == 0 and cursor.next_idx == 0:
                    first = None
                    break
                if kf < 0:
                    cursor.reopen()
                    first = None
                    break
                cursor.container.seek(int(self.kf_seek_ts[kf]), stream=cursor.stream,
                                      backward=True, any_frame=False)
                cursor.frames = cursor.container.decode(cursor.stream)
                first = next(cursor.frames, None)
                if first is not None and first.pts <= target_pts:
                    break
                kf -= 1
            if first is not None:
                f_idx = int(np.searchsorted(self.pts, first.pts))
                cursor.next_idx = f_idx + 1
                if first.pts == target_pts:
                    return self._normalize_bgr(first)
        for frame in cursor.frames:
            f_pts = frame.pts
            f_idx = int(np.searchsorted(self.pts, f_pts))
            cursor.next_idx = f_idx + 1
            if f_pts < target_pts:
                if stream_mode and idx - f_idx <= _CACHE_CAPACITY:
                    bgr = self._normalize_bgr(frame)
                    with self._cond:
                        self._stash(f_idx, bgr)
                        self._cond.notify_all()
                continue
            if f_pts == target_pts:
                bgr = self._normalize_bgr(frame)
                with self._cond:
                    self._stash(idx, bgr)
                return bgr
            break
        raise RuntimeError(f'Frame {idx} not cached')

    def read_bgr(self, idx):
        if idx < 0 or idx >= self.num_frames:
            raise RuntimeError(f'Frame {idx} not cached')
        with self._cond:
            cursor, cached, stream_mode = self._acquire_cursor(idx)
        if cached is not None:
            return cached
        broken = False
        try:
            return self._decode_with_cursor(cursor, idx, stream_mode)
        except Exception:
            broken = True
            raise
        finally:
            with self._cond:
                cursor.busy = False
                cursor.stream_start = -1
                cursor.target_idx = -1
                if broken or self._retired:
                    cursor.close()
                    if cursor in self._cursors:
                        self._cursors.remove(cursor)
                self._cond.notify_all()

    def retire(self):
        with self._cond:
            self._retired = True
            self._cache.clear()
            keep = []
            for c in self._cursors:
                if c.busy:
                    keep.append(c)
                else:
                    c.close()
            self._cursors = keep
            self._cond.notify_all()


_READER_LOCK = threading.Lock()
_ACTIVE_READER = None


def close_video():
    global _ACTIVE_READER
    with _READER_LOCK:
        old = _ACTIVE_READER
        _ACTIVE_READER = None
    if old is not None:
        old.retire()


atexit.register(close_video)


def _video_info(folder, target_wh=None):
    mp4 = folder/'input.mp4'
    if not mp4.is_file():
        return None
    resolved = mp4.resolve()
    st = resolved.stat()
    probe_file = folder/'work/probe.json'
    if probe_file.is_file():
        meta = json.loads(probe_file.read_text(encoding='utf-8-sig'))
        target_wh = (int(meta.get('width', 1920)), int(meta.get('height', 1080)))
    key = (str(resolved), st.st_mtime_ns, st.st_size, target_wh)
    return resolved, key, target_wh


def _video_reader():
    global _ACTIVE_READER
    spec = _video_info(Path('.'))
    if spec is None:
        return None
    resolved, key, target_wh = spec
    with _READER_LOCK:
        if _ACTIVE_READER is not None and _ACTIVE_READER.key == key:
            return _ACTIVE_READER
        old = _ACTIVE_READER
        _ACTIVE_READER = _VideoReader(resolved, key, target_wh)
        reader = _ACTIVE_READER
    if old is not None:
        old.retire()
    return reader


def probe():
    return json.loads(Path('work/probe.json').read_text(encoding='utf-8'))


def _read_frame(folder, open_reader, i, gray=False, scale=1):
    flag = _IMREAD_EXT[scale] + int(not gray)
    idx = int(i)
    if idx >= 0:
        cached = folder/f'work/frames/{idx:05d}.jpg'
        if cached.is_file():
            im = cv2.imread(str(cached), flag)
            if im is None:
                raise RuntimeError(f'Frame {i} not cached')
            return im
    reader = open_reader()
    if reader is None or idx < 0 or idx >= reader.num_frames:
        raise RuntimeError(f'Frame {i} not cached')
    im = reader.read_bgr(idx)
    if scale != 1:
        im = cv2.resize(im, (im.shape[1] // scale, im.shape[0] // scale), interpolation=cv2.INTER_AREA)
    if gray:
        return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return im if im.flags.writeable else im.copy()


def get(i, gray=False, scale=1):
    return _read_frame(Path('.'), _video_reader, i, gray, scale)


@contextmanager
def project_frames(folder):
    """Private decoder for a batch job, independent of the working directory.

    The caller owns one pool for the duration of a crop or mosaic pass.
    A portable viewer with no probe still uses the 1920 by 1080 canvas.
    Existing source JPEGs remain readable. Never create frame files.
    """
    root = Path(folder).resolve()
    reader = None
    lock = threading.Lock()

    def acquire():
        nonlocal reader
        with lock:
            if reader is None:
                spec = _video_info(root, (1920, 1080))
                if spec is None:
                    return None
                reader = _VideoReader(*spec)
            return reader

    def read(i, gray=False, scale=1):
        return _read_frame(root, acquire, i, gray, scale)

    try:
        yield read
    finally:
        if reader is not None:
            reader.retire()


def read_many(indices, func=get, threads=4):
    with ThreadPoolExecutor(threads) as pool:
        pending = deque()
        for i in indices:
            pending.append(pool.submit(func, i))
            if len(pending) > 2 * threads:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def jpg(name, img, quality=94):
    if not cv2.imwrite('work/' + name + '.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, quality]):
        raise IOError(name)


def label(im, text, x=2, y=18, size=.55, color=(60, 255, 255)):
    cv2.putText(im, str(text), (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(im, str(text), (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)
    return im


def sheet(ids, cols=3, w=540, draw=lambda i, im: im, name='sheet', scale=1):
    ids = list(ids)
    ims = []
    for i in ids:
        im = draw(i, get(i, False, scale))
        if len(im.shape) == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        h = round(im.shape[0] * w / im.shape[1])
        im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA if im.shape[1] > w else cv2.INTER_CUBIC)
        ims.append(label(im, i))
    while len(ims) % cols:
        ims.append(np.zeros_like(ims[0]))
    jpg(name, np.vstack([np.hstack(ims[i:i + cols]) for i in range(0, len(ims), cols)]))


def shots():
    meta = probe()
    profile = Path('program.json')
    if profile.exists():
        params = json.loads(profile.read_text('utf8'))
        if params.get('generic') and params['sha256'] == meta['sha256']:
            return [tuple(s['range']) for s in params['views']]
    cuts = [0] + meta['cuts'] + [meta['frames']]
    return list(zip(cuts, cuts[1:]))


def shot_ids():
    return np.repeat(np.arange(len(shots())), [b - a for a, b in shots()])


def unit(a, axis=-1):
    return a / np.maximum(1.e-8, np.linalg.norm(a, axis=axis, keepdims=True))


def write_json(path, val):
    def convert(a):
        if isinstance(a, np.ndarray):
            return a.tolist()
        if isinstance(a, np.generic):
            return a.item()
        raise TypeError(type(a))
    Path(path).write_text(json.dumps(val, ensure_ascii=False, indent=2, allow_nan=False, default=convert), encoding='utf8')
