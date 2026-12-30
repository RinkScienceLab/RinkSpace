"""Local multi-program projects. All generated files live under library/."""
from pathlib import Path
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[2]
LIBRARY = ROOT / 'library'


def read(path):
    return Path(path).read_text(encoding='utf-8-sig')


def load(path):
    return json.loads(read(path))


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.new')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                   encoding='utf-8')
    tmp.replace(path)


def sha(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def slug(value):
    if not re.fullmatch('[a-z0-9][a-z0-9_-]*', value):
        raise ValueError(f'Invalid slug {value!r}')
    return value


def series(event, segment):
    return LIBRARY / 'events' / slug(event) / slug(segment)


def project(folder):
    path = Path(folder).resolve()
    proj_file = path / 'ice-project.json'
    external_ok = False
    if proj_file.is_file():
        rec = load(proj_file)
        external_ok = bool(rec.get('allow_external_project') or isinstance(rec.get('entity_binding'), dict))
    if not external_ok:
        if not path.is_relative_to((LIBRARY / 'events').resolve()) or len(path.relative_to(LIBRARY).parts) != 4:
            raise ValueError('Expected library/events/<event>/<segment>/<program>')
    for key in ('annotations', 'work', 'logs', 'results', 'replay'):
        (path / key).mkdir(exist_ok=True, parents=True)
    return path


def venue_dir(venue_id, folder=None):
    if folder is not None:
        proj_file = Path(folder).resolve() / 'ice-project.json'
        if proj_file.is_file():
            rec = load(proj_file)
            if rec.get('venue_dir'):
                vp = Path(rec['venue_dir'])
                return vp if vp.is_absolute() else (Path(folder).resolve() / vp).resolve()
    return LIBRARY / 'venues' / slug(venue_id)


# Existing callers may import the helper before the same-named submodule.
venue = venue_dir
