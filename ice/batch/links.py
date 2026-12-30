"""Static link and portability audit of the complete library, including work JSON.

Provenance fields such as model and broadcast filenames are identifiers, not
download URLs. The original projection schema describes 'source' relative to
the project and the glTF validator describes 'uri' relative to the GLB.
"""
from collections import Counter
from html.parser import HTMLParser
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit, unquote, parse_qs
import re
from . import LIBRARY, load, read

DRIVE = re.compile(r'(?<![a-zA-Z])[a-zA-Z]:[\\/]|file://',re.I)
ROOTED = re.compile(r'^(?:[\\/]|~[\\/]|[a-z]:[\\/]|[a-z][a-z0-9+.-]*://)',re.I)
LINKS = {'href','src','poster','venue','event','segment','index','image','atlas','meta','replay',
         'analysis','data','report','review','project','profile','input','arcs','pose','schema',
         'events','scene','validation','verification','observations','full_rate','visual_review',
         'log','labels','file','visual','path','result','output','results','cover','url',
         'c3d','trc','jumps_csv','spins_csv','camera_audit','blade_audit'}
EXT = re.compile(r'\.(?:html?|json|svg|txt|jpe?g|png|npz|csv|mp4|js|css|pdf|md|trc|c3d|glb)(?:[?#].*)?$',re.I)


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = []
        self.anchors = set()

    def handle_starttag(self,tag,attrs):
        for key,value in attrs:
            if value is None:
                continue
            if key=='id':
                self.anchors.add(value)
            elif key in ('href','src','poster','action','xlink:href'):
                if not value.startswith('data:'):
                    self.urls.append(value)


@lru_cache(maxsize=512)
def parsed(f):
    parser = Links()
    parser.feed(read(f))
    parser.close()
    return parser


def values(value):
    if isinstance(value,str):
        yield '',value
    if isinstance(value,list):
        for sub in value:
            yield from values(sub)
    if isinstance(value,dict):
        for k,v in value.items():
            if isinstance(v,(dict,list)):
                yield from values(v)
            elif isinstance(v,str):
                yield k,v


def json_links(f,data):
    if f.name.startswith(('journey_','relocated_')) and isinstance(data,dict):
        yield from data.get('route',[])
    for key,v in values(data):
        # glTF validation uses JSON pointers into the GLB, e.g. /buffers/0.
        # Check absolute paths even in non-link metadata and lists of strings.
        if key=='pointer' and f.name=='gltf_validation.json' and v.startswith('/'):
            continue
        if ROOTED.match(v.strip()):
            raise ValueError('Non-relative JSON value in '+f.name+' ('+key+')')
        if (key in LINKS or key.endswith('_csv') or key in ('summary','media_audit')) and EXT.search(v):
            yield v
        if key=='uri' and v=='motion.glb' and f.name=='gltf_validation.json':
            yield '../motion.glb'
        if key=='source' and v=='input.mp4':
            parent = next((p for p in f.parents if (p/'ice-project.json').is_file()),None)
            if parent is not None:
                yield '../'*len(f.parent.relative_to(parent).parts)+'input.mp4'
    if f.parent.name=='weights' and 'models' in data:
        for model in data['models']:
            yield model['name']


def check(root=LIBRARY):
    root = Path(root).resolve()
    counts = Counter()
    problems = []
    parsed.cache_clear()
    sizes = {}
    def audit(f,url):
        u = urlsplit(url)
        path = unquote(u.path)
        if not url or u.scheme or u.netloc or ROOTED.match(path) or '\\' in path:
            return 'external, absolute or invalid'
        p = (f.parent/path).resolve() if path else f
        if not p.is_relative_to(root):
            return 'outside library'
        if not p.is_file():
            return 'target missing'
        if u.fragment and p.suffix.lower()=='.html' and unquote(u.fragment) not in parsed(p).anchors:
            return 'fragment missing'
        args = parse_qs(u.query, keep_blank_values=True)
        if 'f' in args and p.parent.name=='replay':
            meta = p.parent.parent/'meta.json'
            if meta not in sizes:
                a,b = load(meta)['source_frame_interval']
                sizes[meta] = b-a
            def frame(key):
                values = args.get(key, [])
                if len(values) == 1 and re.fullmatch('[0-9]+', values[0]):
                    value = int(values[0])
                    if value < sizes[meta]:
                        return value
            f0 = frame('f')
            if f0 is None:
                return 'replay frame outside clip'
            if 'a' in args or 'b' in args:
                first, last = frame('a'), frame('b')
                if first is None or last is None or first >= last or not first <= f0 <= last:
                    return 'invalid replay loop or target outside loop'
                counts['loop_links']+=1
            counts['frame_links']+=1
        counts['targets']+=1
    for f in sorted(root.rglob('*')):
        ext = f.suffix.lower()
        if ext not in ['.json','.html','.css','.md'] or not f.is_file():
            continue
        name = f.relative_to(root).as_posix()
        counts[ext[1:]]+=1
        s = read(f)
        if DRIVE.search(s):
            problems.append([name,'local absolute path'])
        refs = []
        if ext=='.html':
            refs = parsed(f).urls
        elif ext=='.json':
            refs = list(json_links(f,load(f)))
        elif ext=='.css':
            refs = [v.strip(' \'"') for v in re.findall(r'url\(([^)]+)\)',s) if not v.startswith('data:')]
        elif ext=='.md':
            refs = re.findall(r'\]\(([^)]+)\)',s)
        for url in refs:
            error = audit(f,url)
            if error:
                problems.append([name,url[:125],error])
    report = dict(counts=counts,errors=problems,passed=not problems)
    print('relative file checks',dict(counts),'issues',len(problems))
    if problems:
        raise ValueError(problems[:12])
    return report
