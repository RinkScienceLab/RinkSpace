"""Ground support of the illustrative boot, expressed in the rigid shoe frame.

The axes are anatomical right, forward and boot up. Coordinates here are
metres at unit body scale. No axes, marker positions or frame labels change.
"""
from functools import lru_cache
import numpy as np
from scipy.spatial import ConvexHull
from .skeleton import BOOT_SECTIONS, GEAR, foot_shape

# The origin is strictly inside the lower shell. Upper points
# are carried by the articulated cuff. The ankle ball fits in the tested
# clearance of the ankle joint.
ORIGIN = np.array([0., 0., .074])
CUFF_HEIGHT = .078
ANKLE = np.array([0., -GEAR['ankle_back'], GEAR['ankle_up']])
CUFF_RADIUS = .039
_, _, EDGE = foot_shape(np.repeat(ANKLE[None], 2, axis=0), np.array([[0., 1., 0.]]*2),
                         np.array([[0., 0., 1.]]*2), 1.)
EDGE = EDGE[0]


def _build_shell_planes(ankle, edge, boot_sections, origin=ORIGIN, cuff_radius=CUFF_RADIUS):
    phase = 2.*np.pi*np.arange(24)/24.
    co, si = np.cos(phase), np.sin(phase)
    sections = [np.column_stack([width*co, centre+depth*si, np.full_like(co, h)])
                for h, width, depth, centre in boot_sections]
    sections.append(ankle+cuff_radius*np.column_stack([co, si, np.zeros_like(si)]))
    hull = ConvexHull(np.concatenate([edge, *sections])-origin)
    equations = hull.equations
    planes = equations[:, :3]/-equations[:, 3:]
    return np.unique(np.round(planes, 10), axis=0)


@lru_cache(maxsize=1)
def shell_planes():
    """A lower shell inside the convex hull of measured support primitives.

    If all support points are above ice then every convex combination is
    also above ice, including interpolation on a triangle. Build this once,
    without sampling any poses or making the steel flex toward the floor.
    """
    return _build_shell_planes(ANKLE, EDGE, BOOT_SECTIONS)


def inside_shell(vertices, planes=None, origin=ORIGIN):
    v = np.asarray(vertices)-origin
    pl = shell_planes() if planes is None else planes
    extent = (v@pl.T).max(axis=-1, keepdims=True)
    return origin+v/np.maximum(1., extent)


def steel_strip(height=.014, width=.0019, *, edge=None, planes=None, origin=ORIGIN):
    """A bevel with a single lower contact line through all five rocker points."""
    ed = EDGE if edge is None else edge
    section = np.array([[0.,0.,0.], [width,0.,.003], [width,0.,height],
                        [-width,0.,height], [-width,0.,.003]])
    vertices = inside_shell((ed[:,None]+section[None]).reshape(-1,3), planes=planes, origin=origin)
    n = len(section)
    faces = []
    for i in range(len(ed)-1):
        for j in range(n):
            a = i*n+j
            b = i*n+(j+1)%n
            faces.extend([(a,a+n,b), (b,a+n,b+n)])
    last = n*(len(ed)-1)
    for j in range(1,n-1):
        faces.extend([(0,j,j+1), (last,last+j+1,last+j)])
    return vertices, np.array(faces)


def bound_boot_primitives(source=None):
    """Build `(origin, ankle, edge, sections, planes, gear_scale)` in metres if bound, else template unit-scale."""
    gear = getattr(source, 'gear', None)
    if gear is None:
        return ORIGIN, ANKLE, EDGE, np.asarray(BOOT_SECTIONS, dtype=float), shell_planes(), None
    gs = float(getattr(source, 'gear_scale', float(gear['rail']) / GEAR['rail']))
    origin = ORIGIN * gs
    ankle = np.array([0., -float(gear['ankle_back']), float(gear['ankle_up'])])
    rk = getattr(source, 'rocker_5pt', None)
    _, _, edge_pair = foot_shape(
        np.repeat(ankle[None], 2, axis=0),
        np.array([[0., 1., 0.]]*2),
        np.array([[0., 0., 1.]]*2),
        1.,
        gear=gear,
        rocker_5pt=rk,
        gear_scale=gs,
    )
    edge = edge_pair[0]
    bs = getattr(source, 'boot_sections', None)
    sections = np.asarray(bs, dtype=float) if bs is not None else np.asarray(BOOT_SECTIONS, dtype=float) * gs
    planes = _build_shell_planes(ankle, edge, sections, origin=origin, cuff_radius=CUFF_RADIUS * gs)
    return origin, ankle, edge, sections, planes, gs


def viewer_shell(source=None):
    origin, ankle, edge, _, planes, gs = bound_boot_primitives(source)
    s = 1.0 if gs is None else gs
    vertices, faces = steel_strip(.0045 * s, .0019 * s, edge=edge, planes=planes, origin=origin)
    return dict(origin=origin, ankle=ankle, radius=CUFF_RADIUS * s, height=CUFF_HEIGHT * s,
                planes=planes, metric_baked=(gs is not None),
                vertices=vertices, faces=faces)
