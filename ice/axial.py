"""Leg frames shared by the optimizer, discrete initializer and export checks.

Vectors point proximally along each bone. Positive axial rotation opens the
toe on either side. Angles are radians unless a name explicitly says degrees.
No horizontal heading or knee plane is required for an extended leg.
"""
import numpy as np
from .skeleton import center, dot, norm, normals, unit, turn

DEG = np.pi / 180.
LOWER, UPPER, BACK = -48.*DEG, 108.*DEG, 125.*DEG
WINDOW, EXCURSION, TURN = .28, .38, 110.*DEG


def _unit(x):
    return x / (((x*x).sum(-1, keepdims=True) + 1.e-12)**.5)


def _dot(a, b):
    return (a*b).sum(-1, keepdims=True)


def transport(v, a, b):
    """Shortest swing a -> b applied to v perpendicular to a.

    The two-reflection formula is well conditioned at zero bend. A fully
    inverted axis has no unique shortest swing. In its small polar cap choose
    the half-turn about the transverse axis, followed by the residual swing.
    All branches stay finite, including in reverse-mode differentiation.
    """
    d = 1. + _dot(a, b)
    t = v - (a+b)*(_dot(v, b)/d.clip(1.e-6, 2.))
    alternate = -v + (b-a)*(_dot(v, b)/(2.-d).clip(1.e-6, 2.))
    use = d < 1.e-4
    return _unit(t*(~use) + alternate*use)


def orthogonal(x, z):
    return _unit(x - _dot(x, z)*z)


def leg_frame(x, cross=np.cross, gravity=None):
    """Return calf, transported pelvis forward and flexion-aware forward.

    Smoothstep in 1-cos(flex) gives zero endpoint slopes. The bend plane
    contributes only once the two links resolve it, with no division by
    sin(flex) near full extension. The pelvis frame remains defined when
    its transverse axis or the skate points straight up.
    """
    hip = x[:, 11:13]
    knee = x[:, 13:15]
    lateral = _unit(hip[:, :1] - hip[:, 1:])
    thigh = _unit(hip - knee)
    trunk = _unit((x[:, 5:6]+x[:, 6:7])-(hip[:, :1]+hip[:, 1:]))
    # If image keypoints collapse the torso onto the hip line, the
    # Gram-Schmidt residual would be nearly zero. In that polar cap bring
    # in both proximal thigh axes and gravity, with zero endpoint slopes.
    a = ((abs(_dot(trunk, lateral))-.84)/.14).clip(0., 1.)
    if gravity is None:
        gravity = np.array([0., 0., 1.]) if isinstance(x, np.ndarray) else x.new_tensor([0., 0., 1.])
    fallback = .25*(thigh[:, :1]+thigh[:, 1:]) + gravity
    up = orthogonal(trunk + a*a*(3.-2.*a)*fallback, lateral)
    front = cross(lateral, up)
    calf = _unit(knee - x[:, 15:17])
    carried = transport(transport(front, up, thigh), thigh, calf)
    c = _dot(calf, thigh)
    bend = _unit(c*calf - thigh)
    a, b = np.cos(10.*DEG), np.cos(48.*DEG)
    t = ((a-c)/(a-b)).clip(0., 1.)
    mix = t*t*(3.-2.*t)
    # A completely folded pair is just as ambiguous as an extended one.
    # Taper to the transported axis in the antipodal cap.
    folded = ((c+1.)/.032).clip(0., 1.)
    mix = mix*folded*folded*(3.-2.*folded)
    # Only a shallow bend can plausibly be hyperextension. During a deep
    # crouch the folded trunk can be almost anti-parallel to the thigh.
    # Trust the resolved knee plane there, even when the hip swing alone
    # would transport the forward axis to the opposite side of the shin.
    agreement = _dot(carried, bend)
    visible = ((agreement+.93)/.40).clip(0., 1.)
    lo, hi = np.cos(32.*DEG), np.cos(62.*DEG)
    deep = ((lo-c)/(lo-hi)).clip(0., 1.)
    confidence = deep*deep*(3.-2.*deep)
    mix = mix * (confidence+(1.-confidence)*visible*visible*(3.-2.*visible))
    # Follow the shorter arc if the two proposals are almost opposite.
    # The extra tangent vanishes with zero slope at both ends and prevents
    # the normalized chord collapsing at the midpoint of a half-turn.
    tangent = cross(calf, carried)
    sign = 1.-2.*(_dot(tangent, bend) < 0.)
    cap = ((-.80-agreement)/.16).clip(0., 1.)
    guide = sign*(4.*mix*(1.-mix))**2 * (cap*cap*(3.-2.*cap))
    ref = _unit(carried + mix*(bend-carried) + guide*tangent)
    return calf, carried, ref


def components(x, f, cross=np.cross, gravity=None):
    calf, carried, ref = leg_frame(x, cross, gravity)
    projected = orthogonal(f, calf)
    sine = _dot(cross(ref, projected), calf)[..., 0]
    cosine = _dot(ref, projected)[..., 0]
    return sine, cosine


def outward(x, f):
    sn, cs = components(x, f)
    return np.arctan2(sn, cs) * np.array([1., -1.])


def relative_motion(x, f):
    """Horizontal pelvis frame for detecting unaccompanied changes of heading."""
    left = x[:, 11] - x[:, 12]
    yaw = np.arctan2(-left[:, 0], left[:, 1])
    ankle = turn(x[:, 15:17] - center(x, 11)[:, None], -yaw)
    return ankle, turn(f, -yaw)


def glide_evidence(x, f, up, contact, observed, motion, clock, scale, **gear_kw):
    """A fixed, unsigned tangent cue. Measure on the current starting pose.

    Both ends must move. In particular a moving ankle with a planted pick is
    not gliding. A sharp loss of speed or a crosswise skid during braking has
    no rolling constraint. Do not suppress a glide because F is reversed.
    """
    from scipy.ndimage import gaussian_filter1d, minimum_filter1d, maximum_filter1d
    from .skeleton import foot_shape
    rate = clock.rate
    _, rail, _ = foot_shape(x[:, 15:17], f, up, scale, **gear_kw)
    tip = clock.pack(rail[..., :2])
    v = rate*np.gradient(gaussian_filter1d(tip, .042*rate, axis=0), axis=0)
    velocity = v.mean(2)
    speed = norm(velocity)
    fast_end = norm(v).min(2)
    f0 = clock.pack(f)
    slip = abs(dot(unit(velocity), unit(f0[..., :2])))
    braking = rate*np.gradient(gaussian_filter1d(speed, .06*rate, axis=0), axis=0)
    axis = (motion.spin > 0) | (motion.flight > 0) | ~observed
    exclude = maximum_filter1d(clock.labels(axis, missing=True), 2*round(rate*.10)+1)
    q = minimum_filter1d(clock.pack(contact), 2*round(rate*.055)+1, axis=0)
    q = np.clip((q-.48)/.40, 0., 1.)
    q *= (speed > 1.2) & (fast_end > .88) & (abs(f0[..., 2]) < .30)
    q *= ~exclude[:, None] & (abs(braking) < 7.5) & ((braking > -3.) | (slip > .70))
    return unit(velocity), q


def _viterbi(cost, transition):
    """Minimum-cost path over time, including both signs of every observation."""
    back = np.zeros(cost.shape, np.int16)
    total = cost[0]
    for i in range(1, len(cost)):
        paths = total[:, :, None]+transition[i-1]
        back[i] = paths.argmin(1)
        total = paths.min(1)+cost[i]
    path = np.empty(cost.shape[:2], int)
    path[-1] = total.argmin(1)
    for i in range(len(cost)-2, -1, -1):
        path[i] = back[i+1, np.arange(2), path[i+1]]
    return path


def resolve_directions(x, f, up, contact, camera, motion, clock, evidence, scale, *, warm=False, **gear_kw):
    """Resolve directed boot hypotheses before the continuous solve.

    Costs combine the signed heel-to-pick image evidence, leg torsion and
    the unsigned glide tangent. Transitions operate in the leg and pelvis
    frames on the capture grid, so two views of one exposure share a sign.
    """
    valid = camera.valid & ~camera.dissolve
    tangent, glide = glide_evidence(x, f, up, contact, valid, motion, clock, scale, **gear_kw)
    x, f, up, q = map(clock.pack, (x, f, up, contact))
    f = unit(f)
    n = len(x)
    calf, carried, ref = leg_frame(x)
    lat = np.cross(calf, ref)*np.array([[1.], [-1.]])
    # Include the original pair, the two tangent signs and intermediate
    # alternatives. The latter let the path avoid a forced 180 degree jump
    # if a nearly end-on image changes depth branch.
    horizontal = np.concatenate([tangent, np.zeros_like(q[..., None])], axis=2)
    lean = dot(f, calf).clip(-.55, .60)[..., None]
    pool = [f, -f, horizontal, -horizontal]
    for a in (-30., 5., 46., 91.):
        pole = np.cos(a*DEG)*ref + np.sin(a*DEG)*lat
        pointed = pole*np.sqrt(1.-lean**2)+lean*calf
        level = unit(pole-pole[..., 2:]*np.array([0., 0., 1.]))
        pool.append(unit(pointed+(level-pointed)*q[..., None]))
    candidates = np.stack(pool, axis=2)
    pole = normals(candidates, calf[:, :, None])
    angle = np.arctan2(dot(pole, lat[:, :, None]), dot(pole, ref[:, :, None]))
    barrier = (np.maximum(LOWER-angle, 0.)/(8.*DEG))**2
    barrier += (np.maximum(angle-UPPER, 0.)/(10.*DEG))**2
    barrier += (np.maximum(abs(angle)-116.*DEG, 0.)/(4.*DEG))**2
    # Preserve the original pose when it is feasible and well supported.
    prior = (1.-dot(f[:, :, None], candidates))*(2.3 if warm else .9)
    prior[:, :, 1:] += 1.6 if warm else .24
    # At the entrance to a spread eagle the first monocular knee hypothesis
    # may itself have the wrong depth. A loaded foot moving along the hip axis
    # must point outwards even when that knee pole suggests the opposite.
    hip = x[:, 11]-x[:, 12]
    lateral = unit(hip[:, :2])
    across = abs(dot(tangent, lateral[:, None]))
    outward_sign = dot(unit(candidates[..., :2]), lateral[:, None, None])*np.array([[1.], [-1.]])
    turnout = glide*np.clip((across-.78)/.16, 0., 1.)
    cost = prior + barrier*(1.-.94*turnout[..., None]) + 5.*q[..., None]*candidates[..., 2]**2
    cost += 30.*turnout[..., None]*np.maximum(.65-outward_sign, 0.)**2
    cost[:, :, 2:4] += 1.e4*(glide[:, :, None] < .05)
    cost += 10.*glide[..., None]*(1.-dot(unit(candidates[..., :2]), tangent[:, :, None])**2)
    view = camera.rotation_matrices(safe=True) if hasattr(camera, 'rotation_matrices') else __import__('ice.ptz', fromlist=['basis']).basis(camera.cam)
    projected = np.einsum('nbki,nji->nbkj', candidates[clock.take], view[:, :2])
    blade = evidence['blade'][:, :, 1]-evidence['blade'][:, :, 0]
    confidence = valid[:, None]*evidence['bladeq'].clip(0., 1.)**2
    confidence *= np.clip(norm(blade)/24., 0., 1.)
    image = 1.-dot(unit(projected), unit(blade)[:, :, None])
    np.add.at(cost, clock.take, 4.2*confidence[..., None]*image)
    yaw = np.arctan2(-hip[:, 0], hip[:, 1])
    rel = turn(candidates.reshape(n, -1, 3), -yaw).reshape(candidates.shape)
    delta = rel[1:, :, None]-rel[:-1, :, :, None]
    rotation = norm(delta)
    twist = abs(angle[1:, :, None]-angle[:-1, :, :, None])
    transition = 1.8*np.log1p((rotation*clock.rate/4.2)**2)
    transition += .9*np.log1p((twist*clock.rate/4.5)**2)
    transition += (np.maximum(rotation-.30, 0.)/.29)**2
    path = _viterbi(cost, transition)
    result = candidates[np.arange(n)[:, None], np.arange(2), path]
    good = clock.labels(valid)[:, None]
    change = good & (path != 0)
    if warm:
        # A restart corrects a discrete sign error. Small changes, in
        # particular tilt and edge, are left to the continuous estimate.
        from scipy.ndimage import maximum_filter1d
        infeasible = abs(angle[:, :, 0]) > 116.*DEG
        suspect = maximum_filter1d(infeasible, 2*round(clock.rate*.12)+1, axis=0)
        change &= suspect & (dot(result, f) < .45)
    result = np.where(change[..., None], result, f)
    upright = unit(up*.40 + calf*.60)
    upright = upright + q[..., None]*(np.array([0., 0., 1.])-upright)*.72
    u = np.where(change[..., None], normals(upright, result), up)
    return clock.expand(result), clock.expand(u)
