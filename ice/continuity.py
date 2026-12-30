"""Additional temporal likelihood for constrained refits on the capture clock."""
import numpy as np
import torch
from scipy.ndimage import maximum_filter1d

from .rig import huber, length, normalize


def chord_speed(seed, rate):
    """Velocity over 60 ms, centred on the same half-tick as the jerk.

    Interpolate the seed only. Both ends stay within the four samples
    covered by the phase and shot mask. At 50 Hz the endpoints are exact.
    """
    span = min(.060*rate, 3.)
    if span <= 1.:
        return length(seed[2:-1]-seed[1:-2])*rate
    outer = seed[3:]-seed[:-3]
    inner = seed[2:-1]-seed[1:-2]
    return length(torch.lerp(inner, outer, (span-1.)*.5))*(rate/span)


def temporal_differences(z, unit, rate):
    """Scale acceleration and jerk by dt^2 and dt^3 respectively.

    Detector noise is per exposure. Estimate its high-frequency contribution
    from the departure of the raw third difference from a local linear trend.
    This six-sample term vanishes even for linearly changing jerk. For iid
    position noise the squared stencil norms are 20 (third difference) and
    252 (fifth), so use the same noise scale on either capture clock.
    """
    r = rate/50.
    step = z[1:]-z[:-1]
    second = (step[1:]-step[:-1])/unit[:, None]
    third = second[1:]-second[:-1]
    noise = (third[2:]+third[:-2]-2.*third[1:-1])*(20./252.)**.5
    return second*(r*r), third*(r**3), noise


def reliability(uv, scale, joint, rail, contact, rate):
    """Per-side uncertainty neighbourhoods, in capture order, fixed for a solve."""
    def pulse(q):
        return np.abs(np.diff(q, axis=0, prepend=q[:1]))

    def spread(q):
        return maximum_filter1d(q, 2*max(1, round(.06*rate))+1, axis=0, mode='nearest')

    # Close ankle rays or a swap of horizontal order makes either association
    # ambiguous. Do not change the assignment or the discrete load decision.
    delta = (uv[:, 15]-uv[:, 16])/np.maximum(scale[:, None], 1.)
    overlap = np.clip(1.-np.linalg.norm(delta, axis=1)/.22, 0., 1.)
    crossing = pulse(np.sign(delta[:, 0])) > 1.
    ambiguity = spread(np.maximum(overlap, crossing))[:, None]
    change = spread(pulse((contact > .5).astype(float)))
    key = np.minimum(joint[:, 15:17], joint[:, 13:15])
    weak = np.clip(.65-np.minimum(key, rail), 0., .65)
    dropout = spread(np.maximum(pulse(rail), pulse(key)))
    free = 1.-np.clip(contact, 0., 1.)
    leg = 1.+.45*free+.65*weak+1.3*dropout+.9*ambiguity+1.25*change
    hand = joint[:, 9:11]
    wrist = 1.+.8*np.maximum(.7-hand, 0.)+1.4*spread(pulse(hand))
    return leg, wrist


def components(p):
    r = p.rig
    x = r.x
    xyz = torch.cat((r.rails[:, :, 1], x[:, 15:17], x[:, 13:15], x[:, 9:11],
                     x[:, 5:7], r.chest[:, None], r.head[:, None], x[:, 7:9]), dim=1)
    world = torch.cat((xyz, r.F, r.U), dim=1)
    rel = torch.cat((xyz-r.pelvis[:, None], r.F, r.U), dim=1)
    l, m = normalize(x[:, 11, :2]-x[:, 12, :2]).unbind(-1)
    a, b, z = rel.unbind(-1)
    pelvis = torch.stack((a*m[:, None]-b*l[:, None], a*l[:, None]+b*m[:, None], z), -1)
    return p.sequence(torch.cat((world, pelvis), dim=1))


class Continuity:
    """Bound changes in acceleration without imposing a target pose.

    Robust third differences are independent of the four-neighbour validation
    predictor. Coherent fast sweeps get more slack from a central chord of
    the *seed*. The optimizer cannot reduce cost by raising its own speed.
    """
    @torch.no_grad()
    def __init__(self, p, region, strength=1., adaptive=True, elastic=False, tail=0.):
        k = p.clock
        e = p.view.E
        leg, wrist = reliability(*(k.pack(p.np(t)) for t in
                                 (e['uv'], p.view.px_m, e['weight'], e['bladeq'], p.q)), p.rate)
        if not adaptive:
            leg.fill(1.)
            wrist.fill(1.)
        self.boot_sigma = .004
        if elastic:
            # During ambiguous associations, a tight trust region around every
            # toe and heel perpetuates the previous frame's association error.
            # Relax each *foot* as one unit. The contact and swept limits stay.
            slack = np.clip((leg-1.35)/1.4, 0., 1.)
            ankle = .004+.009*slack
            boot = np.column_stack((ankle, np.repeat(ankle, 3, axis=1)))
            self.boot_sigma = p.tensor(k.expand(boot))[:, :, None]
            leg *= 1.+1.6*slack
            wrist *= 1.25
        w = np.column_stack((leg, leg, np.sqrt(leg), wrist, np.ones((len(leg), 4)),
                             np.sqrt(wrist), leg, leg))
        # Scales in m and unit-vector chord lengths at 50 Hz.
        unit = [v*p.s for v in (.0036,)*2+(.0032,)*2+(.0025,)*2+(.0040,)*2+
                (.0023,)*2+(.0020, .0026)+(.0032,)*2]+[.006]*4
        self.sigma = p.tensor(unit*2)
        seed = components(p)
        chord = chord_speed(seed, p.rate)
        fast = (chord/p.tensor(([3.2*p.s]*14+[5.]*4)*2)).clamp_max(2.)
        inside = np.lib.stride_tricks.sliding_window_view(region, 4).all(1)
        shots = k.labels(p.C.shot, missing=-1)
        inside &= np.ptp(np.lib.stride_tricks.sliding_window_view(shots, 4), axis=1) == 0
        center = p.tensor((w[1:-2]+w[2:-1])*.5)
        both = torch.cat((center, center*.65), dim=1)
        self.weight = strength*both*p.tensor(inside[:, None])/(1.+fast.square())
        # Both neighbouring jerk windows must also be in this phase and shot.
        noise_ok = inside[:-2] & inside[1:-1] & inside[2:]
        self.noise_weight = self.weight[1:-1]*p.tensor(noise_ok[:, None])
        self.tail = tail

    def __call__(self, p):
        acc, change, noise = temporal_differences(components(p), self.sigma, p.rate)
        jerk = length(change)
        cost = huber(jerk, 2.5)+.12*huber(length(acc[1:]+acc[:-1])*.5, 2.)
        if self.tail:
            # A linear tail lets an isolated mistrack absorb several frames
            # of acceleration. Add curvature only beyond that noise scale.
            cost += self.tail*torch.relu(jerk-2.5).square()
        return (self.weight*cost).sum()+(self.noise_weight*huber(length(noise), 2.5)).sum()
