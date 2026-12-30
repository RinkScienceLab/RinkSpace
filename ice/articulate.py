"""Calibrated cache refit with contact, depth and axial re-initialization."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .fit import Problem
from .stance import Stance
from .reconcile import adjust, grip_samples, tracking_surfaces, upright_region
from .validation import axial_check


def guard_region(p, state, valid, region):
    """Redetect active constraints after the global iterations move the feet."""
    k = p.clock
    danger = np.zeros(len(region), bool)
    for t, *_ in tracking_surfaces(*state(), p.s, valid, .0005):
        danger[t:t+2] = True
    h = p.np(p.minh)
    lifted = h-np.minimum(0., h.min(1, keepdims=True))
    danger |= k.labels(((lifted > .011) & (p.np(p.manual) > .5)).any(1))
    danger &= region
    radius = max(1, round(.20*p.rate))
    local = np.convolve(danger.astype(int), np.ones(2*radius+1, int), 'same') > 0
    return local & region


def free_motion(p):
    """Do not re-fit a jump or spin through another view of the same instant."""
    k, c = p.clock, p.C
    blocked = (p.M.flight != 0) | (p.M.spin != 0)
    blocked = np.bincount(k.take[blocked], minlength=len(k.grid)) > 0
    return k.labels(c.valid & ~c.dissolve) & ~blocked


class FitAnchor:
    """Hold the incoming torso, arms and root fixed across trust-region restarts.

    The rig stores head position and axes, shoulders through ankles, palms,
    then two pairs of skate axes. Only the distal legs and skate axes need
    the wider basin when the knee pole or a contact branch has changed.
    """
    def __init__(self, p):
        self.raw = p.raw.detach().clone()
        self.root = p.tr.detach().clone()
        self.distal = torch.zeros_like(self.raw[:1,:,:1], dtype=torch.bool)
        self.distal[:,11:15] = True
        self.distal[:,17:21] = True
        self.tight = .011*p.s

    def bounds(self, origin, guard):
        local = .023 if guard else .078
        center = torch.where(self.distal, origin, self.raw)
        sigma = torch.where(self.distal, local, self.tight)
        return center, sigma, self.root, .008


def run(output, start='fit9', steps=(145, 285), without_steel=False, resolve=False):
    torch.set_num_threads(4)
    p = Problem('cuda' if torch.cuda.is_available() else 'cpu', start, True, 'ev8')
    k, c = p.clock, p.C
    valid = k.labels(c.valid & ~c.dissolve, bridge=True)
    live = k.labels(c.valid & ~c.dissolve)
    active = free_motion(p)
    anchor = FitAnchor(p)
    with np.load('work/ev8.npz') as obs:
        if not np.array_equal(obs['ids'], c.ids):
            raise ValueError('Observation clock mismatch')
    p.view.calibrate_legs()
    with np.load(Path('work', start+'.npz')) as seed:
        if not np.array_equal(seed['ids'],c.ids):
            raise ValueError('Checkpoint clock mismatch')
        if 'lunge_contact' in seed:
            p.details['lunge_contact'] = seed['lunge_contact']
    with torch.no_grad():
        p.forward(3, True)
        p.continuity = Stance(p, initialize=resolve)
        # Branch initialization can shift a centre of mass. Exclude its
        # effects on the frozen phases as well as their gradients.
        keep = p.tensor(k.expand(~active)).bool()
        p.raw[keep] = anchor.raw[keep]
        p.tr[keep] = anchor.root[keep]
        p.forward(3, True)
        if without_steel:
            p.view.E['bladeq'].zero_()
    grips = grip_samples(p)

    def state():
        return [k.pack(p.np(v).astype(float)) for v in (p.rig.x, p.rig.F, p.rig.U)]

    def solve(stage, count, region, guard):
        near = tracking_surfaces(*state(), p.s, valid, .016)
        print('stage', stage, 'iterations', count, 'guard', guard, 'active', region.sum(),
              'constraints', len(near), flush=True)
        adjust(p, near, count, grips, strict_twist=True, upright=upright_region(p.rig),
               tracking=True, stage=stage, px_gain=0., tracking_region=region,
               boot_sigma=.009 if guard else .046, protect_support=guard,
               trust=anchor)
        x, f, _ = state()
        test = axial_check(x, f, live, p.rate, contact=k.pack(p.np(p.q)) > .5)
        print('axial', test['back_samples'], test['anomalous_turns'],
              'max turn', round(test['maximum_turn_deg'], 2), flush=True)

    for stage, count, gain in [(2,steps[0],.015), (3,steps[1]//3,.16), (3,steps[1]-steps[1]//3,1.)]:
        p.continuity.gain = gain
        if count:
            solve(stage, count, active, False)
    if not without_steel:
        for _ in range(3):
            region = guard_region(p, state, valid, active)
            if not region.any():
                break
            solve(3, 56, region, True)
    p.capture(output, 3)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output')
    parser.add_argument('--start', choices=('fit9','stance'), default='fit9')
    parser.add_argument('--steps', nargs=2, type=int, default=(145,285))
    parser.add_argument('--without-steel', action='store_true')
    parser.add_argument('--resolve', action='store_true', help='Resolve articulation from the current fit')
    opts = parser.parse_args()
    if (not opts.output.isidentifier() or not opts.start.isidentifier() or opts.output == opts.start
            or (Path('work',opts.output+'.npz').exists() and opts.output not in ('stance','no_steel'))):
        parser.error('Use an unused checkpoint name')
    if min(opts.steps) < 0 or sum(opts.steps) < 3:
        parser.error('Expected a positive iteration budget')
    run(**vars(opts))
