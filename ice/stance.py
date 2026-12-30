"""Additional training cues for scale-dependent articulation and reviewed skating.

The trajectory, camera, raw observations and review have independent roles.
All adjustments here are initialization or terms inside a joint pose fit.
"""
import numpy as np
import torch

from .continuity import Continuity
from .rig import encode, normalize, length, huber, dot
from .skeleton import mass, norm, unit
from .ptz import ray
from .posture import suppress_reversed_rails, rail_order


def observed_extension(p):
    """Image extension alone is ambiguous for a foreshortened, flexed leg."""
    e, c = p.view.E, p.C
    uv, q = p.np(e['uv']), p.np(e['weight'])
    h, k, a = uv[:, 11:13], uv[:, 13:15], uv[:, 15:17]
    angle = np.degrees(np.arccos(np.clip((unit(h-k)*unit(k-a)).sum(-1), -1., 1.)))
    hip, ankle = (c.ray_directions(y, unit=True, safe=True) for y in (h, a))
    distance = norm(p.np(p.rig.x[:, 15:17])-c.optical_centers(safe=True)[:, None])
    span = norm(np.cross(hip, ankle))*distance
    confidence = q[:, 11:17].reshape(-1, 3, 2).min(1)
    link = p.B.segments['femur']+p.B.segments['tibia']
    weight = np.clip((13.-angle)/7., 0., 1.)*np.clip((confidence-.40)/.28, 0., 1.)
    weight *= np.clip((span/link-.865)/.102, 0., 1.)
    live = c.valid & ~c.dissolve & (p.M.spin == 0) & (p.M.flight == 0)
    weight *= live[:, None]*(p.np(p.q) > .5)
    return np.nan_to_num(weight)


def reviewed(p, key):
    for a, b, side in p.M.info.get(key, []):
        rows = np.flatnonzero((p.ids >= a) & (p.ids <= b))
        yield rows, 'LR'.index(side)


def reinitialize(p, strength):
    """Re-open knee, toe and sweep depth branches before L-BFGS."""
    r, c = p.rig, p.C
    x, f, up = (p.np(v).astype(float) for v in (r.x, r.F, r.U))
    hip, knee, ankle = x[:, 11:13], x[:, 13:15], x[:, 15:17]
    reach = norm(hip-ankle)
    total = p.B.segments['femur']+p.B.segments['tibia']
    fraction = p.B.segments['femur']/total
    load = p.np(p.q)
    # Move the proximal chain together if the new link sum cannot reach
    # the support. Keep the steel and camera points in the original frame.
    need = np.maximum(0., reach-total+.001)*load
    side = need.argmax(1)
    row = np.arange(len(x))
    shift = unit(ankle-hip)[row, side]*need.max(1)[:, None]
    x[:, :13] += shift[:, None]
    x[:, 23:25] += shift[:, None]
    pole = knee-(hip+(ankle-hip)*fraction)
    # Leave the small natural pole of an already extended knee alone.
    relax = np.clip(1.-.023*p.s/np.maximum(.001,norm(pole)), 0., 1.)
    knee -= pole*(strength*relax)[...,None]
    pix = p.np(p.view.E['uv'])
    ctr_all = c.optical_centers(safe=True)
    for j, leg in reviewed(p, 'turn_support'):
        # Seed a freely translating, common turning centre, tapering its
        # influence before the turn and after the free foot passes.
        rows = np.arange(max(0,j[0]-10), min(p.n,j[-1]+11))
        rows = rows[c.shot[rows] == c.shot[j[0]]]
        dist = np.maximum.reduce([j[0]-rows, rows-j[-1], np.zeros_like(rows)])
        weight = np.cos(dist*np.pi/22.)**2
        center = ankle[:,leg]+(r.ankle_back_m*f[:,leg]-r.ankle_up_m*up[:,leg])
        offset = (center[j,:2].mean(0)-center[rows,:2])*weight[:,None]
        ankle[rows,leg,:2] += offset
        knee[rows,leg,:2] += .5*offset
    for j, leg in reviewed(p, 'swing_through'):
        # Resolve the near/far ambiguity with a whole-pass branch, using
        # the relative 3-D observation to select the side of the hip plane.
        direction = c.ray_directions(pix[j,15+leg],j=j,unit=True,safe=True)
        limb = hip[j,leg]-ctr_all[j]
        foot_prior = p.B.xyz[j,15+leg]-p.B.xyz[j,11+leg]
        sign = np.sign(np.median((direction*foot_prior).sum(-1)))
        gap = norm(np.cross(limb,direction))
        along = (limb*direction).sum(-1)+sign*np.sqrt(np.maximum(.0,(.973*total)**2-gap**2))
        target = ctr_all[j]+direction*along[:,None]
        blend = np.sin(np.pi*np.clip(np.minimum(j-j[0],j[-1]-j)/8.,0.,1.)*.5)**2
        move = (target-ankle[j,leg])*blend[:,None]
        ankle[j,leg] += move
        knee[j,leg] += fraction*move
    for j, leg in reviewed(p, 'knee_slide'):
        support = 1-leg
        # Recover the flexed supporting shin where the visible knee has
        # substantial vertical error. Choose the ankle depth of the visible
        # foreground foot by solving the tibia sphere/ray intersection.
        ray_k = c.ray_directions(pix[j,13+support],j=j,unit=True,safe=True)
        anchor = knee[j,support]-ctr_all[j]
        target = ctr_all[j]+ray_k*(anchor*ray_k).sum(-1,keepdims=True)
        gap = knee[j,support,2]-target[:,2]
        wt = np.clip((gap-.04)/.09,0.,1.)*np.clip((p.np(p.view.E['weight'])[j,13+support]-.6)/.23,0.,1.)
        shift = target-knee[j,support]
        knee[j,support] += shift*wt[:,None]
        sight = unit(ankle[j,support]-ctr_all[j])
        legvec = ankle[j,support]-knee[j,support]
        along = (legvec*sight).sum(-1)
        reach = np.sqrt(np.maximum(0.,p.B.segments['tibia']**2-norm(np.cross(legvec,sight))**2))
        ankle[j,support,:2] -= (wt*(along+reach))[:,None]*sight[:,:2]
        # A rising knee behind a skirt can switch to the other knee ray.
        # Seed the exit from the last grounded and next visible shin.
        end = j[-1]
        last = min(len(x)-1, end+round(.30*p.rate))
        if last <= end+1 or c.shot[last] != c.shot[end]:
            continue
        t = np.arange(1, last-end)[:, None]/(last-end)
        for y in (knee, ankle):
            y[end+1:last, leg] = (1.-t)*y[end, leg]+t*y[last, leg]
    center = mass(x)
    raw = encode(x, f, up, p.s)
    raw[:, [0]+list(range(3, 17))] -= center[:, None]
    p.raw.copy_(p.tensor(raw))
    p.tr.copy_((p.tensor(center)-p.root0)/p.normalizer)


class Stance:
    """Second and third differences stay in the fit across kneel and rise."""
    @torch.no_grad()
    def __init__(self, p, initialize=True):
        k, c = p.clock, p.C
        self.ext = p.tensor(observed_extension(p))
        if initialize:
            reinitialize(p, p.np(self.ext))
            p.forward(3, True)
        orders = list(rail_order(c.ids, c.shot, c.valid, p.M.info))
        confidence = p.np(p.view.E['bladeq']).copy()
        suppress_reversed_rails(orders, p.np(p.view.E['blade']), confidence, p.np(p.view.px_m))
        p.view.E['bladeq'].copy_(p.tensor(confidence))
        live = k.labels(c.valid & ~c.dissolve & (p.M.flight == 0) & (p.M.spin == 0))
        self.reg = Continuity(p, live & (k.count == 1), 1., True, True, .40)
        self.gain = 1.
        self.blocks = {}
        for key in ('turn_support','paired_glide','swing_through','toe_brush','knee_slide'):
            self.blocks[key] = [(p.tensor(j).long(), leg) for j, leg in reviewed(p, key)]
        self.exits = []
        for j, leg in reviewed(p, 'knee_slide'):
            end = j[-1]
            ix = np.arange(max(0,end-round(.12*p.rate)), min(p.n, end+round(.46*p.rate)))
            ix = ix[(c.shot[ix] == c.shot[end]) & c.valid[ix]]
            if len(ix) > 3:
                self.exits.append((p.tensor(ix).long(),leg))

    def __call__(self, p):
        r, rate = p.rig, p.rate
        x = r.x
        # Only penalize the part above a small natural bend. Comfortably
        # bent knees with a short projected span do not receive this cue.
        bend = length(r.calf-r.femur)
        cost = self.gain*self.reg(p)+(self.ext*(torch.relu(bend-.125)/.065).square()).sum()
        for j, leg in self.blocks['paired_glide']:
            xy = r.middle[j, leg, :2]
            v = (xy[2:]-xy[:-2])*(rate/2.)
            f = normalize(r.F[j[1:-1], leg, :2])
            cross = f[:, 0]*v[:, 1]-f[:, 1]*v[:, 0]
            cost += huber(cross/.045, 2.).sum()
            cost += huber(length(v[1:]-v[:-1])*rate/2.5, 2.).sum()
            cost += (r.rocker[j,leg,:,2].amin(1)/.0014).square().sum()
        for j, leg in self.blocks['toe_brush']:
            h = r.rocker[j, leg, :, 2].amin(1)
            cost += (torch.relu(h-.006)/.001).square().sum()
        for j, leg in self.blocks['turn_support']:
            xy = r.middle[j, leg, :2]
            # The pivot is a fitted point. Rolling over a short chord and
            # pivoting about either end of the steel are both possible.
            center = xy.mean(0)
            cost += (length(xy-center)/.010).square().sum()
            cost += (length(xy[1:]-xy[:-1])*rate/.36).square().sum()
        for j, leg in self.blocks['swing_through']:
            sight = normalize(x[j, 11+leg]-p.view.center[j])
            v = x[j, 15+leg]-x[j, 11+leg]
            depth = dot(v,sight)
            speed = (depth[1:]-depth[:-1])*rate
            cost += ((speed/1.4).square()+(torch.relu(abs(speed)-2.25)/.30).square()).sum()
            cost += ((speed[1:]-speed[:-1])*rate/8.).square().sum()
            ray_error = (p.view.p[j,15+leg]-p.view.E['uv'][j,15+leg])/p.view.px_m[j,None]
            cost += (ray_error/.022).square().sum()
        for j, leg in self.blocks['knee_slide']:
            # Keep a visible supporting knee on its image ray, even at
            # large residuals where the generic robust loss has little pull.
            idx = 13+1-leg
            target = p.view.E['uv'][j, idx]
            conf = p.view.E['weight'][j, idx]
            delta = (p.view.p[j, idx]-target)/p.view.px_m[j,None]
            cost += ((delta/.009).square().sum(1)*conf.square()).sum()
        for j, leg in self.exits:
            z = x[j, 13+leg, 2]
            speed = (z[1:]-z[:-1])*rate
            cost += ((torch.relu(-speed-.08)/.045).square()+
                     (torch.relu(speed-1.30)/.06).square()).sum()
            cost += ((speed[1:]-speed[:-1])*rate/6.).square().sum()
            v = (p.view.p[j,13+leg,1]-p.view.E['uv'][j,13+leg,1])/p.view.px_m[j]
            cost += ((v/.012).square()*p.view.E['weight'][j,13+leg]).sum()
        return cost
