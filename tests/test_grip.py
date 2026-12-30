"""Synthetic geometry for the glove and finite steel contact model."""
from unittest import TestCase

import numpy as np

from ice.batch.qa import finger_rail_gap


def hand_at(x, y, z):
    """Place the five digits in parallel, with a common proximal plane."""
    digits = np.zeros((1, 21, 3), dtype=float)
    digits[:, 1:, 0] = x
    digits[:, 1:, 1] = y + np.tile(np.arange(4) * .02, 5)
    digits[:, 1:, 2] = z + np.repeat(np.arange(5) * .02, 4)
    return digits


class Grip(TestCase):
    def test_joined_palms_are_an_unordered_pair(self):
        from ice.posture import paired_palms
        from ice.body import free_arms
        from types import SimpleNamespace
        self.assertFalse(paired_palms('R_wrist','L_skate',.1))
        for a,b in [('L_palm','R_palm'),('R_palm','L_palm')]:
            self.assertTrue(paired_palms(a,b,.035))
            for bad in [0,-.02,np.inf,np.nan,True,None]:
                with self.assertRaises(ValueError):
                    paired_palms(a,b,bad)
            for other in (a, 'R_wrist', 'L_skate'):
                with self.assertRaises(ValueError):
                    paired_palms(a,other,.035)
            f=np.arange(8)
            c=SimpleNamespace(ids=f,shot=f*0,valid=f>=0,dissolve=f<0)
            m=SimpleNamespace(flight=f*0,info=dict(relations=[[2,4,a,b,.035]]))
            clk=SimpleNamespace(take=f,count=np.ones_like(f))
            free,_=free_arms(c,m,clk)
            np.testing.assert_array_equal(free,np.repeat(((f<2)|(f>4))[:,None],2,axis=1))

    def test_palm_distance_is_relative_to_body_scale(self):
        import torch
        from ice.fit import palm_pair_cost
        l=torch.zeros((3,3),dtype=torch.float64,requires_grad=True)
        r=torch.tensor([[.01,0,0],[.035,0,0],[.16,0,0]],dtype=l.dtype,requires_grad=True)
        q=palm_pair_cost(l,r,1.,.035)
        self.assertAlmostEqual(q.item(),palm_pair_cost(1.2*r+2,1.2*l+2,1.2,.035).item(),5)
        q.backward()
        torch.testing.assert_close(l.grad,-r.grad)
        self.assertLess(r.grad[0,0].item(),0.)
        self.assertAlmostEqual(r.grad[1,0].item(),0.,4)
        self.assertGreater(r.grad[2,0].item(),0.)
        self.assertTrue(torch.isfinite(r.grad).all())

    def test_finite_segments_and_intersection(self):
        rail = np.array([[[-.1, 0., 0.], [.1, 0., 0.]]])
        for x, y, z, expected in [
            (0., -.015, .008, .008),
            (.1, -.01, 0., 0.),
            (.115, -.01, 0., .015),
            (.115, .02, 0., .025),
            (0., -.08, .015, .025),
        ]:
            hand = hand_at(x, y, z)
            self.assertAlmostEqual(finger_rail_gap(hand, rail)[0], expected)
            self.assertAlmostEqual(finger_rail_gap(hand, rail[:, ::-1])[0], expected)
            self.assertAlmostEqual(finger_rail_gap(hand+10, rail+10)[0], expected)

    def test_parallel_point_and_wrist_exclusion(self):
        rail = np.array([[[0, -.1, 0], [0, .1, 0]], [[0, 0, 0], [0, 0, 0]]])
        hands = np.vstack([hand_at(.04, .02, .03), hand_at(.03, -.013, .04)])
        np.testing.assert_allclose(finger_rail_gap(hands, rail), [.05, .05])
        hands[0, 1:] = [.08, 0, 0]
        self.assertAlmostEqual(finger_rail_gap(hands, rail)[0], .08)

    def test_torso_twist_is_relative_to_the_back(self):
        from ice.balance import torso_cost
        import torch
        t=torch.tensor([[0.,0.,1.]])
        sh=torch.tensor([[0.,.25,0.]])
        hp=torch.tensor([[.12,.12,0.]])
        self.assertEqual(torso_cost(t,sh,hp),0.)
        twisted=torch.tensor([[.1,-.13,.01]],requires_grad=True)
        value=torso_cost(t,sh,twisted)
        self.assertGreater(value,10.)
        value.backward()
        self.assertTrue(torch.isfinite(twisted.grad).all())
        self.assertLess(twisted.grad[0,1],0.)
        self.assertGreater(torso_cost(t,sh,hp+1.2*t),10.)
        for rotation in ([[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]],
                         [[1.,0.,0.],[0.,-1.,0.],[0.,0.,-1.]]):
            r=torch.tensor(rotation)
            self.assertEqual(torso_cost(t@r,sh@r,hp@r),0.)
            torch.testing.assert_close(torso_cost(t@r,sh@r,twisted@r),value)

    def test_rail_direction_requires_three_consecutive_support_sightings(self):
        from types import SimpleNamespace as NS
        from ice.posture import support_rails
        t=np.arange(15)
        C=NS(ids=t+100,valid=t>=0,dissolve=t<0,shot=t*0)
        clock=NS(take=t.copy(),rate=50.)
        event=dict(a=4,b=10,reviewed=True)
        M=NS(info=dict(flights=[event]),support=t*0-1,flight=(t>4)&(t<10),spin=t*0)
        M.support[[4,10]]=[0,1]
        contact=np.full((15,2),.8)
        blade=np.zeros((15,2,2,2))
        blade[:,:,1,0]=80.
        q=np.zeros_like(contact)
        q[2:5]=q[10:13]=.4
        def selected():
            return support_rails(C,clock,M,dict(blade=blade,bladeq=q),t*0+400.,contact)
        j,k,n=selected()
        np.testing.assert_array_equal(j,[2,3,4,10,11,12])
        np.testing.assert_array_equal(k,[0,0,0,1,1,1])
        np.testing.assert_allclose(n,np.tile([0.,-1.],(6,1)))
        for arr,key,value in [(C.shot,2,5),(C.dissolve,3,True),(C.valid,4,False),
                              (q,(3,0),.1),(blade,(3,0,1,0),40.),(clock.take,3,2),
                              (M.spin,3,1),(M.support,3,1),(contact,(2,0),.2)]:
            saved=arr[key]
            arr[key]=value
            np.testing.assert_array_equal(selected()[0],[10,11,12])
            arr[key]=saved
        M.info['toe_steps']=[[110,110,'R','steep']]
        np.testing.assert_array_equal(selected()[0],[2,3,4])
        event['reviewed']=False
        self.assertEqual(len(selected()[0]),0)

    def test_rail_direction_uses_live_steel_weight(self):
        import torch
        from ice.fit import rail_direction_cost
        rail=torch.tensor([[[35.,6.],[100.,24.]]],requires_grad=True)
        normal=torch.tensor([[0.,-1.]])
        scale=torch.tensor([380.])
        q=torch.tensor([.4])
        loss=rail_direction_cost(rail,normal,scale,q)
        self.assertGreater(loss,0)
        loss.backward()
        self.assertTrue(torch.isfinite(rail.grad).all())
        self.assertLess(rail.grad[0,0,1],0.)
        torch.testing.assert_close(rail.grad.sum(1),torch.zeros(1,2))
        torch.testing.assert_close(rail_direction_cost(rail.flip(1)+45,normal,scale,q),loss)
        self.assertEqual(rail_direction_cost(rail,normal,scale,q*0),0.)
        self.assertEqual(rail_direction_cost(rail,normal*0,scale,q),0.)

    def test_reviewed_contact_keeps_its_own_height_gradient(self):
        import torch
        from ice.fit import support_gap_cost
        height=torch.tensor([[.021,0.],[.06,.001],[-.002,.014]],requires_grad=True)
        reviewed=torch.tensor([[1.,0.],[0.,1.],[1.,1.]])
        cost=support_gap_cost(height,reviewed,.002)
        cost.backward()
        grad=height.grad.numpy()
        np.testing.assert_array_equal(grad>0,[[True,False],[False,False],[False,True]])
        self.assertGreater(grad[0,0],grad[2,1])
        self.assertEqual(grad.min(),0.)

    def test_sideways_boot_clears_the_ice_independently_of_steel(self):
        from ice.skeleton import boot_clearance
        rail = np.array([[0., 1., 0.], [0., 1., 0.]])
        up = np.array([[0., 0., 1.], [1., 0., 0.]])
        origin = np.zeros((2, 3))
        height = boot_clearance(origin, rail, up, 1.)
        np.testing.assert_allclose(height, [.042, -.042])
        origin[:, 2] = .084
        np.testing.assert_allclose(boot_clearance(origin, rail, up, 2.), [.168, 0.])

    def test_shared_ice_correction_supports_side_contact_and_gap_checks(self):
        from ice.finalize import ground_shift
        from ice.skeleton import BOOT_SECTIONS
        from tests.dataset import ice_clearance
        dz=ground_shift(np.array([.002,.002,-.005,.012,.016]),
                        np.array([True,True,False,False,False]),
                        np.array([-.004,.001,.001,-.003,.015]))
        np.testing.assert_allclose(dz,[.004,-.001,.005,.003,0.])
        a=dict(capture_ok=np.ones(3,bool),camera_count=np.array([1,0,1]),
               forward=np.zeros((3,2,3)),up=np.zeros((3,2,3)),rocker=np.zeros((3,2,5,3)),
               body=np.zeros((3,25,3)),hand=np.zeros((3,2,21,3)))
        a['forward'][...,1]=1.
        a['up'][...,0]=1.
        a['rocker'][...,2]=.042
        self.assertAlmostEqual(ice_clearance(a,BOOT_SECTIONS)['boot'],0.)
        a['rocker'][1,1,2,2]=.039
        with self.assertRaises(AssertionError):
            ice_clearance(a,BOOT_SECTIONS)

    def test_slide_stats_use_rocker_origin_and_distinct_calibrated_instants(self):
        from ice.batch.independent import slide_heights
        from ice.batch.qa import boot_heights
        from ice.skeleton import GEAR
        rocker=np.zeros((3,2,5,3))
        rocker[:,:,[0,4],0]=[-GEAR['rail']/2,GEAR['rail']/2]
        rocker[:,:,[0,4],2]=[GEAR['tail_lift'],GEAR['tip_lift']]
        rocker[...,2]+=np.array([.010,.030,.090])[:,None,None]
        pose=dict(rocker=rocker,blade=rocker[:,:,[0,4]],capture_ok=np.array([True,True,False]),
                  forward=np.tile([1.,0,0],(3,2,1)),up=np.tile([0.,0,1],(3,2,1)),
                  view_to_source=np.arange(4),view_to_capture=np.array([0,0,1,2]),
                  camera_ok=np.array([True,True,True,False]))
        np.testing.assert_allclose(boot_heights(pose)[:,1],[.052,.072,.132])
        row,=slide_heights(pose,dict(knee_slide=[[0,3,'R']]))
        self.assertEqual(row['samples'],2)
        self.assertAlmostEqual(row['median_mm'],62.)
        self.assertAlmostEqual(row['max_mm'],72.)

    def test_one_knee_and_sideways_boot_need_no_steel_contact(self):
        from types import SimpleNamespace
        from ice.posture import sliding_boots
        from ice.clocking import Clock
        from ice.contact import classify
        ids = np.arange(24)
        review = dict(knee_slide=[[0,23,'L']],boot_slide=[[8,19,'R']])
        c = SimpleNamespace(ids=ids,valid=ids!=19,shot=ids*0)
        m = SimpleNamespace(info=review,omega=ids*0,flight=ids*0,spin=ids*0,support=ids*0-1)
        clk = Clock(c,SimpleNamespace(rate=50.),[{}])
        knee = np.tile([1.,0.],(len(ids),1))
        cues = sliding_boots(ids,review)
        np.testing.assert_array_equal(cues[:,1],(ids>=8)&(ids<=19))
        self.assertFalse(cues[:,0].any())
        # The second boot is close to the ice, so unreviewed steel contact
        # looks plausible, even though the shoe is actually on its side.
        fit = np.tile([-22.,2.],(len(ids),1))
        q,p = classify(fit,knee,c,clk,m)
        self.assertTrue((q[8:20]==0).all())
        self.assertLess(p[8:20].max(),1.e-6)
        self.assertTrue((q[~cues[:,1],1]>.5).all())
        unreviewed,_ = classify(fit,knee,c,clk,m,review=False)
        self.assertTrue((unreviewed[8:19,1]>.5).all())
        for extra in (dict(knee_slide=[]),dict(knee_slide=[[9,19,'L']]),
                      dict(visible_free=[[15,17,'R']]),dict(toe_steps=[[8,23,'both']]),
                      dict(boot_slide=[[-1,7,'L']])):
            with self.assertRaises(ValueError):
                sliding_boots(ids,dict(review,**extra))

    def test_reviewed_depth_order_has_no_attraction_and_recovers_reversals(self):
        import torch
        from ice.fit import depth_order_cost
        from ice.rig import huber
        gap=torch.tensor([-.2,-.09,.03,.12,.36],requires_grad=True)
        cost=depth_order_cost(gap,.085)
        torch.testing.assert_close(cost[2:],huber(torch.relu(.085-gap[2:])/.016,2.5))
        cost.sum().backward()
        self.assertLess(gap.grad[0].item(),gap.grad[1].item())
        self.assertTrue(torch.all(gap.grad[:3]<0))
        torch.testing.assert_close(gap.grad[3:],torch.zeros(2))

    def test_clearance_between_joints_and_across_boot_tips(self):
        import torch
        from ice.balance import segment_gap
        # Crossed in projection, parallel overlap, endpoint, collapsed link.
        a = torch.zeros(4,3,dtype=torch.double,requires_grad=True)
        b = torch.tensor([[1.,0.,0.]]*3+[[0.,0.,0.]],dtype=a.dtype)
        c = torch.tensor([[.4,-1.,.01],[.7,.015,0.],[1.03,0.,0.],[.2,0.,0.]],dtype=a.dtype)
        d = torch.tensor([[.4,2.,.01],[1.3,.015,0.],[1.07,.01,0.],[0.,.2,0.]],dtype=a.dtype)
        want = [.01,.015,.03,np.sqrt(.02)]
        for i,j,k,l in ((a,b,c,d),(d,c,b,a),(b,a,c,d),(c,d,a,b)):
            np.testing.assert_allclose(segment_gap(i,j,k,l).detach(),want,atol=1.e-7)
        result=segment_gap(a,b,c,d)
        result.sum().backward()
        self.assertTrue(torch.isfinite(a.grad).all())
        self.assertAlmostEqual(a.grad[0,2].item(),-.6,places=5)
        self.assertAlmostEqual(a.grad[2].abs().sum().item(),0.)

    def test_free_leg_fold_is_soft_and_uses_capture_time(self):
        import torch
        from ice.balance import leg_fold_cost
        span = torch.tensor([[.50],[.38]],requires_grad=True)
        knee = torch.zeros_like(span)
        one = lambda x:x
        two = lambda x:torch.stack([x[0],x.mean(0),x[1]])
        self.assertEqual(leg_fold_cost(span,knee,one,25.).item(),0.)
        self.assertEqual(leg_fold_cost(span,knee,two,50.).item(),0.)
        loss=leg_fold_cost(span,knee,one,50.)
        self.assertGreater(loss.item(),0.)
        loss.backward()
        self.assertLess(span.grad[1].item(),0.)
        self.assertAlmostEqual(span.grad.sum().item(),0.)
        short = torch.full_like(span,.15)
        self.assertEqual(leg_fold_cost(short,knee+1.,one,50.).item(),0.)
        self.assertGreater(leg_fold_cost(short,knee,one,50.).item(),0.)

    def test_bent_knee_and_toe_share_a_shank_frame(self):
        import torch
        from ice.balance import shank_cost
        calf=torch.tensor([[0.,0.,1.]])
        femur=torch.tensor([[-.8,0.,-.6]])
        toe=torch.tensor([[.8,0.,-.6]])
        self.assertEqual(shank_cost(femur,calf,toe).item(),0.)
        self.assertEqual(shank_cost(calf,calf,-toe).item(),0.)
        # Free pitch around the transverse axis, but not a backward toe.
        phi=torch.tensor([2.6],requires_grad=True)
        reverse=torch.stack([phi.cos(),phi.sin(),torch.zeros_like(phi)],1)
        wrong=shank_cost(femur,calf,reverse)
        self.assertGreater(wrong.item(),0.)
        torch.testing.assert_close(wrong,shank_cost(*(x.roll(1,1) for x in (femur,calf,reverse))))
        wrong.backward()
        self.assertGreater(phi.grad.item(),0.)

    def test_folded_skate_restart_stays_in_grip_on_opposite_support(self):
        from types import SimpleNamespace
        from ice.body import resolve_held_skate
        n=24
        t=np.arange(n)
        C=SimpleNamespace(ids=200+t,valid=t>=0,dissolve=t==17,shot=t>=11)
        M=SimpleNamespace(info=dict(relations=[[202,221,'R_wrist','L_skate',.09]]),
                          spin=t<21,flight=t==20,support=(t!=19).astype(int))
        clock=SimpleNamespace(rate=50.,count=np.where(t==18,2,1),take=t)
        x=np.zeros((n,25,3))
        x[:,13:15,2]=1.
        x[:,11:13]=[-.8,0.,.4]
        F=np.zeros((n,2,3));F[...,0]=1.
        F[[1,10,17,18,19,20,21,22],:]*=-1.
        U=np.zeros_like(F);U[...,2]=1.
        old=x.copy(),F.copy(),U.copy()
        resolve_held_skate(x,F,U,C,M,clock)
        np.testing.assert_array_equal(x,old[0])
        changed=np.any(F!=old[1],axis=-1)
        np.testing.assert_array_equal(changed[:,0],(t>=2)&(t<=10))
        self.assertFalse(changed[:,1].any())
        self.assertGreater(F[10,0,0],.9)
        np.testing.assert_allclose((U*F).sum(2),0.,atol=1.e-7)
        np.testing.assert_allclose(np.linalg.norm(U,axis=2),1.)
        np.testing.assert_array_equal(U[~changed],old[2][~changed])

    def test_free_foot_opens_without_reversing_the_bent_knee(self):
        from types import SimpleNamespace
        from ice.ptz import project
        from ice.body import resolve_release
        t=np.arange(40)
        cam=np.tile([0.,0.,0.,np.log(1300.)],(len(t),1))
        camera=np.tile([0.,-8.,1.],(len(t),1))
        C=SimpleNamespace(ids=100+t,valid=t>=0,dissolve=t<0,shot=t*0,cam=cam,center=camera)
        M=SimpleNamespace(info=dict(relations=[[102,114,'R_wrist','L_skate',.09]]),
                          spin=t>=0,flight=t<0,support=np.ones_like(t))
        clock=SimpleNamespace(rate=50.,count=t*0+1,take=t)
        for sign in [1.,-1.]:
            truth=np.zeros((len(t),25,3))
            truth[...,2]=1.
            truth[:,13]=truth[:,11]+.36*np.array([-.6*sign,.8,0.])
            truth[:,15]=truth[:,13]+.34*np.array([-.8*sign,-.6,0.])
            uv=project(truth,cam[:,None],camera[:,None])
            E=dict(uv=uv.copy(),weight=np.ones(uv.shape[:2]))
            start=truth.copy()
            start[15:25,13]=truth[15:25,11]+.36*np.array([-.6*sign,-np.sqrt(.48),.4])
            start[15:25,15]=start[15:25,13]+.34*np.array([-.8*sign,.6,0.])
            F=np.zeros((len(t),2,3));F[...,0]=1.
            U=np.zeros_like(F);U[...,2]=1.
            x=start.copy()
            resolve_release(x,F,U,C,M,clock,E)
            np.testing.assert_allclose(x,truth,atol=1.e-6)
            np.testing.assert_allclose((F*U).sum(2),0.,atol=1.e-6)
            np.testing.assert_array_equal(E['uv'],uv)
            for arr,bad in [(C.shot,2),(C.dissolve,True),(M.flight,1),(M.support,0),
                            (clock.count,2),(clock.take,23),(E['weight'][:,15],.05)]:
                old=arr[19]
                arr[19]=bad
                x=start.copy()
                resolve_release(x,F,U,C,M,clock,E)
                np.testing.assert_array_equal(x,start)
                arr[19]=old
            E['uv']=project(start,cam[:,None],camera[:,None])
            x=start.copy()
            resolve_release(x,F,U,C,M,clock,E)
            np.testing.assert_array_equal(x,start)

    def test_cuff_alignment_uses_boot_axes_and_load(self):
        import torch
        from ice.balance import cuff_cost
        from ice.rig import dot
        angle=torch.deg2rad(torch.tensor([0.,18.,26.,43.,60.])).requires_grad_()
        z=torch.zeros_like(angle)
        shank=torch.stack([angle.sin(),z,angle.cos()],1)
        def penalty(v,load):
            return cuff_cost(dot(v,v.new_tensor([0.,0.,1.])),v[:,0],load)
        self.assertEqual(penalty(shank[:2],0.).item(),0.)
        self.assertEqual(penalty(shank[:3],1.).item(),0.)
        free=penalty(shank,0.)
        self.assertGreater(free.item(),penalty(shank,1.).item())
        tilted=shank.roll(1,dims=1)
        torch.testing.assert_close(free,cuff_cost(tilted[:,0],tilted[:,1],0.))
        free.backward()
        self.assertTrue(torch.isfinite(angle.grad).all())
        self.assertTrue(torch.all(torch.diff(angle.grad[1:])>0))

    def test_capsule_core_only_repels_deep_overlaps(self):
        import torch
        from ice.balance import capsule_core
        d=torch.tensor([[.01,.025,.05,.06]],requires_grad=True)
        loss=capsule_core(d,torch.tensor(.06))
        loss.backward()
        self.assertLess(d.grad[0,0],d.grad[0,1])
        self.assertLess(d.grad[0,1],0)
        self.assertTrue(torch.equal(d.grad[0,2:],torch.zeros(2)))

    def test_swept_plane_separates_between_exposures(self):
        import torch
        from ice.balance import separating_direction, relative_endpoints, capsule_core
        # Perpendicular segments pass through each other. The common camera
        # translation between exposures must not influence the correction.
        a = torch.tensor([[[-1.,0.,.10],[0.,-1.,0.]],
                          [[-1.,0.,-.04],[0.,-1.,0.]]],dtype=torch.double)
        b = a + torch.tensor([[2.,0.,0.],[0.,2.,0.]])
        pair = torch.tensor([[0,1]]),torch.tensor([0]),torch.tensor([1])
        v = relative_endpoints(a,b,*pair)
        u = separating_direction(v)
        self.assertEqual(v.shape,(1,2,4,3))
        torch.testing.assert_close(u,torch.tensor([[0.,0.,1.]],dtype=u.dtype))
        d = torch.tensor([[[0.,0.,0.]],[[1.,2.,3.]]])
        shifted = relative_endpoints(b+d,a+d,*pair)
        torch.testing.assert_close(separating_direction(shifted),u)
        torch.testing.assert_close(separating_direction(-v),-u)
        depth = (v.requires_grad_()*u[:,None,None]).sum(-1).amin(-1)
        loss = capsule_core(depth,torch.tensor(.06))
        loss.backward()
        self.assertEqual(v.grad[0,0].abs().sum().item(),0.)
        self.assertLess(v.grad[0,1,:,2].sum().item(),0.)

    def test_clearance_agrees_with_independent_check(self):
        import torch
        from ice.balance import segment_gap
        from ice.batch.qa import segment_distance
        x = np.random.default_rng(27).normal(size=(4,1000,3))
        expected = segment_distance(*x)
        values = torch.tensor(x,requires_grad=True)
        gap = segment_gap(*values)
        np.testing.assert_allclose(expected,gap.detach(),atol=1.e-5)
        gap.sum().backward()
        self.assertTrue(torch.isfinite(values.grad).all())
        np.testing.assert_allclose(values.grad.sum(0),0.,atol=1.e-11)

    def test_crossed_ankles_use_visible_knees(self):
        from ice.posture import order_chains, order_cost
        ids = np.arange(3)
        scale = np.full(3, 100.)
        points = np.ones((3,17,1,3))
        points[:,13:17,0,0] = [48.,22.,31.,30.]
        points[2,14,0,2] = 0.
        flags = np.zeros((3,5,1),bool)
        review = dict(image_order=[[1,2,'knee','x','L']])
        order_chains(points,flags,ids,review,scale)
        np.testing.assert_array_equal(flags[:,4,0],[0,1,0])
        np.testing.assert_array_equal(points[1,13:17,0,0],[22.,48.,30.,31.])
        cost = np.zeros((3,1))
        order_cost(cost,ids,review,False,points.transpose(0,2,1,3),scale)
        np.testing.assert_array_equal(cost[:,0],[0.,0.,14.])

    def test_hip_and_ear_order_keep_the_other_chains(self):
        from ice.posture import order_chains, order_cost
        ids=np.arange(3)
        scale=np.full(3,100.)
        p=np.ones((3,17,1,3))
        p[:,1:5,0,0]=[10,5,26,2]
        p[:,11:13,0,1]=[1,14]
        p[2,12,0,2]=0.
        flags=np.zeros((3,5,1),bool)
        review=dict(image_order=[[1,1,'ear','x','L'],[1,2,'hip','y','R']])
        obs=p.transpose(0,2,1,3)
        for upper,expected in [(True,[0,14,0]),(False,[0,14,14])]:
            cost=np.zeros((3,1))
            order_cost(cost,ids,review,upper,obs,scale)
            np.testing.assert_array_equal(cost[:,0],expected)
        old=p.copy()
        order_chains(p,flags,ids,review,scale)
        np.testing.assert_array_equal(flags[1,:,0],[1,0,0,1,0])
        np.testing.assert_array_equal(p[1,1:5,0,0],[5,10,2,26])
        np.testing.assert_array_equal(p[1,11:13,0,1],[14,1])
        np.testing.assert_array_equal(p[:,5:11],old[:,5:11])
        np.testing.assert_array_equal(p[:,13:],old[:,13:])
        np.testing.assert_array_equal(p[[0,2]],old[[0,2]])

    def test_folded_arms_use_visible_elbows(self):
        from ice.posture import order_chains, order_cost
        ids = np.arange(3)
        scale = np.full(3, 100.)
        points = np.ones((3,17,2,3))
        points[:,5:11:2,:,1] = 45.
        points[:,6:11:2,:,1] = 10.
        points[:,7,1,2] = 0.  # invisible elbow in the second crop
        flags = np.zeros((3,5,2),bool)
        review = dict(image_order=[[1,2,'elbow','y','L'],[2,2,'shoulder','y','L']])
        before = points.copy()
        order_chains(points,flags,ids,review,scale)
        np.testing.assert_array_equal(flags[:,2],[[0,0],[1,0],[1,0]])
        np.testing.assert_array_equal(flags[:,1],[[0,0],[0,0],[1,1]])
        np.testing.assert_array_equal(points[1:,9,0],before[1:,10,0])
        np.testing.assert_array_equal(points[:,11:],before[:,11:])
        cost = np.zeros((3,2))
        order_cost(cost,ids,review,True,points.transpose(0,2,1,3),scale)
        np.testing.assert_array_equal(cost,[[0,0],[0,14],[0,14]])
        order_cost(cost,ids,review,False,points.transpose(0,2,1,3),scale)
        np.testing.assert_array_equal(cost,[[0,0],[0,14],[0,14]])

    def test_toe_rail_gaps_require_two_reviewed_axes_and_persistent_detections(self):
        from ice.posture import toe_rail_gaps
        ids=np.arange(10)
        blade=np.zeros((10,2,2,2))
        blade[:,1,0]=[80,-60]
        blade[3,1,0]=[0,0]
        blade[6,1,0]=[-80,-60]
        raised=np.ones((10,2),bool)
        scale=np.full(10,500.)
        orders=[(ids,1,0,1),(ids,1,1,-1)]
        gaps=toe_rail_gaps(orders,raised,blade,scale)
        np.testing.assert_allclose(gaps[0,1],[.144,.108])
        np.testing.assert_array_equal(gaps.any(axis=(1,2)),[1,1,1,0,0,0,0,1,1,1])
        self.assertFalse(toe_rail_gaps(orders[:1],raised,blade,scale).any())
        raised[1,1]=raised[9,1]=False
        self.assertFalse(toe_rail_gaps(orders,raised,blade,scale).any())

    def test_reviewed_rail_conflict_rejects_only_a_resolved_opposite_order(self):
        from ice.posture import rail_order, suppress_reversed_rails
        ids=np.arange(7)
        rules=dict(rail_order=[[1,5,'L','x','heel'],[0,2,'R','y','tip']])
        orders=rail_order(ids,ids//6,ids>=0,rules)
        blade=np.zeros((7,2,2,2))
        blade[:,0,0,0]=[25,4,4,20,-20,0,25]
        blade[:,1,1,1]=[2,18,-8,20,20,20,20]
        scale=np.array([40,50,300,500,500,500,500])
        before=blade.copy()
        confidence=np.full((7,2),.73)
        suppress_reversed_rails(orders,blade,confidence,scale)
        np.testing.assert_array_equal(blade,before)
        np.testing.assert_array_equal(confidence[:,0],[.73,0,.73,0,.73,.73,.73])
        np.testing.assert_array_equal(confidence[:,1],[.73,0,.73,.73,.73,.73,.73])

    def test_rail_order_endpoint_and_axis_are_independent(self):
        from ice.posture import rail_order
        ids = np.arange(8)
        def order(*items):
            return list(rail_order(ids,ids//4,ids>0,dict(rail_order=items)))
        tip = [1,3,'L','x','tip']
        x,y,r = order(tip,[2,3,'L','y','heel'],[3,3,'R','x','heel'])
        np.testing.assert_array_equal(x[0],[1,2,3])
        self.assertEqual(x[1:],(0,0,1))
        self.assertEqual(y[1:],(0,1,-1))
        self.assertEqual(r[1:],(1,0,-1))
        for row in ([0,1,'R','x','tip'],[3,4,'L','y','heel'],[6,8,'L','y','tip'],
                    [1,3,'R','z','tip'],[1,3,'L','x','edge'],[1,3,'both','x','tip']):
            with self.assertRaises(ValueError):order(row)
        with self.assertRaises(ValueError):
            order(tip,[3,3,'L','x','heel'])

    def test_occlusion_order_stops_at_shot_boundaries(self):
        from ice.posture import occlusion_order
        ids = np.arange(8)
        def order(*items):
            return list(occlusion_order(ids,ids//4,ids>0,dict(occlusion_order=items)))
        (at,near,far,margin), = order([2,3,'ankle','L'])
        np.testing.assert_array_equal(at,[2,3])
        self.assertEqual((near,far),(15,16))
        self.assertGreater(margin,0)
        self.assertEqual(order([4,6,'shoulder','R'])[0][1:3],(6,5))
        self.assertEqual(order([4,6,'elbow','R'])[0][1:3],(8,7))
        self.assertEqual(order([1,3,'ankle_knee','L'])[0][1:3],(15,14))
        self.assertEqual(order([4,7,'ankle_knee','R'])[0][1:3],(16,13))
        for row in ([0,3,'ankle','L'],[3,4,'ankle','R'],[4,6,'face','R'],[4,6,'ankle','X']):
            with self.assertRaises(ValueError):order(row)
        with self.assertRaises(ValueError):
            order([1,2,'knee','R'],[2,3,'knee','L'])

    def test_airborne_pairs_exclude_landings_and_time_gaps(self):
        from ice.posture import air_steps
        ids=np.arange(10)
        moments=np.array([0,1,2,2,3,5,6,7,8,9])
        flight=np.array([0,1,1,1,1,1,1,1,2,0])
        def pairs(*intervals):
            return air_steps(ids,moments,flight,dict(held_air=intervals))
        np.testing.assert_array_equal(pairs([1,7],[2,6]),[1,2,5,6])
        for row in ([0,3],[4,5],[2,3],[4,8],[8,11]):
            with self.assertRaises(ValueError):pairs(row)

    def test_fine_sampling_detects_leg_crossing_with_clear_endpoints(self):
        from ice.batch.qa import swept_check
        from ice.skeleton import GEAR
        body=np.zeros((3,25,3))
        body[:,11]=[-1,0,0]
        body[:,13]=[1,0,0]
        body[:,15]=[1,0,-1]
        body[:,12]=[0,1,1]
        body[:,14]=[0,1,0]
        body[:,16]=[0,1,0]
        body[:,14:17:2,2]=[-1,1]
        body[:,14:17:2,1]=np.array([-1.,1.,1.])[:,None]
        forward=np.broadcast_to([1.,0.,0.],(3,2,3))
        steel=np.zeros((3,2,2,3))
        steel[:,:,1]=GEAR['rail']*forward
        data=dict(primary_source=np.array([7,8,10]),capture_ok=np.ones(3,bool),
                  camera_count=np.ones(3,int),body=body,forward=forward,up=forward,
                  blade=steel,rocker=np.repeat(steel[:,:,:1],5,axis=2))
        row=swept_check(data)['thigh_shin']
        self.assertEqual(row['frames'],[7,8])
        self.assertEqual(row['below'],1)
        self.assertEqual(row['fraction'],.5)
        self.assertAlmostEqual(row['minimum_mm'],0.)
        body[:,7],body[:,9]=body[:,14],body[:,16]
        body[:,8],body[:,10]=body[:,11],body[:,13]
        extra=swept_check(data,include_limbs=True)['forearm']
        self.assertEqual((extra['below'],extra['fraction']),(1,.5))
        data['camera_count'][1]=0
        self.assertEqual(swept_check(data),{})
        data['primary_source'][1]=-1
        row=swept_check(data,include_gaps=True)['thigh_shin']
        self.assertEqual((row['below'],row['first_capture'],row['frames']),(1,0,[7,-1]))
        data['capture_ok'][1]=False
        self.assertEqual(swept_check(data,include_gaps=True),{})

    def test_body_sweep_detects_forearm_crossing_the_chest(self):
        from ice.batch.qa import swept_check
        from ice.skeleton import GEAR
        body=np.zeros((2,25,3))
        body[:,5:7,2]=1.
        body[:,7:9]=[-.5,2.,.5]
        body[:,9:11]=[.5,2.,.5]
        body[:,7:10:2,1]=np.array([[-1.],[1.]])
        forward=np.broadcast_to([1.,0.,0.],(2,2,3))
        steel=np.zeros((2,2,2,3))
        steel[:,:,1]=GEAR['rail']*forward
        d=dict(primary_source=np.array([2,3]),capture_ok=np.ones(2,bool),
               camera_count=np.ones(2,int),body=body,forward=forward,up=forward,
               blade=steel,rocker=np.repeat(steel[:,:,:1],5,axis=2))
        rows=swept_check(d,include_limbs=True,include_body=True,certify=True)
        self.assertEqual(len(rows),22)
        row=rows['forearm_trunk']
        self.assertEqual((row['below'],row['fraction']),(1,.5))
        self.assertAlmostEqual(row['threshold_mm'],.65*121)
        body[:,7:10:2,2]=1.15
        self.assertEqual(swept_check(d,include_body=True,certify=True)['forearm_trunk']['below'],0)

    def test_swept_clearance_refines_between_eighths(self):
        from ice.batch.qa import _refine_sweep, segment_distance
        def sweep(offset):
            # Parallel rails pass each other at 1/16 between the first two probes.
            a=np.zeros((2,1,3))
            b=a+[1,0,0]
            c=a.copy()
            c[:,0,1]=[-.01,.15]
            c[:,0,2]=offset
            paths=(a,b,c,c+[1,0,0])
            t=np.linspace(0.,1.,9)[:,None,None,None]
            probes=[x[:1]+t*(x[1:]-x[:1]) for x in paths]
            mm=1000.*segment_distance(*probes).min(2)
            self.assertTrue((mm>4.).all())
            return _refine_sweep(paths,np.array([0]),mm,4.)
        (value,k,t),info=sweep(0.)
        self.assertAlmostEqual(value,0.)
        self.assertEqual((k,t,info['below'],info['unresolved']),(0,.0625,1,0))
        (value,k,t),info=sweep(.0041)
        self.assertAlmostEqual(value,4.1)
        self.assertEqual((info['below'],info['unresolved']),(0,0))
        self.assertGreater(info['additional_probes'],1)

    def test_sweep_follows_capture_order_only(self):
        from types import SimpleNamespace
        from ice.balance import adjacent_poses
        clock=SimpleNamespace(count=np.array([1,2,2,0,1,1,1,1]),
                              primary=np.array([0,1,2,2,5,6,7,8]))
        visible=np.arange(9)!=6
        a,b=adjacent_poses(clock,visible)
        np.testing.assert_array_equal(a,[0,1,7])
        np.testing.assert_array_equal(b,[1,2,8])

    def test_steady_spin_uses_capture_pairs(self):
        from ice.posture import held_spin_steps
        ids = np.arange(12)
        times = np.array([0,1,2,3,2,3,4,6,7,8,9,10])
        spin = np.array([0,1,1,1,1,1,1,1,1,1,2,2])
        air = np.zeros(12)
        def steps(*ranges):
            return held_spin_steps(ids,times,spin,air,ranges)
        np.testing.assert_array_equal(steps([1,8],[10,11]),[1,2,3,6,9])
        np.testing.assert_array_equal(steps([1,7],[4,9]),[1,2,3,6,7])
        with self.assertRaises(ValueError):steps([0,3])
        with self.assertRaises(ValueError):steps([9,11])
        air[3]=1
        with self.assertRaises(ValueError):steps([1,7])

    def test_steady_free_boot_requires_grounded_other_side(self):
        from ice.posture import held_skate_pairs
        ids = np.arange(25)
        times = ids + (ids>=12)
        support = ids*0
        spin = ids*0+1
        flight = ids*0
        def pairs(*rows):
            return list(held_skate_pairs(ids,times,spin,flight,support,dict(held_skate=rows),50))
        (leg,span), = pairs([0,23,'R'],[1,24,'R'])
        self.assertEqual(leg,1)
        self.assertEqual(len(span),len(np.unique(span,axis=0)))
        np.testing.assert_array_equal(np.unique(np.diff(span)),[1,8])
        self.assertFalse(((span[:,0]<12)&(span[:,1]>12)).any())
        with self.assertRaises(ValueError):pairs([0,10,'L'])
        flight[3]=1
        with self.assertRaises(ValueError):pairs([0,10,'R'])
        flight[3]=0
        support[3]=-1
        with self.assertRaises(ValueError):pairs([0,10,'R'])

    def test_stationary_pose_seeds_only_occluded_legs_across_registered_cut(self):
        from types import SimpleNamespace
        from ice.posture import seed_settled,settled_views
        i=np.arange(10)
        c=SimpleNamespace(ids=i,shot=i//5,valid=i>0)
        review=dict(settled_kneel=[[0,8]],boot_occluded=[[0,4,'R']])
        rng=np.random.default_rng(37)
        x=rng.normal(size=(10,25,3))
        f,u=rng.normal(size=(2,10,2,3))
        x[5:8,11:17]=x[5,11:17]
        f[5:8]=f[5]
        u[5:8]=u[5]
        before=x.copy()
        seed_settled(c,review,x,f,u)
        self.assertEqual(len(list(settled_views(i,i*0,c.valid,review))),0)
        np.testing.assert_array_equal(x[[0,5,6,7,8,9]],before[[0,5,6,7,8,9]])
        np.testing.assert_array_equal(x[:,:11],before[:,:11])
        np.testing.assert_allclose(x[:,11:13].mean(1),before[:,11:13].mean(1))
        for j in range(1,5):
            np.testing.assert_allclose(x[j,11:17]-x[j,11],x[5,11:17]-x[5,11])
            np.testing.assert_array_equal(f[j],f[5])
            np.testing.assert_array_equal(u[j],u[5])

    def test_stationary_support_needs_agreement_and_a_baseline(self):
        from types import SimpleNamespace
        from ice.posture import settled_anchor
        from ice.ptz import project
        # A longer first shot, then an orthogonal view of the same knee and ankle.
        j=np.arange(40)
        shot=(j>=32).astype(int)
        C=SimpleNamespace(shot=shot,valid=j>=0,dissolve=j<0,
            center=np.array([[0.,-10.,1.5],[-9.,0.,1.5]])[shot],
            cam=np.column_stack([shot*np.pi/2,.1+j*0,j*0,np.log(4000)+j*0,j*0]))
        pos=np.array([[.25,.4,.38],[.28,.6,.12]])
        e=dict(weight=np.zeros((len(j),17)),uv=np.zeros((len(j),17,2)))
        e['weight'][:,[13,15]]=.85
        def estimate(x):
            e['uv'][:,[13,15]]=project(x,C.cam[:,None],C.center[:,None])
            return settled_anchor(C,j,e,1.)
        k,xy=estimate(pos)
        self.assertEqual(k,[13,15])
        np.testing.assert_allclose(xy,pos[:,:2])
        e['weight'][:,10]=.91
        # A hand that is no longer close to the ice must not fix position.
        def wrist(z):
            e['uv'][:,10]=project(np.array([.5,.3,z]),C.cam,C.center)
            return settled_anchor(C,j,e,1.,wrist=10)
        hand,target=wrist(.04)
        self.assertEqual(hand,[10])
        np.testing.assert_allclose(target,[[.5,.3]])
        self.assertIsNone(wrist(.30))
        self.assertIsNone(estimate(pos+j[:,None,None]*np.array([.012,0,0])))
        e['weight'][shot==1,15]=0
        self.assertIsNone(estimate(pos))
        e['weight'][shot==1,15]=.85
        C.dissolve[0]=True
        self.assertIsNone(estimate(pos))
        C.dissolve[0]=False
        C.center[:]=C.center[0]
        C.cam[:]=C.cam[0]
        self.assertIsNone(estimate(pos))

    def test_settled_kneel_requires_a_review_and_respects_gaps(self):
        from ice.posture import settled_pairs
        ids = np.arange(105)
        times = ids+(ids>=52)-(ids>=63)
        spin,flight = np.zeros((2,len(ids)))
        visible = np.ones(len(ids),bool)
        def pairs(knee):
            review=dict(knee_slide=knee,settled_kneel=[[0,103],[48,104]])
            return settled_pairs(ids,times,spin,flight,visible,review,50)
        ok = [[0,104,'R']]
        rows = pairs(ok)
        np.testing.assert_array_equal(np.unique(np.diff(rows)),[1,8,18,45])
        self.assertFalse(((rows[:,0]<52)&(rows[:,1]>52)).any())
        self.assertEqual(len(rows),len(np.unique(rows,axis=0)))
        for bad in ([],[[0,103,'R']],[[0,51,'R'],[52,104,'L']]):
            with self.assertRaises(ValueError):pairs(bad)
        for signal in (spin,flight,visible):
            signal[20] = not signal[20]
            with self.assertRaises(ValueError):pairs(ok)
            signal[20] = not signal[20]

    def test_longer_baselines_never_bridge_missing_instants(self):
        from ice.posture import held_pairs
        for rate in (25,50):
            pairs=held_pairs(np.delete(np.arange(2*rate),rate),rate)
            self.assertFalse(((pairs[:,0]<=rate)&(pairs[:,1]>rate)).any())
            np.testing.assert_allclose(np.unique(np.diff(pairs)/rate),[.16,.36])
        self.assertEqual(held_pairs(np.array([],int),50).shape,(0,2))

    def test_rotating_seed_rejects_unobserved_depth(self):
        from ice.orbit import held_template
        ang=np.arange(50)*2*np.pi/25
        A=np.zeros((50,3,2,3))
        A[:,:,0,0]=np.cos(ang)[:,None]
        A[:,:,0,1]=np.sin(ang)[:,None]
        A[:,:,1,2]=1.
        A[:,1]=A[0,1].copy()
        target=np.array([[.3,-.4,1.],[-.2,.1,.4],[.1,.4,.9]])
        b=-(A@target[None,...,None])[...,0]
        b[::6,0,0]+=.65
        q=np.ones((50,3))
        q[:,2]=0.
        x,w=held_template(A,b,q,np.zeros((50,3,3)),1.)
        np.testing.assert_allclose(x[0],target[0],atol=.003)
        self.assertGreater(w[0],.8)
        np.testing.assert_array_equal(w[1:],0.)

    def test_grip_reach_at_release(self):
        import torch
        from ice.fit import grip_reach
        gap=torch.tensor([.036,.065,.074,.090],dtype=torch.double,requires_grad=True)
        grip_reach(gap).backward()
        self.assertAlmostEqual(float(gap.grad[0]),0.)
        self.assertTrue((gap.grad.diff()>0).all())
        self.assertGreater(gap.grad[3],gap.grad[2]*1.5)

    def test_grip_motion_scales_in_physical_seconds(self):
        import torch
        from ice.fit import grip_motion
        losses=[]
        for hz in (25,50):
            t=torch.arange(hz+1,dtype=torch.double)/hz
            palm=torch.stack((t*.08,t*.03,-.03+0*t),1)
            hand=torch.stack((palm,palm-.04),1)
            losses.append(float(grip_motion(hand,t.diff()))/hz)
            idx=torch.arange(hz//2+1)*2
            self.assertAlmostEqual(float(grip_motion(hand[idx],t[idx].diff()))/(len(idx)-1),losses[-1])
            hand[:,:,2]+=.08
            self.assertGreater(float(grip_motion(hand,t.diff())),losses[-1]*hz)
        self.assertAlmostEqual(*losses)

    def test_finger_objective_scale_and_gradient(self):
        import torch
        from ice.hands import finger_shell
        hand = torch.tensor(hand_at(.003, -.014, .035), requires_grad=True)
        rail = torch.tensor([[[-.1, 0., 0.], [.1, 0., 0.]]], dtype=hand.dtype)
        v = finger_shell(hand, rail, 1.)
        v.backward()
        self.assertTrue(torch.isfinite(hand.grad).all())
        self.assertGreater(hand.grad[0, 1:, 2].sum().item(), 0.)
        self.assertEqual(hand.grad[0, 0].abs().sum().item(), 0.)
        self.assertAlmostEqual(finger_shell(hand*1.2, rail*1.2, 1.2).item(), v.item(), 5)
