"""Synthetic cadence, pose and exchange invariants, without a library or GPU."""
from types import SimpleNamespace as Bag
from unittest import TestCase

import numpy as np

from ice.anchors import solve_view, validate
from ice.batch.register import anchors
from ice.batch.sync import shape_gaps, overlap_indices
from ice.batch.spacing import ratios
from ice.clocking import Clock
from ice.events import merge
from ice.kinematics import centroid_motion
from ice.phase import smooth_increment, periodic_phase
from ice.posture import hand_support, suppress, suppress_skates, toe_steps
from ice.ptz import make_diff
from ice.technique import jumps, spins
from ice.steps import load_path, sequence_title, series, usable
from ice.selection import timing_trials
from ice.timeline import cadence, cadence_windows, samples, odd_window, acquisition_steps


class Film(TestCase):
    def test_marker_error_detects_swapped_fingers_skates_and_partial_gaps(self):
        from ice.exchange import FINGER, point_set
        from ice.skeleton import NAMES
        from tests.dataset import marker_error
        rng=np.random.default_rng(537)
        x=rng.normal(size=(5,len(NAMES),3))
        p=Bag(good=np.array([False,True,True,True,False]),K=Bag(count=np.array([1,1,0,2,1])),
              xyz=x,root=x[:,0],hip=x[:,11:13].mean(1),chest=x[:,5:7].mean(1),
              hand_xyz=rng.normal(size=(5,2,21,3)),pivot=rng.normal(size=(5,2,5,3)))
        first,names,trc=point_set(p)
        dims=dict(point=NAMES,finger=FINGER,side=['L','R'])
        a=dict(capture_ok=p.good,camera_count=p.K.count,centre=p.root,body=x,hand=p.hand_xyz,rocker=p.pivot)
        profile=dict(first_u=first,last_u=first+len(trc)-1,missing_rows=[2],
                     frame_number_origin=1,trc_units='m',markers=names)
        self.assertEqual(marker_error(trc,profile,dims,a),0.)
        for left,right in [('L_thumb1','R_thumb1'),('R_pick','R_tail'),('hip_centre','shoulder_mid')]:
            bad=trc.copy()
            bad[0,names.index(left)]=bad[0,names.index(right)]
            with self.assertRaises(AssertionError):
                marker_error(bad,profile,dims,a)
        trc[1,-1,-1]=0.
        with self.assertRaises(AssertionError):
            marker_error(trc,profile,dims,a)

    def test_glb_lens_covers_apex_with_one_constant_angle(self):
        from ice.scene import camera
        cameras=[]
        doc=Bag(push=lambda key,value:cameras.append(value),
                node=lambda *a,**kw:0,animate=lambda *a:None)
        pos=np.tile([0.,0.,3.],(3,1))
        markers=np.zeros((3,2,3))
        def lens():
            camera(doc,'Follow',pos,np.zeros_like(pos),39.,markers=markers)
            return cameras[-1]['perspective']['yfov']
        self.assertAlmostEqual(lens(),np.radians(39))
        markers[1,0]=[0.,1.25,.5]
        self.assertAlmostEqual(np.tan(lens()/2),1.25/(2.5*.95))
        markers[2,1]=[-3.,0.,.5]
        self.assertAlmostEqual(np.tan(lens()/2),3.*9/16/(2.5*.95))
        markers[1,0,2]=3.1
        with self.assertRaises(ValueError):
            lens()

    def test_support_trial_keeps_review_and_counterfactual_separate(self):
        from ice.supportstudy import decode
        n=23
        c=Bag(ids=np.arange(n),shot=np.zeros(n,int),valid=np.ones(n,bool))
        k=Clock(c,Bag(rate=50.),[{}])
        info=dict(hand_support=[[4,8]],hand_ice=[[3,9,'R']],seated=[[14,19]])
        m=Bag(info=info,omega=np.zeros(n),flight=np.zeros(n,int),support=np.full(n,-1),spin=np.zeros(n,int))
        v=Bag(touch_score=np.tile([10.,-10.],(n,1)),knee=np.zeros((n,2)),contact=np.zeros((n,2)))
        p=Bag(V=v,C=c,K=k,M=m,step=np.zeros(n),phase=np.zeros(n),boots=lambda:None)
        nominal=decode(p)
        trial=decode(p,review=False)
        self.assertFalse(nominal.V.contact[[5,16]].any())
        self.assertTrue(trial.V.contact[[5,16],0].all())
        self.assertEqual(set(trial.M.info),{'hand_ice'})
        self.assertEqual(set(p.M.info),{'hand_ice','seated','hand_support'})
        self.assertFalse(p.V.contact.any())

    def test_speed_prior_only_on_registered_foreshortened_glides(self):
        from ice.balance import coast_weights
        for rate in (25,50):
            n=rate*4
            c=Bag(ids=np.arange(n),shot=np.zeros(n,int),valid=np.ones(n,bool),
                  center=np.tile([0.,0.,1.5],(n,1)),cam=np.zeros((n,5)))
            c.cam[:,3]=np.log(10000.)
            clock=Clock(c,Bag(rate=rate),[dict(acquisition_steps=[[5,0],[9,2]])])
            motion=Bag(flight=np.zeros(n,int),spin=np.zeros(n,int),info={})
            t=clock.take/rate-2.
            x=np.stack((40.+6.*t,t*0,t*0+1.),1)
            def mid(path):
                d,w=coast_weights(path,c,motion,clock)
                self.assertEqual(len(w),len(clock.grid)-2*d)
                self.assertEqual(d,round(.22*rate))
                return w[rate*2-d]
            self.assertAlmostEqual(mid(x),1.)
            self.assertEqual(mid(x-[32.,0.,0.]),0.)  # strong ground rays
            self.assertEqual(mid(x+np.c_[-6.*t,6.*t,t*0]),0.)
            self.assertEqual(mid(x-np.c_[4.*t,t*0,t*0]),0.)
            c.valid[rate*2+1]=False
            self.assertEqual(mid(x),0.)
            c.valid[:]=True
            motion.flight[rate*2-1]=1
            self.assertEqual(mid(x),0.)
            motion.flight[:]=0
            motion.spin[rate*2]=1
            self.assertEqual(mid(x),0.)
            motion.spin[:]=0
            motion.info['knee_slide']=[[2*rate,2*rate+10,'L']]
            self.assertEqual(mid(x),0.)

    def test_glide_uses_both_endpoints_on_the_capture_clock(self):
        from ice.balance import glide_weight
        for rate in (25,50):
            c=Bag(ids=np.arange(22),shot=np.zeros(22,int))
            clock=Clock(c,Bag(rate=rate),[dict(acquisition_steps=[[5,0],[8,2]])])
            rails=np.zeros((22,2,2,3))
            rails[...,0]=clock.take[:,None,None]*4./rate
            rails[:,1,1,0]=0. # planted toe, moving heel
            contact=np.ones((22,2))
            contact[:10,1]=0.
            valid=np.ones(22,bool)
            valid[-1]=False
            w=glide_weight(rails,contact,valid,clock)
            self.assertAlmostEqual(w[5,0],1.)
            self.assertEqual(w[5,0],w[4,0])
            self.assertFalse(w[:,1].any())
            self.assertLess(w[15,0],.1)
            self.assertEqual(w[-1,0],0.)

    def test_both_blades_in_spread_eagle_and_unconstrained_trial(self):
        from ice.contact import classify
        n=17
        c=Bag(ids=np.arange(n),shot=np.zeros(n,int),valid=np.ones(n,bool))
        clock=Clock(c,Bag(rate=50.),[{}])
        m=Bag(omega=np.zeros(n),flight=np.zeros(n,int),spin=np.zeros(n,int),
              info=dict(observed_support=[[4,12,'R'],[0,16,'L']]),support=np.zeros(n,int))
        score=np.tile([12.,-12.],(n,1))
        def mask(review):
            return classify(score,np.zeros_like(score),c,clock,m,review=review)[0]>.5
        np.testing.assert_array_equal(mask(True).all(1),(c.ids>=4)&(c.ids<=12))
        self.assertFalse(mask(False)[:,1].any())

    def test_knee_and_blade_reviews_share_the_same_exposure(self):
        from ice.posture import check_knee_support
        ids=np.arange(7)
        take=np.array([0,1,2,3,3,4,5])
        support=np.array([0,0,0,0,0,1,1])
        cues=dict(knee_slide=[[0,3,'R']],toe_steps=[[3,6,'R']])
        check_knee_support(ids,take,support,cues)
        for key in ('observed_support','pick_contact'):
            with self.assertRaisesRegex(ValueError,'frame 4'):
                check_knee_support(ids,take,support,dict(cues,**{key:[[4,5,'R']]}))
        support[3]=1
        with self.assertRaisesRegex(ValueError,'frame 3'):
            check_knee_support(ids,take,support,cues)

    def test_extended_split_leg_is_not_an_automatic_kneel(self):
        from unittest.mock import patch
        from ice.correct import knee_contacts
        ids=np.arange(45)
        c=Bag(ids=ids,valid=np.ones(len(ids),bool))
        v=Bag(xyz=np.zeros((len(ids),17,3)),scale=1.)
        v.xyz[:,11,:]=[-.34,0.,.092]
        v.xyz[:,12,:]=[0.,0.,.40]
        v.xyz[:,13:15,2]=.064
        v.xyz[:,15:17,:]=[.32,0.,.057]
        with patch('ice.correct.review_file',return_value={}):
            result=knee_contacts(c,Bag(flight=np.zeros(len(ids))),Bag(rate=50.,pts=ids/50.),v)
        self.assertFalse(result[:,0].any())
        self.assertGreater(result[17,1],0.)

    def test_two_close_knee_slides_keep_the_reviewed_endpoints(self):
        from unittest.mock import patch
        from ice.correct import knee_contacts
        ids=np.arange(93)
        c=Bag(ids=ids,valid=np.ones(len(ids),bool))
        t=Bag(rate=50.,pts=ids/50.)
        v=Bag(xyz=np.zeros((len(ids),17,3)),scale=1.)
        v.xyz[:,13:15,2]=.06
        v.xyz[:,15:17,:]=[.32,0.,.07]
        rows=[[20,41,'R'],[53,72,'R']]
        mask=((ids>=20)&(ids<=41))|((ids>=53)&(ids<=72))
        for pair in (rows,rows[::-1]):
            cues=dict(knee_slide=pair,low_lunge=[[42,52,'R']])
            with patch('ice.correct.review_file',return_value=cues):
                weights=knee_contacts(c,Bag(flight=np.zeros(len(ids))),t,v)
            np.testing.assert_array_equal(weights[:,1],mask.astype(float))
            self.assertGreater(weights[30,0],0)

    def test_seated_support_with_knee_and_boot_contact(self):
        from ice.posture import seated, sliding_boots
        ids=np.arange(60)
        cues=dict(seated=[[6,19]],hand_ice=[[9,26,'R']],knee_slide=[[17,23,'L']],
                  boot_slide=[[12,22,'L']])
        np.testing.assert_array_equal(ids[seated(ids,cues)],np.arange(6,20))
        np.testing.assert_array_equal(ids[sliding_boots(ids,cues)[:,0]],np.arange(12,23))
        with self.assertRaises(ValueError):
            seated(ids,dict(cues,hand_support=[[19,21]]))
        with self.assertRaises(ValueError):
            seated(ids,dict(cues,observed_support=[[0,9,'R']]))
        with self.assertRaises(ValueError):
            sliding_boots(ids,dict(cues,boot_slide=[[5,22,'L']]))

    def test_inverted_palm_support_is_distinct_from_a_grazing_hand(self):
        ids=np.arange(90,111)
        cue=dict(hand_ice=[[93,100,'L'],[97,108,'R']])
        self.assertFalse(hand_support(ids,cue).any())
        on=hand_support(ids,dict(cue,hand_support=[[94,105]]))
        np.testing.assert_array_equal(ids[on[:,0]],np.arange(94,101))
        np.testing.assert_array_equal(ids[on[:,1]],np.arange(97,106))
        with self.assertRaises(ValueError):
            hand_support(ids,dict(cue,hand_support=[[90,105]]))
        with self.assertRaises(ValueError):
            hand_support(ids,dict(cue,hand_support=[[97,103]],knee_slide=[[100,105,'L']]))

    def test_free_skate_native_clock_and_choreography(self):
        # Four minutes, one in-shot skip and a camera with a one-frame delay.
        ids=np.arange(12000)
        pts=ids/50.
        delta=np.ones(len(ids)-1)
        delta[:260]=0
        dup,rate,_=cadence(pts,delta,50)
        self.assertEqual(rate,50)
        self.assertFalse(dup.any())
        c=Bag(ids=ids,shot=ids//4000)
        views=[dict(acquisition_steps=[[3510,2]]),dict(acquisition_offset=-1),{}]
        k=Clock(c,Bag(rate=rate),views)
        self.assertEqual(len(k.grid),12000)
        np.testing.assert_array_equal(k.double,[3999,4000])
        np.testing.assert_array_equal(k.missing,[3510,7999])
        np.testing.assert_allclose(k.seconds,pts)
        np.testing.assert_allclose(k.pack(k.expand(pts)),pts)
        graphics=[dict(frame=8600,tag='ChSq1'),dict(frame=10950,tag='ChSp1')]
        self.assertEqual(sequence_title(dict(score_frame=8600),graphics),('ChSq1','编排步法分析区间'))
        self.assertEqual(sequence_title(dict(code='ChSq'),[])[0],'ChSq')
        self.assertEqual(sequence_title({},[]),('ST','接续步分析区间'))

    def test_skips_and_interleaved_angles_preserve_images(self):
        # Three sample spacings to the last image, then another angle
        # provides both missing samples and a new view of the same instant.
        c=Bag(ids=np.array([0,1,3,4,5,6,7,8,9]),shot=np.repeat([0,1],[4,5]))
        v=[dict(acquisition_steps=[[4,3]]),
           dict(acquisition_offset=-1,acquisition_steps=[[8,2]])]
        k=Clock(c,Bag(rate=50.),v)
        np.testing.assert_array_equal(k.take,[0,1,2,5,3,4,5,7,8])
        np.testing.assert_array_equal(k.double,[5])
        np.testing.assert_array_equal(k.missing,[6])
        a,b=overlap_indices(k.take,4,3)
        np.testing.assert_array_equal([a,b],[[3],[6]])
        np.testing.assert_allclose(k.pack(k.expand(k.seconds)),k.seconds)
        for bad in [[[0,3]],[[2,2]],[[4,1]],[[3,1.5]],[[4,3],[3,2]],[[7,3]]]:
            with self.assertRaises(ValueError):
                acquisition_steps(dict(acquisition_steps=bad),c.ids[:4],50.)

    def test_short_broadcast_hold_keeps_views_and_ties_the_camera(self):
        from ice.ptz import adjust
        from ice.anchors import interpolate
        f=np.arange(11)
        view=dict(acquisition_steps=[[4,0],[5,0],[6,0],[7,0],[8,5]])
        k=Clock(Bag(ids=f,shot=0*f),Bag(rate=50.),[view])
        np.testing.assert_array_equal(k.take,[0,1,2,3,3,3,3,3,8,9,10])
        np.testing.assert_array_equal(k.missing,[4,5,6,7])
        self.assertEqual(k.count[3],5)
        np.testing.assert_allclose(k.pack(k.take.astype(float)),f)
        steps=acquisition_steps(view,f,50.)
        t=k.take/50.
        np.testing.assert_allclose(make_diff(f,1,50,steps)@t,1./25.)
        np.testing.assert_allclose(make_diff(f,2,50,steps)@t,0.,atol=1.e-12)
        np.testing.assert_allclose(interpolate(f,t,len(t),steps),t)
        initial=np.zeros((len(f),5))
        initial[:,0]=f*.0001
        initial[:,3]=np.log(2400.)
        matches=np.array([[3,4,100.,50.,100.,50.],[5,7,305.,40.,305.,40.]])
        q=adjust(f,initial,matches,steps=steps,rate=50.,sigmas=[1.])
        self.assertTrue(np.isfinite(q).all())
        np.testing.assert_array_equal(q[3:8],np.repeat(q[3:4],5,axis=0))
        with self.assertRaises(ValueError):
            acquisition_steps(dict(acquisition_steps=[[2,-1]]),f,50.)

    def test_reviewed_intervals_across_a_cut(self):
        # The last step spans three intervals. The new shot starts two
        # intervals earlier and skips the last instant of the first shot.
        take=np.r_[0,1,2,3,4,5,8,6,7,9,10,11,12,13]
        x=take[:,None]*np.linspace(-.024,.022,17)+.0004*take[:,None]**2
        d=shape_gaps(x,np.ones_like(x),np.arange(-4,6),take=take)
        self.assertEqual(d['best_gap_samples'],-2)
        self.assertAlmostEqual(min(d['cost_m']),0.)

    def test_skates_keep_length_and_clear_ice_through_an_unobserved_turn(self):
        from ice.kinematics import rigid_skates_in_gaps, SUPPORT, SUPPORT_ZH
        from ice.skeleton import boot_clearance, foot_shape
        self.assertEqual(len(SUPPORT),len(SUPPORT_ZH))
        # A rolled-over skate can touch its side first, even with steel in the air.
        f=np.broadcast_to([1.,0.,0.],(2,2,3))
        u=np.array([[[0.,1.,0.],[0.,0.,1.]],[[0.,0.,1.],[0.,0.,1.]]])
        x=np.ones((2,25,3))
        x[0,15:17,2]=[.035,.132]
        x[1,15:17,2]=[.124,.155]
        y,pivot,lift=rigid_skates_in_gaps(x,f,u,1.)
        self.assertTrue(np.all(lift>0))
        np.testing.assert_allclose(y[:,:17,2]-x[:,:17,2],np.broadcast_to(lift[:,None],(2,17)))
        np.testing.assert_allclose(foot_shape(y[:,15:17],f,u)[2],pivot,atol=1.e-10)
        self.assertGreaterEqual(pivot[...,2].min(),-1.e-10)
        self.assertGreaterEqual(boot_clearance(pivot[:,:,2],f,u,1.).min(),-1.e-10)

    def test_gaps_adjacent_to_both_flight_boundaries(self):
        c=Bag(ids=np.arange(6),shot=np.zeros(6,int))
        clock=Clock(c,Bag(rate=50.),[dict(acquisition_steps=[[1,2],[2,2],[3,3],[5,2]])])
        observed=np.array([0,0,1,0,0,0])
        phase=clock.flight_labels(observed,[dict(a=1,b=3)])
        np.testing.assert_array_equal(clock.take,[0,2,4,7,8,10])
        np.testing.assert_array_equal(phase,[0,0,0,1,1,1,1,0,0,0,0])
        np.testing.assert_array_equal(clock.expand(phase),observed)
        self.assertFalse(clock.labels(observed)[clock.missing].any())

    def test_flight_phase_crosses_gaps_without_fabricating_support_evidence(self):
        from tests.dataset import flight_support
        a=dict(camera_count=np.array([1,1,0,2,1]),phase=np.array([1,2,2,2,1]),
               support=np.array([1,4,0,4,2]),contact=np.zeros((5,2),bool),knee_ice=np.zeros((5,2),bool))
        flight_support(a,'jump',0,4)
        for field,j,value in [('support',1,0),('support',2,4),('phase',2,1),
                              ('contact',3,True),('knee_ice',2,True)]:
            bad={k:v.copy() for k,v in a.items()}
            bad[field][j]=value
            with self.assertRaises(AssertionError):
                flight_support(bad,'jump',0,4)

    def test_missing_samples_do_not_claim_a_support_side(self):
        c=Bag(ids=np.arange(5),shot=np.zeros(5,int))
        clock=Clock(c,Bag(rate=50.),[dict(acquisition_steps=[[2,2],[4,3]])])
        support=np.array([-1,-1,1,1,1])
        expected=[-1,-1,-1,1,1,-1,-1,1]
        np.testing.assert_array_equal(clock.labels(support,-1),expected)
        good=support>0
        np.testing.assert_array_equal(clock.labels(good,bridge=True),[0,0,0,1,1,1,1,1])
        both=clock.labels(np.column_stack([good,~good]))
        self.assertFalse(both[clock.missing].any())
        np.testing.assert_array_equal(clock.expand(both)[:,0],good)

    def test_interval_trials_leave_other_gaps_alone(self):
        c=Bag(ids=np.arange(13),shot=np.repeat([0,1,2,3],[2,4,4,3]))
        c.label=np.array(['close','main','left','main'])[c.shot]
        t=Bag(rate=50.)
        views=[dict(id='close'),dict(id='main',acquisition_steps=[[4,2]]),
               dict(id='left'),dict(id='main',acquisition_offset=-1)]
        clock=Clock(c,t,views)
        p=Bag(C=c,K=clock,observed=c.shot>0,T=t)
        before=clock.take.copy()
        trials=list(timing_trials(p,views))
        self.assertEqual(len(trials),6)
        for kind,_,delta,(j,),changed in trials:
            self.assertIn(j,[4,6,10])
            self.assertEqual(kind,'spacing' if j==4 else 'cut')
            np.testing.assert_array_equal(changed.take,before+delta*(c.ids>=j))
        np.testing.assert_array_equal(before,clock.take)

    def test_irregular_ptz_sampling(self):
        dt=np.array([1,1,1,2,1,1,1,3])
        t=np.r_[0,np.cumsum(dt)]/50.
        ids=np.arange(len(t))
        np.testing.assert_allclose(make_diff(ids,1,50,dt)@t,1/25.)
        np.testing.assert_allclose(make_diff(ids,2,50,dt)@t,0.,atol=1.e-12)
        np.testing.assert_allclose(make_diff(ids,2,50,dt)@(t*t),2/25.**2)
        M=np.repeat(np.eye(3)[None],len(dt),axis=0)
        M[:,0,2]=-13.*dt
        uv=np.zeros((len(t),17,2))
        uv[...,0]=np.arange(17)+t[:,None]*110.
        bg,velocity,fg=ratios(M,uv)
        jumps=np.where(dt>1)
        np.testing.assert_allclose(bg[jumps],dt[jumps])
        np.testing.assert_allclose(fg[jumps],dt[jumps])
        np.testing.assert_allclose(velocity[jumps],13.)

    def test_native_exposures_include_still_holds(self):
        for hz in (25,30,50):
            pts=np.arange(800)/hz
            for d in (np.zeros(799),np.ones(799),np.r_[np.zeros(180),np.ones(619)]):
                mask,rate,rule=cadence(pts,d,hz)
                self.assertFalse(mask.any())
                self.assertEqual((rate,rule),(hz,{}))

    def test_only_periodic_repeats_collapse(self):
        for fps,period,phase in ((30,6,4),(50,2,1),(50,2,0)):
            d=np.ones(1199)
            where=np.arange(len(d))%period==phase
            d[where]=.006
            mask,rate,rule=cadence(np.arange(1200)/fps,d,fps)
            self.assertEqual(rule['period'],period)
            self.assertEqual(rate,25.)
            np.testing.assert_array_equal(mask,np.r_[False,where])

    def test_reject_invalid_clock(self):
        for t,d,r in [([0,0],[1],50),([0,.02],[np.nan],50),([0,.02],[1],0)]:
            with self.assertRaises(ValueError):
                cadence(t,d,r)

    def test_periodic_block_in_native_film(self):
        pts=np.arange(1600)/50.
        d=np.ones(1599)
        d[601:1000:2]=.01
        self.assertFalse(cadence(pts,d,50)[0].any())
        audit=cadence_windows(pts,d,50)
        self.assertTrue(audit['periodic'])
        for block in audit['periodic']:
            self.assertEqual((block['period'],block['repeat_phase']),(2,2))
            self.assertTrue(400<block['frames'][0]<1000)

    def test_exposure_time_and_ground_clock(self):
        for rate in (25,50):
            frames=np.arange(5*rate)
            pts=frames/rate
            T=Bag(t=pts,rate=rate,pts=pts,dup=np.zeros(len(pts),bool))
            C=Bag(ids=frames,shot=frames//(2*rate))
            delay=samples(rate,.20)
            views=[dict(id='v',range=[2*rate*i,min(len(pts),2*rate*(i+1))],
                        acquisition_offset=-delay if i==1 else 0) for i in range(3)]
            d=dict(generic=True,views=views,dimensions=[60,30,8])
            self.assertTrue(validate(d,T))
            clk=Clock(C,T,views)
            self.assertEqual(len(clk.double),delay)
            self.assertEqual(len(clk.missing),delay)
            self.assertEqual(len(clk.grid),len(pts))
            line=clk.seconds*2.75
            np.testing.assert_allclose(clk.pack(clk.expand(line),mean=True),line)
            views[1]['acquisition_offset']=round(.24*rate)+1
            with self.assertRaises(ValueError):
                validate(d,T)

    def test_moving_camera_limits_in_seconds(self):
        for rate in (25,50):
            count=round(.24*rate)
            a=dict(frame=0,center=[0,-10,2],angles_deg=[10,5,0],focal_px=2500.)
            b=dict(a,frame=count,center=[1,-10,2])
            v=dict(id='track',type='moving',range=[0,count+1],anchors=[a,b])
            centre,cam,_=solve_view(0,v,np.arange(count+1),rate)
            self.assertAlmostEqual(centre[-1,0],1)
            notes=list(anchors(np.arange(count+1),cam,centre,True,rate))
            self.assertEqual(notes[1]['frame'],round(.16*rate))
            b['frame']+=1
            v['range'][1]+=1
            with self.assertRaises(ValueError):
                solve_view(0,v,np.arange(count+2),rate)

    def test_joint_clock_with_image_shift(self):
        """A common displacement should not hide the arms' relative motion."""
        gaps=np.arange(-5,8)
        n=7
        speed=np.linspace(-.021,.021,19)
        for gap in (-3,0,1,4):
            t=np.r_[np.arange(1-n,1),gap+np.arange(n)][:,None]
            xy=t*speed+.0004*t*t
            xy[n:]+=.04
            observed=shape_gaps(xy,np.ones_like(xy),gaps,True)
            self.assertEqual(observed['best_gap_samples'],gap)
            k=observed['trial_gap_samples'].index(gap)
            self.assertAlmostEqual(observed['common_bias_m'][k],.04)
            self.assertAlmostEqual(observed['residual_m'][k],0)

    def test_mixed_camera_rates_do_not_span_a_cut(self):
        ids=np.r_[np.arange(25),100+np.arange(50)]
        hz=np.repeat([25.,50.],[25,50])
        t=np.r_[np.arange(25)/25,np.arange(50)/50]
        np.testing.assert_allclose(make_diff(ids,1,hz)@t,1/25)
        np.testing.assert_allclose(make_diff(ids,2,hz)@(t*t),2/25**2)
        self.assertEqual(make_diff(ids,2,hz).shape,(71,75))


class Motion(TestCase):
    def test_head_reseed_respects_body_turns_and_acquisition_gaps(self):
        from ice.body import resolve_head_turns
        from ice.skeleton import turn
        for rate in (25,50):
            n=2*rate
            f=np.arange(n)
            pose=np.zeros((n,25,3))
            pose[:,5:7]=[[0,.14,0],[0,-.14,0]]
            pose[:,11:13]=pose[:,5:7]-[0,0,.43]
            pose[:,:5]=[[.10,0,0],[.08,.028,.02],[.08,-.028,.02],
                        [0,.067,0],[0,-.067,0]]
            def spin(angle):
                x=pose.copy()
                x[:,:5]=turn(x[:,:5],angle)+[0,0,.18]
                return turn(x,f*5.*np.pi/rate)+[11.,-3.,1.2]
            expected=spin(np.linspace(-.7,.7,n))
            def trigger(angle,k):
                a=np.linspace(-.7,.7,n)
                a[rate-k:rate+k]=angle
                return spin(a)
            for mode in ('valid','short_bend','long','cut','dissolve','missing','gap','repeat'):
                k=rate//2 if mode=='long' else rate//6
                x=trigger(1.91 if mode=='short_bend' else 3.10,k)
                original=x.copy()
                c=Bag(shot=f*0,dissolve=f<0,valid=f>=0)
                t=f.copy()
                if mode=='cut':c.shot[rate:]=1
                if mode=='dissolve':c.dissolve[rate]=True
                if mode=='missing':c.valid[rate]=False
                if mode=='gap':t[rate:]+=1
                if mode=='repeat':t[rate:]-=1
                resolve_head_turns(x,c,Bag(rate=rate,take=t,count=np.bincount(t)))
                if mode=='valid':
                    np.testing.assert_allclose(x,expected,atol=1.e-10)
                    np.testing.assert_array_equal(x[:,5:],original[:,5:])
                else:
                    np.testing.assert_array_equal(x,original)

    def test_arm_depth_preserves_projection_and_reviewed_contacts(self):
        from ice.body import resolve_arm_depth
        for rate in (25,50):
            n=rate*5
            f=np.arange(n)
            x=np.zeros((n,25,3))
            x[:,7]=[.16,0.,.18]
            x[:,9]=[.32,0.,0.]  # Opposite depth signs can mimic a reach.
            x[:,23]=[.38,.05,0.]
            prior=x.copy()
            prior[:,9,2]=.36
            c=Bag(ids=f,center=np.tile([0.,0.,-6.],(n,1)),shot=(f>=rate*4).astype(int),
                  valid=np.ones(n,bool),dissolve=np.zeros(n,bool))
            m=Bag(flight=(f<rate//2),info=dict(
                relations=[[rate*2,rate*3,'R_wrist','L_elbow',.1]],
                hand_ice=[[rate*3,rate*3+5,'L']]))
            take=f.copy()
            take[rate+4]+=1  # A gap followed by a repeated exposure.
            clock=Bag(take=take,count=np.bincount(take),rate=rate)
            b=Bag(scale=1.,xyz=prior,prior_conf=np.ones((n,25)))
            e=dict(uv=x[:,:,:2].copy(),weight=np.ones((n,25)))
            y=x.copy()
            resolve_arm_depth(y,c,b,m,clock,e)
            self.assertGreater(y[rate*3//2,9,2],.33)
            np.testing.assert_allclose(y[:,:,:2],x[:,:,:2])
            np.testing.assert_allclose(y[:,23]-y[:,9],x[:,23]-x[:,9])
            np.testing.assert_array_equal(y[:,[7,8,10,24]],x[:,[7,8,10,24]])
            locked=np.r_[:rate//2,rate+3:rate+6,rate*2:rate*3+6,rate*4-1:rate*4+1]
            np.testing.assert_array_equal(y[locked],x[locked])
            for reason in ('bent','unobserved','low_trust'):
                y=x.copy()
                obs={k:v.copy() for k,v in e.items()}
                if reason=='bent':obs['uv'][:,9]=[.05,.12]
                if reason=='unobserved':obs['weight'][:,7]=0.
                if reason=='low_trust':b.prior_conf[:,9]=.2
                resolve_arm_depth(y,c,b,m,clock,obs)
                np.testing.assert_array_equal(y,x)

    def test_smooth_turns_on_the_acquisition_clock(self):
        from ice.events import smooth_turns
        from scipy.ndimage import gaussian_filter1d
        f=np.arange(40)
        c=Bag(ids=f,shot=(f>=20).astype(int))
        # One held exposure, a skipped pair, then a cut overlapping two instants.
        views=[dict(acquisition_steps=[[8,0],[12,3]]),dict(acquisition_offset=-1)]
        clock=Clock(c,Bag(rate=50.),views)
        self.assertEqual(np.diff(clock.take)[[7,11,19]].tolist(),[0,3,-1])
        for rate in (25.,50.):
            for signed in (2.4,-2.4):
                delta=np.diff(clock.take)*signed/rate
                np.testing.assert_allclose(smooth_turns(delta,.045*rate,clock),delta,atol=1e-12)
        # Opposite errors on duplicate views cancel before smoothing.
        phase=.025*clock.take+.0001*clock.take**2
        delta=smooth_turns(np.diff(phase),1.6,clock)
        phase[[18,20]]+=[.03,-.03]
        np.testing.assert_allclose(smooth_turns(np.diff(phase),1.6,clock),delta,atol=1e-12)
        regular=Clock(c,Bag(rate=50.),[{},{}])
        np.testing.assert_array_equal(smooth_turns(delta,1.6,regular),gaussian_filter1d(delta,1.6))

    def test_leg_proportions_use_two_links_without_a_flexion_threshold(self):
        from ice.body import leg_proportion
        from ice.skeleton import LENGTHS
        cameras=np.repeat(['main','side'],140)
        n=len(cameras)
        side=np.arange(n)%2
        def estimate(factor,flex):
            x=np.zeros((n,17,3))
            x[:,5:7,2]=LENGTHS['trunk']
            x[:,13:15,2]=-LENGTHS['femur']*factor
            v=np.array([np.sin(flex),0,-np.cos(flex)])
            x[:,15:17]=x[:,13:15]+LENGTHS['tibia']*factor*v
            return leg_proportion(x,side,cameras,1.)
        for factor in (.98,1.,1.012,1.025,1.055):
            straight=estimate(factor,0.)
            bent=estimate(factor,.39)
            self.assertAlmostEqual(straight[0],bent[0])
            self.assertAlmostEqual(straight[0],1.+(factor-1.)*n/(n+24.))
            self.assertEqual(set(bent[2]),{'main','side'})
            self.assertAlmostEqual(bent[1],.36/.704)
        self.assertEqual(estimate(1.27,.3)[0],1.10)
        self.assertEqual(estimate(.75,.3)[0],.96)
        self.assertEqual(estimate(2.,.3)[0],1.)

    def test_aerial_wrap_requires_independent_facing_and_disagreement(self):
        from ice.events import aerial_cycle
        for rate in (25,50):
            n=2*round(.12*rate)
            t=np.arange(2*n+1)/n
            facing=np.cos(2*np.pi*t)[:,None]*np.array([[.23,.16]])
            # Keep the first cycle, lose a wrap in the middle of the next.
            lost=np.interp(t,[1.25,1.75],[0.,1.])
            conf=np.full(len(t),.9)
            conf[n+n//2]=.35
            for sign in (-1,1):
                yaw=sign*(t-lost)
                self.assertEqual(aerial_cycle(yaw,conf,facing,rate),
                                 (n,n+n//2,2*n,sign))
                # Consistent sensors or a stationary pelvis cannot authorize
                # a repair, nor can a correct turn with a single weak frame.
                self.assertIsNone(aerial_cycle(yaw,np.ones_like(t),facing,rate))
                self.assertIsNone(aerial_cycle(yaw,conf,abs(facing),rate))
                self.assertIsNone(aerial_cycle(yaw,conf,facing*[1,0],rate))
                self.assertIsNone(aerial_cycle(sign*t,conf,facing,rate))

    def test_body_rotation_when_the_shoulder_axis_is_vertical(self):
        from ice.batch.qa import spin_direction
        for hz in (25,50):
            t=np.arange(hz*2+1)/hz
            ids=np.arange(len(t))
            ids[hz]=-1
            for sign in (1,-1):
                spin=dict(code='FCSp',u0=0,u1=len(t)-1,direction='CCW' if sign>0 else 'CW')
                for reverse in (False,True):
                    phase=t if not reverse else t-2*np.clip(t-.8,0,.4)
                    xy=np.exp(sign*2j*np.pi*phase)
                    body=np.zeros((len(t),17,3))
                    body[:,:5,0]=.6*xy.real[:,None]
                    body[:,:5,1]=.6*xy.imag[:,None]
                    body[:,5,2]=.2
                    body[:,6,2]=-.2
                    body[:,:,0]+=3*t[:,None]
                    d=dict(body=body,time=t,primary_source=ids)
                    rec,=spin_direction(d,dict(spins=[spin]))
                    self.assertEqual(rec['reverse'],reverse)
                    self.assertNotIn(-1,rec['frames'])
                    self.assertAlmostEqual(rec['minimum_directed_rps'],-1. if reverse else 1.)
                    self.assertAlmostEqual(rec['turns'],sign*(1.2 if reverse else 2.))

    def test_toe_pitch_review_uses_source_indices(self):
        ids=np.array([0,1,2,4,5,6])
        mask=toe_steps(ids,dict(toe_steps=[[1,2,'L'],[3,4,'both'],[6,6,'R']]))
        np.testing.assert_array_equal(mask,[[0,0],[1,0],[1,0],[1,1],[0,0],[0,1]])
        self.assertFalse(toe_steps(ids,{}).any())
        with self.assertRaises(ValueError):
            toe_steps(ids,dict(toe_steps=[[2,8,'both']]))

    def test_steep_pick_is_a_subset_of_all_heel_lifts(self):
        ids=np.array([0,1,2,4,5,6])
        cues=dict(toe_steps=[[0,1,'both'],[2,4,'R','steep'],[5,6,'R']])
        mask=toe_steps(ids,cues)
        steep=toe_steps(ids,cues,steep=True)
        np.testing.assert_array_equal(mask[:,1],True)
        np.testing.assert_array_equal(steep[:,0],False)
        np.testing.assert_array_equal(steep[:,1],[0,0,1,1,0,0])
        for extra in [['typo'],['steep',1]]:
            with self.assertRaises(ValueError):
                toe_steps(ids,dict(toe_steps=[[1,5,'R',*extra]]))

    def test_linear_velocity_and_gaps(self):
        for rate in (25,30,50):
            t=np.arange(rate*4+1)/rate
            xyz=np.c_[3*t,-4*t,1.8*t]
            ok=(t<1.4)|(t>2.6)
            xyz[t>2.6,0]+=60
            _,_,speed,distance,acc,vz,_=centroid_motion(xyz,ok,rate)
            self.assertAlmostEqual(distance[-1],np.sum(ok[1:]&ok[:-1])*5/rate)
            np.testing.assert_allclose(speed[ok],5)
            np.testing.assert_allclose(vz[ok],1.8)
            np.testing.assert_allclose(acc[ok],0,atol=1.e-8)
            self.assertEqual(odd_window(rate,.2),2*round(rate*.2)+1)

    def test_ballistic_jump_metrics_at_both_rates(self):
        for hz in (25,50):
            k=np.arange(3*hz)
            t=k/hz
            a,b=hz,hz+round(.4*hz)
            event=dict(start=a,end=b,uncertainty_samples=hz//25,code='test',name='test',
                       score_frame=None,auto_peak=None,auto_takeoff=a,auto_landing=b,
                       reviewed=True,type='rotational')
            z=np.maximum(0.,4.903325*(t-1.)*(1.4-t))
            yaw=2*np.pi*4*t
            axis=np.c_[np.cos(yaw),np.sin(yaw),k*0]
            support=np.where(k<a,1,np.where(k>b,2,0))
            support[[a,b]]=3
            touch=np.stack([k<=a,k>=b],axis=1)
            touch[[a,b]]=True
            q=np.ones((len(t),2))
            p=Bag(hz=hz,time=t,T=Bag(pts=t),original=int,um=int,k=k,ic=k,good=k>=0,
                  root=np.c_[3*t,-4*t,1+z],speed=t*0+5,h=np.c_[z,z],
                  yaw=yaw,rotation_clock=yaw,shoulders=axis,pelvis=axis,
                  M=Bag(info=dict(flights=[event]),support=(k>=b).astype(int)),
                  K=Bag(primary=k),C=Bag(label=np.full(len(t),'test')),
                  root_delta=k*0,knee=q*20,pitch=q*0,roll=q*8,conf=q,
                  along=q*3,roll_delta=q,edge=q.astype(int),touch=touch,
                  support=support,preference=(k>=b).astype(float))
            row,=jumps(p)
            self.assertEqual((row['launch']['dominant'],row['landing']['dominant']),('L','R'))
            self.assertEqual((row['duration_s'],row['time_to_apex_s']),(.4,.2))
            self.assertAlmostEqual(row['rise_above_chord_m'],row['ballistic_equal_height_m'])
            self.assertAlmostEqual(row['air_horizontal_m'],2.)
            self.assertAlmostEqual(row['rotation_turns'],1.6)
            self.assertAlmostEqual(row['air_peak_abs_rps'],4.)
            np.testing.assert_allclose(row['elapsed_bracket_s'],[.32,.48])

    def test_short_ambiguous_double_contact_keeps_same_dominance(self):
        for hz in (25,50):
            k=np.arange(3*hz)
            p=Bag(hz=hz,time=k/hz,touch=np.ones((len(k),2),bool),K=Bag(count=np.ones(len(k),int)))
            for duration,dominant in [(.16,0),(.36,2)]:
                middle=(k>=hz)&(k<hz+round(duration*hz))
                p.preference=np.where(middle,.5,1.)
                np.testing.assert_array_equal(load_path(p),np.where(middle,dominant,0))

    def test_turn_series_and_protected_jump_in_seconds(self):
        for hz in (25,50):
            t=np.arange(4*hz+1)/hz
            step=(t>=1)&(t<=2)
            speed=t*0+2
            ok=np.ones(len(t),bool)
            p=Bag(hz=hz,time=t,T=Bag(pts=t),original=int,good=ok,speed=speed,K=Bag(count=np.ones(len(t),int)),
                  spin=~ok,flight=t==3.,near=np.zeros((len(t),2),bool),
                  step=step,root=np.c_[2*t,t*0,t*0],rps=step*2.,yaw_s=t*4*np.pi,
                  distance=t*2.,touch=np.stack((ok,~ok),axis=1),yaw_q=ok)
            valid=usable(p)
            self.assertFalse(valid[np.abs(t-3.)<.22].any())
            self.assertTrue(valid[np.abs(t-3.)>.26].all())
            row,=series(p,valid)
            self.assertEqual((row['type'],row['side'],row['direction']),('series','L','CCW'))
            self.assertAlmostEqual(row['turns'],2.)
            self.assertAlmostEqual(row['horizontal_path_m'],2.)
            self.assertAlmostEqual(row['peak_rpm'],120.)
            p.K.count[hz]=0
            self.assertFalse(usable(p)[hz])

    def test_rotation_clock_and_sign(self):
        shape=np.random.default_rng(343).normal(0,.23,(1,2,17,3))
        for hz in (25,50):
            t=np.arange(4*hz+1)/hz
            for rps in (-1.5,2.5,4.5):
                u=np.exp(2j*np.pi*rps*t[:,None,None])*(shape[...,0]+1j*shape[...,1])
                x=np.stack([u.real,u.imag,np.zeros_like(u.real)],-1)
                v,_,signal=smooth_increment(x,hz)
                phi=periodic_phase(signal,v,hz)
                self.assertAlmostEqual(np.median(v),rps,places=2)
                self.assertLess(abs(phi[-1]-4*rps),.05)

    def test_spins_keep_physical_phase_length_and_support(self):
        for hz in (25,50):
            t=np.arange(hz*4+1)/hz
            n=len(t)
            a=np.zeros((n,3))
            rails=np.zeros((n,2,5,3))
            xyz=np.zeros((n,25,3))
            high=(t>=1)&(t<2)
            rails[high,1,:,2]=1.72
            xyz[:,23:,2]=1.69
            head=a+[0,0,1.58]
            yaw=2*np.pi*t*(-3.)
            event=dict(start=0,end=n-1,code='CCoSp',name='combination',score_frame=None)
            p=Bag(hz=hz,time=t,T=Bag(pts=t),original=int,um=int,s=1.,good=t>=0,
                  support=np.where(t<2,1,2),preference=np.ones(n),
                  knee=np.zeros((n,2)),trunk=np.zeros(n),rails=rails,head=head,
                  hip=a+[0,0,.89],pelvis=a+[1,0,0],xyz=xyz,boot=rails.mean(2),
                  heading=np.repeat(np.degrees(yaw)[:,None],2,axis=1),
                  M=Bag(info=dict(spins=[event])),yaw=yaw,rps=np.full(n,-3.),
                  rotation_clock=yaw)
            row,=spins(p,diagnostics=[])
            self.assertEqual(row['duration_s'],4.)
            self.assertEqual(row['direction'],'CW')
            self.assertAlmostEqual(row['turns'],-12.)
            self.assertAlmostEqual(row['avg_rpm'],180.)
            self.assertAlmostEqual(row['peak_rpm'],180.)
            self.assertTrue(row['change_foot'])
            self.assertEqual([r['side'] for r in row['feet']],['L','R'])
            self.assertEqual(row['feet'][1]['u0'],hz*2)
            lifted,=[r for r in row['phases'] if r['name']=='提刀过头']
            self.assertEqual((lifted['u0'],lifted['u1']),(hz,hz*2-1))

    def test_hop_interrupts_support_inside_spin(self):
        f=np.arange(200)
        C=Bag(ids=f)
        T=Bag(t=f/50,idx=f,rate=50.)
        review=dict(complete_events=True,
                    flights=[dict(off=80,near=84,on=88,type='hop',off_side='R',on_side='R')],
                    spins=[dict(range=[10,180],near=90,support=[[10,80,'R'],[88,180,'R']])])
        _,_,side,flight,spin=merge(C,T,[],dict(phase=f/25),review)
        self.assertTrue((spin[10:181]==1).all())
        self.assertEqual([side[80],side[88]],[1,1])
        np.testing.assert_array_equal(np.where(flight)[0],np.arange(81,88))
        self.assertTrue((side[flight>0]==-1).all())

    def test_cropped_ankle_retains_thigh_and_opposite_leg(self):
        from ice.posture import hidden_boot
        from ice.viewloss import marker_weights
        from ice.fit import lower_crop_cost
        import torch
        ids=np.arange(10)
        review=dict(boot_occluded=[[1,3,'R'],[4,6,'L','below'],[6,7,'R','below']])
        self.assertEqual(len(list(hidden_boot(ids,review))),3)
        self.assertEqual(len(list(hidden_boot(ids,review,below=True))),2)
        weight=marker_weights(ids,ids*0,review)
        wanted=np.ones_like(weight)
        wanted[4:7,28:38]=0
        wanted[6:8,54:64]=0
        np.testing.assert_array_equal(weight,wanted)
        with self.assertRaises(ValueError):
            list(hidden_boot(ids,dict(boot_occluded=[[2,4,'R','unknown']])))
        uv=np.zeros((10,25,2))
        q=np.ones((10,25))
        suppress(ids,review,uv,q,np.ones(10))
        self.assertTrue(q[:,13:15].all() and q[4:6,16].all())
        self.assertFalse(q[4:7,15].any() or q[6:8,16].any())
        y=torch.tensor([1040.,1077.,1080.,1110.],requires_grad=True)
        lower_crop_cost(y,1080.,torch.full_like(y,500.)).backward()
        self.assertTrue(torch.isfinite(y.grad).all())
        self.assertLess(y.grad[0],y.grad[1])
        self.assertLess(y.grad[1],0.)
        self.assertEqual(y.grad[2:].abs().sum(),0.)

    def test_covered_boot_does_not_suppress_opposite_side(self):
        ids=np.arange(8)
        review=dict(boot_occluded=[[1,5,'R']])
        uv=np.zeros((8,25,2))
        q=np.ones((8,25))
        bq=np.ones((8,2))
        suppress(ids,review,uv,q,np.ones(8))
        suppress_skates(ids,review,uv,np.ones(8),uv[:,15:17],bq)
        self.assertTrue(q[:,[15,17,18,19]].all() and bq[:,0].all())
        self.assertFalse(q[1:6,[16,20,21,22]].any() or bq[1:6,1].any())
        self.assertTrue(q[[0,6,7]].all() and bq[[0,6,7]].all())
