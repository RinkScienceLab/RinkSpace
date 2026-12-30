# Multi-program offline library (batch pipeline)

**English** · [简体中文](README.zh-CN.md)

> [!NOTE]
> This pipeline builds the multi-event program library from broadcast media that you hold
> locally. Source media paths are passed only on the command line and are never stored; the
> library keeps file names, digests and time ranges only. The repository ships no media, no model
> weights and no generated library (`library/` is built locally). Acceptance is data-only:
> programs are checked from numerical outputs and replay arrays, with no browser receipt. See
> also the [v2 data notes](../../docs/V2.md), [Methods](../../docs/METHODS.md),
> [Reuse](../../docs/REUSE.md) and the [repository README](../../README.md).

Run `python run.py batch --help` from the repository root. Every subprocess sets its working
directory to the target program and shares the engine, general models and templates of the root
directory read-only through `ICE_ASSET_HOME`. Do not run cache-writing modules such as
`python -m ice.scan` directly in the repository root. Open the web pages from
`library/index.html`; no server is needed. The source media location is used only as a
command-line argument when clipping; the library stores only file names, digests and ranges.

`batch` actions: `status`, `media`, `decode`, `prepare`, `venue`, `register`, `stage`, `solve`,
`refresh`, `viewer`, `review`, `verify`, `browser`, `present`, `index`, `links`, `journey`,
`report`, `baseline`, `mirror`, `accept`, `slim`. `--segment` defaults to `junior_women_sp`
(all segments for `slim`).

## v2 library-wide data acceptance

The published program library uses `validation_scope = data`. Unit-test discovery includes
`ice.batch.test_pipeline`. The commands below cover the three segments of the two events and also
re-check the first batch of locked programs. They do not start a browser.

```powershell
python run.py check
python -m unittest discover
foreach ($action in @("verify", "accept")) {
    python run.py batch $action --event chongqing_gpf_2026 --segment junior_women_sp
    python run.py batch $action --event ankara_2026 --segment junior_women_sp
    python run.py batch $action --event ankara_2026 --segment junior_women_fs
}
python run.py batch links
python -m ice.batch.comparison
python -m ice.batch.bundle --event ankara_2026 --verify
```

`verify` rewrites the verification record. It requires TRC, C3D and GLB to correspond to the
pose, reads back the boot shell, steel and boot cuff meshes and the animation tangents, and
verifies the spacing between samples with a curvature upper bound. Replay arrays are decoded
independently. `accept` additionally checks the source media, manual review, index, engineering
report and links. Before the first release, complete the review-plate review and the index and
report generation described below.

## v2 frozen-perception refit

The [v2 data notes](../../docs/V2.md) list the display window, calibration recomputation,
same-skater segment measurement and acceptance conditions. Run `venue` projects whose perception
is complete as in the example below. The selected programs must be writable, and `cut_review` in
`meta.json` must match the source media hash.

```powershell
$targets = @("--event", $event, "--segment", $segment, "--program", $slug)
python run.py batch stage @targets --stage fit --reuse-perception --calibrated --force
python run.py batch stage @targets --stage export --stage audit --force
python run.py batch verify @targets
```

The first step rebuilds the geometric observations that depend on the camera and the clock, and
checks the hashes of the caches and of the solver code. Missing perception artefacts are reported
before the run starts. Inference outputs are reused as read-only inputs. The venue pipeline decodes
the images it needs in memory through `ice.util.get` and writes no frame directory. Building a
library for the first time still requires full inference to produce these inputs.

`--force` runs from the first command of the stage. `--calibrated` rebuilds the segmented body and
initial values from the frozen observations, then performs fitting, ice contact, the constrained
solve and the no-steel-observation control in turn. Hands and the final export follow the main
solution's `stance`. The solve log keeps each command, its duration and a summary;
`python -m ice.batch.fitstats $project` recomputes optimiser call counts and local coverage. The
control solve is listed separately, and several local corrections at the same instant count as
one unit of coverage.

`motion_quality` in the comparison table fixes the earlier version's support-leg samples and
high-confidence pixel targets. Five-frame windows contain only measured skating from the same
shot, the same source frames and a single view; the neighbourhoods of the earlier version's
reversed blades and abnormal snap turns are removed. The local frame has its origin at the centre
of the left and right hips, and its horizontal axis rotates with the horizontal projection of the
hip line. The centre frame is predicted by cubic interpolation from the four neighbouring frames;
position deviation is given in millimetres, blade-direction and face-normal deviation in degrees.
Exceedances on the same side no more than 100 ms apart are merged, left and right separately; an
excluded window breaks the count. Position threshold 5 mm, angle threshold 0.5°. Geometry and
collision checks still cover the complete delivery window.

After all reviews are complete, run `python run.py batch slim --keep-perception --dry-run` to list
the candidates, then run it again without `--dry-run`. This mode keeps the inference and camera
caches. The 3 programs locked in the first Ankara batch are reviewed to the same standard and stay
in their original delivery batch. Run `python -m ice.batch.bundle --event ankara_2026` to rebuild
the incremental numerical bundle (`motion_bundle.zip` and `motion_bundle.json`) of the non-locked
programs; add `--verify` to check the files and the archive item by item on their own.

When `V2_COMPARISON.csv` and `V2_COMPARISON.json` exist locally, `python -m ice.batch.comparison`
checks the program set, result hashes, display windows and the new measured values, and validates
every column of the CSV. For the review clips in `selected_turns`, it also checks the foot sides
and in-clip frame numbers before and after, and independently recomputes the qualifying short
windows, maximum turn angle, ankle displacement and twist range on each version's own capture
clock. If the earlier library folder has been kept, `--baseline $previousLibrary` recomputes
segment lengths, stature estimates, blade headings and reprojection residuals on identical pixels
from the poses of both versions. The earlier folder must keep each program's `meta.json`,
`results/pose.npz`, `results/schema.json` and `results/summary.json` in the original folder
structure. This check does not read model weights.

For programs that kept the venue's static adjustment record, `--baseline` also recomputes
`frozen_camera_checks`. It first matches the source exposures of the two versions and takes the
views measured in both, then pairs them by the reviewed capture clock. The same set of earlier
joint and blade-end pixels is back-projected with each of the two camera sets to check
simultaneous intersection, adjacent cuts, changes in foot and ear height, and the camera
difference under a fixed upright pose. Only the exchange results of the two versions are read;
neither the old camera working folders nor source decoding are needed.

To refresh both tables after a later refit of the same programs, first complete the new data
acceptance and the review-plate review, then run the commands below. Without `--rebuild-from` the
command is read-only.

```powershell
python -m ice.batch.comparison --baseline $previousLibrary --rebuild-from library/V2_COMPARISON.json
python run.py batch index --event chongqing_gpf_2026
python run.py batch index --event ankara_2026
```

A refresh carries over only the baseline identifier, program order, review clips, biography
record numbers and biography heights. It first checks the clips and the baseline pose digests,
re-measures every program, then appends the biography fields, writes JSON and CSV and reads them
back for verification. All values come from completed exports and acceptance records. Neither
venue calibration nor body solving reads the comparison files.

In v2, every project marks `validation_scope` as `data` in `meta.json`. For each of the three
segments, run `verify`, `index`, `report`, `index`, `links` and `accept` in turn. Replay is checked
from the `data.js` binary arrays, the pose timeline and the GLB transforms; no browser receipt is
needed. The original Chongqing clips are marked `media_check` = `packets` and are checked against
the source digest, per-packet payloads and timestamps. Ankara keeps the frame-by-frame decode
comparison and the audio-track check. Even when metadata is locked, the current replay arrays and
boot clearances are recomputed. Earlier browser records do not count towards this acceptance.

## Adding an event or segment

1. Name folders with lowercase letters, digits, hyphens and underscores. When rink geometry or
   camera positions change, use a new `library/venues/<venue_id>`. A completely new set of fixed
   cameras can supply survey assets through the joint calibration workflow below. An existing
   prior from the same venue can be reused. The legacy venue extractor uses the registered main,
   low, wide and overhead caches. For a first extraction from a same-venue baseline, run
   `batch venue --event <event_id> --baseline <calibrated project>`; landmarks and cameras added
   later are kept. An uncalibrated venue still needs scale, static references, ice control points
   and lens priors. Do not reuse another venue's camera centres.
2. Create `library/events/<event_id>/event.json` with `schema`, `event_id`, `name`, `venue_id`,
   `venue` and `segments`. Each segment registers `id`, `name`, `index` and `data`; the last two
   are `<segment_id>/index.html` and `<segment_id>/segment.json`, relative to the event folder.
   A segment may share one broadcast source or name a source per program. The latter is marked
   `source_scope=program` in `segment.json`, and each row keeps that program's own source and clip
   information.
3. Create `<segment_id>/<slug>/meta.json` with `skater_name`, `slug`, the three parent IDs,
   `source_broadcast`, `source_audio`, `source_slice_s`, `appearance` and `status`.
   Each of the two media objects contains the file name `name` and the original `sha256`. When
   audio and video are in one file the two are identical, and `source_audio` may be omitted.
   Video-only sources must state `"source_audio": null` explicitly; an omitted key is still
   treated as muxed. For separate tracks, give the actual audio file name and digest.
   New data-only projects set `"validation_scope": "data"`. In the event's segment entry,
   `locked_metadata` can map existing program folder names to the SHA-256 of their `meta.json`;
   when appending, the bindings are checked first, and writing and cover generation for the
   existing programs are skipped. `source_slice_s` uses source display seconds `[start,end)`;
   `order` can set the display order of independently sourced programs. The initial status is
   `processing`. `catalog_frame` can name one frame as the cover. The optional `cut_review`
   records the clip digest, suggested start and end seconds, representative frames for the
   opening pose, the action and the finish, the type of the next shot, and the reasoning for the
   cut; its fields match the metadata of newly created programs at the same event. The indexer
   generates `links`, `review_summary`, `metrics_summary` and `checks` from this program's
   outputs. Drive letters and links pointing outside the library are not allowed.

<a id="capture-clock"></a>
## Sources and capture clock

Pass one complete file name to `--media-file` and name one `--program`. Start and end are first
checked PTS by PTS. The start must be a keyframe; the end is the time of the next frame, at which
the clip can be cut independently. The interface is accurate to the millisecond. For input with
separate tracks, `--media-root` matches the two file names. Remuxing keeps the original video
payload and order and shifts both PTS and DTS. When audio exists, the packet covering the start is
kept together with its negative start offset. Video-only sources get no silent track; the actual
stream layout must match the declaration. `logs/media.json` checks every video packet and any
audio packets and records the half-open source video frame range. Data-only projects are checked
frame by frame automatically; other projects can add `--check-decode`. Decoding starts from the
first source frame and compares relative PTS and the pixels of each plane against the clip; the
result is written to `logs/decoded.json`. `logs/audio_comparison.json` gives waveform similarity
and per-window delay; video-only sources record `skipped` and `no_source_audio`. The waveform
check suits programs of a few minutes and source audio decoded to planar float PCM. Delay is not
estimated in silent windows. Reordered video is also checked for PTS continuity after sorting. At
the end of the clip, audio packets may extend past the last frame.

```powershell
$py = '.\.venv\Scripts\python.exe'
$targets = @('--event',$event,'--segment',$segment,'--program',$slug)
& $py run.py batch media @targets --media-file $sourceFile --check-decode
# For separate tracks, replace --media-file $sourceFile in the line above with --media-root $originals
& $py run.py batch prepare @targets
```

Check `work/cadence.json` for the whole-clip decision, the local scans, the source frame count and
the number of valid samples. Periodic repeat frames are folded only when there is a stable repeat
period. Local reports are for review; mixed clocks must be split into sections first. Native
50 fps without repeats is solved frame by frame, with speed and rotation rate computed on 20 ms.
A broadcast at 30 fps with one repeat in every 6 frames is still solved at 25 Hz. Playback always
seeks by the original PTS. `acquisition_offset` is the offset of a shot's first frame relative to
the deduplicated view index, in valid samples. The interval across a cut is
1 + (first-frame offset of the new shot) − (last-frame offset of the previous shot).
At 0 both frames share the same capture instant; a negative value means more overlap. Joint rays,
silhouette extrema and relative motion after removing the overall offset are checked, and
conflicting evidence is kept. Interpolated gaps and simultaneous multi-view instants keep their
flags in the export. `rotation_clock_turns` in `capture.csv` is a signed reference turn count
accumulated from the first valid capture instant. Subtract the two endpoints of one element; the
result corresponds to the field of the same name in `events.json`. The smoothed derivative
`rotation_clock_rps` is in revolutions per second. `torso_unwrapped_turns` is the horizontal
heading of the shoulder and hip transverse axes; it may swing back briefly when the body leans or
changes position. `torso_heading_index` describes the image and geometry conditions under which
this heading was estimated; it is blank for infill and close-ups and 0 where the reference clock
bridges.

When frames are known to be missing within a shot, write `acquisition_steps` for that shot in
increasing order. Each item is `[source frame number, capture steps since the previous valid view]`.
For example, `[[411,2],[530,3]]` means that one instant is skipped on reaching frame 411 and two
more on reaching frame 530. The remaining steps stay at 1 until a new cut restarts timing from
its own first-frame offset. When the broadcast briefly freezes and this can be confirmed from both
the background and the body, the step for the frozen frames may be set explicitly to 0. Each frame
still has its own PTS and view index but shares one capture and one PTZ pose. The interval at the
end of the freeze must still be reviewed from displacement. Static moves must not be folded
automatically on this basis. With static-camera joint calibration, first complete `register` and
`inspect`, then run `python -m ice.batch.spacing` in the program working folder; it screens
candidates by background pan and zoom and by body displacement with background motion removed.
Check the source, the caches and the surrounding motion; acceleration and small movements can be
misjudged. Only after review are the shots written, camera registration redone and later solves
rerun. The program never changes the clock automatically on the basis of candidates.

## Same-venue computation

The following commands use, in PowerShell, an interpreter with the dependencies installed; the
example selects one program. Omitting `--program` processes all applicable programs of the
segment in broadcast order. Recomputation automatically excludes mirrors.

```powershell
$py = '.\.venv\Scripts\python.exe'
$targets = @('--event','chongqing_gpf_2026','--segment','junior_women_sp','--program','okada_mei_sp')
& $py run.py batch status @targets
& $py run.py batch media @targets --media-root $originals
& $py run.py batch prepare @targets
& $py run.py batch register @targets
& $py run.py batch stage @targets --stage pose2d --stage pose3d --stage masks --stage inspect
& $py run.py batch solve @targets
```

- Set `$originals` to the source media folder. This example uses 1080p, 30 frames per second,
  millisecond PTS, a separate AAC track and directly decodable VP9 keyframes. First check the
  boundaries with `ice.batch.media.survey` and take a left-closed, right-open range of original
  broadcast PTS. Existing clips are only checked packet by packet. New clips generate
  `ice-project.json` with the project recipe `venue`.
- Before `prepare`, write this program's `program.json`, including `sha256`, `dimensions`,
  `appearance`, `views` and so on. For each shot give `id`, `type`, a half-open `range` that
  covers the source contiguously, and `acquisition_offset` in valid samples. Fill in
  `opening_dissolve`, `box_edits`, `panel_x_px` with `reference_frame`, and `floor_controls` as
  needed. Opening close-ups take no part in absolute coordinate measurement. Check for exits from
  the frame and for occlusions, especially in distant jumps and overhead shots. After
  registration, check before and after cuts, the background held-out error and
  `work/sync_audit.json`, and record the delay decision in `clock_review`. In the legacy
  four-cache workflow, an existing right-end camera should use the default fixed centre.
  `--enroll-right` is only for jointly re-estimating that centre from the whole set; afterwards
  every affected program must be re-registered.
- `inspect` provides initial candidates. After the camera clock has been reviewed, if the source,
  person boxes, model inputs and run parameters are unchanged, `difficult` checks the frame
  selection and output length of the seven groups of rotated crops one by one. The image detection
  records are kept only if all are identical; `--force` always redoes them. 3D fitting and export
  after a clock revision must still be rerun.

  **Review annotations.** After viewing the source, write `annotations/review.json`, bound to this
  program's SHA-256. A complete review uses `complete_events`, listing `score_graphics`,
  `flights`, `spins` and `step_review`. Frame numbers start at 0; take-off and landing are the
  last and first contact frames, and element constraints include both ends. L/R refer to the
  skater's own left and right. Fill in `observed_support`, `knee_slide`, `hand_ice`,
  `pose_relations` and so on from the images. Fill in `image_order` only for joints whose crossing
  can be tracked. The format is `[first frame, last frame, joint, axis, side]`, where `x` marks
  the side further left in the image and `y` the side higher up. Allowed joints are `ankle`,
  `knee`, `hip`, `shoulder`, `elbow`, `wrist`, `ear`. Elbow and wrist, knee and ankle, and eye
  and ear each switch sides together; shoulder and hip can be corrected individually. When both
  ankles overlap, the crossing can be tracked through the projected order of the two knees.

  Within one calibrated shot, if it can be followed clearly from before and after the occlusion
  which side hides the other, record `occlusion_order` as `[first frame, last frame, joint, near side]`.
  Allowed joints are `knee`, `ankle`, `shoulder`, `elbow`, `wrist`. When the free foot passes in
  front of the support knee during a landing leg sweep, `ankle_knee` states that the near-side
  ankle is in front of the opposite knee. Limb dimensions set the spacing of the soft constraint;
  visibility annotations are not treated as depth observations.

  For the part of a rotational jump in which both ankles stay crossed in the air, `held_air`
  records `[first frame, last frame]`. It only limits the relative velocity of the two ankles in
  the rotating frame; the range must lie inside the flight of one jump and must not cover
  take-off, landing or opening out. `held_spin` holds only local spin ranges
  `[first frame, last frame]` in which the posture in the source is essentially unchanged.
  Initial values use projections from the same shot during the spin, and the smallest eigenvalue
  of the projection equations screens out updates with unreliable depth. The solver constrains
  limb velocity and relative displacement at intervals of about 160 and 360 ms in a frame that
  rotates with the body; it does not constrain the number of revolutions and does not span
  flight, missing instants or changes of position. `pose_relations` may use the opposite
  `shoulder` as the reference for a pulled-in arm. For ranges in which the hands can be seen
  joined frame by frame, enter `[first frame, last frame, "L_palm", "R_palm", template spacing in metres]`.
  This only constrains the distance between the metacarpophalangeal joints of the two middle
  fingers; it does not set the elbow orientation or decide finger contact. When the arms change
  position in a sit spin while the free boot stays fixed, `held_skate` can be listed separately
  as `[first frame, last frame, free side]`. It only limits the relative displacement of the two
  ankles and the turning of the free boot, and requires support on the other side, one continuous
  spin and no flight. Reference points for a palm near the laces are written `L_laces` or
  `R_laces`, distinct from gripping the blade.

  For moves such as a two-foot spread eagle, overlapping `observed_support` ranges can be entered
  for the left and right foot; both blades must be on the ice. The single-side field
  `review_support` keeps the reference foot listed last; two-blade contact is given by `contact`,
  and load is not inferred. `visible_free` is only used to confirm a foot that is off the ice; the
  other foot must have an explicit support record. With `segment_clearance` enabled, a 14 mm soft
  clearance constraint is applied to the lowest blade point of this foot after contact
  classification. Leave it blank when brushing the ice cannot be distinguished from being off the
  ice. `above_knee` is for ranges in which the free ankle appears above the opposite knee in the
  image but is mismatched to the support foot by the detector. Both use the inclusive form
  `[first frame, last frame, side]`.

  `limb_review` entries `[start,end,"L","extend_far"]` or `extend_near` apply within one shot when
  support by the other foot has been checked and the free leg is straight and close to the line of
  sight. They must lie inside a `visible_free` range of the same side. Far and near are relative
  to the hip on the same side. The ankle observation ray and the reachable sphere around the hip
  provide the initial value; knee bend and projection residuals are kept. `lift_far` is for a
  far-side bent-knee leg lift and does not require a straight leg. Where nothing is observed, only
  initial values are interpolated and no image coordinates are added. In the same array,
  `reach_near` and `reach_far` are for arm extensions confirmed from the surrounding frames; far
  and near are relative to the shoulder on the same side. When near or far cannot yet be decided,
  `reach` only softly constrains elbow flexion. When the wrist is misdetected on clothing or on
  the other hand, `wrist_occluded` turns off that side's wrist and palm-base observations for that
  range and keeps a low-weight elbow observation.

  `outline_omissions` entries `[start,end,"L","leg"]` or `arm` are for limbs that are visible in
  the source but missed by segmentation. They lift the outside-silhouette penalty only for the
  given limb, side and time range, keeping the silhouette coverage term and the original
  observations. If the wrist or ankle has a distinguishable matching detection, its robust
  reprojection constraint is kept. The finished review plates allow segmentation boundaries, crop
  boxes and limb projections to be compared.

  `boot_occluded` suppresses observations of an occluded single boot and blade; `toe_steps` allows
  heel lifts in toe steps that are backed by image evidence. Both are likewise entered as closed
  source-frame ranges. `pick_contact` is only for segments already marked as heel lifts in which
  toe-pick contact with the ice can be confirmed; it does not infer load. If the ankle point is
  confirmed to be below the bottom edge of the frame, a fourth item `"below"` can be added to
  `boot_occluded`. Use it only within a single calibrated shot. The outer silhouette limits for the
  lower leg and boot are then removed, the visible knee point is kept, and the ankle's vertical
  image coordinate is constrained one-sidedly by the bottom edge only. Boots hidden by the boards,
  clothing or the other leg still use the three-item form; when only the blade tip is cropped, do
  not mark the ankle as out of frame on that basis. If the blade tail is clearly raised when
  getting up or in a toe step, a fourth item `"steep"` can be added to `toe_steps`; this adds a
  soft constraint for a large downward pitch and adjusts the boot roll constraint according to the
  pitch. Ice contact needs separate evidence such as `pick_contact`.

  If the source shows the relative direction of blade tip and tail clearly, `rail_order` records,
  within a single registered shot, `[start,end,"L" or "R","x" or "y","tip" or "heel"]`; the last
  item is the end further left or higher up in the image. If the fused blade-end detections are
  in the opposite order on the marked axis, and the gap exceeds both 3 pixels and the projected
  scale of 35 mm on the template, the blade-end fitting weight of that foot at that instant is set
  to zero and the original image points are kept. When the two ends almost coincide, the
  observation weight is kept. With `segment_clearance` enabled, within 120 ms before take-off or
  after landing, when the support blade has clear, consistently oriented low-inclination
  detections over three consecutive exposures in the same shot, the final round keeps their
  image-direction constraint. Heel raises, flight, spins and dissolves are excluded. This does not
  require the blade to be level in 3D. During a heel lift, if both axes can be read, the measured
  direction agrees over three consecutive frames and the projected length is close to the blade
  length, the last step may keep a soft lower bound on the projected component for weak
  detections. The control experiment that removes blade observations also removes this lower
  bound and the support-blade image-direction constraint. `rail_order` does not specify depth or
  ice-contact state. Leave it blank when the blade faces the camera or the two ends are hard to
  tell apart.

  When a knee slide, a seated position or the back leg of a low lunge is confirmed to have the side
  of the boot on the ice, enter `boot_slide` as `[first frame, last frame, "L" or "R"]`. This
  brings the boot side close to the ice and lifts, for that side, the assumptions that the blade
  is upright and that at least one blade must be on the ice. It does not mean that load was
  measured. If the boot toe can be seen pointing down with the upper brushing the ice, set a fourth
  item `"toe"`. The constraint on lying-sideways orientation is then relaxed; this remains
  distinct from a toe-pick touch. For kneeling ranges in which the lower body is clearly settled
  while the upper body keeps moving, `settled_kneel` can be entered as `[first frame, last frame]`.
  It only constrains the shape of the lower limbs relative to the hips and the boot orientation,
  not the absolute position. A same-side knee-on-ice record is required, and the range must not
  span flight, spins or stretches without visibility. If the stillness continues across a
  calibrated cut, the occluded part is first initialised from a pose in which both boots are
  visible, then the relative shape is constrained jointly. A capture instant shared by two cameras
  counts once. If the knee or boot has already turned, mark separate ranges.

  **Glide posture.** Based on the displacement of the two endpoints from the previous step 40 ms
  before and after in capture time, excessive pitch is suppressed according to the speed at the
  slower end and the degree of continuous contact. Spins, flight, toe steps and stretches without
  rink localisation are excluded. Where the other blade may be in contact the constraint is
  weakened; weights are fixed within one fit.

  **Body scale.** `results/validation/body_scale.json` stores the body scale and segment lengths.
  Support legs with a near-upright upper body and a near-flat blade are selected; distance is
  fixed from the ice and the ankle point, and hip, knee and ankle are recovered from camera rays
  and local depth differences. Within one exposure, femur and tibia lengths are summed first. Each
  camera needs at least 8 samples per side; per group, the medians of total length and of the
  femur fraction are taken. When there are enough extended samples, the hip-to-ankle span gets
  more weight. Groups are robustly weighted, small samples shrink continuously towards the
  template, and the leg-length factor is limited to 0.96–1.10. Several programs of the same
  skater can share the segment estimates in `annotations/segment_pool.json` or bind an authoritative
  same-period `BodyRevision` and independent `GearRevision` via `entity_binding`
  (`require_entity_binding: true`) in `ice-project.json`; see the
  [v2 methods](../../docs/V2.md). In v2 and bound exports, blade and boot dimensions follow
  `gear_scale` / `gear_m` rather than the body scale (see the [v2 data notes](../../docs/V2.md)).

  **Clearance and grip.** `grip_fit=wrap` enables a grip constraint from the finger joints to a
  finite blade segment. `segment_clearance=true` adds clearance constraints between limb segments
  and boots/blades, and also keeps the wrist from coming too close to the same-side shoulder and
  limits sudden changes in shoulder–wrist distance. During fitting, each pair of adjacent capture
  instants is divided into six equal parts; at the five interior points the straight-line
  interpolation of limb segments, head, trunk and boots/blades is checked, and the separation
  directions of segments that are too close are updated between iteration stages. The
  interpolation serves only the clearance constraint, skips missing frames and is not exported as
  a new observation. With both options enabled, palm sliding in the local frame of the blade
  holder is also limited by capture time.

  `head_passes` is limited to positive horizontal peaks of the head relative to the hip that
  appear consecutively within one shot, with a reverse swing in between. Within a reviewed cycle,
  when the shoulder and hip transverse axes are near vertical, the horizontal angle is bridged
  from the clock and the headings at both ends. Flag 32768 and `yaw_bridges` in `events.json` mark
  the affected range and the original turn counts. With `segment_clearance` enabled, the final
  vertical correction also computes the lower edge of the elliptical cross-sections of a boot
  lying on its side, and the lowest points of the trunk, limb and finger markers. Observed frames
  are shifted vertically as a whole, frame by frame, without changing relative joint positions.
  The correction amounts are in `work/ground.json`. For missing frames with valid calibration, the
  equal-length blade track and boot surface points are recovered from interpolated ankle points
  and orthogonalised boot directions, then lifted as a whole by the lowest point. `gap_lift_m` in
  `schema.json` records only the capture indices that need lifting and the lift in metres;
  `tests.dataset` independently recomputes the lowest point at every instant from
  `boot_sections_m` and checks the geometric relations of blade length, heading, ankle point and
  blade body. `diagnostics.spin_direction` in the plate manifest separately fits a per-instant
  rotation angle from the plane coordinates of the head centre, both shoulders and both hips.
  Within 160 ms windows, ranges below −0.2 rev/s relative to the overall spin direction enter
  plate review. This value is used to find false reversals under occlusion; changes of position
  and choreographed reverse movements must be compared with the source.
- Reuse the time hold-out split of `ice.skate_labels`. The audit reads `annotations/blades.json`
  and `blade_protocol.json` with its bound digest. Separate `checks.json` and
  `support_checks.json` are evaluated in addition when present. Venue-specific boot and blade
  weights are selected by `blade_profile` and `boot_profile`; by default the original weights in
  the root directory are used.
- `solve` chains the stages, including difficult frames, fitting, core export, plates and
  numerical checks. Checkpoints and logs are in `work/run_*.json` and `logs/`. To rerun one stage,
  use `stage --stage <stage name> --force`. After changes to models or algorithm code, force
  recomputation from the affected stage. To redo only export and audit, use `refresh`. After
  changing element annotations, run `solve` again. The pipeline never writes the root baseline.
- The optional `illustration` object in `meta.json` uses six-digit sRGB colour values; the basic
  fields are `bodice`, `skirt`, `trim`, `seam`, `accent`, `piping`. `boot_cover`, `upper_L`,
  `upper_R`, `fore_L`, `fore_R` can be added for boot covers and sleeves. For light hair, also give
  `hair`, `highlights` and `brows`. These only distinguish the illustrative model and are kept
  separate from `appearance`, which takes part in observation. `gloves` colours the gloves;
  `costume`, alongside `illustration`, accepts `drop` (skirt length, metres) and `asymmetry`
  (asymmetry amount, metres) and reads `hem`, `flower` and `leaf` from the palette. When only the
  name and display colours change, `batch viewer` can regenerate this program's replay appearance
  from the root template while keeping the existing `data.js`. At release, arrays, links and the
  engineering report are re-checked with Python.

## Joint calibration and venue-specific boot and blade models

When `venue.json` sets `registration=surveyed_ptz`, `batch register` reads the jointly surveyed
fixed centres, ice dimensions and board top height of the venue, and matches the files listed in
`controls` and their digests by the clip digest. Each shot is prefixed with its first frame
number plus an underscore; `id` binds the camera, `knots` stores frame number, three angles
(radians), the natural log of the focal length and the radial coefficient, `rays` stores frame
number, a static image point, the corresponding two ray angles and the held-out flag, and `ice`
stores check points on ice lines or circles. Control files come from the venue's joint
calibration. New shots must be surveyed first and cannot be assigned by program order.
`ice.batch.rail` targets the blue board top rail; `ice.batch.survey` refines with this program's
full-rate optical flow and board constraints and reports the held-out image error in
`work/camera_test.json`. If a camera really translates, use `moving` or `floor` controls instead.
Close-ups report local pose; `local_body` can state the visible range. They cannot count towards
rink-wide distances.

Joint survey shot controls are used only for initialisation. If capture intervals, shot
registration or rink parameters change, run `python -m ice.batch.atlas EVENT SEGMENT --rebuild`
after all target clips have been exported. It applies only to `surveyed_ptz` and rebuilds the
atlas and orthographic images from the finished camera matrices, decoded frames and the static
feature cache. First check the per-point feature projections in a temporary folder; update the
venue only after they pass. Program numbers come from `atlas_index`, independent of segment order.
Keys are the program number × 100000 plus the source frame number; each program's frame numbers
must be below 100000. Without `--rebuild` it only verifies against finished outputs, control
files and venue assets, and can run without working caches. Feature back-projection checks the
consistency between atlas and camera versions; for actual image residuals, see the held-out
entries in `camera_test.json`.

Venue adaptation first freezes each program's `blades_test.json` and protocol and saves the
performance of the general weights (`weights/blade_full_{124,329,647}.pt` at the repository root,
which are not distributed with the repository; see [REUSE](../../docs/REUSE.md)), then splits
training, validation and test sets by time hold-out. When the programs come from different source media,
`python -m ice.batch.pool EVENT SEGMENT PROFILE` merges training for the venue and selects weights
by the validation set only. Use a new name; the trainer does not overwrite existing models.
Specify `blade_profile` in `ice-project.json`; set `use_blades_on_boot_crops=true` when it should
also be used on boot close-up crops, and redo the later stages from `inspect`.

To re-measure on exactly the same crops after re-registration, save the first measurement's
`ids`, `proposal` (two image centres per frame), `extent` (side length per frame) and the clip
`sha256` to `annotations/blade_proposals.npz`. Enter this archive's `blade_proposals_sha256` in the
project file. Loading checks the digest, view order and shapes; the audit checks the ensemble
inputs item by item. Use this only for controls on the same clip with the same image cache.

## Release and acceptance

Look through each program's `results/validation/visual/index.html` and go back to the source and
neighbouring frames for anything doubtful. Review again after revisions and recomputation.
Finally, record the observations with `batch review @targets --note $finding`; `--note` can be
passed repeatedly for several entries. The command checks the source, pose, review annotations,
manifest and every page image; it does not generate conclusions automatically. Numerical validity
is checked from the arrays `camera_ok`, `capture_ok` and `camera_count`. Replay starts from a
source frame and looks up `source_to_view` and then `view_to_capture`; do not treat repeated
frames or cross-shot overlaps as independent samples.

```powershell
& $py run.py batch verify @targets
& $py run.py batch index --event $event
& $py run.py batch report --event $event --segment $segment
& $py run.py batch index --event $event
& $py run.py batch links
& $py run.py batch accept --event $event --segment $segment
```

Run `verify` for each program separately. `tests.dataset` restores the 76 body, finger and blade
markers by the names defined in the NPZ, aligns them row by row with the TRC, then checks the C3D
and GLB. TRC row numbers and `missing_rows` in `markers.json` count from 1; subtract 1 and add
`first_u` to get the capture index. Hidden GLB instants in `hidden_u` of `scene.json` use capture
indices directly. The venue workflow checks C3D, TRC, GLB, NPZ and replay arrays in Python and,
after pose export, recomputes limb, two-blade, boot and blade-grab distances in actual capture
order. Clearance checks also cover gap infill and close-up continuations. Blade grabs are counted
per hand–blade pair, taking per frame the shortest distance from the finger bones to the finite
blade track. Results and input digests are written to `logs/verification.json`. In it,
`geometry.interframe` first checks the linear trajectory between adjacent instants at eight equal
subdivisions, then verifies the clearance within the interval using an upper bound on the
relative velocity of the endpoints. Where a crossing cannot be ruled out it keeps bisecting;
intervals that remain undetermined are listed in `unresolved` and block acceptance. Where the
source frame is −1, the capture index is used. Blade heading is transported from the pelvis frame
along thigh and shank to the ankle, then smoothly blended with a reliable knee-flexion plane. Even
with a fully extended knee, the toe-direction constraint is kept. Initial values are disambiguated
with the direction over the whole section, and the solver jointly limits axial rotation rate and
side slip in steady gliding. `axial` in `verification.json` records the short-window turning check
relative to the pelvis and the number of reversed samples.

When a blade grab is released and the knee-bend direction reverses strongly in the horizontal
plane, while the knee and ankle visible over several frames clearly disagree with the images, the
free leg's initial value is first re-estimated on the joint projection rays with the original
segment lengths, using the depth direction of the thigh before the release as reference. This is
enabled only within the same shot and the same spin, with single-foot support on the other side
and continuous capture. It is skipped at cuts, at overlapping exposures or when observations are
insufficient.

The final solve with `segment_clearance` enabled rechecks the initial values for arm depth. The
elbow can produce the same projection in two positions, nearer to or farther from the camera. If
the joint detections in consecutive images and the 3D estimates from several augmented views
support an extended arm, it considers keeping the original pose, flipping the upper arm, or
flipping the forearm's component along the shoulder's line of sight. Temporally coherent initial
values are chosen shot by shot, keeping the relative position of palm and wrist, and then the
whole body is fitted jointly. Annotated grips, supports, arm occlusions and arm extensions, as
well as flight, dissolves, repeated captures and places adjacent to cuts and missing frames, keep
the original initial values. Ablation experiments start from the fitted pose. Monocular video
cannot uniquely determine the distance of the elbow and wrist from the camera.

At high skating speed, depth observations from distant cameras can be sensitive to an error of a
single pixel. For the final solve with `segment_clearance` enabled and contact inference complete,
this risk is estimated from the initial trajectory, the camera height and the focal length. Only
for fast skating along the line of sight, the change in horizontal chord speed between two
adjacent sections is softly constrained. Each section is about 0.22 s, with points taken on the
capture clock. Stretches without calibration, flight, spins, low lunges and hand, knee,
boot-upper or seated contact are excluded. Individual peak speeds are still estimates.

In the same final initial-value processing, a face frame is built from the ear midpoint, the nose
and the left and right ears, and a trunk frame from the shoulder line and the shoulder–hip line.
If their relative rotation briefly exceeds 130°, then only within one shot, a single view and
continuous capture, rotation-vector initial values are interpolated between the two poses before
and after in which the relative rotation returns to within 90°. The longest range is 0.60 s.
Distances between the head centre and the face points are kept, and the pose is then refitted;
the angle threshold is used only to select initial values.

`geometry.contacts` checks the annotated take-off and landing feet, support, toe-pick touches,
free feet and knee slides. Two feet in the same view are counted separately. A toe-pick touch is
checked for whether the toe-pick end is the lowest point and within the contact tolerance. The
capture mapping is rebuilt item by item from the per-shot offsets and exceptional steps. These
segment checks cannot determine whether skin or clothing surfaces touch. Inverted moves with both
blades off the ice and palm support can be entered in `hand_support` as inclusive frame pairs;
each frame must have `hand_ice` palm-contact evidence. Support code 8 means hand support, 4 means
flight. Pelvis load is recorded with `seated` frame pairs, support code 9. Hand, knee or boot-upper
contact may be marked at the same time; blade load or an inversion cannot also be specified. Where
there is no image, the support code is always 0; even if that capture instant lies inside a
flight range, no support observation is fabricated by interpolation.

Generate engineering reports and indexes only after the whole segment is complete.
`index --event` refreshes the given event and the library-wide entry page and merges the other
published segments read-only. `index` without arguments only fills in missing segments and
rebuilds the entry page. `links` always traverses the whole library. The lightweight replay is for
manual spot checks; data-only projects are accepted from numerical values and replay arrays.
Programs that need full playback proof get a separate browser record.
