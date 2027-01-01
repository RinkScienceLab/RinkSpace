# Reconstruction methods and research data dictionary

**English** · [简体中文](METHODS.zh-CN.md)

This document defines the coordinates, clocks, fields and metric definitions shared by all
RinkSpace programs. For v2 library programs (`schema.json` → `"version": 2`), read
[V2.md](V2.md) first: it covers the display window, measured-sample masks, venue calibration and
the split between body scale and equipment scale. The repository overview is in the
[README](../README.md).

Worked numbers in this document come from **the reference program**: a Chongqing 2026 junior short
program processed with the original single-program `film` recipe, clip SHA-256
`252f213a0aa3189f5b6df93698f63194588c4b641b41fd4d7e7d1dfc1dd199a4`. Other programs use the same
coordinates and field definitions. Read their own times, usable ranges, frame rates and dimensions
from each program's `results/summary.json`, `schema.json` and `markers.json`.

## 1　What can be obtained from the footage

1. **Direct observations** are the broadcast images, container timestamps, cuts, ice texture and
   on-screen score graphics. Element names and levels shown on screen are used only as labels.
   The reference program itself used only its clip and these on-screen graphics. v2 library
   programs additionally use the nominal 60 × 30 m rink from the ISU event announcement as a
   prior, and the official results protocol for element order and labels. Published athlete
   heights are never used in fitting or calibration; they appear only in post-hoc comparison
   tables.
2. **Image measurements** are landmarks, boot/blade and body check points read manually image by
   image, plus network outputs: boxes, joints, silhouettes and blade ends. A JPEG cache of the
   source is used for computation; synchronised playback uses the unmodified MP4. Low resolution,
   motion blur, graphics, foreshortening and self-occlusion can make several interpretations of
   the same spot plausible.
3. **Model estimates** cover the rink and cameras, joint depth, whole-body proportions, boot/blade
   orientation, ice contact, action phase and the capture clock. The 3D replay uses a dressed
   illustrative figure. Clothing, face, hair, blade-holder details and rink-side fixtures are used
   only to understand pose and direction. Fingers are approximated by a parametric model anchored
   on the wrist, palm and identifiable finger points.
4. **Derived metrics** include path length, speed, edge roll, and jump, spin and step candidates.
   The body centre is a weighted proxy point. Ice contact is a geometric judgement and cannot
   replace pressure, moment, load-sharing or edge-contact measurements. Without an independent 3D
   reference, no traceable accuracy can be stated for whole-program absolute position, joint
   angles or blade angles. Metric results are conditional estimates from a single broadcast camera
   without on-site survey. All kinematic readings are descriptive references and never replace ISU
   judging (rotation calls, edge calls, levels, GOE).

## 2　From a frame to a 3D state

All three indices start at **0**. `f` is the display index in the source video, `j` is the
deduplicated camera-view index, and `u` is the sample index ordered by estimated capture time.
Times are in seconds. Counts and times in the table below belong to the reference program only.
For other programs map with `source_to_view[f]`, then `view_to_capture[j]`. Adjacent capture
instants are `1 / rate_hz` seconds apart; rates, smoothing, integration and turn counts all use
the capture clock. Native 50 Hz gives 20 ms spacing. Multi-view overlap around cuts and periodic
container repeats are handled separately. Display always follows the source PTS. For v2 programs,
the playable range is the `display_window` described in [V2.md](V2.md).

Evenly spaced PTS alone cannot rule out occasional dropped frames upstream in the broadcast. After
shot-by-shot review, `acquisition_steps` can record adjacent views with abnormal spacing; `u` may
then skip numbers within one shot. Although two views overlap at a cut, frames from the same true
capture instant are only the intersection of their `view_to_capture`. A `u` with zero
observations serves temporal continuity and must not be treated as a measurement of contact,
joints or blades. Index through the mappings first, then restrict to calibrated instants with
`capture_ok` and `camera_count > 0`. In `ice/clocking.py`, `Clock.exposures_for_u(u)` preserves all
overlapping `(primary, secondary, ...)` `ExposureRecord`s at cuts, while missing instants use
`primary_source == -1` and `safe_index` prevents `-1` from indexing the last frame.

| Index | Length | File | Definition |
|---|---:|---|---|
| `f` | 5,145 | `source_frames.csv` | Decoded by presentation timestamp (PTS), including broadcast repeats. Last frame #5144; container duration 171.5 s |
| `j` | 4,288 | `cameras.csv` | Thumbnail differencing finds one repeat every 6 frames. #4, #10 and so on fold into the preceding picture; the mapping from every source index to its view is kept |
| `u` | 4,286 | `capture.csv`, `body.csv` | Capture clock estimated at 25 Hz. `time[u] = u / 25`. Samples may repeat or skip at cuts |

```python
import numpy as np

with np.load("results/pose.npz", allow_pickle=False) as a:
    f = 2261
    j = int(a["source_to_view"][f])
    u = int(a["view_to_capture"][j])
    source_time = a["pts"][f]
    motion_time = a["time"][u]
    same_instant = np.flatnonzero(a["view_to_capture"] == u)
    same_source = a["view_to_source"][same_instant]
    if a["camera_ok"][j] and a["camera_count"][u] > 0:
        xyz = a["body"][u]              # 25 × 3, m
        uv = a["body_uv"][j]           # 25 × 2, px
        left_endpoints = a["blade"][u, 0]  # tail then pick
```

**Cut latency.** Keypoint rays on both sides of a cut were compared together with short-term
motion consistency. The high wide shot and the final overhead shot were given
`acquisition_offset = -2`, i.e. 80 ms earlier relative to the preceding camera class. This
implies four pairs that share a state: #2258 and #2261, #2259 and #2262, #4909 and #4911, #4910
and #4913. Each pair keeps both projections; the world trajectory is integrated once. This is an
inference; no hardware sync timecode is known. See `validation/clock_report.json` and
`timing_sensitivity.json`.

**Gaps.** #0–101 contain the opening close-up and a dissolve and have no reliable metric world
coordinates. The usable part runs from #102, i.e. `u=85`, to `u=4285`. `u=2017,2018` have
`camera_count[u]=0`, no source frame, and `primary_source=-1`. The NPZ and the capture table keep
interpolated values and flags for these two so that plotting, differentiation and integration stay
continuous. Including the infill there are 4,201 entries; 4,199 are measured and locatable. 4,203
`j` have a picture and a calibration. Whether an instant has an original observation must be read
from both `capture_ok` and `camera_count`.

**Do not difference in source frame order.** `view_to_capture` can step backwards at cuts.
Deduplicate and fold dual-camera instants, then smooth and differentiate in time order. When
selecting samples, compute metrics over the full continuous window first, then select the output.
Deleting hard-to-read rows and reconnecting the rest joins two discontinuous pieces of path. The
default path length includes the two gap samples. Summing only adjacent segments whose two ends
both have measured images gives 525.77 m.

## 3　Rink and cameras

The system is right-handed. The origin is the rink's geometric centre projected onto the ice. X
runs along the long side towards the right of the main camera picture, Y points away from the
main camera, Z points up. Distances are in metres; angle fields are usually in degrees. Speeds are
horizontal; fields containing `3d` are spatial. For the reference program the rink prior is 60 m
long and 30 m wide, with a fitted corner radius of about 8.554 m. **The actual rink dimensions
were not independently measured.** If the panorama and the body are scaled together by a
similarity factor `s`, pure perspective reprojection is unchanged while distances and speeds scale
with `s`. Priors on body size, the ground plane and gravity constrain this ambiguity only in part.
In v2, the rink and the fixed cameras are jointly calibrated per venue and then frozen (see
[V2.md](V2.md)); without an on-site survey, absolute scale remains a conditional estimate.

- The source is split into close-ups, a fixed-centre zoom PTZ, a lower camera, a high moving
  camera and a final moving overhead shot. Shot ranges in `program.json` are half-open; calibration
  landmarks and motion priors are in `control.json`. The panoramic source shot is named `wide`;
  the user-selectable whole-rink virtual camera is named `rink`. They mean different things.
- For the fixed-centre camera, athlete boxes and broadcast layers are excluded, static features
  are tracked, and revisits across time, the board base, ice texture and control points jointly
  estimate rotation, focal length, distortion and camera position. Moving segments are registered
  dynamically from shared rink references, cuts and ice features. `ice/recipe.py`,
  `calibrate.py`, `survey.py`, `moving.py` and `floor.py` implement the example's specific
  registration. `ice/anchors.py` provides reusable camera control and solving.
- Each row of `cameras.csv` holds the camera centre, rotation matrix, equivalent focal length,
  radial coefficient and pose. Pixel coordinates have their origin at the top left, positive right
  and down. The analysis canvas is always 1,920 × 1,080; for another 16∶9 resolution, scale pixel
  coordinates by the size ratio. The principal point is `(960,540)`, with square pixels. There are
  no rolling-shutter parameters in `legacy_ptz`. Camera axes are right, down, forward. v2 programs
  record the canvas, principal point and active camera model in `schema.json` as
  `calibration_canvas_px`, `camera_principal_px` and `camera_model` (`ice/camera_model.py`,
  unifying `legacy_ptz`, `chongqing_sp26` off-centre 2-term polynomial distortion with sub-ice
  print refraction separation, and `ankara_zf6pub` rolling-shutter per-row readout and motion
  compensation). When `chongqing_sp26` or `ankara_zf6pub` is used, `pose.npz` and `cameras.csv`
  also export their exact per-exposure principal points and model parameters (`camera_principal`,
  `camera_k2`, `master_frame`, or `camera_extra`, `camera_twist`, `camera_rig`, `camera_readout`,
  `camera_cal_frame`).

Given a world point `X`, camera centre `C`, world-to-camera rotation `R`, focal length `F` and
distortion coefficient `k`, the projection consistent with `ice/ptz.py` is computed as below. Keep
only views with positive depth and a usable calibration.

```python
v = (X - C) @ R.T
q = F * v[..., :2] / v[..., 2:3]
r = k * np.sum(q*q, axis=-1, keepdims=True) * 1e-6
pixel = np.array([960., 540.]) + q * 2 / (1 + np.sqrt(np.maximum(.01, 1 - 4*r)))
```

`row_sensitivity` projects the body centre onto the ice, perturbs the image point one row up and
one row down, and takes half the distance between the two back-projections on the ice. It
describes local geometric conditioning. On low-angle cameras in particular, a pixel-level
perturbation can cause a much larger depth difference than on other cameras.

## 4　Recovering the body and both blades from images

### Observation and review

1. `ice/detect.py` associates YOLOX person boxes within each shot and tolerates short misses.
   RTMW3D and ViTPose++ run several inferences over person boxes, flips and varied crops.
   Multi-HMR 2 provides optional initial values for depth, trunk and limbs. SAM 2.1 provides
   silhouette constraints. All models run locally; sources are listed in [NOTICES.md](NOTICES.md).
   Different models share the same images and training priors, so their outputs are correlated.
2. Blades are localised separately. Tail, toe pick and visibility were marked image by image on
   the source, and three small heatmap networks run over several crops. The source annotations
   are in `annotations/blades.json`, the weights in `weights/`. Of the 768 crops used for
   training, 616 are readable. Of 120 separately held-out crops, 91 show both ends. Raw detections
   and blade ends after whole-program optimisation are reported separately. Even when a crop was
   not used in training, neighbouring instants can look similar, so no cross-program performance
   can be inferred from this.
3. `ice/phase.py`, `flights.py` and `events.py` form rotation-phase, flight and spin candidates from
   the images. `annotations/review.json` applies only to the reference program; it records action
   windows, on-screen graphics, local support, occlusion and grab relationships found in review.
   The program keeps both the automatic pre-review frames and the adopted boundaries. On-screen
   score graphics can be used to name elements and locate review. Turns, durations and speeds come
   from the motion sequence.
4. `ice/body.py`, `track.py`, `appearance.py`, `bootviews.py`, `orbit.py` and `observations.py`
   compare side and orientation hypotheses during fast turns, crossed legs and foot occlusion, and
   fuse different sources. `image_observation`, `blade_observation` and similar arrays are the
   image targets used in fitting. Manual check points and held-out blade ends are stored
   separately and are not fed to the solver as projection targets.

### Geometry and optimisation

- `ice/rig.py` provides differentiable joint and blade geometry. Variables include the overall
  position, body points relative to the centre, each blade's long axis and up direction, and
  rotation-phase corrections. Horizontally, per-sample displacement and cubic-spline corrections at
  several spacings are allowed. Overlapping exposures share a state. Each projection uses the
  camera of its own view.
- `ice/fit.py` combines robust keypoint and boot/blade residuals, silhouettes, body proportions,
  joint limits, segment collisions, grabs, ice contact, and velocity and second differences in a
  rotating body frame. Inside jumps, gravitational acceleration 9.80665 m/s² is a soft target;
  take-off velocity is free. A fitted curve being close to a parabola therefore cannot be used
  again as proof that the scale or the take-off boundary is correct. Stage weights, residuals and
  step counts are defined by that module and `run.py`.
- The first optimisation uses Adam and staged L-BFGS. Ambiguous observations are re-associated, and
  bone-length and contact constraints are tightened step by step. The contact constraint on the
  second blade is relaxed, support is re-judged, and the whole is optimised again.
  `ice/finalize.py` tidies the pose. `ice/hands.py` recovers hand points separately, mainly for the
  replay. Wrists and palms have more independent image evidence than distal phalanges; do not
  treat all 42 hand points as clearly visible measurements.
- The body centre `centre` is a weighted sum of the bilateral means of the ears, shoulders, elbows,
  wrists, hips, knees and ankles, with weights 0.082, 0.205, 0.044, 0.028, 0.355, 0.176, 0.110 in
  that order. It is convenient for extracting smooth overall motion. Individual segment masses and
  inertias are unknown, so it cannot be used directly to compute joint moments.

### Boot and blade geometry

Both sides are ordered as the skater's left, right. Let `F = forward` be the unit vector from
blade tail to toe pick, `U = up` the orthogonalised boot-top up direction, and `g = gear_scale` the
equipment scale (not the body scale `s = body_scale`). All quantities below are priors; there is
no physical ruler.

```text
rocker origin = ankle + g × (0.036 F − 0.126 U)
point_i = rocker origin + g × (x_i F + z_i U)
x = [−0.1185, −0.068, 0, 0.065, 0.1185] m
z = [ 0.0050,  0.001, 0, 0.001, 0.0060] m
```

`schema.json` records `boot_dimensions_m` as the template times `g`. At `g = 1` the template is
`rail = 0.237`, `ankle_up = 0.126`, `ankle_back = 0.036`, `tip_lift = 0.006` and
`tail_lift = 0.005` m. `rail` is an effective heel-to-pick chord, not a manufacturer blade size.
When native entity binding (`ice/binding.py`) is active, `entity_binding` in `schema.json` and
`summary.json` (plus `results/result_binding_ref.json`) records the bound `gear_scale`, `gear_m`,
`rocker_5pt_local_m` and rigid `segments_m`; earlier v2 exports store `gear_scale` and `body_model`
at top level in `summary.json`. Exports without `gear_scale` or `entity_binding` use `g = s`; this
includes the reference program, which used `s = 1.0179976` for both body and blade.

`rocker` holds these five samples; `blade` takes the two ends, ordered tail, pick. Blade speed uses
the midpoint of the two ends; ice clearance is the minimum Z over the rocker points. Because the
rocker is lifted at the ends, the end midpoint differs slightly from the rocker origin. The white
boot in the image, the projected end points, the 3D rocker and the edge line that actually touches
the ice are different objects. The model does not resolve the two edges of the hollow, the
grinding radius or penetration depth.

## 5　Kinematics and technical metrics

### Skating and posture

- `ice/kinematics.py` applies Gaussian smoothing with a 96 ms standard deviation to the body-centre
  XY within valid segments. `trajectory` is this horizontal path; `distance` is the arc length
  summed from Euclidean distances between adjacent samples. `velocity` uses central differences,
  one-sided at the ends; `speed` is the magnitude of the velocity vector. The overall mean is total
  path divided by the time between the first and last valid samples. The peak is the highest
  single smoothed sample. `acceleration` is two successive derivatives after 145 ms smoothing;
  `v_z` is a derivative after 52 ms smoothing. Neither is suitable for estimating impact forces.
- Left and right blade-midpoint paths are smoothed at 31 ms. Blade speed is split into horizontal
  magnitude, 3D magnitude, and components along and across the blade. The lateral component is
  positive to the left of the in-plane blade direction. On-ice path sums only horizontal segments
  where both adjacent samples support contact; total path per blade also includes off-ice 3D
  motion. Two-blade perimeter, support path and body-centre path are not interchangeable.
- `knee` and `elbow` are angles between adjacent segment directions; a straight limb is near 0°.
  The knee angle uses hip→knee and knee→ankle; the elbow angle uses shoulder→elbow and
  elbow→wrist. `trunk_tilt` is the angle between the hip-midpoint→shoulder-midpoint line and
  vertical up. Angles are not calibrated to individual anatomical bone axes.
- Shoulder and hip unit vectors, each pointing from right to left, are combined with weights 0.46
  and 0.54. The continuous rotation phase helps unwrap the horizontal angle `yaw_unwrapped`, in
  radians. `rps` is the unwrapped angle after 73 ms Gaussian smoothing, differenced and divided by
  2π. Positive is counter-clockwise seen from above. Rotation-phase errors occur when shoulders and
  hips are out of sync, the body is horizontal, or the side is hard to judge.

### Support and edge use

- `contact` is true when the contact prior exceeds 0.5, the lowest rocker point is below 14 mm,
  and the sample is calibratable and not a knee slide on that side. The contact penalty in the
  solver itself demands low clearance, so a rocker near Z = 0 only checks that the constraint was
  enforced. With two blades down, the body centre, acceleration and both foot positions give a
  foot-change order hint. It does not give the load split between feet.
- `pitch = asin(Fz)`; toe pick down is negative. `roll` is `atan2(−(U × F)z, Uz)`, with the sign
  flipped for the right foot, both converted to degrees. For both feet, positive tends to the
  outside edge and negative to the inside edge. `heading` is the unwrapped azimuth of the
  horizontal blade direction. When the foot's projection is tiny or points almost straight at the
  camera, these angles can be far off.
- `edge` values 0–7 mean, in order: no measurement, outside-edge tendency, inside-edge tendency,
  near-flat, toe, unclear, lifted, heel. |roll| ≤ 4° is a near-flat candidate; above 4° and below
  7° stays unclear. Further checks cover the deviation under blade-end ablation, horizontal blade
  speed ≥ 0.72 m/s, lateral motion, pitch and image support. For example, a sample is usually
  unclear when |lateral speed| exceeds `max(0.92, 0.54 × |along-blade speed|)` or |pitch| exceeds
  11°. With enough support and pitch reaching −16° or +16°, toe or heel takes priority. Samples
  near the ice without stable contact can remain unclear. The full conditions and their override
  order are in `classify_edges` and `Program.boots`.
- For every view judged outside or inside edge, the roll is reversed while heading and rocker
  midpoint are kept, and the same camera compares the image-plane shift and residuals of the blade
  ends, boot and ankle under both versions. Blade ends lie close to the rotation axis, so their
  projected shift can be much smaller than the joint errors one row above. This counterfactual
  projection does not refit the whole body and does not observe real edge forces.
  `edge_observability.csv` separates readings backed directly by image support from those that
  rely more on limb priors.

### Jumps, spins and steps

- In `ice/technique.py`, the start and end are the take-off and landing contact reference samples;
  the flight lies between them. Duration is their difference, without adding a sample. Each
  boundary's uncertainty is displayed as one capture interval, 40 ms at 25 Hz. If the two
  boundaries move in opposite directions, the duration can differ by 80 ms. Actual errors can be
  larger.
- Horizontal jump distance is the straight-line distance between the centre XY at the two ends.
  Entry speed is the median from about 0.28 s before the start to the start; exit speed uses about
  0.25 s after the end. The entry-edge window is about 0.43–0.09 s before the start, the exit-edge
  window about 0.08–0.39 s after the end; both summarise the adjacent skating. For toe jumps, the
  approach foot and the actual take-off edge foot can differ.
- `center_rise_from_launch_m` is the highest centre Z above the ice minus the start Z.
  `rise_above_chord_m` is the largest perpendicular distance above the line joining take-off and
  landing heights. `ballistic_equal_height_m = 9.80665 × duration² / 8` applies only to a
  simplified equal-height parabola. `max_lower_blade_clearance_m` is the largest ice clearance of
  the lower of the two blades. These four are not interchangeable.
- `rotation_turns` is the difference of the unwrapped trunk angle between take-off and landing,
  divided by 2π. Shoulder line, hip line and rotation phase are listed separately. Pre-rotation
  and residual rotation on the ice, and differences between trunk and blade direction, can all
  make this differ from the nominal revolutions in the graphics. Under-rotation cannot be inferred
  directly from it.
- Mean spin rate over a spin interval is absolute net turns divided by duration, times 60; the
  peak is the maximum absolute smoothed rate. The spin centre is approximated by the support-blade
  midpoint smoothed over 0.21 s, from which first-to-last drift, the 90th-percentile radius about
  the mean, and swept path are computed. Foot changes and positions are segmented from support,
  knee bend, trunk angle, free leg and hand–foot distance; brief transitions can be mis-segmented.
- `ice/steps.py` first excludes the surroundings of jumps and sustained spins, then detects foot
  changes, crossovers, forward/backward turns, pivots, continuous travelling rotations, same-foot
  edge changes, toe steps and knee slides. Candidates may overlap in time. Forward/backward turns
  require a large same-foot change of blade direction together with a reversal of along-blade
  velocity. Continuous rotations require more than about 1.12 turns in one direction and at least
  0.45 m of path. Same-foot edge changes also require sufficiently sustained tendencies on both
  sides, a gap between them, a change of heading and enough roll amplitude. Use the type, side and
  focus frame in `steps.csv` to go back to the source and check.
- The step-sequence window in the reference program comes from review of the source. **Candidate
  counts are not rule-based step counts or levels.** `spin_phases.csv`, `spin_feet.csv` and
  `glides.csv` can be used to cross-check interval boundaries, support changes and glide segments.

## 6　Files, arrays and flags

File paths are relative to `results/`. CSV files are UTF-8 with BOM, comma-separated, with
machine-readable column names in the first row. `_m`, `_mps`, `_mps2`, `_deg`, `_px` and `_s`
mean metres, metres per second, metres per second squared, degrees, analysis-canvas pixels and
seconds. Empty cells, JSON `null` and NPZ `NaN` mean missing. Booleans and flags are
dimensionless. Foot sides follow the skater's anatomical left and right.

| File | Row meaning | Main content |
|---|---|---|
| `source_frames.csv` | Each `f` | Original PTS, repeat, representative frame, `j`, `u`, camera, pose and technical values |
| `cameras.csv` | Each `j` | Key frame, shot, usability, camera centre, orientation, focal length and distortion. R is flattened row-wise |
| `capture.csv` | Each `u` | Time, primary view, number of views, infill, weighted centre, smoothed path, motion and support |
| `body.csv`, `hands.csv` | `u`; the latter also split by hand | 25 body points; 21 points per hand. Three world coordinates per point |
| `skates.csv` | `u × side` | Blade axis, rocker, clearance, contact, angles, blade speed, along and lateral components, path |
| `jumps.csv`, `spins.csv`, `steps.csv` | Each element or candidate | Start and end, focus frame, PTS, capture time, itemised metrics. Some fields are defined only for one kind of element |
| `glides.csv`, `spin_feet.csv`, `spin_phases.csv` | Intervals | Stable glides, spin support, geometric positions |
| `summary.json`, `events.json` | Whole program | Source checksums, rink, statistics, element hierarchy, graphics and automatic candidates |
| `pose.npz`, `schema.json` | Raw arrays and dictionary | Axes, shape, type and unit of every entry; point names, weights, flags and enums are defined by the dictionary |
| `validation/*.json` | Separate topics | Statistics, research selection, perturbation settings, check results and program tests. A missing item usually means the test was not requested or there is no matching reference |

**Files present in every v2 program:** `pose.npz`, `schema.json`, `summary.json`, `events.json`,
`source_frames.csv`, `cameras.csv`, `capture.csv`, `body.csv`, `hands.csv`, `skates.csv`,
`jumps.csv`, `spins.csv`, `spin_feet.csv`, `spin_phases.csv`, `steps.csv`, `glides.csv`,
`edge_observability.csv`, `research_selection.csv`, `markers.json`, `scene.json`, `motion.glb`,
`motion.trc`, `motion.c3d` and `validation/` (local builds with native entity binding also emit
`result_binding_ref.json`, which records local `results_dir` and stays outside redistributed
download packages).

**Optional post-study / `film`-pipeline files (emitted when `ice.curvature`, `ice.supportstudy` or `ice.arcs` are run):**
`flight_curvature.csv`, `support_sensitivity.csv`, `step_sensitivity.csv`, `blade_arcs.csv` and
`blade_proposals.npz`.

**Files present only in the reference-program study:** `refits.npz`, `landmarks.csv`,
`variants.npz`, `replication.csv`, `crossview.csv`, `boundary_refits.csv`, `review_effect.csv`,
`sensitivity.csv`, `event_sensitivity.csv` and `automatic/`.

### Using the arrays

- Arrays with `f` as the first axis: `pts`, `repeat`, `source_to_view` and `source_flags`.
  `source_flags` includes the repeat flag. Arrays with `j` as the first axis: `view_to_source`,
  `view_to_capture`, `camera_*`, `shot`, `box`, projections `*_uv`, raw observations
  `*_observation` and their weights, spreads and support indices. `body_uv` is the reprojection;
  `image_observation` is the image target.
- Arrays with `u` as the first axis: `time`, `primary_source`, `camera_count`, `capture_ok`,
  `body`, `hand`, `centre`, `blade`, `rocker` and the kinematic quantities. `phase` is 0–6: close-up
  or unknown, skating, jump, hop, spin, step-sequence segment, knee slide. `support` is 0–9:
  unknown, left blade, right blade, both blades, flight, left knee, right knee, both knees, hands,
  seated (8 and 9 are added in v2). `axis_foot` is 0, 1, 2: not spinning, left, right.
  `review_support` is −1, 0, 1: no hint, left, right. The meaning of 0 differs between enums.
- v2 programs add `view_count[u]` (views mapped to the instant, close-ups included),
  `pose_available[u]` (usable for 3D display, including continuations and gap infill; not a
  measurement mask), `lunge_contact` (an inferred extra contact in deep lunges, also in
  `skates.csv`) and `knee_ice` (knee-on-ice support). See [V2.md](V2.md) for their exact rules.
- `flags` are combinable bitmasks. Test with bitwise AND; for example
  `(capture_flags & (4 | 2048 | 8192)) != 0` finds samples near a cut, near a capture gap, or
  interpolated. `view_flags` apply to a single view; `capture_flags` take the representative view
  and add the gaps. For overlapping views, use `view_to_capture` to find all observations.

| Bit | Name | Meaning |
|---:|---|---|
| 1 | `no_rink_solution` | No valid rink localisation |
| 2 | `dissolve` | Dissolve |
| 4 | `near_cut` | Near a cut |
| 8 | `low_angle` | Low camera |
| 16 | `wide` | High wide shot |
| 32 | `overhead` | Moving overhead shot |
| 64 | `pose_weak` | Weak body evidence |
| 128 | `blade_evidence_weak` | Weak evidence for at least one blade |
| 256 | `contact_ambiguous` | Contact state ambiguous |
| 512 | `kneeling` | Knee slide |
| 1024 | `timing_overlap` | Several observations of the same instant |
| 2048 | `near_capture_gap` | Near a capture gap |
| 4096 | `repeat_of_source` | Broadcast repeat picture |
| 8192 | `interpolated_capture` | Interpolated capture instant (gap infill) |
| 16384 | `direction_ambiguous` | Contact-blade direction sensitive to observation choice |
| 32768 | `torso_angle_from_reviewed_clock` | Torso angle taken from the reviewed clock |
| 65536 | `closeup_continuation` | Close-up continuation (display only) |
| 131072 | `cropped_lower_body_inferred` | Lower body mainly completed by the model in a cropped view |

### Animation and external software

`motion.trc` and `motion.c3d` record 76 **virtual markers** in the order of `markers.json`:
centre, pelvis and shoulder midpoints, body points, hand points and rocker points. TRC is in
metres, C3D in millimetres; there are no force plates or analog channels. In the reference
program, Frame 1 corresponds to `u=85`, TRC time starts at zero, and `u = Frame + 84` converts
back to the capture clock; rows 1,933 and 1,934 are marked missing. In v2 programs these exports
cover only the display window, with `u = first_u + row − 1` (see [V2.md](V2.md)). Read C3D with
marker-missing semantics; do not treat placeholder coordinates as valid zeros.

`motion.glb` is a directly importable skeleton, motion path, rink and virtual-camera animation.
Its coordinate transform is `(X, Z, −Y)`, in metres, with the same start as the TRC. Gap samples
hide the body. `scene.json` contains node names, axes and timing notes. The spheres, line
segments and cameras in the model are not skinned meshes or biomechanical joint rotations. The
web replay additionally draws the dressed illustrative figure and the viewing interface, using
compressed arrays: 3D points quantised to millimetres, projections often to 1/8 pixel. For
reanalysis, read the NPZ directly.

## 7　Validation studies on the reference program

The studies in this section were run on the reference program. All numbers belong to it and do
not extrapolate to other programs. Some of the files are produced for every v2 program, others
only for this study (see the lists in section 6).

### Check the images first, then discuss 3D

- After the fit was frozen, 64 frames were drawn from the reference program by camera and action
  and read independently on crops without the fitted overlay. 604 of 704 body points to check were
  readable. Matching same-type left/right points by nearest pairing, the median reprojection error
  is 10.21 px and the P90 25.20 px. This rule does not penalise left/right swaps. For the 182 end
  points of 91 readable held-out boots/blades, the final projection error has a median of 5.05 px
  and a P90 of 12.95 px. The marker had seen the same video, there was no independent multi-rater
  re-marking, and blurred or unreadable points tend to be dropped. Errors of the raw detections and
  of the final reconstruction are in `blade_test_report.json` and `spot_report.json` respectively.
- A further 160 instants without reviewed support or annotated frames were checked. 27 were
  unreadable, and in 92 the feet were too close together or nearly level. In 41 one foot was
  clearly lower; 37 of these could be clearly associated with the projection, and 36 of those were
  judged the only contact foot. Of 15 samples where the anatomical side could be checked, 12
  agreed. `validation/contact_checks.json` keeps the disagreements. A foot that looks lower is not
  necessarily bearing weight.
- In the four presumed synchronous cut pairs, 28 additional visible feature pairs were marked and
  triangulated from the two cameras. Compared with the reconstruction, the median position
  difference is about 6.5 cm and the P90 about 12.6 cm. Cameras and the sync assumption are shared,
  and coverage is very small. The numbers cannot be extrapolated to a whole-program 3D error. See
  `overlap_check.json`.
- `flight_curvature.csv` estimates vertical acceleration by fitting a quadratic to the 2D weighted
  centre of detected points, the near-contact blade ends and camera-inferred depth. It does not load
  the optimised 3D centre or the gravity penalty. Baseline values for the four main jumps are about
  9.5–9.8 m/s²; short hops are especially sensitive to timing and geometric errors. Shared cameras,
  action windows and body assumptions can still pass on bias.

### Identification sensitivity and timing error

| File | Operation | What can be interpreted |
|---|---|---|
| `sensitivity.csv`, `event_sensitivity.csv`, `validation/stress.json` | Continue optimisation from the same state: one matched control and 14 modified conditions, perturbing cameras, focal length, boots/blades, limb segments, ankles, gravity, hand constraints, silhouettes and blade-end terms | Changes caused by these assumptions with the original timing and support held fixed. Total path about 525.16–527.10 m. Actual rink-dimension error is not covered |
| `validation/timing_sensitivity.json` | Keep 3D positions, shift the cut clock by one sample, then re-merge, interpolate, smooth and differentiate | Explains only timing effects near cuts |
| `boundary_refits.csv`, `validation/boundary.json` | For each of six flights, shift take-off and landing each by −1, 0, +1 capture instants and refit flight and contact constraints to the new boundaries. Also a −2, 0 combination for the 3Lz | 9 × 6 + 1 = 55 readings. `case=0` is an equal-budget continuation with the original boundaries; `case=9` is an extra control and is not part of the nine-cell range. `fixed_*` keeps the original solution and changes only the instants at which values are read. `boundary_*_wrms_px` is the weighted RMS image residual against the fit inputs over the 5 samples at each original end |
| `support_sensitivity.csv`, `step_sensitivity.csv` | Fix pose and action windows; vary contact score, left/right preference and foot-change cost; reclassify and one-to-one match candidates under 8 conditions | Same foot, same type, focus frames at most 0.16 s apart. 138 / 166 candidates in the whole program and 46 / 56 in the step-sequence window matched every time |
| `automatic/`, `review_effect.csv` | Keep the original cameras and image inference; remove action, support, occlusion and grab review; solve independently | 49 of 4,199 instants change support. The 3Lz take-off moves from #2705 to #2702, and centre rise changes from 38.7 to 58.7 cm. This setting removes more review conditions than `case=9` |
| `variants.npz`, `replication.csv` | Rerun the original settings from scratch; also recompute a jump segment and a closing segment at 720p with sparse calibration and no action review | Each `<case>_u` indexes the main file's `u` directly. Other suffixes with the same name share the main file's units and axes. The segments change several conditions at once. Agreement or disagreement between models cannot by itself decide which solution is correct |

The whole-program rerun changes 8 support decisions. Its path is 526.266 m, against 526.375 m in
the main result. In the source, the 3Lz is particularly sensitive to its take-off point. In refits
shifting by only one sample, the highest body centre above the ice is about 1.292–1.310 m and the
rise from take-off height 0.303–0.488 m. The rotation angle also changes with the window. The
conditions differ in physical plausibility and strength of image evidence; none of these ranges is
a statistical confidence interval.

In `replication.csv`, `rerun` is the whole program and `jump720` and `spin720` are the two
segments. `body_alert` means a centre difference above 0.10 m, any knee-angle difference above
25°, or a speed difference above 0.50 m/s. `L_foot_alert` and `R_foot_alert` compare blade
direction and roll only when both solutions are in contact, with thresholds 45° and 15°. These
are hints for finding disagreements. At #5101 the two solutions projected into the same overhead
camera have a median image distance of about 1.14 px over 25 markers, yet a median 3D distance of
about 30.4 cm, with right-knee flexion of about 4.7° versus 84.0°. Monocular depth ambiguity can
be far larger than reprojection differences suggest.

### Selecting a research subset

Website full-model kinematic analysis and strict research extraction stay separate. Full-model
exports (`pose.npz`, `capture.csv`, `body.csv`, `skates.csv`, `hands.csv`, `events.json`,
`summary.metrics`, `motion.*`) are reconstruction and replay diagnostics that include unscreened or
inferred states; `capture_ok & (camera_count > 0)` alone never authorises per-quantity research
extraction. In published v2 program datasets, always identify the package format from its verified
in-package cryptographic bindings and definitions (see [`examples/analyze.py`](../examples/analyze.py)
and [REUSE.md](REUSE.md)) — never from filenames, athlete names, the mere presence of
`schema.research_scope`, or spotting `*_screen` columns. Missing, conflicting (such as coexisting
`schema.research`/`schema.research_scope` and `validation/research_usage*`), or checksum- or
clock-mismatched bindings are rejected rather than falling back to legacy illustrative masks or raw
diagnostic tables. For sample queries, `--frame` specifies a zero-based delivery clip frame `f`
(`f → j → u`), `--time` specifies delivery clip PTS in seconds (`f → j → u`), and `--u` queries a
zero-based native capture sample index `u` directly; neither web replay sequence indices nor broadcast
programme clocks can directly substitute for them. Never infer whole-program edge-use ratios, blade
skid or ice reaction forces from replay telemetry.

1. **Per-quantity `use_*` tables (`per_quantity_v2`).** Applies only to packages bound by
   `schema.research` or `schema.research_scope` (`pose_sha256`, `selection_sha256`,
   `definitions_sha256`, and optional per-row `pose_sha12`) whose `research_selection.csv` carries
   `use_<quantity>` / `why_<quantity>` columns matching `quantities` in `validation/selection.json`:
   - Even where `capture_ok & (camera_count > 0)` holds, a quantity enters research only where its
     own `use_<quantity> == 1` (satisfying same-shot dependency stencils where defined). Read
     strictly from the paired output columns (`quantities.<quantity>.fields`) in
     `research_selection.csv`, with bilateral quantities keyed per anatomical side (`L_*` / `R_*`).
     When `use_<quantity> == 0`, paired cells are blank (`null`), `why_<quantity>` records
     pipe-separated exclusion codes, and blanks must never be filled from `0`, raw `pose.npz`
     arrays, `velocity_screen`, `*_glide_screen` or neighbouring frames.
   - Event interval timings enter research only through `validation/selection.json` →
     `interval_evidence` where provided: dictionary-form lists adopt an interval only where
     `use_interval` is `true` and `elapsed_s` is a positive finite value (`sensitivity_s` shows
     endpoint-perturbation bounds, not a statistical confidence interval), while list-form entries
     with `use_statistic == false` and no `elapsed_s` serve event localization only.
2. **Companion value tables (`validation/research_usage.json`, `research_usage_v2`).** Applies to
   packages bound by `validation/research_usage.json` (without `schema.research` /
   `schema.research_scope` or `use_*` / `quantities`), verifying program ID, version against
   `pose.npz`, native `u` alignment, and six SHA-256 digests (`pose.npz`,
   `research_selection.csv`, `validation/selection.json`, and
   `validation/research_{values,runs,events}.csv`):
   - Each metric column in `validation/research_values.csv` (including per-side `L_*` / `R_*`
     columns) maps via `map_value_to_screen` to a binary screen column in `research_selection.csv`.
     Read `validation/research_values.csv` on the native `u` grid strictly where the mapped screen
     flag is `1` and the cell is non-blank; closed cells remain blank (`null`) and must never be
     backfilled.
   - `validation/research_runs.csv` holds same-shot contiguous open runs (`u0..u1`) and
     `validation/research_events.csv` reports coverage counts and full-coverage event means only
     (partial-coverage means remain blank); keep these roles separate without adding summary
     statistics.
3. **Screened capture/skate tables (`screened_tables_v2`, e.g. `dzepka-sofiia-chongqing-2026-fs`).**
   Applies to packages with a verified `schema.research_scope` binding
   (`format = "screened_tables_v2"`) together with `filtered_capture_columns` and
   `filtered_skate_columns` in `validation/selection.json` (without `use_*` / `quantities`),
   verifying all seven bound SHA-256 digests (`pose.npz`, `research_selection.csv`,
   `validation/selection.json`, `capture.csv`, `skates.csv`, `source_frames.csv`, `cameras.csv`),
   completed sensitivity metadata (`trial == false`, `stress_available == true`, 12
   `stress_cases`), and exact `u` alignment across `pose.npz`, `research_selection.csv`,
   `capture.csv` (`U` rows) and `skates.csv` (`2U` rows ordered `L`, `R` per `u`):
   - *Per-quantity screening and value sources:* Every screening group `<group>` in
     `research_selection.csv` carries paired `<group>_screen` (`0`/`1`), `<group>_state`
     (`observed` iff `screen == 1`, otherwise `inferred` / `unknown`) and `<group>_why` (empty iff
     `screen == 1`, blocker codes when `0`), enforcing complete same-shot dependency windows
     (`complete_same_shot_radius`). Research values are stored in `capture.csv` and `skates.csv`,
     not duplicated in `research_selection.csv`: after confirming `<group>_screen == 1` (and row
     readiness `calibrated == 1`, `observations == 1`, `camera_count == 1`), read approved capture
     fields from `capture.csv` via `filtered_capture_columns` and approved per-skate fields from
     the matching `L` or `R` row of `skates.csv` via `filtered_skate_columns`. **Because
     `capture.csv` and `skates.csv` are full-model tables, a raw numeric value may exist even where
     `<group>_screen == 0`.** Any disallowed quantity must return `null` for research; never
     substitute raw diagnostic values, neighbouring frames or `0`.
   - *Per-side vs shared screening groups:* In `filtered_capture_columns`, columns map directly to
     either shared groups (`speed`, `velocity`, `pose`, `support`, `flight`,
     `cumulative_distance`, etc.) or explicit side-prefixed groups (`L_knee`, `R_knee`, `L_edge`,
     `R_edge`, `L_roll`, `R_roll`, etc.). In `filtered_skate_columns`, each base group resolves per
     anatomical side to `L_<group>_screen` / `R_<group>_screen` (for example `roll_out_deg` →
     `L_roll` / `R_roll`, `xy_speed_mps` → `L_blade_velocity` / `R_blade_velocity`), except the
     shared `cumulative_distance` group (`path_contact_xy_m`, `path_3d_m`), which checks the
     unprefixed `cumulative_distance_screen`.
   - *Interval boundary (`--interval`):* Supported only on `screened_tables_v2` packages.
     `--interval FIELD FIRST_U LAST_U` (adding `--side L` or `--side R` for fields in
     `filtered_skate_columns`, omitting `--side` for fields in `filtered_capture_columns`) queries
     an **inclusive** native capture span `[FIRST_U, LAST_U]` on a **numeric** field only
     (categorical columns such as `support`, `phase`, `L_edge`, `R_edge`, `edge` are rejected).
     Every sample from `FIRST_U` through `LAST_U` must be approved (non-`null`) and lie within the
     **same shot**; if any sample is disallowed or crosses a shot boundary, the entire interval is
     rejected rather than dropping disallowed samples and computing on the remainder. Whole-episode
     or cut-spanning summaries remain withheld whenever any required sample fails.

On the earlier reference-program `film` build (which predates bound research formats and carries
only baseline illustrative mask columns without `schema.research`, `schema.research_scope`, or
`validation/research_usage.json`), `research_selection.csv` and `validation/selection.json` provide
an illustrative whole-program mask example only (`examples/analyze.py` reports
`research.available = false` and returns no per-quantity research values): first
exclude dual-view, interpolated and near-cut frames, then require a body support index ≥ 0.53. For
speed, the full smoothing and differencing window must additionally lie within one shot. Of 4,199
observed instants, 4,019 pose samples remain and 3,943 are usable for speed. Edge use additionally
checks the foot index, continuous stable contact, orientation after removing blade ends, boot and
ankle evidence in the reversed-roll test, and sign and threshold under each perturbation. This
keeps 1,890 single-foot instants; excluding flight, sustained spins and speed ≤ 0.75 m/s gives
1,826 single-foot gliding instants. Left and right blades may each count once at the same instant.

These masks tend to keep well-lit, clearly outlined and smoother intervals, and may shift the
distribution of elements and cameras. Report denominators before and after selection, and
distinguish support-review status. Samples are strongly correlated; a thousand adjacent frames are
not a thousand independent subjects. Verifying absolute spatial accuracy still requires a surveyed
rink, a common time base, synchronised multi-camera capture, and independent joint and blade
measurements. Load questions additionally require independently calibrated force measurement.

### Recomputing sensitivity per body marker

`refits.npz` stores the 3D states under the control and 14 conditions, so individual joint or blade
end differences can be recomputed without a browser. `case` lists the conditions; `control` is the
equal-budget control, continuing optimisation with the same initialisation and compute. `u` holds
capture indices with measured images and a valid rink, 4,199 in the reference program. `body`,
`blade`, `centre`, `forward`, `up`, `knee`, `roll`, `pitch`, `speed`, `rps` and `yaw_unwrapped`
have condition and observation as their first two axes; remaining dimensions, units and directions
are as in `pose.npz`. Speed and rotation rate are computed before excluding gaps. Arrays are
single precision. Contact assumptions and the action clock are unchanged. The parameters actually
used by each condition are in `validation/stress.json`.

`landmarks.csv` lists the 25 body markers and 4 blade ends one per row, 121,771 rows in total. The
last four points are left tail, left pick, right tail, right pick. Fingers were not refitted point
by point. `max_m` compares each condition with `control` for the same point at the same instant in
rink coordinates and takes the largest Euclidean distance; `max_case` names that condition. For
that condition, the displacement is split into a signed component along the original calibrated
camera's direction to the control point, `depth_component_m`, and the length of the orthogonal
component, `transverse_component_m`. Positive means away from the camera. At instants presumed to
have two cameras, the camera of `primary_f` is used. `max_relative_m` first subtracts each
solution's own body centre at that instant and then takes the largest distance;
`max_relative_case` may name a different condition. No condition is rotationally aligned.

For example, during the knee slide at source frame #3997 of the reference program, removing the
direct projection error terms of both blade ends changes the right toe pick's position relative to
the body centre by about 21.47 cm. Actual edge pressure cannot be inferred here from a large change
in blade roll. `validation/landmarks.json` summarises by camera and marker. Local changes being
smaller than rink displacement only shows that much of the change is an overall translation; it
cannot rule out a bias common to all conditions. Rather than deciding which data are correct with
one set of thresholds, choose markers and metrics for the research question first, then report the
selection criteria, coverage and excluded periods.

In `sensitivity.csv`, `L_max_roll_deg` and `R_max_roll_deg` are the maximum absolute circular
angle difference from the control. `L_min_fitted_roll_deg` and `L_max_fitted_roll_deg` give the
numeric range of left-blade roll across the conditions together with the main solution, provided
only when the main solution is in contact; the right blade likewise. When roll is near ±180°, the
blade is off the ice, or the blade is nearly vertical, the signed minimum-to-maximum range must not
be read as the actual range of motion.

```python
import numpy as np

with np.load("results/pose.npz", allow_pickle=False) as pose, \
     np.load("results/refits.npz", allow_pickle=False) as samples:
    f = 3997
    u = pose["view_to_capture"][pose["source_to_view"][f]]
    i = np.flatnonzero(samples["u"] == u).item()
    xyz = samples["blade"][:, i, 1, 1] - samples["centre"][:, i]
    base = samples["case"].tolist().index("control")
    delta = np.linalg.norm(xyz - xyz[base], axis=1)
    print(samples["case"][delta.argmax()], 100 * delta.max(), "cm")
```

### Solving the two sides of a cut separately

Two cuts contain four presumed overlapping capture instants. To test whether a pose estimated from
one view holds in the other, 120 distinct frames before and after each cut were split into two
segments. The four segments were solved separately, each using only its own frames, without
reading the whole-program pose, action review or observations from the other side. The blade
network was retrained after removing the four segments and their neighbourhoods, 107 samples, from
the original training set, leaving 661. Camera calibration, body priors and the time-pairing
assumption are still shared. `validation/crossview.json` stores, under `training`, the sources,
model digests, source frame numbers and the eight solutions. How to run `tests.crossview` and
`ice.crossview` is described in [REUSE.md](REUSE.md).

The interactive page `results/crossview.html`, generated locally in a project folder (it is not in
the repository), lets you rotate both skeletons, compare with source marks, and switch to the
result that uses all frames. `crossview.csv` has two prediction directions per marker: 28 pairs,
56 rows. `source_frame` is the view frame used for computation; `target_frame` is the other source
picture projected into. `own_error_px` and `held_error_px` are the distances from the image marks
of the single-view solution in its own view and in the other view; `joint_error_px` projects the
whole-program joint solution into the target view. `held_height_percent` uses the target person's
detection-box height as denominator. `swapped_error_px` keeps the target and uses instead the
source-view solution from the adjacent instant at the same cut (40 ms apart), to test whether the
pairing helps.

The distance between the 3D points estimated independently on the two sides, `mono_gap_m`, and the
shortest distance between the marker rays, `ray_gap_m`, repeat in the forward and reverse rows.
`mono_to_midpoint_m` is the distance from the row's source solution to the midpoint of the closest
points of the two rays. If both cameras misjudge the same marker, the rays can still intersect. The
body centres at the four instants differ by 7.8, 11.2, 11.5 and 13.3 cm. The median marker distance
of 10.9 cm shows how far the two solutions deviate from each other.

The cross-view image error has a median of 11.83 px and a 90th percentile of 48.01 px. With a
deliberate one-sample offset the median is 35.65 px, and in 46 of 56 cases the original pairing is
closer to the target mark. By group, the two gliding pairs give 9.76 and 9.24 px, the two spinning
pairs 41.68 and 42.74 px. The groups differ in number of markers, body parts, motion speed and image
scale. Repeated directions, adjacent instants and points of the same skeleton are all correlated.
The joint solution used both sides, so its median error of 5.54 px only describes the fit. These
data give neither an upper bound on whole-program 3D error nor laboratory measurement accuracy.

### Checking glide arcs with blade-end image midpoints

The interactive page `results/arcs.html`, also generated locally in a project folder, shows
single-foot contact samples classified as agree, disagree, no edge judgement, condition-sensitive
and insufficient window. Clicking the timeline selects the nearest contact instant on that blade
side. In the source picture the yellow dashed line is the blade-end detection, the cyan line the
projection of the whole-program 3D solution, and the pink cross the midpoint prediction with the
current picture left out. Both axes of the top view use the same scale. In along-travel mode, right
is the arc's tangent at the central instant and up is left of the direction of travel. In rink mode,
right is +X and up is +Y. The top view hides far points more than 2.5 m from the corresponding 3D
blade position and shows how many were hidden. The records used for recomputation are kept.

**Inputs and correspondence.** In `results/blade_proposals.npz`, `ids`, `uv`, `confidence` and
`extent` are the source frame number for each camera view, the image points of the initial blade-end
network ensemble, the detection scores, and the pixel side length of the local square window.
`uv[j,p]` holds the tail and pick (two xy) of candidate p; the candidate side may be wrong. Each row
of `test` stores the source frame number of a held-out mark, the candidate index, tail xy and pick
xy. The program compares the two candidate midpoints with the main pipeline's image observations of
both feet and takes the assignment with the smaller total distance. Normalised by the window side,
the same-side distance must be below 0.12, the opposite side at least 0.08 farther than the same
side, the two candidates more than 0.10 apart, the score at least 0.25, and the ends inside the
picture. The 3D solution took part in assigning image points to feet and in choosing contact
windows. The regression reads the original network pixel coordinates directly and does not read
fitted joint positions, blade roll or edge.

**Regression.** Only gliding and step-sequence samples with continuous contact within one shot,
calibratable, without dissolve and with a single picture are used. On each side of the centre, the
integer number of samples closest to 0.24 s is taken; 6 in the reference program. At least 60% of
pictures must have usable blade ends, at least two on each side, and at least one valid among the
first three and the last three of the window. The detected midpoint height is set to 0.0055 m
times the equipment scale (`gear_scale` when present in `summary.json`, else `body_scale`). Using
each picture's camera, focal length and radial distortion, the horizontal position is fitted as
`P(t) = P₀ + vt + at²/2`, with `t` zero at the central instant, in seconds. Seven iterations of
weighted least squares weight by depth, detection score, image scale and reprojection residual. The
regression velocity is a local estimate for this short stretch. Per-frame windows overlap; for path
length, still use `skates.csv`.

- Let `T` be the half-window duration and the left normal `N = (−vy, vx) / |v|`.
  `bend_left_m = (a·N)T²/2` is the displacement of the midpoint of the chord joining the two ends
  relative to the central point along the left normal. `signed_curvature_per_m = (a·N) / |v|²` is
  the signed instantaneous curvature. No curvature is listed for speeds below 1 m/s. `radius_m` is
  the absolute reciprocal only for non-zero curvature that passed screening. Curvature radius is
  particularly sensitive to noise on nearly straight paths.
- `travel_cosine` compares the image tail-to-pick vector with the projection of the predicted
  velocity, weighted by detection score and visible length. Positive is forward, negative backward.
  The bend is multiplied by the sign of this direction, and negated for the right blade. Positive
  values bend towards the outside, negative towards the inside. `bend_side` describes the arc. The
  geometry assumes motion along the blade with little side-slip. Take special care with two-foot
  contact, crossovers and stops.
- `apparent_bend_px` projects the first, middle and last fitted positions without distortion in the
  same central camera and takes the perpendicular distance from the midpoint to the line through the
  ends. It must be at least 2 px and not below the median midpoint observation residual. The
  absolute bend must also be at least 2 cm; the fitted speed at least 1 m/s at the centre and 0.6
  m/s at surrounding samples; |direction cosine| at least 0.65; the median visible blade length at
  least 12 px; and the median residual at most 2 px plus 5% of the central window side.
- `window_ok` compares half-windows of 0.16, 0.24 and 0.32 s, requiring the same sign of bend and of
  forward/backward travel and |direction cosine| at least 0.65 for the short and long windows.
  `omission_ok` removes one picture at a time. `heights_ok` compares two assumed heights varying
  quadratically in time, raised by 12 mm at the centre or at the ends. Each checks whether either
  direction sign changes. `screened` requires the baseline conditions and all three above.
  `comparison` compares the two where roll has an inside/outside judgement; `sensitive` and
  `unavailable` should both be kept as undecided.
- `pixel3_ok` and `pixel6_ok` separately test sensitivity to correlated image bias. With `n` the
  image unit normal of the projected chord, both ends of every picture are offset by
  `±A(2(t/T)²−1)n`, `A` being 3 or 6 px, and the fit is redone. Both offsets must preserve bend and
  travel direction. These two are not part of `screened`; the offset size only represents the test
  condition. `central_test_error_px` is the pixel difference from the left-out detected midpoint
  after removing the central picture and refitting. `manual_test_error_px` and
  `manual_joint_error_px` compare the left-out prediction and the full 3D projection with the
  held-out marks respectively; the latter's 3D solution used the central image observation.

Of 5,168 contact samples in the reference program, 2,277 can fit a baseline arc and 919 pass
screening. Of 2,848 contact samples with an inside/outside edge tendency, 764 can be compared with
an arc: 749 agree in direction, 15 disagree. Requiring the ±6 px test leaves 520, of which 515
agree. The main camera contributes 691 of the 764. The raw blade-end midpoint error on 91 readable
held-out marks has a median of 3.16 px. At the 34 places with a usable central detection, a fit and
a held-out mark, the left-out prediction and the full solution have median errors of 5.04 and 3.28
px. This subset, the overlapping windows and the interdependent processing steps all limit the
conclusions. The agreement ratio must not be read as an edge-call accuracy.

A disagreement example is the right blade at #2490. The 3D boot/blade shows an inside-edge
tendency, while the arc bends towards the outside. On the low camera, one image row at the body
centre's ice projection corresponds to about 20.5 cm. The bend derived from blade ends within the
window is about 94 cm, while the visible bend in the central camera is only 4.7 px. Moving the
detections by 6 px can flip the sign. Such results are suited to re-watching, not to computing
physiological load from local radius.

With Python 3.11 and NumPy, run
`python examples/blade_arcs.py --results <program>/results --out my_arcs`. The 5.5 mm midpoint
height is multiplied by the equipment scale (`gear_scale` at top level or inside
`entity_binding` / `body_model` in `summary.json`, else `body_scale`). On a clean checkout,
`python -c "from tests.arc_numeric import synthetic; synthetic()"` verifies 80 known motion paths,
moving cameras with distortion, forward and inverse coordinate projection, forward/backward
direction, left and right feet, missing data and leave-one-out; running `python -m tests.arc_numeric`
inside a built program directory additionally checks `./results/blade_arcs.csv`. The synthetic tests
only verify the implementation.
