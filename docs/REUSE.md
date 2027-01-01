# Reproducing results and analysing other programs

**English** · [简体中文](REUSE.zh-CN.md)

Relative paths start at the repository root unless a project folder is named. We recommend Windows PowerShell, Python 3.11, short paths and a separate folder for each project.

Viewing published programs needs no Python, network access or models. Open the RinkScience Lab website, or open a locally built `library/index.html` or a project's `replay/index.html` in desktop Chrome or Edge, for frame-by-frame replay, interval analysis and CSV downloads. You supply the program video locally. The repository and the website host no competition audio or video. The commands below are for numerical checks and for processing new programs. Model terms of use are listed in [NOTICES.md](NOTICES.md). Method details are in [METHODS.md](METHODS.md).

All results are conditional estimates from broadcast video without an on-site survey. Kinematic readings are descriptive references and never replace ISU judging (rotation calls, edge calls, levels, GOE).

## 1　What is (and is not) in the repository

| Included | Not included |
|---|---|
| Code (`run.py`, `ice/`), browser templates, tests (`tests/`), examples (`examples/`) | Competition video and audio |
| The reference program's tracked inputs: `program.json`, `control.json`, `annotations/` | Extracted frames and decoding caches |
| `model-lock.json` (sources and digests of third-party models) | Third-party model weights (`models/`, downloaded with `run.py fetch`) |
| | Locally trained blade weights (`weights/`) |
| | Generated outputs (`results/`, `output/`, `library/`, `archive/`, `work/`) |

You must obtain any program video lawfully yourself. Model files are checked against `model-lock.json`. Program outputs are checked with `run.py verify` (Section 2) and, for the multi-event library, with the acceptance steps in the [offline library guide](../ice/batch/README.md).

Keep your original files and run experiments in copies or new folders. `refresh` rewrites the data and pages of the named project. `init` and `film` need an empty folder, so that no stale cache is reused.

## 2　Checking exported data and offline synthetic tests without the solver

Offline checks split across three environment tiers depending on whether C3D/SciPy packages or PyTorch (`ice.camera_model`) are imported:

1. **Pure NumPy only (Python 3.11 + `numpy`, no PyTorch, no media, no model weights):** `examples/analyze.py` reads any unpacked program `results/` folder by verifying its actual in-package bindings and format definitions — never inferring the reading rule from filenames, athlete names, `schema.research_scope` alone, or merely seeing `*_screen` columns. Website full-model kinematic analysis and strict research extraction stay separate. Across the three supported published formats, `examples/analyze.py` verifies: (a) per-quantity `use_*` tables bound by `schema.research` or `schema.research_scope` (`pose.npz`, `research_selection.csv`, `validation/selection.json`), returning values strictly where `use_<quantity> == 1` (`null` with `why_<quantity>` when `0`) and keeping `interval_evidence` rules; (b) `validation/research_usage.json` bundles (six companion SHA-256 digests covering `pose.npz`, `research_selection.csv`, `validation/selection.json`, and `validation/research_{values,runs,events}.csv`), reading `validation/research_values.csv` by native `u` strictly where the `map_value_to_screen` flag is `1` and non-blank while keeping contiguous runs and full-coverage event tables separate without adding summary statistics; and (c) `screened_tables_v2` packages (`schema.research_scope.format = "screened_tables_v2"`, e.g. `dzepka-sofiia-chongqing-2026-fs`, identified together with `filtered_capture_columns` and `filtered_skate_columns` in `validation/selection.json`), verifying all seven bound SHA-256 digests (`pose.npz`, `research_selection.csv`, `validation/selection.json`, `capture.csv`, `skates.csv`, `source_frames.csv`, `cameras.csv`) and native `u` alignment, checking `*_screen`, `*_state`, and `*_why` in `research_selection.csv` (distinguishing per-side and shared screening groups), and reading approved fields from `capture.csv` or left/right `skates.csv` — returning `null` whenever a screen is `0` even if a raw numeric value exists in `capture.csv` or `skates.csv`. Missing, conflicting or tampered bindings are rejected without falling back to legacy illustrative masks or raw diagnostic tables, and full-model replay diagnostics stay isolated. The 80-path synthetic blade-arc check (`python -c "from tests.arc_numeric import synthetic; synthetic()"`) and `examples/blade_arcs.py` (for single-program `film` / `ice.arcs` exports carrying `blade_proposals.npz`) also need only `numpy`.
2. **Lightweight CLI and export verification (`requirements-export.txt`, no PyTorch):** `python run.py --help` and `python run.py batch --help` load `ice.batch.cli` (which imports `numpy` and `cv2`). To run the CLI help checks, inspect an unpacked website research ZIP (`<unzipped>/results`, e.g. `jin-shuxian-ankara-2026-sp` version `2e2e64dde820`), and verify all exported arrays, CSV tables, camera round-trips, research selection/value bindings, optional `steps.approved_footwork_table` (`footwork/events.json`), and C3D/TRC/GLB files (including parent-node transforms on `Tracked athlete`) on a writable copy (`run.py verify` writes `results/validation/invariants.json`), install `requirements-export.txt` into `.env-export`. A local package mirror can be used for the first installation.

```powershell
py -3.11 -m venv .env-export
$P_EXP = ".\.env-export\Scripts\python.exe"
& $P_EXP -m pip install -r requirements-export.txt
& $P_EXP run.py --help
& $P_EXP run.py batch --help
& $P_EXP -c "from tests.arc_numeric import synthetic; synthetic()"
& $P_EXP examples/analyze.py --results <unzipped>/results --frame 450
& $P_EXP examples/analyze.py --results <unzipped>/results --frame 5748 --json f5748.json
# Native capture-index single-point query (e.g. dzepka-sofiia-chongqing-2026-fs) and interval query (screened_tables_v2 only)
& $P_EXP examples/analyze.py --results <unzipped>/results --u 2800
& $P_EXP examples/analyze.py --results <unzipped>/results --interval <FIELD> <FIRST_U> <LAST_U>
& $P_EXP examples/analyze.py --results <unzipped>/results --interval <SKATE_FIELD> <FIRST_U> <LAST_U> --side L
& $P_EXP run.py verify <unzipped_copy>
```

`<unzipped>` is an unpacked research ZIP (containing `results/`) or a locally built program folder; pass a writable copy `<unzipped_copy>` to `run.py verify` so the original unpacked files stay unmodified. Without `--results`, `examples/analyze.py` reads `results/` at the repository root, which exists only where a project has been built in that folder. Always read each downloaded package by its own verified binding and clock: `--frame` takes a zero-based delivery clip frame `f` (`f → j → u`), `--time` selects by delivery clip PTS in seconds (`f → j → u`), and `--u` queries a zero-based native capture sample index `u` directly on the capture grid. Neither web replay frame indices nor broadcast programme clock times (nor fixed frame-rate ratios or neighbouring rows) can directly substitute for `--frame`, `--time`, or `--u`. On `jin-shuxian-ankara-2026-sp` (`2e2e64dde820`), `--frame 450` maps to `u=450` (`velocity` and `R_knee` open, `L_knee` `null` with `why=["control"]`), whereas `--frame 5748` maps to `u=5753` (`velocity` and `R_knee` both `null`, while raw replay figures stay isolated under `diagnostics.sample_raw_model`). As a reproducible `--u` single-point example on `dzepka-sofiia-chongqing-2026-fs` (`3bfd805ebc7e`, `screened_tables_v2`), `--u 2800` queries native sample `u=2800` (`f=3360`) directly, returning approved fields from `capture.csv` (such as `speed_mps`) and per-side `skates.csv` (such as left-skate `roll_out_deg`) while leaving closed fields (such as right-skate `roll_out_deg`) as `null`; whenever a quantity's `*_screen` is `0`, `examples/analyze.py` returns `null` even when `capture.csv`, `skates.csv`, or `diagnostics.sample_raw_model` contains a raw value (sample indices and open/closed states are package-specific, not general rules). On supported `screened_tables_v2` packages only, `--interval FIELD FIRST_U LAST_U` queries an inclusive native capture span `[FIRST_U, LAST_U]` for a numeric field in `filtered_capture_columns` (or, with `--side L` or `--side R`, a numeric field in `filtered_skate_columns`; categorical fields such as `support`, `phase`, `L_edge`, `R_edge`, `edge` are rejected): every sample across the inclusive span must be approved and belong to the same `shot`, and any disallowed sample or shot boundary rejects the entire interval rather than dropping failed points. Genuine legacy `results/` folders that carry only the baseline illustrative mask columns without research bindings or `validation/research_*.{json,csv}` files return `research.available = false` with an explicit limitation note, whereas research packages with missing, conflicting or tampered bindings are rejected. Never fill closed quantities from raw `pose.npz`, `capture.csv`, `skates.csv`, `velocity_screen`, `*_glide_screen`, `0`, or neighbouring frames, and never infer edge-use ratios, skid or forces from whole-program diagnostics. For single-program `film` builds carrying `blade_proposals.npz`, `& $P_EXP examples/blade_arcs.py --results <job>/results --out my_arcs` and `& $P_EXP -m tests.arc_numeric` (run inside `<job>`) recompute and cross-check `./results/blade_arcs.csv`. `run.py verify <unzipped_copy>` invokes `tests.dataset --require-c3d` inside `<unzipped_copy>` (rejecting any mismatched selection/values/capture/skates/footwork table or missing binding); in `.env-export` you can separately run `& $P_EXP -m tests.scene` and compare two already-exported project folders with `& $P_EXP -m tests.repeat ..\Rebuilt --frozen --out work\repeat_export.json` (run from the unmodified folder).

> **Verification boundary on public packages:** `examples/analyze.py` and `run.py verify` check the complete exported `results/` contract offline without `input.mp4`, `result_binding_ref.json`, `work/` caches, PyTorch or any model weights. Re-exporting (`run.py refresh`) requires `work/` solver states and PyTorch; solving from video requires lawfully obtained footage, the 13 locked third-party model files (`model-lock.json`) and external `weights/blade_full_{124,329,647}.pt`; reproducing a published program release additionally depends on its venue calibration, athlete/equipment entity registry, program-specific continuation and per-quantity exclusion audit, and the website's neutral-mannequin display converter.

3. **Unit tests, synthetic camera checks and frozen re-export `refresh` (require PyTorch — use `.env-fit` from Section 3):** `ice/camera_model.py` imports `torch` for differentiable camera projection, so the unit-test suite (`unittest discover`), the synthetic camera calibration checks (`tests.planar`, `tests.radial`), and `run.py refresh` (`ice.export → ice.kinematics → ice.cameras → ice.camera_model`) all require PyTorch even when running offline on the CPU without media or model weights. Reuse the verified full environment `.env-fit` (`PyTorch + requirements-full.txt`, Section 3):

```powershell
$P = ".\.env-fit\Scripts\python.exe"
& $P -m unittest discover
& $P -m tests.planar
& $P -m tests.radial
& $P run.py refresh <project>
```

`refresh` re-exports from frozen states without calling any neural network: it reads the frozen pose, camera, hand, silhouette, observation and comparison states and rebuilds the metrics, TRC, C3D, GLB, browser data and HTML report. It needs the solver states in `<project>/work/`. Published mirrors in `library/` carry no solver cache and can only be checked with `verify`. Some completed independent checks are kept as JSON files in the project's `results/`. `refresh` does not retrain models and does not print PDFs. A frozen numerical re-export and a recomputation from video are two different experiments: the first checks export consistency, while the second is also affected by the GPU, numerical libraries, execution order, batch size and optimisation path.

## 3　Preparing the environment for computing from video

Full inference was tested on Windows, Python 3.11 and a single 16 GB NVIDIA GPU (RTX 5070 Ti). A CUDA GPU is recommended. Install the CUDA 12.8 builds of PyTorch and torchvision first, then the other dependencies into the same environment. `onnxruntime-gpu` also provides a CPU execution path. The reference program's recipe uses ONNX on the CPU by default and PyTorch on CUDA. Performance and feasibility of a fully CPU-only run have not been verified.

```powershell
py -3.11 -m venv .env-fit
$P = ".\.env-fit\Scripts\python.exe"
& $P -m pip install torch==2.9.1+cu128 torchvision==0.24.1+cu128 --index-url https://download.pytorch.org/whl/cu128
& $P -m pip install -r requirements-full.txt
& $P -m pip check
& $P -c "import torch; print(torch.__version__, torch.cuda.is_available())"
& $P run.py fetch
& $P run.py check
& $P -m tests.dependencies --fresh
```

- `fetch` downloads from the public sources listed in `ice/fetch.py`, with resumable transfers, fixed digest checks and extraction of pinned sources. [model-lock.json](../model-lock.json) lists 13 entries, about 6.606 GB in total, including the Three.js file and its license text, which are tracked in the repository under `replay/`. `check` verifies the files locally only. If you obtained the files another approved way, place them at the listed relative paths and run the same checks. Model terms and sources are in [NOTICES.md](NOTICES.md).
- The optional `tests.dependencies --fresh` loads the body, silhouette, tracking and blade models one by one in a temporary empty cache and aborts if Python tries to open a network connection. If resuming a large download fails, `& $P -m ice.parts hmr`, `& $P -m ice.parts vit` or `& $P -m ice.parts sam` fetch the same file in parts; then run `fetch` and `check` again.
- Inference uses the project folder as its working directory, with `ICE_ASSET_HOME` pointing to the code folder. `run.py` sets the import path and the Hugging Face offline mode automatically. Video, frame caches, annotations and estimates are processed on your machine. Use a separate folder for each program.
- For the reference program, a full recomputation folder without the extra perturbations took about 4.63 GB, and the timed stages took about 4,722 s. Reserve extra disk space for virtual environments, installation caches, third-party models and experimental versions. `--stress`, retraining, more cameras or longer programs all add time and space.
- `weights/` is not distributed in the repository, has no download URL or SHA-256 entry in `model-lock.json`, and carries no redistribution licence commitment in this release. Without `--retrain`, `film`, `solve`, `batch` and venue adaptation (`ice.batch.adapt`, `ice.batch.pool`, `ice.batch.boots`) require `weights/blade_full_124.pt`, `weights/blade_full_329.pt` and `weights/blade_full_647.pt` (`ice/blade.py:EdgeNet`, initialised from random weights without a third-party backbone). Verified training paths in code: (1) if you lawfully hold the exact reference program clip (Section 4), running `run.py film .\input.mp4 .\jobs\example --retrain` trains the three checkpoints (`ice.blade train 124 165 full 24`, `647 175 full 32`, `329 180 full 24`) from the tracked 888 records in `annotations/blades.json` into `jobs/example/weights/`, which can then be copied to `weights/` at the repository root; (2) on your own initialised project (`work/time.npz` plus user-annotated `annotations/blades.json`), you can run `python -m ice.blade train <seed> <epochs> full <width>` directly. Without the unhosted reference clip, reproducing the exact reference checkpoints cannot be verified on a clean checkout.

## 4　Recomputing the reference program

The reference program is a junior short program from Chongqing 2026, processed with the original single-program `film` recipe. It needs the identical clip (SHA-256 `252f213a0aa3189f5b6df93698f63194588c4b641b41fd4d7e7d1dfc1dd199a4`), which you must obtain yourself. In the commands below, `.\input.mp4` is the path where you placed it.

```powershell
& $P run.py film .\input.mp4 .\jobs\example --batch 8 --stress
& $P run.py verify .\jobs\example
```

`film` checks the clip's SHA-256 and refuses any other file. It copies the reference program's measurement control and review data (`program.json`, `control.json`, `annotations/`) into the project and runs the dedicated multi-shot registration. `--stress` adds parameter perturbations, equal-budget controls and, where available, recomputation of take-off and landing boundaries. Leaving it out shortens the run and still produces the base data, an initial sensitivity check and the replay. `--retrain` applies only to the reference program: it retrains the three detectors from the reference program's blade labels. Without it, the existing blade weights are reused (see Section 3). `--onnx-gpu` tries an additional GPU inference path; whether it is actually used depends on the available execution providers.

Results are in `jobs/example/replay/index.html` and `jobs/example/results/analysis.html`. Decoded frames and neural-network caches are in the job's `work` folder. Each stage writes its own log under `logs`. If the run stops, continue with the same options as below. Do not run `film` again over the existing folder.

```powershell
& $P run.py solve .\jobs\example --batch 8 --stress
```

The progress file `work/progress.json` stores the input digests, the stage order and the completion state. Changing the batch size makes the solver resume from the first stage that differs. If you change the source video, calibration, annotations, models or algorithm code, start a new folder so that results stay consistent. A recomputation does not include the reference program's browser tests, independent repeat runs or 720p comparisons. Section 6 gives the commands for these additional experiments.

## 5　Processing another program

The general workflow expects a single skater, continuous normal-speed footage, square pixels and a landscape 16∶9 MP4 with at least 100 valid samples at about 23–31 Hz or 50 Hz. Analysis is mapped to 1,920 × 1,080. Keep the original PTS and audio track where possible. Variable-speed replays, montages, frame interpolation, portrait video, mutual occlusion by two skaters, letterboxing and other sampling rates need separate handling. If you re-encode, keep the original file and a frame-by-frame mapping, so that playback speed or synthetic frames are not taken as the capture clock.

Check the whole-clip repeat period, the windowed diagnostics, adjacent-frame differences and PTS spacing in `work/cadence.json`. A 50 fps source without stable evidence of repeats keeps all 50 Hz observations. Still images and isolated near-duplicate frames do not trigger whole-clip decimation. If the whole-clip and local diagnostics disagree, inspect the source first and split it by its actual capture clock, rather than forcing mixed sampling rates onto one evenly spaced time axis. Multiple events, sources with a separate audio track per program, and full-frame checks are covered in the [offline library guide](../ice/batch/README.md).

```powershell
& $P run.py init .\OTHER.mp4 .\jobs\other
```

Initialisation copies the video and saves its digest, the decoding cache, the deduplication index and candidate shots. It creates `jobs/other/program.json` and the offline calibration editor `jobs/other/review/controls.html`. Camera calibration decides whether metric recovery is possible at all. Without reliable dimensions or landmarks, label the results as conditional estimates.

1. Open the editor in a browser; you can load an existing `program.json` to continue. Check the cuts, the recorded range and `dimensions` (length, width and corner radius, in metres). The initial values 60, 30, 8.5 are placeholder priors. Shot ranges `[a,b)` use source frame numbers and must cover the whole clip without gaps; the first frame of a shot must not be a repeated frame. `id` uses 1–24 letters, digits, underscores or hyphens. Give different sections different names. Split intervals where the camera is still from intervals where it moves.
2. Choose the shot type and valid calibration frames. Enter a known rink coordinate `X,Y,Z` on the right of the editor, then click the matching image point. Scroll to zoom, right-drag to pan. Points are stored as `[X_m,Y_m,Z_m,u_px,v_px]`, with pixels in the analysis frame. The origin is the rink centre and the ice surface is Z=0. Spread points across the image and use known dimensions, texture intersections or dasher-board features. Do not enter ice markings whose position you only guess from experience as measured values.
3. With a known equivalent focal length, at least 4 non-collinear points are needed; with an unknown focal length, at least 6. Use more landmarks and different heights where possible. With ice-surface points only, the focal length can be estimated if the principal point is centred, pixels are square, radial distortion is known or assumed, and perspective is strong enough. Near-frontal views, narrow fields of view or tightly clustered points degenerate. In that case add a known `center`, `focal_px`, non-coplanar points, or choose better control frames. Focal lengths refer to a frame 1920 pixels wide.
   - If a reliable radial coefficient is available, enter it as `k`. Otherwise it is fixed at 0. If the distortion is unknown and there are at least 8 control points covering the centre and the corners, you can tick "also estimate radial distortion for this frame" or set `"estimate_k": true`. On the preflight page, check the coefficient and the local sensitivity of position and focal length. Degenerate parameters, out-of-range values or excessive local sensitivity are rejected. If the points lie on a circle of similar radius, widening their radial spread helps more than adding points on the same circle.
4. If complete extrinsic and intrinsic parameters are known, you can delete the frame's `points` and give `center`, `angles_deg`, `focal_px` and optionally `k` directly. The angles are pan, downward tilt and roll, using the `basis` convention of `ice/ptz.py`. Per-frame parameters override shot-level defaults. `acquisition_offset` defaults to 0 and is counted in valid samples; its largest absolute value is the number of samples in 0.24 s (rounded, at least ±6), i.e. ±6 at 25 Hz and ±12 at 50 Hz. Change it only where there is verifiable evidence of a delay at the cut. For combining per-shot first-frame offsets with special in-shot steps `acquisition_steps`, see [capture clock](../ice/batch/README.md#capture-clock).
5. "Save program.json" creates a local download. Put the checked version back at `jobs/other/program.json`. Frames left without points at initialisation must be filled in or removed. If the camera positions are known, you can also edit the JSON directly. `appearance.white_boots` and `appearance.dark_hair` are optional appearance hints and default to false. Enable them only when the footage supports these assumptions.

| `type` | Shots | Constraints |
|---|---|---|
| `static` | Fixed camera without pan, tilt or zoom | Calibrated once, shared by the whole section |
| `ptz` | Fixed camera centre, variable pan, tilt and focal length | Control frames are linked through static background features; add control frames at fast pans, fast zooms and where background texture is sparse |
| `moving` | Moving camera centre | Control frames at both ends, by default at most 0.24 s apart (6 intervals at 25 Hz, 12 at 50 Hz); interpolated between neighbouring control frames |
| `floor` | Moving shot with visible ice texture | Control frames at both ends, by default at most 2.4 s apart (60 intervals at 25 Hz, 120 at 50 Hz); ice texture is tracked jointly; `floor_region` [left,top,right,bottom] can limit the search box |
| `closeup` | Close-ups without reliable rink cues | No metric positioning; the clip needs at least one calibrated shot |

```powershell
& $P run.py calibrate .\jobs\other
```

Check the rink projection, control-point residuals, camera positions, focal lengths and conditional sensitivities in `jobs/other/review/preflight.html` and `preflight.json`. Keep a separate set of points out of the solve, so that a good fit to the control points cannot hide a shift of the whole rink. Check the first and last frames and fast zooms. Repeated editing and calibration do not run the full networks. Finalise the inputs before the full computation.

```powershell
& $P run.py solve .\jobs\other --batch 4
& $P run.py verify .\jobs\other
```

Inspect the result in its `replay/index.html`. First check the ground grid in the broadcast view, then overlay shoulders and hips, boots and blades, and silhouettes. Focus on fast rotations, crossed feet and cuts. If the body scale drifts over a whole section, check the shots and control points first. New programs do not load the reference program's elements, on-screen graphics, ice contacts, grabs or checkpoints by default. Following the format of `annotations/review.json`, you can add review information keyed to the new clip's SHA-256 in the job's own `annotations` folder. Do this before running `solve`, and keep a version without review for comparison. All frame numbers in new records refer to the new video.

Endpoints, edge use and left/right sides must be spot-checked again. The three blade-tip weight sets trained on the reference program may be biased towards its boot type, colours and camera style. There is no quantitative cross-skater guarantee for new costumes, skin tones, boot colours or shooting conditions. External single-camera calibration, body dimensions needed for research and synchronisation checks must be established separately for each new study.

## 6　Additional experiments on the reference program

Run the following commands in a writable copy of the reference-program project folder; replace paths as needed. The commands are written as run from a working folder where `run.py`, `tests/` and the reference program's `input.mp4`, `work/` and `results/` are side by side; adjust the paths to your layout. The two short-clip tests need the reference program's camera, timing and pose data in the root of that folder, the system FFmpeg and the environment from Section 3. The tests only re-encode the reference program clip. The control frames of both clips come from cameras already estimated for the full clip; they test the portability of the workflow and cannot validate an independent new competition.

### Recomputing from scratch and removing element review

```powershell
& $P run.py film .\input.mp4 .\jobs\repeat --batch 8
& $P -m tests.repeat .\jobs\repeat --out work\repeatability.json
& $P -m tests.unreviewed .\jobs\repeat .\jobs\unreviewed --batch 8 --publish
& $P run.py refresh .\jobs\repeat
```

`tests.unreviewed` needs the neural-network caches in `jobs/repeat` from a just-completed full inference run. `--publish` writes the comparison data without element review into `results/automatic` of the **named local source project**; nothing is sent anywhere. The comparison uses this new project as its baseline and may differ numerically from the earlier frozen results.

### Single-shot 720p jump

```powershell
ffmpeg -hide_banner -loglevel error -ss 36 -i input.mp4 -vframes 300 -an -vf scale=1280:720:flags=lanczos -pix_fmt yuv420p -c:v libx264 -crf 15 -preset fast -r 30 -movflags +faststart -n work/segment.mp4
& $P run.py init work/segment.mp4 jobs/clip
& $P -m tests.clip make jobs/clip
& $P run.py calibrate jobs/clip
& $P run.py solve jobs/clip --batch 8
& $P -m tests.clip compare jobs/clip
```

The clip starts at 36 s, with 4 control frames; all other frames are held out. `tests.clip make` generates simulated control points and known camera positions. The general workflow independently found a 0.52 s flight corresponding to #1233–1249. The test does not pass any element names.

### Calibration from ice-surface points only

Keep `work/segment.mp4` from the previous test and use another empty folder. The test projects four sets of known coordinates through the full-clip calibration, each with 24 coplanar points, and adds simulated noise with a standard deviation of 0.5 px to both pixel coordinates in the analysis frame. No camera position, orientation, focal length, distortion or element information is given. The program estimates these camera parameters itself.

```powershell
& $P run.py init work/segment.mp4 jobs/flat
& $P -m tests.flatclip setup jobs/flat
& $P run.py calibrate jobs/flat
& $P run.py solve jobs/flat --batch 6 --stress
& $P -m tests.flatclip compare jobs/flat
```

In the reported run, calibration and solving were done in a separate clean checkout of the repository; the simulated points and the final comparison were generated in the reference-program project folder. On the remaining 246 valid frames, projecting the same 3D joints through both camera sets gives a median image difference of 1.05 px. The re-solved body centre differs by a median of 1.59 cm and the speed by a median of 0.024 m/s. Support labels differ at 3 of 250 instants, and the 0.52 s flight at #1233–1249 of the full clip is still found. Details are in `results/validation/flatclip.json`. The camera control points are simulated from the main solution, so this test checks the reuse workflow and consistency; it cannot validate field accuracy.

`tests.radial` tests scenes with and without radial distortion using 36 simulated cameras. Each camera has 32 additional check points off the ice surface. Taking the median check-point image error per camera and then the median across cameras: with distortion, fixing the coefficient at zero gives 4.80 px and joint estimation gives 0.27 px. Without distortion, the corresponding values are 0.26 and 0.28 px. When control points do not cover the image well, do not add unknown parameters blindly. See `results/validation/radial_calibration.json`.

### 720p ending with cuts

```powershell
ffmpeg -hide_banner -loglevel error -ss 154 -i input.mp4 -an -vf "select='not(eq(mod(n\,6)\,4))',setpts=N/(25*TB),scale=1280:720:flags=lanczos" -c:v libx264 -pix_fmt yuv420p -preset fast -crf 16 -r 25 -movflags +faststart -n work/spin_test.mp4
& $P run.py init work/spin_test.mp4 jobs/ending
& $P -m tests.overhead setup jobs/ending
& $P run.py calibrate jobs/ending
& $P run.py solve jobs/ending --batch 4
& $P -m tests.overhead compare jobs/ending
```

This FFmpeg filter fits only the repeat phase of the reference program clip from the given start position. The test gives 5 known calibration frames for the fixed-centre shot and 6 for the moving overhead shot, and keeps the cut-delay assumption. The first and last frames of the closing spin, detected independently, agree with the main solution; local depth can still differ substantially.

The next two commands update `results/variants.npz` and the displayed results in the current copy. Keep an unmodified copy of the previous outputs to compare platforms and batch sizes.

```powershell
& $P -m tests.collate --root . --repeat jobs/repeat --short jobs/clip --mixed jobs/ending
& $P run.py refresh .
```

### Solving the two sides of a cut separately

Run from the writable copy of the reference-program project folder. Using the frozen full-clip camera calibration and rink coordinates, the test selects four non-overlapping segments on the deduplicated clock. Each segment contains a single camera. The last two frames before a cut and the first two after it are assumed to correspond. The boot and blade crops of the four segments, plus about one second on either side, are removed from the training set. The program retrains the three blade-tip networks and runs four single-camera solves, each from detection to trajectory export. This needs FFmpeg, the full inference environment, the reference program clip and a separate test folder.

```powershell
& $P -m tests.crossview jobs/cross --batch 6
& $P -m ice.crossview --collect jobs/cross
& $P run.py refresh .
```

The first command can reuse stages already completed with the same settings. The second reads the pairing marks only after solving has finished, and replaces the cut-check state and outputs in the current copy. To regenerate the charts from frozen data only, use the third command directly. Test videos are written losslessly for local decoding and solving. Do not replace the program clip next to the replay folder with these lossless test segments.

### Browser, data and graphics checks

Install the QA dependencies and use a locally installed Chrome or Edge. The report test generates a PDF, and also check images if Poppler is installed. `tests.playback --full` seeks every frame and can take several minutes. Browser checks use a separate temporary profile and run on local content; they do not touch your personal browser session.

```powershell
& $P -m pip install -r requirements-qa.txt
& $P -m tests.dataset --require-c3d
& $P -m tests.scene
& $P -m tests.calibration work/calibration_checks.json
& $P -m tests.planar
& $P -m tests.radial
& $P -m tests.controls
& $P -m tests.variants
& $P -m tests.refits
& $P -m tests.stability
& $P -m tests.crossview_ui
& $P -m tests.arcs_ui
& $P -m tests.arcs_pts
& $P -m tests.boundary
& $P -m tests.intervals
& $P -m tests.fallback
& $P -m tests.view_sync
& $P -m tests.playback --full --result work/browser_pts.json
& $P -m tests.playback --channel msedge --full --result work/edge_full.json
& $P -m tests.report
```

`tests.variants`, `tests.crossview_ui`, `tests.boundary`, `tests.fallback` and `tests.view_sync` are designed mainly for the reference program and its extensions. For a new project, use `& $P -m tests.controls --folder jobs/other/replay --out jobs/other/work/controls.json` and `& $P -m tests.report --root jobs/other --skip-print` instead. After a `--stress` run with `refits.npz`, you can also run `& $P -m tests.refits --root jobs/other` and `& $P -m tests.stability --root jobs/other`. The general browser check for blade arcs is `& $P -m tests.arcs_ui --root jobs/other --smoke`. The general control-point editor check is `& $P -m tests.anchor_editor jobs/other`. The independent animation check uses Node.js and the local standard loader. Selectively regenerating previews also needs FFmpeg.

```powershell
npm.cmd install --prefix .\work\glcheck --no-audit --no-fund --ignore-scripts gltf-validator@2.0.0-dev.3.10 three@0.160.1
node tests/gltf_check.cjs
& $P -m tests.gltf_render
& $P -m tests.preview --output output/preview-new.mp4
& $P -m ice.movie --output output/full-replay-new.mp4
```

### Rendering a full-length comparison video

`ice.movie` drives the locally generated replay, draws frames with Chrome, encodes H.264 with PyAV and finally copies the original audio track with FFmpeg. Analysis and video rendering are independent. The reference program clip starts at time zero, and the output keeps the display timestamps frame by frame. For files assembled by other software or with a non-zero start time, confirm the time base and audio-video sync before initialising the project.

- To render a few test frames, run `& $P -m ice.movie --stills 135 866 1452 2705 5101`. Images and per-frame digests are stored in the project's `tmp/render-…` folder. A full-length render needs about 2 GB of extra temporary space, depending on content and frame count.
- Running the same command again checks the video, replay assets and existing frames, and continues with unfinished frames. `--render-only` and `--encode-only` can be used separately. The temporary video replaces the output only after the checks pass, and `work/movie_checks.json` is written. The checks cover per-frame display times, the virtual camera framing, sampled frames and audio packets.
- For other projects, pass `--folder jobs/other --output jobs/other/output/full-replay.mp4`. The output path is relative to the current working directory; keep it separate from the input files. Rendering needs WebGL and a local browser that can seek frame by frame.

## 7　Troubleshooting

- **No program video, or the page stops while loading frames.** Check that `input.mp4` one level above `replay` is the correct file, or load the same file with the page's file-chooser button. Desktop Chrome or Edge is recommended. Never use a file with a different frame count, PTS or crop for the same set of estimates.
- **Unstable focal length or position.** Check coordinate units, pixel frame size, cut points and control-point distribution first. Check whether ice texture is hidden by advertising, skaters or highlights. If the camera translates, the fixed-centre `ptz` assumption does not apply.
- **Model download fails or digests differ.** Check sources and permissions against `model-lock.json` first. Do not skip the digest check. Replacing weights changes the measurement system; validate again in a separate job. Fixed links may also break or change their access method.
- **Out of GPU memory or interrupted run.** Close unrelated GPU jobs, reduce `--batch` and continue `solve` with all other inputs unchanged. Look at `logs` for the first failed stage. `--batch` affects only the neural-network batches that support it. Memory for whole-clip optimisation still grows with the number of samples.
- **Many close-ups or consecutive replays.** Parts marked `closeup` do not export reliable rink coordinates. Split by original capture order first and verify each clock separately. Do not join different skaters, repeated playback, or footage from before and after an edit into one physical trajectory.
- **No real scale.** Record the priors used and what cannot be independently verified. Image coordinates, technical-segment search and relative timing can still be used. Discuss absolute metric accuracy only after the rink, cameras and timing are adequately calibrated.
