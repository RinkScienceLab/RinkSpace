# RinkSpace

**English** · [简体中文](README.zh-CN.md)

RinkSpace is the open-source reconstruction engine maintained by RinkScience Lab. It estimates the
rink, the broadcast cameras, a skater's body (25 body points and 42 hand points) and both skates
from ordinary single-camera figure skating broadcasts, and derives descriptive kinematics such as
path, speed, flight time, rotation and blade orientation. Published program analyses are hosted at
[rinksciencelab.org](https://rinksciencelab.org), starting with the companion release for Shuxian
Jin's Ankara 2026 short program.

> [!IMPORTANT]
> Every metric value is a conditional estimate from a single broadcast view. No venue has been
> surveyed on site, there is no synchronised multi-camera ground truth, and depth along each camera's
> viewing ray is the least constrained direction. The readings describe motion for research and
> viewing. They never replace ISU judging, including rotation calls, edge calls, levels or GOE.

## Project history

RinkSpace began in September 2026 with an effort to reconstruct rink geometry, camera motion and 3D skater trajectories from broadcast footage of the Junior Grand Prix in Ankara. We published our code on GitHub in October. On December 4, we launched our first public 3D replay, featuring Mei Okada’s short program in Ankara. Over the following weeks, we released additional programs and [tools for reproducing kinematic reports](https://github.com/gsbetablocker/RinkSpace/blob/55cf692ab27c760ba34d1da77a63d5b48d8c4451/docs/REPRODUCE.md).

In late December 2026, we began developing a second-generation engine to extend our reconstruction and kinematic analysis capabilities across programs and competitions. On December 30, the project moved to RinkScience Lab with the open-source release of the new engine in this repository. The [original repository](https://github.com/gsbetablocker/RinkSpace) preserves the first-generation engine, its development history and earlier program data for reference and reproducibility.

## What this repository contains

| Included | Not included |
|---|---|
| Original source code (`run.py`, `ice/`), offline replay templates (`replay/`), tests (`tests/`), reading examples (`examples/`) | Competition broadcast video or audio, clips, extracted frames or screenshots |
| Hash-locked list of external models (`model-lock.json`) and pinned Python requirements (`requirements-*.txt`) | Third-party pretrained weights and upstream source archives (fetched locally into `models/`) |
| Tracked inputs of one reference program: camera profile (`program.json`), measurement controls (`control.json`), review and blade annotations (`annotations/`) | Locally trained blade-endpoint weights (`weights/blade_full_*.pt`) and venue-adapted weights |
| Bilingual documentation (`docs/`, `ice/batch/README.md`) | Private athlete/venue registries, program release locks, and generated libraries or results (`library/`, `results/`, `output/`, `archive/`, `work/`) |

The engine processes video locally. Program media is passed to the pipeline as a command-line path
and is never stored in the library. Users must obtain any video they process lawfully and are
responsible for respecting the rights of broadcasters and athletes.

> [!NOTE]
> Program-level reconstructions undergo ongoing calibration and motion research. This repository
> provides the verified engine capabilities described below; running default commands without a
> program's specific media, camera/entity bindings, release lock and trained blade weights does not
> by itself reproduce a published program release.

## How the engine works

```mermaid
flowchart LR
    A["Broadcast clip"] --> B["Clock: f → j → u"]
    B --> C["Shot typing and camera model"]
    C --> D["Image evidence: boxes, keypoints, silhouettes, blade endpoints"]
    D --> E["Whole-program fit: bound body, hands, independent skates"]
    E --> F["Exports: pose.npz, CSV, GLB, TRC, C3D"]
    F --> G["Data-only verification and library index"]
```

- **Three clocks and multi-shot exposure tracking (`ice/timeline.py`, `ice/clocking.py`).** Decoded
  display frame `f` (container PTS, including repeated broadcast pictures) maps via
  `source_to_view[f]` to a deduplicated physical exposure `j`, and via `view_to_capture[j]` to a
  uniform capture instant `u`. Native 50 fps sources are solved at 50 Hz (20 ms); 30 fps sources
  with one repeat in six are solved at 25 Hz (40 ms). Overlapping multi-camera cuts preserve all
  `ExposureRecord`s (`Clock.exposures_for_u(u)`); missing capture instants carry explicit sentinel
  `primary_source[u] == -1` and are guarded against accidental negative array indexing. Playback
  always seeks by source PTS.
- **Venue calibration and unified camera models (`ice/camera_model.py`, `ice/batch/`).** Programs
  from the same venue share a rounded rink, board top-rail height and camera calibration. Behind one
  differentiable NumPy and PyTorch interface, `CameraModel` supports fixed-centre PTZ
  (`legacy_ptz`), per-exposure off-centre two-term radial distortion with refractive sub-ice print
  separation (`chongqing_sp26`, rejecting diagnostic-only rinkside second cameras from human
  fitting), and rolling-shutter row-readout timing with single-pass `dt * velocity` motion
  compensation (`ankara_zf6pub`). The nominal 60 × 30 m rink from the event announcement serves as a
  prior; adjusted dimensions remain conditional estimates.
- **Same-skater body consistency decoupled from skate equipment (`ice/binding.py`, `ice/rig.py`).**
  Body proportions (`body_scale`, `segments_m`) and skate/boot equipment (`gear_scale`, `gear_m`,
  `boot_dimensions_m`, `boot_sections_m`) are modelled separately. Programs may share a cross-program
  segment pool (`annotations/segment_pool.json`) or bind an explicit entity registry
  (`rinkscience.entity_binding/1.1` via `entity_binding` in `ice-project.json`), which locks a
  skater's same-period rigid segments through exact differentiable forward kinematics (keeping
  shoulder girdle, pelvis, spine and neck free to articulate), binds independent skate gear without
  body-scale fallback, separates costume/boot appearance, and stamps cryptographic provenance across
  intermediate caches and `results/result_binding_ref.json`.
- **Measured samples, inferences and research extraction boundary.** Close-up continuations
  (`capture_flags & 65536`) and missing-exposure infill (`capture_flags & 8192`) have
  `camera_count == 0`: they keep 3D display continuous inside `display_window` (`pose_available`),
  but are excluded from every metric statistic. Website full-model kinematic analysis and strict
  research data extraction stay separate. `capture_ok & (camera_count > 0)` is a necessary baseline
  condition, not a per-quantity research authorisation: full-model arrays and tables (`pose.npz`,
  `capture.csv`, `body.csv`, `skates.csv`, `hands.csv`, `events.json`, `summary.metrics`,
  `motion.*`) serve 3D reconstruction and replay diagnostics. Published research datasets are
  distinguished by their verified in-package bindings and definitions — never by filename, athlete,
  `schema.research_scope` alone, or merely spotting `*_screen` columns — across three supported
  formats: (1) per-quantity `use_*` tables bound via `schema.research` or `schema.research_scope`,
  reading `research_selection.csv` strictly where `use_<quantity> == 1` (returning `null` with
  `why_<quantity>` exclusion codes when `0` — never substituting raw `pose.npz` values,
  `velocity_screen`, `*_glide_screen`, `0` or neighbouring frames) and reading `interval_evidence`
  from `validation/selection.json`. For dictionary-form evidence, use a duration only when
  `use_interval` is `true` and `elapsed_s` is positive, finite and consistent with the sample span.
  List-form entries locate events only and require `use_statistic` to be `false` with no duration; (2) `validation/research_usage.json` bundles verifying six companion
  SHA-256 digests (`pose.npz`, `research_selection.csv`, `validation/selection.json`, and
  `validation/research_{values,runs,events}.csv`) and reading `validation/research_values.csv` by
  capture instant `u` strictly where the mapped `map_value_to_screen` flag is `1` and non-blank,
  keeping contiguous-run and full-coverage event tables distinct without adding summary statistics;
  and (3) screened-table packages (`schema.research_scope.format = "screened_tables_v2"`, e.g.
  `dzepka-sofiia-chongqing-2026-fs`), identified by their verified binding together with
  `filtered_capture_columns` and `filtered_skate_columns` in `validation/selection.json`: they
  verify the seven bound SHA-256 digests (`pose.npz`, `research_selection.csv`,
  `validation/selection.json`, `capture.csv`, `skates.csv`, `source_frames.csv`, `cameras.csv`) and
  native capture index `u`, approve each group via `*_screen`, `*_state` and `*_why` in
  `research_selection.csv` (distinguishing per-side and shared screening groups), and read approved
  fields from `capture.csv` or left/right `skates.csv` — **even when a raw numeric value is present
  in the table, a closed screen (`0`) returns `null` for research** and must never be filled from
  diagnostics, neighbouring frames or `0`. Missing, conflicting or mismatched bindings are rejected
  rather than falling back to legacy illustrative masks or diagnostic values. Never difference in
  `f` order, never join samples across excluded gaps, and never infer edge-use ratios, blade skid
  or ice reaction forces from whole-program replay telemetry.

Details: [docs/V2.md](docs/V2.md) (v2 and native binding rules), [docs/METHODS.md](docs/METHODS.md)
(methods, equations and data dictionary) and [docs/REUSE.md](docs/REUSE.md) (package-aware reading
examples and offline checks).

## Repository layout

| Path | Purpose |
|---|---|
| `run.py` | Command-line entry: `fetch`, `check`, `init`, `calibrate`, `solve`, `film`, `refresh`, `verify`, `batch …` |
| `ice/` | Decoding, clocks, unified camera models, entity binding, perception adapters, differentiable body and skate fit, kinematics, exports, reports |
| `ice/batch/` | Multi-event library pipeline: media slicing, venue registration, staged solving, verification, indexing ([guide](ice/batch/README.md)) |
| `replay/` | Offline browser replay template (Three.js 0.160.1, MIT, bundled with its licence) |
| `examples/` | NumPy-only readers for exported `results/` folders: [`analyze.py`](examples/analyze.py), [`blade_arcs.py`](examples/blade_arcs.py) |
| `tests/` | Unit tests, synthetic geometry checks, dataset/scene validators and optional browser QA scripts |
| `program.json`, `control.json`, `annotations/` | Tracked inputs of the reference program, bound to its clip SHA-256 |
| `docs/` | Methods, v2 rules, reproduction guide, third-party notices, anonymised baseline validation report |

## Data format

Each program folder in a built library (or a downloaded program dataset) contains `results/`. The
main files in `results/` are:

| File | Content |
|---|---|
| `pose.npz`, `schema.json` | All arrays with axes, units, enums, flags, masks, `camera_model`, `boot_dimensions_m`, `boot_sections_m`, optional `entity_binding`, and `research` / `research_scope` digest bindings (including `research_scope.format = "screened_tables_v2"` where used; `schema.json` `"version": 2`) |
| `research_selection.csv`, `validation/selection.json` | Per-quantity research gates (`use_<qty>` / `why_<qty>`, `map_value_to_screen` masks, or `*_screen` / `*_state` / `*_why` groups with `filtered_capture_columns` / `filtered_skate_columns` under `screened_tables_v2`), paired research output columns (or `validation/research_{values,runs,events}.csv` bound by `validation/research_usage.json`, or screened fields in `capture.csv` / `skates.csv`), and `interval_evidence` / `complete_same_shot_radius` where defined |
| `summary.json`, `events.json` | Source and camera metadata, `body_scale`, bound body/gear model (`entity_binding` or `body_model` / `gear_scale`), full-model diagnostic summaries, element windows and optional `steps.approved_footwork_table` (`footwork/events.json`) |
| `result_binding_ref.json` | Local build provenance emitted when native entity binding is active (`rinkscience.result_binding_ref/1.0`): binds body, gear and appearance hashes to `pose.npz`, `schema.json`, `summary.json` and `events.json` (records local `results_dir`; kept outside redistributed download packages) |
| `source_frames.csv`, `cameras.csv`, `capture.csv` | One row per `f`, per `j` and per `u` (full-model diagnostic tables; in `screened_tables_v2` packages, `capture.csv` also supplies research values strictly for fields listed in `filtered_capture_columns` after `research_selection.csv` approval, while disallowed rows remain `null` for research) |
| `body.csv`, `hands.csv`, `skates.csv` | World coordinates (m) of body points, hand points and per-skate geometry (full-model diagnostic tables; in `screened_tables_v2` packages, left/right rows of `skates.csv` also supply research values strictly for fields listed in `filtered_skate_columns` after `research_selection.csv` approval, while disallowed rows remain `null` for research) |
| `jumps.csv`, `spins.csv`, `steps.csv`, `glides.csv`, `spin_*.csv` | Full-model element and candidate tables (for research intervals, follow the package's verified `validation/selection.json` or `validation/research_{runs,events}.csv` rules instead; see [docs/REUSE.md](docs/REUSE.md) and [docs/METHODS.md](docs/METHODS.md)) |
| `motion.glb`, `motion.trc`, `motion.c3d`, `markers.json`, `scene.json` | Exchange files for 3D and biomechanics software (display window only; includes display continuations and gap infill) |
| `validation/` | Selection definitions, edge observability, timing sensitivity and numerical checks; in a built library `logs/verification.json` holds the acceptance record |

Coordinates are metres in a right-handed rink frame: origin at the rink centre on the ice, +X along
the long axis to the main camera's right, +Y away from the main camera, +Z up. glTF files use
`(X, Z, −Y)`.

Run [`examples/analyze.py`](examples/analyze.py) directly on an unpacked research ZIP
`<unzipped>/results`. It identifies and verifies the package's actual binding and definitions along
`f → j → u` across all three supported formats — per-quantity `use_*` tables (`schema.research` /
`schema.research_scope`), `validation/research_usage.json` companion tables, and
`screened_tables_v2` packages (identified by verified `schema.research_scope` with
`format = "screened_tables_v2"` together with `filtered_capture_columns` and
`filtered_skate_columns` in `validation/selection.json`, e.g. `dzepka-sofiia-chongqing-2026-fs`) —
working across published packages including `jin-shuxian-ankara-2026-sp`,
`wang-yihan-chongqing-2026-sp`, `bath-hana-chongqing-2026-fs` and
`dzepka-sofiia-chongqing-2026-fs`. `--frame` takes a delivery clip frame `f`, `--time` uses
delivery clip PTS, and `--u` queries a native capture index `u` (web replay indices and broadcast
programme clocks cannot directly substitute for them); for `--u` single-point examples and
`--interval` usage on supported `screened_tables_v2` packages, see [docs/REUSE.md](docs/REUSE.md).
Illustrated below with `jin-shuxian-ankara-2026-sp` (motion `2e2e64dde820`):

```powershell
python examples/analyze.py --results <unzipped>/results --frame 450
python examples/analyze.py --results <unzipped>/results --frame 5748
```

- At `--frame 450` (`f=450 → u=450`, `9.00 s`), `research.sample` reports `velocity` open
  (`speed_mps = 0.4736703`) and `R_knee` open (`R_knee_deg = 5.3367457`), while `L_knee` is closed
  (`L_knee_deg = null`, `why = ["control"]`).
- At `--frame 5748` (`f=5748 → u=5753`, `pts_s = 114.96 s`, `motion_s = 115.06 s`), both `velocity`
  (`why = ["cut", "window", "shot"]`) and `R_knee` (`why = ["cut", "hidden", "board", "proposals"]`)
  return `null` under `research.sample`, while raw replay figures (`0.6769 m/s`, `26.82°`) remain
  separated under `diagnostics.sample_raw_model`.

Minimal handwritten Python reading pattern (Python 3.11 and NumPy only — **applies only to
`jin-shuxian-ankara-2026-sp` (`2e2e64dde820`) with 50 Hz capture, `schema.research`, and
dictionary-form `interval_evidence`**; for `wang-yihan-chongqing-2026-sp` (`schema.research_scope`),
`bath-hana-chongqing-2026-fs` (`validation/research_usage.json`) and
`dzepka-sofiia-chongqing-2026-fs` (`screened_tables_v2`), use the general
[`examples/analyze.py`](examples/analyze.py) CLI above and see [docs/REUSE.md](docs/REUSE.md)):

```python
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

base = Path("<unzipped>/results")
schema = json.loads((base / "schema.json").read_text(encoding="utf-8-sig"))
rmeta = schema["research"]
pose_sha = hashlib.sha256((base / "pose.npz").read_bytes()).hexdigest()
sel_path = base / rmeta["selection"]
def_path = base / rmeta["definitions"]
assert pose_sha == rmeta["pose_sha256"]
assert hashlib.sha256(sel_path.read_bytes()).hexdigest() == rmeta["selection_sha256"]
assert hashlib.sha256(def_path.read_bytes()).hexdigest() == rmeta["definitions_sha256"]

definitions = json.loads(def_path.read_text(encoding="utf-8-sig"))
with np.load(base / "pose.npz", allow_pickle=False) as d:
    s2v, v2c = d["source_to_view"], d["view_to_capture"]
with sel_path.open(encoding="utf-8-sig", newline="") as fh:
    rows = list(csv.DictReader(fh))

f = 450                                         # zero-based delivery clip frame
u = int(v2c[int(s2v[f])])                       # physical 50 Hz capture instant (u != f after gaps/cuts)
row = rows[u]
speed_mps = float(row["speed_mps"]) if row["use_velocity"] == "1" else None
r_knee_deg = float(row["R_knee_deg"]) if row["use_R_knee"] == "1" else None
l_knee_deg = float(row["L_knee_deg"]) if row["use_L_knee"] == "1" else None
intervals = [
    x for x in definitions["interval_evidence"]["departure_return"]
    if x.get("use_interval") is True and x.get("elapsed_s") is not None
]
```

## Viewing offline

After a library is built locally (`python run.py batch index`), open `library/index.html` in desktop
Chrome or Edge. No server is needed. Each program offers side-by-side video and model, projected
overlay and free 3D views; `results/validation/visual/index.html` shows frame-by-frame comparison
plates. The replay plays a program video only if the user supplies a local copy; neither this
repository nor the website hosts competition video.

## Running checks and reproducing

- **Pure NumPy reading and synthetic arc check (Python 3.11 + `numpy`, no media or models required):**
  - Per-quantity research and diagnostic reading on an unpacked `<unzipped>/results` folder:
    `python examples/analyze.py --results <unzipped>/results --frame 450`
    (`examples/blade_arcs.py --results <job>/results --out my_arcs` reads `blade_proposals.npz` from
    single-program `film` / `ice.arcs` exports)
  - Synthetic 80-path blade-arc check on a clean checkout:
    `python -c "from tests.arc_numeric import synthetic; synthetic()"`
- **Lightweight offline CLI and dataset verification (`pip install -r requirements-export.txt`, no PyTorch required):**
  - Command-line help checks (`run.py` registers `ice.batch.cli`, which imports `numpy` and `cv2`):
    `python run.py --help` and `python run.py batch --help`
  - Verify all exported arrays, CSV tables, camera projection round-trips, bound segment/gear
    geometry, research bindings (`schema.research`, `schema.research_scope`, or
    `validation/research_usage.json`), optional approved footwork tables (`footwork/events.json`),
    and C3D/TRC/GLB exchange files (including parent-node transforms on `Tracked athlete`) on a
    writable copy of a built or downloaded project (`verify` writes `results/validation/invariants.json`):
    `python run.py verify <unzipped_copy>` (invokes `python -m tests.dataset --require-c3d`; in the
    same environment you can separately run `python -m tests.scene` and two-project exported
    comparisons with `python -m tests.repeat`).
- **What is directly verifiable offline vs what requires unhosted inputs or program-specific research:**
  - *Directly verifiable from an unpacked public `results/` directory:* clock mapping (`f → j → u`),
    research digest and `pose_sha12` anti-mismatch integrity (`schema.research` /
    `schema.research_scope` for per-quantity `use_*` tables or `screened_tables_v2` filtered
    `capture.csv` / `skates.csv` tables, or `validation/research_usage.json` with
    `research_values.csv`),
    per-quantity gating and interval/event rules, approved footwork bindings (`footwork/events.json`),
    camera reprojection (`legacy_ptz`, `chongqing_sp26`, rolling-shutter `ankara_zf6pub`), rigid
    segment and skate-gear lengths, rink/board bounds, and TRC/C3D/GLB world transforms and
    sub-frame mesh clearance.
  - *Requires unhosted assets or program-specific research:* `run.py refresh` needs a local build's
    `work/` solver caches and PyTorch; solving from video needs lawfully obtained broadcast media,
    the 13 external model files in `model-lock.json`, and external `weights/blade_full_{124,329,647}.pt`;
    reproducing a published program release (such as `jin-shuxian-ankara-2026-sp`, `2e2e64dde820`)
    additionally relies on venue camera calibration, cross-program athlete/equipment entity
    registries, program-specific boundary/continuation review and per-quantity exclusion audits, and
    the website's neutral-mannequin display converter (maintained outside this repository).
- **Offline CPU unit tests, synthetic camera checks and frozen re-export `refresh` (require PyTorch; use the verified full environment in [docs/REUSE.md](docs/REUSE.md) Section 3):**
  - Clean-checkout unit tests and synthetic camera calibration checks (offline CPU, no media or model weights required; `ice.camera_model` and native binding/autograd tests import `torch`):
    `python -m unittest discover`, `python -m tests.planar`, and `python -m tests.radial`
  - Frozen numerical re-export on a project with `work/` solver states:
    `python run.py refresh <project>` (calls no neural-network weights, but
    `ice.export → ice.kinematics → ice.cameras → ice.camera_model` requires `torch`).
- **Full inference pipeline from video:** install PyTorch for your hardware, then
  `pip install -r requirements-full.txt`, `python run.py fetch` and `python run.py check`
  (downloads and verifies the 13 entries in `model-lock.json`). See [docs/REUSE.md](docs/REUSE.md).
- **Blade-endpoint weights (`weights/blade_full_{124,329,647}.pt`):** these three small
  project-trained networks (`ice/blade.py:EdgeNet`) are **not distributed** with the repository,
  are not listed in `model-lock.json`, and carry no separate redistribution licence commitment here.
  Solving a program (`solve`, `film`, `batch`) or running venue adaptation (`ice.batch.adapt`,
  `ice.batch.pool`, `ice.batch.boots`) requires them. Their architecture and local training commands
  (`--retrain` / `python -m ice.blade train`) are in the source tree, but reproducing the reference
  weights requires the unhosted reference broadcast clip (SHA-256 `252f213a…dd199a4`); see
  [docs/REUSE.md](docs/REUSE.md) and [docs/NOTICES.md](docs/NOTICES.md) for verified paths and
  limits.
- **Multi-event library workflow (`batch verify`, `batch accept`, `batch links`):** see
  [ice/batch/README.md](ice/batch/README.md).

## Documentation

| Document | Content |
|---|---|
| [docs/METHODS.md](docs/METHODS.md) | Coordinates, clocks, camera projections, kinematic definitions, `pose.npz` fields, reference-program validation studies |
| [docs/V2.md](docs/V2.md) | Display window, measured-sample rules, venue calibration, unified camera models, entity/gear separation |
| [docs/REUSE.md](docs/REUSE.md) | Environment setup, offline verification, blade-weight training path, camera calibration editor, processing new programs |
| [ice/batch/README.md](ice/batch/README.md) | Multi-event library pipeline, review annotations, verification and acceptance |
| [docs/NOTICES.md](docs/NOTICES.md) | External models, pinned versions, blade-weight boundary, licence terms and media rights (bilingual) |
| [docs/V2_REPORT.md](docs/V2_REPORT.md) | Baseline refit and data-acceptance report across 17 programs (Chinese; individual minor body metrics anonymised) |

## Licences: code, models and data

- **Code, templates, schemas and documentation:** released under the MIT License; see
  [LICENSE.md](LICENSE.md).
- **External models and upstream archives:** not distributed; governed by their respective upstream
  licences, including **non-commercial** terms (NAVER Multi-HMR 2) and attribution / field-of-use
  conditions (Meta DINOv3).
- **Locally trained blade weights (`weights/*.pt`) and broadcast media:** not distributed and not
  licensed by this repository.
- **Derived program outputs:** full-pipeline outputs inherit upstream non-commercial research
  constraints. Read [docs/NOTICES.md](docs/NOTICES.md) before downloading models or redistributing
  derived outputs.

## Citing

Please cite the program ID and version shown on the program page and keep the evidence-tier notes,
for example:

```text
RinkScience Lab (2026). RinkSpace, program jin-shuxian-ankara-2026-sp, version 2e2e64dde820.
https://rinksciencelab.org/program/jin-shuxian-ankara-2026-sp
Source code: https://github.com/RinkScienceLab/RinkSpace
```

## Contact, corrections and removal requests

Report calibration problems, timeline errors or calculation issues through GitHub Issues or
`contact@rinksciencelab.org`. Skaters, guardians, coaches and rights holders may write to the same
address to correct or remove a listed program. RinkScience Lab is an independent, non-commercial
research group and is not affiliated with the ISU or any federation.
