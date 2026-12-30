# License & Third-Party Notices

## 1. Original Project Code, Templates & Documentation (MIT License)

Unless explicitly noted otherwise below, all original project-authored source code, scripts, browser replay templates, configuration schemas, and documentation in this repository are licensed under the **MIT License**:

```text
MIT License

Copyright (c) 2026 RinkScience Lab

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 2. Explicit Scope Exclusions: Models, Trained Weights, Media & Derived Data

The MIT License above applies **solely** to original project-authored files distributed in this repository. Code, external models, locally trained weights, broadcast media, and derived program datasets are governed separately:

### A. External Pretrained Models & Pinned Upstream Repositories (Not Distributed)

The external pretrained weights, model assets, and pinned upstream source archives referenced in `model-lock.json`, `requirements-full.txt`, and `docs/NOTICES.md` — including:

- **YOLOX-M** (Megvii YOLOX — Apache-2.0)
- **RTMW3D-X** (OpenMMLab MMPose RTMPose3D / Soykaf ONNX mirror — MMPose Apache-2.0; check mirror/training-data terms)
- **ViTPose++ Huge** (ViTAE-Transformer / usyd-community — Apache-2.0)
- **SAM 2.1 Hiera Large** (Meta — Apache-2.0)
- **Multi-HMR 2** (NAVER Corporation — **non-commercial license**)
- **DINOv3** (Meta — **DINOv3 License**, field-of-use and attribution conditions)
- **Anny** (NAVER Corporation — code Apache-2.0; topology assets derived from MakeHuman / MPFB2 under CC0 1.0)

are **NOT** distributed with this repository. When fetched or installed locally (e.g., via `python run.py fetch` and `pip install -r requirements-full.txt`), each component remains governed strictly by its own upstream license and data usage terms.

> **Important:** The full inference pipeline includes upstream components subject to **non-commercial use restrictions** (such as Multi-HMR 2) and **research attribution / redistribution requirements** (such as DINOv3). This repository grants no commercial rights of any kind over any third-party model, upstream codebase, or full-pipeline inference output. Review `docs/NOTICES.md` and each upstream project's pinned `LICENSE` / `NOTICE` files before downloading, running, or redistributing outputs.

### B. Locally Trained Blade-Endpoint Weights (Not Distributed)

- Task-specific blade-endpoint detector weights (`weights/blade_full_*.pt`) and any venue-adapted weights are **NOT** distributed with this repository and are **NOT** covered by the MIT License above.
- No separate download license or redistribution right over `weights/*.pt` is promised or granted here; see `docs/REUSE.md` and `docs/NOTICES.md` for the verified local training path (`ice.blade` / `--retrain`) and its source-media prerequisites.

### C. Competition Broadcast Media & Derived Program Datasets (Not Distributed Here)

- Competition broadcast videos, audio tracks, video clips, extracted frames, screenshots, and derived source imagery are **NOT** distributed with this repository; all rights to source media remain with their respective rights holders.
- Generated program libraries and derived outputs (`library/`, `results/`, `output/`, `archive/`) are **NOT** distributed in this code repository. Because full-pipeline estimates depend on non-commercial upstream components (Multi-HMR 2), any derived datasets published separately by RinkScience Lab are provided for non-commercial research and viewing under their accompanying dataset notice and upstream model terms.

### D. Bundled Browser Dependency & External Packages

- **Three.js 0.160.1** (`replay/three.min.js`) is bundled for offline browser replay and remains licensed under the **MIT License** by the three.js authors; see `replay/three-LICENSE.txt`.
- Python packages listed in `requirements-export.txt`, `requirements-full.txt`, and `requirements-qa.txt` are not bundled and remain subject to their respective open-source licenses.
