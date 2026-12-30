# Models, software and terms of use · 模型、软件与使用条件

English and 简体中文 in one file. Each section gives the English text first, followed by the Chinese text.
本文中英对照，每节先英文、后中文。

> This note is an orientation for users of the repository, not legal advice. Where it differs from an
> upstream licence, the licence text shipped with the pinned upstream version prevails.
>
> 本说明供使用者了解组件来源与条件，不构成法律意见。与上游许可不一致时，以固定版本随附的许可原文为准。

## 1. Scope and licence separation · 适用范围与许可区分

This document separates four distinct categories in the RinkSpace ecosystem:

1. **Original code, browser templates, schemas and documentation** in this repository: licensed under
   the MIT License in [LICENSE.md](../LICENSE.md).
2. **External pretrained models, upstream source archives and Python/system libraries**: not
   distributed in this repository; governed strictly by their own upstream licences (Sections 3–7).
3. **Locally trained blade-endpoint weights (`weights/blade_full_*.pt`) and venue-adapted weights**:
   not distributed in this repository and not covered by the MIT License; no redistribution licence is
   promised or granted here (Section 4).
4. **Competition broadcast media and derived program datasets (`results/`)**: no media or program
   dataset is distributed in this code repository; derived outputs from the full pipeline are subject
   to upstream non-commercial terms (Sections 2 and 5).

本文明确区分 RinkSpace 涉及的四类对象及其许可边界：

1. **本仓库内的原创代码、浏览器回放模板、结构定义与文档**：适用 [LICENSE.md](../LICENSE.md) 中的 MIT License。
2. **外部预训练模型、上游源码归档及 Python/系统软件库**：不随仓分发，严格适用各自上游许可（第 3–7 节）。
3. **本地自训刀端权重（`weights/blade_full_*.pt`）及场馆微调权重**：不随仓分发，不适用 MIT License，本文亦不就其作出任何分发授权承诺（第 4 节）。
4. **比赛转播媒体与派生节目数据集（`results/`）**：本代码仓不分发任何比赛音视频或节目结果数据包；经完整推理流程生成的派生结果受上游非商业条款约束（第 2、5 节）。

## 2. Media and derived-data boundary · 媒体与派生数据边界

- The repository and the RinkScience Lab website do not host or distribute competition audio or
  video, clips, extracted frames or screenshots. All rights in broadcast media remain with their
  respective rights holders.
- The engine processes media on the user's machine. Source media paths are passed on the command
  line and are not stored; a program library records only file names, SHA-256 digests and time
  ranges. Anyone processing video must obtain it lawfully and confirm their own right to do so.
- Exported results (`pose.npz`, CSV, JSON, GLB, TRC, C3D) are derived estimates. They contain no
  source imagery. The replay draws a simplified illustrative figure; it does not use athlete meshes,
  body scans or textures. Only part of the body features predicted by generic models is used as a
  pose prior.
- Apart from broadcast footage of the program and of the same venue, v2 library workflows use public
  information only in these roles: the nominal rink size published in the ISU event announcement
  (a prior that is then adjusted), the official results protocol and on-screen score graphics
  (element order and labels only), and published athlete heights from ISU biographies, which appear
  **only** in post-hoc aggregate validation checks and are never used in fitting or calibration.
- Results produced by the full pipeline depend on model components with non-commercial terms
  (Section 5). RinkScience Lab publishes program analyses for non-commercial research and viewing
  only. Before redistributing derived outputs or using them in any commercial context, check both
  the dataset notice accompanying any published package and the upstream model terms yourself.

- 本仓库与 RinkScience Lab 网站不托管、不分发任何比赛音视频、切片、抽帧或截图。转播媒体的全部权利归相应权利人所有。
- 引擎在使用者本机处理媒体。原片路径只作为命令行参数传入，不被保存；节目库只记录文件名、SHA-256 摘要和时间区间。处理视频者须以合法途径取得素材，并自行确认使用权限。
- 导出结果（`pose.npz`、CSV、JSON、GLB、TRC、C3D）是派生估计，不含原片画面。回放绘制的是简化示意人物，不使用运动员网格、身体扫描或贴图。通用模型输出的身体特征只取一部分作为姿态先验。
- 除本节目及同场馆的转播画面外，v2 节目库工作流只在以下用途使用公开信息：ISU 赛事公告公布的名义冰场尺寸（作为先验，随后参与平差）、官方成绩报告与转播技术字幕（仅用于动作顺序和标签），以及 ISU 运动员档案中的公开身高。档案身高**只**用于事后汇总校验，从不参与拟合或标定。
- 完整流程的结果依赖带非商业条款的模型组件（见第 5 节）。RinkScience Lab 仅以非商业研究和观赛参考为目的发布节目分析结果。再分发派生输出或在任何商业场景使用前，请自行核对公开数据包随附声明及上游模型条款。

## 3. Pinned external models (not distributed) · 固定版本的外部模型（不随仓分发）

Weights and upstream source archives are not part of the repository. `python run.py fetch`
downloads the 13 entries in [model-lock.json](../model-lock.json) (about 6.606 GB including the
bundled Three.js file and its licence), resumes interrupted transfers, verifies every SHA-256 and
unpacks the pinned sources. `python run.py check` repeats the verification offline. During inference
`run.py` sets Hugging Face offline mode. Read the licence and data terms of each component before
downloading.

权重和上游源码归档不在仓库中。`python run.py fetch` 下载 [model-lock.json](../model-lock.json) 中的 13 项（约 6.606 GB，含随仓的 Three.js 文件及其许可文本），支持断点续传，逐项核对 SHA-256 并解压固定版本源码。`python run.py check` 在离线状态下重复核对。推理时 `run.py` 启用 Hugging Face 离线模式。下载前请阅读各组件的许可和数据条款。

| Purpose · 用途 | Component · 组件 | Pin · 固定版本 | Source · 来源 | Licence summary · 许可摘要 |
|---|---|---|---|---|
| Person detection · 选手检测 | YOLOX-M (ONNX) | release `0.1.1rc0`, `yolox_m.onnx` | [Megvii YOLOX](https://github.com/Megvii-BaseDetection/YOLOX), [release](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0) | Apache-2.0 |
| Whole-body keypoints and depth cue · 全身关键点与深度提示 | RTMW3D-X, 384 × 288 (ONNX) | `rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx` | [MMPose RTMPose3D](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose3d); file via the third-party [Soykaf mirror](https://huggingface.co/Soykaf/RTMW3D-x) | MMPose: Apache-2.0. Mirror maintained by a different party; training-data terms may apply · 镜像维护方不同，训练数据可能另有条款 |
| Keypoint re-check · 图像关键点复测 | ViTPose++ Huge | `usyd-community/vitpose-plus-huge` | [model card](https://huggingface.co/usyd-community/vitpose-plus-huge), [ViTPose](https://github.com/ViTAE-Transformer/ViTPose) | Apache-2.0 (model card / project) |
| Silhouettes · 人物轮廓 | SAM 2.1 Hiera Large | revision `665f8e2ad61cf5f53d65644ff27c8ee525124610` | [Meta model card](https://huggingface.co/facebook/sam2.1-hiera-large), [Transformers SAM 2](https://huggingface.co/docs/transformers/model_doc/sam2) | Apache-2.0 |
| Root-relative 3D body prior · 人体相对三维姿态先验 | Multi-HMR 2 (`multihmr2.pt`) | source commit `f066532d096034700e5ba8b7b1ca655729d3ea6e`; checkpoint fixed by SHA-256 | [NAVER Multi-HMR 2](https://github.com/naver/multi-hmr2) | **Non-commercial** NAVER licence (Section 5) · **限非商业用途** |
| Image backbone · 图像主干 | DINOv3 ViT-L/16 architecture | source commit `6876159a11b4df116f30f667f8c9888617df0751` | [Meta DINOv3](https://github.com/facebookresearch/dinov3) | DINOv3 License (Section 5) |
| Body topology and keypoint regressor · 人体拓扑与关键点回归 | Anny | Python package `anny==0.6.2` | [NAVER Anny](https://github.com/naver/anny) | Code Apache-2.0; model assets derived from MakeHuman / MPFB2, CC0 1.0 |

Notes · 说明

- The DINOv3 network is built locally from the pinned source with `pretrained=False`; its weights are
  those contained in `multihmr2.pt`. No separate DINOv3 checkpoint is downloaded.
- The RTMW3D-X and ViTPose++ files are resolved from a branch head (`resolve/main`) rather than a
  fixed revision, and `multihmr2.pt` uses a versionless upstream URL. The SHA-256 in
  `model-lock.json` guarantees that a changed file is rejected, but an upstream link can stop
  working.
- Anny's assets are obtained by the `anny` package and cached under `models/anny`. They are not
  listed in `model-lock.json`.
- The project provides no SMPL or SMPL-X assets and does not require them.

- DINOv3 网络由固定版本源码在本地构建（`pretrained=False`），其权重来自 `multihmr2.pt` 内部，不另行下载 DINOv3 检查点。
- RTMW3D-X 与 ViTPose++ 文件按分支最新版本（`resolve/main`）解析，而非固定修订号；`multihmr2.pt` 使用无版本号直链。`model-lock.json` 中的 SHA-256 保证文件被改动时会被拒绝，但上游链接可能失效。
- Anny 的模型资源由 `anny` 软件包取得并缓存在 `models/anny`，未列入 `model-lock.json`。
- 本项目不提供也不需要 SMPL 或 SMPL-X 资产。

## 4. Locally trained blade-endpoint weights (externalised) · 本地自训刀端权重（外置方案）

- **Role in the pipeline:** Full program solving (`run.py solve`, `run.py film`, `run.py batch`) and
  venue-specific fine-tuning (`ice.batch.adapt`, `ice.batch.pool`, `ice.batch.boots`) load three
  small heatmap checkpoints from `weights/blade_full_124.pt`, `weights/blade_full_329.pt` and
  `weights/blade_full_647.pt` (`run.py`, `ice/blade.py`).
- **Verified code and training path:** `ice/blade.py` defines `EdgeNet` (width 24 for seeds 124 and
  329; width 32 for seed 647), initialised from random PyTorch weights with no third-party
  pretrained backbone. The repository tracks the 888 manual endpoint records of the reference
  program in `annotations/blades.json` (768 `train` crops of which 616 have positive weight, and 120
  held-out `test` crops of which 91 show both endpoints), bound to `program.json` clip SHA-256
  `252f213a0aa3189f5b6df93698f63194588c4b641b41fd4d7e7d1dfc1dd199a4`. Running
  `python run.py film <input.mp4> <project> --retrain` invokes
  `python -m ice.blade train 124 165 full 24`, `647 175 full 32` and `329 180 full 24` to train the
  three checkpoints into `<project>/weights/` (see [REUSE.md](REUSE.md)). On another initialized
  project with user-annotated `annotations/blades.json` and `work/time.npz`, `python -m ice.blade train`
  can also train fresh weights directly on user-held footage.
- **Unverified / excluded aspects and no licence commitment:** These `.pt` files are **not**
  distributed in the repository, have no download URL or SHA-256 lock in `model-lock.json`, and
  cannot be reproduced via `run.py film --retrain` without obtaining the exact reference broadcast
  clip independently. Offline CPU checks without media or GPU do not verify training convergence or
  cross-skater generalisation. Because the project's internal checkpoints were trained on broadcast
  crops, RinkScience Lab makes **no commitment or grant of public redistribution or open-source
  licensing** for `weights/*.pt` in this release.

- **在管线中的作用：** 完整节目求解（`run.py solve`、`run.py film`、`run.py batch`）以及场馆专用微调（`ice.batch.adapt`、`ice.batch.pool`、`ice.batch.boots`）均需从 `weights/blade_full_124.pt`、`weights/blade_full_329.pt` 和 `weights/blade_full_647.pt` 读取三份小型刀端热图权重（见 `run.py` 与 `ice/blade.py`）。
- **已核实的源码与训练路径：** `ice/blade.py` 定义了纯随机初始化的 `EdgeNet`（随机种子 124、329 宽度为 24，种子 647 宽度为 32），不加载任何第三方预训练主干。仓库已跟踪参考节目的 888 条人工刀端标注 `annotations/blades.json`（768 条 `train` 中 616 条正权重可读，120 条留出 `test` 中 91 条双端可读），绑定 `program.json` 中的切片 SHA-256 `252f213a0aa3189f5b6df93698f63194588c4b641b41fd4d7e7d1dfc1dd199a4`。执行 `python run.py film <input.mp4> <project> --retrain` 会依次调用 `python -m ice.blade train 124 165 full 24`、`647 175 full 32` 与 `329 180 full 24`，在 `<project>/weights/` 中训练生成三份权重（见 [REUSE.zh-CN.md](REUSE.zh-CN.md)）。若使用者在自建项目中按同格式准备 `annotations/blades.json` 与 `work/time.npz`，也可直接调用 `python -m ice.blade train` 在自有素材上从头训练。
- **无法在无媒体干净检出中验证之处及无授权承诺声明：** 这三份 `.pt` 权重**不随仓分发**，未列入 `model-lock.json` 的下载源或 SHA-256 锁定表；未持有上述参考节目原切片的使用者无法通过 `run.py film --retrain` 原样复算参考权重。无媒体、无 GPU 的离线 CPU 核验不验证该训练过程的收敛性与跨选手泛化表现。鉴于原训练样本取自赛事转播画面裁片，本版本对 `weights/*.pt` **不作公开分发或开源授权承诺**。

## 5. Non-commercial and attribution conditions · 非商业与致谢条件

**The full inference pipeline includes components restricted to non-commercial use.**
Multi-HMR 2 © NAVER Corporation. The pinned source is commit
`f066532d096034700e5ba8b7b1ca655729d3ea6e`. Read the
[licence at that commit](https://github.com/naver/multi-hmr2/blob/f066532d096034700e5ba8b7b1ca655729d3ea6e/LICENSE.txt)
and the [data and component notice](https://github.com/naver/multi-hmr2/blob/f066532d096034700e5ba8b7b1ca655729d3ea6e/NOTICE.txt).
After `fetch`, both files are in `models/multi-hmr2-main/`. RinkScience Lab grants no commercial
rights of any kind over Multi-HMR 2 or its outputs.

DINOv3 is used under Meta's DINOv3 License; read the
[licence at the pinned commit](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/LICENSE.md).
It restricts certain fields of use, requires that redistributed DINOv3 materials or derivatives
carry the same licence, and requires publications that use DINOv3 materials to acknowledge them.

If you publish research based on outputs of the full pipeline, acknowledge DINOv3 and cite the
models you rely on (for example YOLOX, RTMW3D / RTMPose, ViTPose++, SAM 2, Multi-HMR 2, DINOv3 and
Anny; references are listed on the website's technical page).

**完整推理流程包含限非商业用途的组件。** Multi-HMR 2 © NAVER Corporation，固定源码版本为 `f066532d096034700e5ba8b7b1ca655729d3ea6e`。请阅读[该版本许可](https://github.com/naver/multi-hmr2/blob/f066532d096034700e5ba8b7b1ca655729d3ea6e/LICENSE.txt)和[数据与组件声明](https://github.com/naver/multi-hmr2/blob/f066532d096034700e5ba8b7b1ca655729d3ea6e/NOTICE.txt)。执行 `fetch` 后，两份文件位于 `models/multi-hmr2-main/`。RinkScience Lab 不就 Multi-HMR 2 及其输出授予任何商业权利。

DINOv3 依 Meta 的 DINOv3 License 使用，请阅读[固定版本许可](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/LICENSE.md)。该许可限制部分使用领域，要求再分发的 DINOv3 材料或其衍生物沿用同一许可，并要求使用 DINOv3 材料的研究发表予以致谢。

基于完整流程输出发表研究时，请致谢 DINOv3，并引用所依赖的模型（如 YOLOX、RTMW3D / RTMPose、ViTPose++、SAM 2、Multi-HMR 2、DINOv3 与 Anny，文献见网站技术页）。

## 6. Bundled and related browser components · 随仓及相关浏览器组件

- The offline replay bundles [Three.js 0.160.1](https://www.npmjs.com/package/three/v/0.160.1)
  as `replay/three.min.js`, © 2010–2023 three.js authors, MIT License. The licence is kept in
  `replay/three-LICENSE.txt`; both files are pinned by SHA-256 in `model-lock.json`. The replay
  reads scripts, video and images from the local machine only.
- The public website's 3D mannequin is adapted from NAVER Anny (Apache-2.0) with base topology from
  MakeHuman / MPFB2 (CC0 1.0). It is maintained outside this repository and reproduces no personal
  likeness.

- 离线回放随仓提供 [Three.js 0.160.1](https://www.npmjs.com/package/three/v/0.160.1)（`replay/three.min.js`），© 2010–2023 three.js authors，MIT 许可，许可文本保存在 `replay/three-LICENSE.txt`，两份文件均在 `model-lock.json` 中以 SHA-256 锁定。回放只从本机读取脚本、视频和图像。
- 公开网站的三维素模改编自 NAVER Anny（Apache-2.0），基础拓扑来自 MakeHuman / MPFB2（CC0 1.0）。素模在本仓库之外维护，不复刻任何个人外貌。

## 7. Python packages · Python 依赖

Packages are installed by the user from their own indexes and are not bundled. Versions are pinned in
`requirements-export.txt`, `requirements-full.txt` and `requirements-qa.txt`. The licence column is
a summary for orientation; binary wheels may bundle further third-party libraries (for example
FFmpeg in `av` and `opencv-python`) under their own terms.

软件包由使用者自行安装，不随仓分发，版本固定在 `requirements-export.txt`、`requirements-full.txt` 和 `requirements-qa.txt`。许可一栏仅为摘要；二进制安装包可能另含第三方库（如 `av` 和 `opencv-python` 中的 FFmpeg），这些库适用各自条款。

| File · 清单 | Package · 软件包 | Licence summary · 许可摘要 |
|---|---|---|
| export | `numpy==2.4.6`, `scipy==1.17.1`, `threadpoolctl==3.6.0` | BSD-3-Clause |
| export | `opencv-python==5.0.0.93` | Apache-2.0 (bundled libraries under their own terms) |
| export | `ezc3d==1.7.3` | MIT |
| export | `av==18.0.0` | BSD-3-Clause (bundled FFmpeg under LGPL/GPL terms) |
| full | `torch==2.9.1`, `torchvision==0.24.1` | BSD-3-Clause |
| full | `onnxruntime-gpu==1.23.2` | MIT |
| full | `pillow==12.2.0` | MIT-CMU (HPND) |
| full | `transformers==5.5.4`, `tokenizers==0.22.2`, `huggingface-hub==1.26.0`, `safetensors==0.8.0`, `requests==2.34.2` | Apache-2.0 |
| full | `anny==0.6.2` | Apache-2.0 (assets CC0 1.0) |
| full | `warp-lang==1.20.0` | Apache-2.0 |
| full | `trimesh==5.2.2`, `einops==0.8.2` | MIT |
| full | `roma==1.8.0`, `omegaconf==2.3.1`, `scikit-learn==1.9.0` | BSD-3-Clause |
| full | `tqdm==4.70.0` | MPL-2.0 and MIT |
| qa | `playwright==1.66.1` | Apache-2.0 (downloaded browsers under their own terms) |
| qa | `pypdf==6.7.5` | BSD-3-Clause |

System software used for decoding, inference and optional checks (FFmpeg, CUDA drivers, Chrome or
Edge, Node.js, Poppler) is not distributed with the repository.

解码、推理和可选检查使用的系统软件（FFmpeg、CUDA 驱动、Chrome 或 Edge、Node.js、Poppler）不随仓分发。

## 8. Exchange formats and verification tools · 交换格式与验证工具

- Skeleton animation follows the [Khronos glTF 2.0 specification](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html).
  Tests use a local Node.js copy of the [Khronos glTF Validator](https://github.com/KhronosGroup/glTF-Validator)
  (Apache-2.0) and the standard [GLTFLoader](https://threejs.org/docs/#examples/en/loaders/GLTFLoader).
  These tools are used only for testing.
- C3D files are written and read back with [ezc3d](https://github.com/pyomeca/ezc3d) (MIT). TRC is a
  tab-separated marker table. Both contain estimated trajectories only. Replay skeletons, motion
  capture markers and raw laboratory instrument data carry different strengths of evidence.

- 骨架动画按 [Khronos glTF 2.0 规范](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html) 构建。测试使用本地 Node.js 版 [Khronos glTF Validator](https://github.com/KhronosGroup/glTF-Validator)（Apache-2.0）和标准 [GLTFLoader](https://threejs.org/docs/#examples/en/loaders/GLTFLoader)，仅用于测试。
- C3D 由 [ezc3d](https://github.com/pyomeca/ezc3d)（MIT）写出并读回。TRC 为制表符分隔的标记表。两者都只含估计轨迹。回放骨架、运动捕捉标记与实验室器械原始采集数据的证据强度不同。
