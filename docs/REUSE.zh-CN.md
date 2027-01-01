# 复算与分析其他节目

[English](REUSE.md) · **简体中文**

除非另行指明项目目录，所有相对路径均从仓库根目录出发。建议在 Windows PowerShell 使用 Python 3.11、短路径和独立目录。

观看已发布节目无需 Python、网络或模型。可访问 RinkScience Lab 网站，或在桌面版 Chrome、Edge 中打开本地构建的 `library/index.html` 或某个项目的 `replay/index.html`，进行逐帧回放、区间分析及下载 CSV。节目视频由用户在本机自行提供。仓库与网站均不托管任何比赛音视频。下文命令用于数值验证或处理新节目。模型使用条件见 [NOTICES.md](NOTICES.md)，方法细节见 [METHODS.zh-CN.md](METHODS.zh-CN.md)。

所有结果都是基于转播画面、未经现场测量的条件估计。运动学读数仅作描述性参考，绝不替代 ISU 裁判判定（周数、用刃、定级、GOE）。

## 1　仓库包含与不包含的内容

| 包含 | 不包含 |
|---|---|
| 代码（`run.py`、`ice/`）、浏览器模板、测试（`tests/`）、示例（`examples/`） | 比赛视频与音频 |
| 参考节目已跟踪的输入：`program.json`、`control.json`、`annotations/` | 抽取的帧与解码缓存 |
| `model-lock.json`（第三方模型的来源与摘要） | 第三方模型权重（`models/`，由 `run.py fetch` 下载） |
| | 本地训练的刀端权重（`weights/`） |
| | 生成的输出（`results/`、`output/`、`library/`、`archive/`、`work/`） |

节目视频须由用户自行合法取得。模型文件按 `model-lock.json` 校验。节目输出用 `run.py verify` 校验（见第 2 节），多赛事节目库另按[离线库流程](../ice/batch/README.zh-CN.md)中的验收步骤校验。

保留原始文件，在副本或新目录做实验。`refresh` 会重写指定项目中的数据和页面。`init` 及 `film` 需要空目录，避免引用旧缓存。

## 2　不运行求解器执行离线合成检查与复核导出数据

按是否需要 C3D/SciPy 依赖以及是否触发 `ice.camera_model` 的 PyTorch 导入，离线核验分为三档环境：

1. **纯 NumPy（Python 3.11 + `numpy`，无需 PyTorch、比赛媒体或任何模型权重）：** `examples/analyze.py` 按每个已解压节目 `results/` 目录内已验证的绑定与定义按包读取——不凭文件名、运动员、`schema.research_scope` 或出现 `*_screen` 列推断取数方式，且官网完整模型分析与严格科研取数保持分开。工具自动识别并校验三种有效科研数据包：（a）通过 `schema.research` 或 `schema.research_scope` 绑定的逐量 `use_*` 表（核验 `pose.npz`、`research_selection.csv` 与 `validation/selection.json`），仅在 `use_<量> == 1` 时返回配套列研究值、未开放时返回 `null` 及 `why_<量>`，并沿用 `interval_evidence` 适用规则；（b）通过 `validation/research_usage.json` 绑定的数据包（核验节目、版本及 `pose.npz`、`research_selection.csv`、`validation/selection.json`、`validation/research_{values,runs,events}.csv` 六项摘要），按原生 `u` 读取 `validation/research_values.csv` 并仅在 `map_value_to_screen` 对应标记为 `1` 且非空时返回值，保留连续段与完整覆盖事件各自语义而不新增统计；（c）`screened_tables_v2` 筛选表数据包（`schema.research_scope.format = "screened_tables_v2"`，如 `dzepka-sofiia-chongqing-2026-fs`，须结合 `validation/selection.json` 的 `filtered_capture_columns`、`filtered_skate_columns` 共同识别），核验 `pose.npz`、`research_selection.csv`、`validation/selection.json`、`capture.csv`、`skates.csv`、`source_frames.csv`、`cameras.csv` 七项摘要及原生采样号 `u`，依据 `research_selection.csv` 的 `*_screen`、`*_state`、`*_why` 核准对应筛选组（区分逐侧与共用筛选组）后，从 `capture.csv` 或分左右脚的 `skates.csv` 读取指定字段——即使原始表中存在数值，筛选标记为 `0` 时科研值仍须返回 `null`。对绑定缺失、冲突或篡改显式拒绝而不退回旧示意掩码或原始诊断表，并将完整模型回放诊断显式隔离。80 条合成刀痕检验（`python -c "from tests.arc_numeric import synthetic; synthetic()"`）及 `examples/blade_arcs.py`（针对含 `blade_proposals.npz` 的单节目 `film` / `ice.arcs` 导出）同样仅需 `numpy`。
2. **轻量命令行与导出核验环境（`requirements-export.txt`，无需 PyTorch）：** `python run.py --help` 与 `python run.py batch --help` 在注册 `ice.batch.cli` 时会导入 `numpy` 与 `cv2`。运行命令行帮助检查、读取官网研究 ZIP 解压目录（`<unzipped>/results`，如 `jin-shuxian-ankara-2026-sp` 版本 `2e2e64dde820`），并在可写副本上执行 `run.py verify`（写出 `results/validation/invariants.json`，全量核验数组、CSV 表、相机重投影、研究筛选与数值表防误配绑定、可选 `steps.approved_footwork_table` 指向的 `footwork/events.json` 及含 `Tracked athlete` 父节点动画变换的 C3D/TRC/GLB），可创建 `.env-export`。首次安装可使用本地包镜像。

```powershell
py -3.11 -m venv .env-export
$P_EXP = ".\.env-export\Scripts\python.exe"
& $P_EXP -m pip install -r requirements-export.txt
& $P_EXP run.py --help
& $P_EXP run.py batch --help
& $P_EXP -c "from tests.arc_numeric import synthetic; synthetic()"
& $P_EXP examples/analyze.py --results <unzipped>/results --frame 450
& $P_EXP examples/analyze.py --results <unzipped>/results --frame 5748 --json f5748.json
# 原生采样号单点查询（如 dzepka-sofiia-chongqing-2026-fs）与区间查询（仅 screened_tables_v2 支持）
& $P_EXP examples/analyze.py --results <unzipped>/results --u 2800
& $P_EXP examples/analyze.py --results <unzipped>/results --interval <FIELD> <FIRST_U> <LAST_U>
& $P_EXP examples/analyze.py --results <unzipped>/results --interval <SKATE_FIELD> <FIRST_U> <LAST_U> --side L
& $P_EXP run.py verify <unzipped_copy>
```

`<unzipped>` 是官网研究包解压目录（内含 `results/`）或本地已构建节目目录；调用 `run.py verify` 时请指向临时可写副本 `<unzipped_copy>` 以免向原解压目录写入校验结果。省略 `--results` 时，`examples/analyze.py` 读取仓库根目录下的 `results/`（仅在根目录自身构建过项目时存在）。取数须按所在数据包自身的绑定与时钟执行：`--frame` 指交付片零基帧号 `f`（按导出时钟映射 `f → j → u`），`--time` 按交付片 PTS 秒数定位（再映射 `f → j → u`），`--u` 指原生采样号 `u`（直接在采集网格查询）。网页回放序号、节目计时、固定帧率比例或相邻行均不可直接替代上述三个参数。在 `jin-shuxian-ankara-2026-sp`（`2e2e64dde820`）上，`--frame 450` 映射到 `u=450`（`velocity` 与 `R_knee` 开放可用，`L_knee` 返回 `null` 及 `why=["control"]`）；`--frame 5748` 映射到 `u=5753`（`velocity` 与 `R_knee` 均返回 `null`，原始回放模型读数单独隔离在 `diagnostics.sample_raw_model`）。以 `dzepka-sofiia-chongqing-2026-fs`（`3bfd805ebc7e`，`screened_tables_v2`）作可复现的 `--u` 单点示例：`--u 2800` 直接读取原生采样 `u=2800`（对应 `f=3360`），返回经核准的 `capture.csv` 字段（如 `speed_mps`）和分侧 `skates.csv` 字段（如左脚 `roll_out_deg`），未放行字段（如右脚 `roll_out_deg`）返回 `null`；凡筛选标记为 `0` 的样本，即使 `capture.csv`、`skates.csv` 或 `diagnostics.sample_raw_model` 中存在原始数值，科研输出仍返回 `null`（各采样号及放行状态仅对应具体数据包，并非跨节目通用规则）。仅对支持的 `screened_tables_v2` 数据包，可用 `--interval FIELD FIRST_U LAST_U` 查询原生采样含首尾闭区间 `[FIRST_U, LAST_U]` 内的数值统计：未加 `--side` 时 `FIELD` 取自 `filtered_capture_columns`，冰刀字段取自 `filtered_skate_columns` 并按需加 `--side L` 或 `--side R`；仅支持数值字段（`support`、`phase`、`L_edge`、`R_edge`、`edge` 等类别列会拒绝），且要求首尾及中间全部样本同属一个镜头并全部有效，只要含任一禁取样本或跨镜头即整段拒绝，禁止剔除禁取点后继续计算。仅含基线示意掩码列且不带任何研究绑定或 `validation/research_*.{json,csv}` 的真正旧格式 `results/` 会返回 `research.available = false` 并说明限制；凡含研究筛选/数值产物但绑定缺失、冲突或被篡改的数据包均会被明确拒绝。切勿用原始 `pose.npz`、`capture.csv`、`skates.csv`、`velocity_screen`、`*_glide_screen`、`0` 或相邻帧补作有效研究值，也切勿据全片诊断推算用刃比例、滑移或力。对含 `blade_proposals.npz` 的单节目 `film` 构建，可另行运行 `& $P_EXP examples/blade_arcs.py --results <job>/results --out my_arcs`，或在 `<job>` 内运行 `& $P_EXP -m tests.arc_numeric` 复核 `./results/blade_arcs.csv`。`run.py verify <unzipped_copy>` 在副本内调用 `tests.dataset --require-c3d`（若绑定缺失或误配他版筛选表、数值表、`capture.csv` / `skates.csv` 或核准步法表会直接拒绝）；同一 `.env-export` 环境可另行运行 `& $P_EXP -m tests.scene`，或在未经改写的目录中用 `& $P_EXP -m tests.repeat ..\Rebuilt --frozen --out work\repeat_export.json` 比较两个已导出的项目目录。

> **公开数据包的离线复核边界：** `examples/analyze.py` 与 `run.py verify` 无需 `input.mp4`、`result_binding_ref.json`、`work/` 缓存、PyTorch 或任何模型权重即可离线复核整套 `results/` 导出契约。冻结重导出（`run.py refresh`）需要 `work/` 求解状态与 PyTorch；从视频求解需要合法取得的比赛原片、`model-lock.json` 列出的 13 项第三方模型及外置 `weights/blade_full_{124,329,647}.pt`；复现已发布节目成品还依赖该场馆相机标定、同人同期身体与装备档案、本片首尾续接与逐量排除审查以及网站侧中立人偶显示转换器。

3. **单元测试、合成相机标定检验与冻结重导出 `refresh`（需 PyTorch，复用第 3 节 `.env-fit`）：** `ice/camera_model.py` 在顶层导入 `torch` 以提供统一可微投影接口，因此单元测试套件（`unittest discover`）、合成相机标定检验（`tests.planar`、`tests.radial`）以及 `run.py refresh`（导入链 `ice.export → ice.kinematics → ice.cameras → ice.camera_model`）均需要 PyTorch，即使在无媒体、无模型权重的纯 CPU 离线环境下也是如此。可直接复用第 3 节已验证的完整环境 `.env-fit`（`PyTorch + requirements-full.txt`）：

```powershell
$P = ".\.env-fit\Scripts\python.exe"
& $P -m unittest discover
& $P -m tests.planar
& $P -m tests.radial
& $P run.py refresh <project>
```

`refresh` 从冻结状态重新导出，不调用任何神经网络权重：读取冻结的姿态、相机、手部、轮廓、观测与对照状态，重建指标、TRC、C3D、GLB、浏览器数据和 HTML 报告。它需要 `<project>/work/` 中的求解状态。`library/` 中的已发布镜像不含求解缓存，只能用 `verify` 校验。部分已完成的独立核查以 JSON 保存在项目的 `results/` 中。`refresh` 不重新训练模型，也不自动打印 PDF。冻结数值重导出与视频从头推理是两个不同的试验：前者检查导出一致性，后者还受 GPU、数值库、执行顺序、批尺寸和优化路径影响。

## 3　准备从视频计算的环境

完整推理在 Windows、Python 3.11 和单块 16 GB NVIDIA 显卡（RTX 5070 Ti）上测试过。推荐 CUDA 显卡。下列组合先装 CUDA 12.8 版 PyTorch 和 torchvision，再装同一环境的其他依赖。`onnxruntime-gpu` 也提供 CPU 执行路径。参考节目的流程默认使用 ONNX CPU，PyTorch 使用 CUDA。全套纯 CPU 性能和可行性没有验证。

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

- `fetch` 从 `ice/fetch.py` 列出的公开来源下载，带断点续传、固定摘要核对，并提取固定版本的源码归档。[model-lock.json](../model-lock.json) 记录 13 项，共约 6.606 GB，含仓库 `replay/` 下已跟踪的 Three.js 文件及其许可文本。`check` 只做本地核对。若已通过其他获准途径取得对应文件，放到所列相对路径后执行同样的校验。模型条款与来源见 [NOTICES.md](NOTICES.md)。
- 选做的 `tests.dependencies --fresh` 在临时空缓存中分别加载人体、轮廓、跟踪与刀端模型，发现 Python 尝试建立网络连接会中断。大文件续传不顺利时，可用 `& $P -m ice.parts hmr`、`& $P -m ice.parts vit` 或 `& $P -m ice.parts sam` 分块取得同一文件，然后重新执行 `fetch` 和 `check`。
- 推理程序以项目为工作目录，`ICE_ASSET_HOME` 指向代码目录。`run.py` 自动设置导入路径及 Hugging Face 离线模式。视频、帧缓存、标注和估计均在本机处理。每个节目使用独立目录。
- 参考节目不含额外扰动的整段复算目录实测约 4.63 GB，计时阶段约 4,722 秒。预留额外磁盘给虚拟环境、安装缓存、第三方模型与试验版本。开启 `--stress`、重新训练、增加相机或处理更长节目都会增加耗时和占用。
- 仓库不分发 `weights/`，未在 `model-lock.json` 中提供下载链接或 SHA-256 锁定，本版本亦不就其作出公开分发授权承诺。未指定 `--retrain` 时，`film`、`solve`、`batch` 及场馆微调（`ice.batch.adapt`、`ice.batch.pool`、`ice.batch.boots`）均依赖 `weights/blade_full_124.pt`、`weights/blade_full_329.pt` 和 `weights/blade_full_647.pt`（对应 `ice/blade.py:EdgeNet`，纯随机初始化，不含第三方预训练主干）。源码中已核实的两种本地训练路径为：（1）若使用者自行合法持有完全相同的参考节目原切片（第 4 节），运行 `run.py film .\input.mp4 .\jobs\example --retrain` 会用仓库已跟踪的 888 条 `annotations/blades.json` 标注依次执行 `ice.blade train 124 165 full 24`、`647 175 full 32` 与 `329 180 full 24`，在 `jobs/example/weights/` 生成三份权重，复制到仓库根 `weights/` 后即可供其他节目调用；（2）在自建的已初始化项目中准备好 `work/time.npz` 与同格式的 `annotations/blades.json` 后，可直接运行 `python -m ice.blade train <seed> <epochs> full <width>` 在自有素材上训练。缺少未分发的参考原切片时，干净检出环境无法原样验证参考权重的复算。

## 4　复算参考节目

参考节目是 2026 年重庆站的一套青年组短节目，采用原有的单节目 `film` 流程处理。复算需要完全相同的切片（SHA-256 `252f213a0aa3189f5b6df93698f63194588c4b641b41fd4d7e7d1dfc1dd199a4`），须由用户自行取得。下列命令中的 `.\input.mp4` 即其存放路径。

```powershell
& $P run.py film .\input.mp4 .\jobs\example --batch 8 --stress
& $P run.py verify .\jobs\example
```

`film` 校对切片的 SHA-256，拒绝其他文件。它把参考节目的测量控制与复核数据（`program.json`、`control.json`、`annotations/`）复制到项目中，按专用多镜头配准流程运行。`--stress` 加做参数扰动、等预算对照以及可用的起落边界重算。省略该选项可缩短运行，仍生成基础数据、初步敏感性检查和回放。`--retrain` 仅适用于参考节目，用参考节目的刀端标注重新训练三个检测器。未指定时复用已有刀端权重（见第 3 节）。`--onnx-gpu` 会尝试额外的 GPU 推理路径，实际是否启用取决于执行提供程序。

结果在 `jobs/example/replay/index.html` 与 `jobs/example/results/analysis.html`。原始解码帧和神经网络缓存位于该任务的 `work`。`logs` 下每个阶段单独保存日志。若中途停止，保持同样参数，执行以下命令继续。不要重新执行 `film` 覆盖原目录。

```powershell
& $P run.py solve .\jobs\example --batch 8 --stress
```

进度文件 `work/progress.json` 保存输入摘要、顺序及完成状态。变更批尺寸会使求解器从第一个不同的阶段继续。变更源视频、标定、标注、模型、代码算法时请新建目录，防止前后不一致。复算不包含参考节目的浏览器测试、独立重跑和 720p 对照。这些附加试验的复现命令见第 6 节。

## 5　处理另一个节目

通用流程面向单人、连续正常速度、方形像素、横屏 16∶9 的 MP4，至少 100 个有效采样，有效采样约 23–31 Hz 或 50 Hz。分析统一映射到 1,920 × 1,080。建议保留原始 PTS 和音轨。可变速回放、混剪、插帧、竖屏、双人互相遮挡、遮幅及其他采样率需另外处理。若重编码，请保留原始文件和逐帧映射，避免把回放速度或人造帧当作拍摄时钟。

在 `work/cadence.json` 核对全片重复周期、分窗诊断、相邻差分和 PTS 间距。50 fps 源若没有稳定的重复证据则保留全部 50 Hz 观测。静止画面和孤立的近似帧不会触发全片抽帧。若全片与局部诊断不符，先检查原片，按实际拍摄时钟分段处理，避免把混合采样率硬套在一条等距时间轴上。多赛事、各节目独立带音轨的来源及全帧验证见[离线库流程](../ice/batch/README.zh-CN.md)。

```powershell
& $P run.py init .\OTHER.mp4 .\jobs\other
```

初始化会复制视频，保存校验值、解码缓存、去重索引与候选镜头，生成 `jobs/other/program.json` 和离线标定编辑器 `jobs/other/review/controls.html`。相机标定决定米制恢复能否成立。没有可靠尺寸或地标时，请把结果标为条件估计。

1. 用浏览器打开编辑器，可载入已有的 `program.json` 继续。核对切镜、录像范围和 `dimensions`，依次为长、宽、圆角半径，单位米。初始值 60、30、8.5 是占位先验。镜头范围 `[a,b)` 按原片帧号，需连续覆盖整片，起始帧自身不能是重复帧。`id` 使用 1–24 位字母、数字、下划线或连字符。给不同段取不同名。相机静止和移动的区间请分开。
2. 选择镜头类型及有效标定帧。在编辑器右侧输入已知的场地 `X,Y,Z`，再点对应影像。滚轮缩放，右键平移。存储格式为 `[X_m,Y_m,Z_m,u_px,v_px]`，像素基于分析画幅。以场地中心为原点，冰面 Z=0。尽量分布到画面各处，使用确知尺寸、纹理交点或围板特征。不能把自己凭经验猜测的冰印位置当作实测值。
3. 已知等效焦距时至少需要 4 个非共线点，未知焦距至少 6 个。尽量用更多地标和不同高度。只有冰面点时可在主点居中、方形像素、已知或假定径向畸变且透视充分的条件下估计焦距。近正视、窄视角或点分布过于集中会退化。此时可补充已知 `center`、`focal_px`、非共面点或选择更好的控制帧。焦距以 1920 像素宽的画面为准。
   - 有可靠径向系数时建议填入 `k`。未填时默认固定为 0。若畸变未知且控制点至少 8 个，覆盖中心和边角，可以勾选「同时估计本帧径向畸变」或设置 `"estimate_k": true`。在预检页检查系数和位置、焦距的局部灵敏度。参数退化、超界或局部灵敏度过大时会拒绝。测点集中在相近半径的圆周上时，增大测点的径向跨度比重复同一圈更有效。
4. 如果已有完整相机外参和内参，可以删除该帧的 `points`，直接指定 `center`、`angles_deg`、`focal_px` 和可选的 `k`。角度依次是水平转向、向下俯仰和画面横滚，采用 `ice/ptz.py` 的 `basis` 约定。每帧参数会覆盖镜头级默认值。`acquisition_offset` 默认 0，以有效采样为单位，最大绝对值为 0.24 秒对应的采样数（四舍五入，至少可填 ±6），25 Hz 时 ±6，50 Hz 时 ±12。只在切口有可核实的时延证据时更改。逐镜头首帧偏移与镜内特殊步长 `acquisition_steps` 的组合见[拍摄时钟](../ice/batch/README.zh-CN.md#capture-clock)。
5. 「保存 program.json」会生成本地下载文件。将校对过的版本放回 `jobs/other/program.json`。初始化时的空测点帧需要填好或移除。机位已知时，也可直接编辑 JSON。`appearance.white_boots` 和 `appearance.dark_hair` 是可选外观提示，默认为假。只有原片支持这些假设时再启用。

| `type` | 适用镜头 | 约束 |
|---|---|---|
| `static` | 固定机位且无转动或变焦 | 一次标定，整段共用 |
| `ptz` | 相机中心固定，云台和焦距可变 | 以静态背景特征连接控制帧，转动快、快速变焦和背景纹理少处增加控制帧 |
| `moving` | 相机中心在移动 | 首尾都有控制帧，默认最多间隔 0.24 秒，25 Hz 为 6 个间隔，50 Hz 为 12 个间隔。靠相邻控制插值 |
| `floor` | 移动镜头且冰面有纹理 | 首尾都需控制帧，默认最多间隔 2.4 秒，25 Hz 为 60 个间隔，50 Hz 为 120 个间隔。联合跟踪地面纹理。`floor_region` 可以 `[左,上,右,下]` 限制搜索框 |
| `closeup` | 没有可靠场地线索的特写 | 放弃米制定位。整片至少应有一个已标定镜头 |

```powershell
& $P run.py calibrate .\jobs\other
```

检查 `jobs/other/review/preflight.html`、`preflight.json` 里的场地投影、控制点残差、相机位置、焦距和条件敏感性。建议另留一组测点不参与求解，避免控制点本身贴合但场地整体偏移。检查首尾和快速变焦处。重复编辑、校准不会运行完整网络。正式计算前定好输入。

```powershell
& $P run.py solve .\jobs\other --batch 4
& $P run.py verify .\jobs\other
```

检查结果的 `replay/index.html`。先在转播视角观察地面网格，再叠加肩髋、靴刀与轮廓。聚焦快速转体、双足交叉和切镜。若一整段人体尺度漂移，先核查镜头与控制点。新节目默认不载入参考节目的动作、字幕、接冰、抓握或检查点。可参照 `annotations/review.json` 的格式，在独立任务的 `annotations` 目录添加针对新片 SHA-256 的复核信息。请在运行 `solve` 之前完成，并保留一份无复核版本作对照。新增记录中的帧号都相对于新视频。

对端点、用刃和解剖侧别须重新抽查。用参考节目训练的三套刀端权重可能偏向参考节目的鞋型、画面色彩和摄影风格。新服装、肤色、靴色和拍摄条件下没有跨选手的定量保证。单机位外部标定、研究所需的身体尺寸和同步验证需按新的研究条件另行建立。

## 6　参考节目的附加试验

以下命令在参考节目项目目录的**可写副本**中执行，路径可自行替换。命令按 `run.py`、`tests/` 与参考节目的 `input.mp4`、`work/`、`results/` 位于同一工作目录的布局书写，请按实际布局调整路径。两个短片测试需要该目录根部的参考节目相机、时间与姿态数据，使用系统的 FFmpeg 和第 3 节环境。测试只重编码参考节目切片。两段的控制帧来自全片已估计的相机，用以检验程序移植，不能验证独立的新比赛。

### 从头复算与移除动作复核

```powershell
& $P run.py film .\input.mp4 .\jobs\repeat --batch 8
& $P -m tests.repeat .\jobs\repeat --out work\repeatability.json
& $P -m tests.unreviewed .\jobs\repeat .\jobs\unreviewed --batch 8 --publish
& $P run.py refresh .\jobs\repeat
```

`tests.unreviewed` 需要刚完成全流程推理的 `jobs/repeat` 中的神经网络缓存。`--publish` 的作用是将无动作复核的比较数据写入**指定本地源项目**的 `results/automatic`，不向外部发送。比较以这个新项目为基准，与此前的冻结结果间可能有数值差异。

### 单镜头 720p 跳跃

```powershell
ffmpeg -hide_banner -loglevel error -ss 36 -i input.mp4 -vframes 300 -an -vf scale=1280:720:flags=lanczos -pix_fmt yuv420p -c:v libx264 -crf 15 -preset fast -r 30 -movflags +faststart -n work/segment.mp4
& $P run.py init work/segment.mp4 jobs/clip
& $P -m tests.clip make jobs/clip
& $P run.py calibrate jobs/clip
& $P run.py solve jobs/clip --batch 8
& $P -m tests.clip compare jobs/clip
```

从 36 s 开始，4 个控制帧，其余留出。`tests.clip make` 生成模拟控制点和已知相机位置。通用流程独立检测到与 #1233–1249 对应的 0.52 s 腾空。测试不会传入动作名称。

### 只给冰面测点的标定试验

保留上一节生成的 `work/segment.mp4`，另开一个空目录。试验用全片标定投出四组已知坐标，每组各 24 个共面点，并在分析画幅的两个像素坐标上各加标准差 0.5 px 的模拟噪声。不给相机位置、朝向、焦距、畸变或动作信息。程序自行估计这些相机参数。

```powershell
& $P run.py init work/segment.mp4 jobs/flat
& $P -m tests.flatclip setup jobs/flat
& $P run.py calibrate jobs/flat
& $P run.py solve jobs/flat --batch 6 --stress
& $P -m tests.flatclip compare jobs/flat
```

所报告的这次运行在另行检出的干净仓库中完成标定和求解，模拟测点及最后对照在参考节目项目目录中生成。其余 246 个有效画面中，将同一组三维关节投到两套相机，像面差中位数 1.05 px。重新求出的身体中心相差中位数 1.59 cm，速率差中位数 0.024 m/s。250 个时刻中有 3 个支撑判断不同，仍检出全片 #1233–1249 的 0.52 秒腾空。`results/validation/flatclip.json` 提供明细。相机控制点由主解模拟，这一试验检验复用流程和一致性，不能验证实地精度。

`tests.radial` 用 36 个模拟相机分别测试有无径向畸变的场景。每个机位另留 32 个不在冰面上的检验点。以各机位检验点像差中位数再取中位数，有畸变时，将系数固定为零得到 4.80 px，联合估计得到 0.27 px。无畸变时相应为 0.26 和 0.28 px。控制点覆盖不足时，不宜盲目增加未知参数。见 `results/validation/radial_calibration.json`。

### 含切镜的 720p 结尾

```powershell
ffmpeg -hide_banner -loglevel error -ss 154 -i input.mp4 -an -vf "select='not(eq(mod(n\,6)\,4))',setpts=N/(25*TB),scale=1280:720:flags=lanczos" -c:v libx264 -pix_fmt yuv420p -preset fast -crf 16 -r 25 -movflags +faststart -n work/spin_test.mp4
& $P run.py init work/spin_test.mp4 jobs/ending
& $P -m tests.overhead setup jobs/ending
& $P run.py calibrate jobs/ending
& $P run.py solve jobs/ending --batch 4
& $P -m tests.overhead compare jobs/ending
```

这个 FFmpeg 滤镜只适用于参考节目切片从指定位置起的重复相位。程序给固定中心镜头 5 个、移动俯拍镜头 6 个已知标定帧，并保留切镜时延假设。独立检测的末段旋转首末帧与主解一致，局部深度仍可显著分歧。

下面的两个命令会更新当前副本中的 `results/variants.npz` 以及展示结果。另存一份未改动的先前输出，可比较平台和批大小差异。

```powershell
& $P -m tests.collate --root . --repeat jobs/repeat --short jobs/clip --mixed jobs/ending
& $P run.py refresh .
```

### 分开求解切镜两侧

在参考节目项目目录的可写副本中运行。使用全片冻结的相机标定和场地坐标，按去重时钟选择四个互不交叠的片段。单段仅含一个机位。切镜前的最后两幅与切镜后的最初两幅假定对应。训练集移除四段及外侧约一秒的刀靴局部。程序重新训练三套刀端网络，分别运行四次从检测到轨迹导出的单机位求解。需要 FFmpeg、完整推理环境、参考节目切片和单独试验目录。

```powershell
& $P -m tests.crossview jobs/cross --batch 6
& $P -m ice.crossview --collect jobs/cross
& $P run.py refresh .
```

第一条命令可以复用相同设置下已完成的阶段。第二条在求解结束后才读取配对标记，并替换当前副本的切镜检验状态和输出。仅从冻结数据重新生成图表时可直接使用第三条。试验视频以无损方式写入，供本机解码求解。不要用无损编码的试验片段替换回放目录对应的节目视频。

### 浏览器、数据与图形验证

另装 QA 依赖，使用本机安装的 Chrome、Edge。报告测试会生成 PDF，系统有 Poppler 时同时生成检查图。`tests.playback --full` 逐帧定位可能需数分钟。浏览器验证使用独立临时配置，对本地内容运行，不连接个人浏览器会话。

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

`tests.variants`、`tests.crossview_ui`、`tests.boundary`、`tests.fallback` 和 `tests.view_sync` 主要为参考节目及相应扩展设计。新项目可替换为 `& $P -m tests.controls --folder jobs/other/replay --out jobs/other/work/controls.json` 与 `& $P -m tests.report --root jobs/other --skip-print`。做过 `--stress` 且有 `refits.npz` 时，也可运行 `& $P -m tests.refits --root jobs/other` 与 `& $P -m tests.stability --root jobs/other`。冰刀弧线的通用浏览器检查使用 `& $P -m tests.arcs_ui --root jobs/other --smoke`。通用控制点编辑器用 `& $P -m tests.anchor_editor jobs/other`。动画独立检查使用 Node.js 及本地的标准加载器。选择性重新生成预览还需要 FFmpeg。

```powershell
npm.cmd install --prefix .\work\glcheck --no-audit --no-fund --ignore-scripts gltf-validator@2.0.0-dev.3.10 three@0.160.1
node tests/gltf_check.cjs
& $P -m tests.gltf_render
& $P -m tests.preview --output output/preview-new.mp4
& $P -m ice.movie --output output/full-replay-new.mp4
```

### 生成全长对照视频

`ice.movie` 调用已生成的本机回放，使用 Chrome 绘制画面，PyAV 编码 H.264，最后由 FFmpeg 复制原音轨。分析与生成视频相互独立。参考节目切片从零时刻开始，输出逐帧沿用展示时间戳。对于由其他软件拼接或含非零起始时间的文件，请在项目初始化前先确认时间基和声画同步。

- 试画数帧可运行 `& $P -m ice.movie --stills 135 866 1452 2705 5101`。图片与每帧校验值存入项目的 `tmp/render-…` 目录。全长渲染需额外预留约 2 GB 临时空间，具体占用取决于画面内容和帧数。
- 重复运行相同命令会检查视频、回放资源和已有画面，续做未完成的帧。可分别使用 `--render-only` 和 `--encode-only`。验证通过后才把临时视频替换到输出位置，并写入 `work/movie_checks.json`。核对内容包括逐帧展示时刻、虚拟机位取景范围、抽样画面与音频包。
- 其他项目可传入 `--folder jobs/other --output jobs/other/output/full-replay.mp4`。输出路径以当前工作目录为基准，请与输入文件分开。绘制需要 WebGL 和可逐帧定位的本地浏览器。

## 7　故障排查

- **没有节目视频或停在画面加载**　检查 `replay` 上一级的 `input.mp4` 是否正确，或在页面的选择文件按钮载入同一份文件。推荐桌面 Chrome 或 Edge。切勿对同一组估计替换帧数、PTS 或裁切不同的文件。
- **焦距、位置不稳**　优先复查坐标单位、像素画幅、镜头切点和控制点分布。检查冰面纹理是否被广告、选手或高光遮挡。若相机平移，不能沿用固定中心的 `ptz` 条件。
- **模型下载或摘要不一致**　先按 `model-lock.json` 核实来源和权限。不要忽略摘要检查。更换权重等于改变测量系统，请在独立任务中重新验证。固定链接也可能失效或变更访问方式。
- **显存不足或运行中断**　关闭不相关的 GPU 任务，缩小 `--batch`，保持其他输入不变继续 `solve`。查看首个失败阶段的 `logs`。`--batch` 只影响支持该参数的神经网络批处理。全片优化的内存需求仍随样本数增长。
- **视频有大量近景或连续回放**　标为 `closeup` 的部分不导出可靠场地坐标。优先按原始拍摄顺序分段，分别核实时钟。不同运动员、重复播放或剪辑前后请勿拼接为同一物理轨迹。
- **没有真实尺度**　保存所用先验和无法独立验证的内容。可先使用画面坐标、技术片段检索和相对时序。仅当场地、相机与时间获得充分标定后，才讨论绝对米制精度。
