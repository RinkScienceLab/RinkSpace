# RinkSpace

[English](README.md) · **简体中文**

RinkSpace 是 RinkScience Lab 维护的开源三维重建引擎。它从普通的单路花样滑冰电视转播中估计冰场、转播相机、选手身体（25 个身体点与 42 个手部点）和双脚冰刀，并派生路程、速度、腾空时间、转体和刀向等描述性运动学读数。已发布的节目分析见 [rinksciencelab.org](https://rinksciencelab.org)，本开源仓库随金书贤安卡拉 2026 短节目首发配套公开。

> [!IMPORTANT]
> 所有米制读数都是基于单路转播画面的条件估计。场馆未经实地测绘，没有同步多机位真值，沿每台相机视线方向的纵深是约束最弱的方向。读数用于研究和观赛参考，只描述运动，绝不替代 ISU 裁判判罚，包括周数、用刃、定级和执行分（GOE）。

## 项目沿革

RinkSpace 始于 2026 年 9 月。我们最初以花样滑冰青年大奖赛安卡拉站的转播画面为素材，研究如何从不断切换的镜头中重建冰场、相机和选手的三维运动。10 月，我们在 GitHub 上公开了项目代码。12 月 4 日，冈田芽依在安卡拉站的短节目成为我们上线的首套公开三维回放。随后几周，我们陆续发布了更多节目和[运动学报告复算工具](https://github.com/gsbetablocker/RinkSpace/blob/55cf692ab27c760ba34d1da77a63d5b48d8c4451/docs/REPRODUCE.md)。

2026 年 12 月下旬，我们开始开发第二代重建引擎，进一步支持跨节目、跨赛事的三维重建与运动学分析。12 月 30 日，项目迁至 RinkScience Lab，新引擎在本仓库正式开源。[原仓库](https://github.com/gsbetablocker/RinkSpace)保留了第一代引擎的源代码、开发历史和早期节目数据，供查阅与复现。

## 仓库包含什么

| 包含 | 不包含 |
|---|---|
| 原创源代码（`run.py`、`ice/`）、离线回放模板（`replay/`）、测试（`tests/`）、读取示例（`examples/`） | 比赛转播视频或音频、切片、抽帧和截图 |
| 外部模型哈希锁定清单（`model-lock.json`）和固定版本的 Python 依赖清单（`requirements-*.txt`） | 第三方预训练权重和上游源码归档（在本机下载到 `models/`） |
| 一套参考节目的跟踪输入：相机配置（`program.json`）、测量控制（`control.json`）、复核与刀端标注（`annotations/`） | 本地训练的刀端检测权重（`weights/blade_full_*.pt`）及场馆微调权重 |
| 中英双语文档（`docs/`、`ice/batch/README.zh-CN.md`） | 私有选手/场馆档案、节目发布锁以及生成的节目库与结果（`library/`、`results/`、`output/`、`archive/`、`work/`） |

引擎在本机处理视频。节目媒体只以命令行路径传入管线，不写入节目库。使用者须以合法途径取得所处理的视频，并尊重转播方和运动员的相关权利。

> [!NOTE]
> 单套节目的标定与动作重建仍在持续研究与迭代中。本仓库仅陈述和提供当前候选已验证具备的引擎能力；在缺少对应节目的原始媒体、相机与实体绑定档案、发布锁及自训刀端权重时，仅凭仓库默认命令不能直接复现某套已发布或后续修订的节目成品。

## 引擎如何工作

```mermaid
flowchart LR
    A["转播切片"] --> B["时钟 f → j → u"]
    B --> C["镜头分类与统一相机模型"]
    C --> D["图像证据：人框、关键点、轮廓、刀端"]
    D --> E["整套节目拟合：同人身体、双手、独立鞋刀"]
    E --> F["导出：pose.npz、CSV、GLB、TRC、C3D"]
    F --> G["纯数据验收与节目库索引"]
```

- **三级时钟与跨镜头曝光追踪（`ice/timeline.py`、`ice/clocking.py`）。** 显示帧 `f`（容器 PTS，含转播重复画面）经 `source_to_view[f]` 映射到去重物理曝光 `j`，再经 `view_to_capture[j]` 映射到等距采集时刻 `u`。原生 50 fps 片源按 50 Hz（20 ms）求解，每 6 帧含 1 个重复帧的 30 fps 片源按 25 Hz（40 ms）求解。切镜重叠处完整保留同一 `u` 关联的全部 `ExposureRecord`（`Clock.exposures_for_u(u)`）；缺失曝光的采集时刻以显式哨兵值 `primary_source[u] == -1` 标记，并由 `safe_index` 阻断负索引误读末帧。回放始终按原片 PTS 定位。
- **场馆标定与统一相机模型（`ice/camera_model.py`、`ice/batch/`）。** 同一场馆的节目共用圆角冰场、围板上沿标高和相机标定。`CameraModel` 在同一套 NumPy 与 PyTorch 可微接口下支持三类转播相机：固定光心云台（`legacy_ptz`）、逐曝光光心/旋转加偏心主点与二阶径向畸变并区分冰面接触 `ice_xy` 与冰下印刷折射 `backproject_print` 的场馆相机（`chongqing_sp26`，且显式拦截场边诊断机位进入单目人体拟合），以及带逐行读出时延 `dt` 与单次 `dt * velocity` 运动补偿的卷帘快门相机（`ankara_zf6pub`）。赛事公告中的 60 × 30 米名义尺寸仅作先验，平差后的尺寸仍是条件估计。
- **同人同期身体一致性与鞋刀装备解耦（`ice/binding.py`、`ice/rig.py`）。** 人体比例（`body_scale`、`segments_m`）与冰靴冰刀几何（`gear_scale`、`gear_m`、`boot_dimensions_m`、`boot_sections_m`）完全分离。多套节目可共享分节骨长池（`annotations/segment_pool.json`），或通过 `ice-project.json` 的 `entity_binding` 显式绑定实体档案（`rinkscience.entity_binding/1.1`）：求解器以精确可微正向运动学固定同人同期的刚性体段长度（保留肩带、骨盆三维朝向以及脊柱、颈部生理活动度），独立绑定鞋刀几何（禁止回退为体型比例缩放，并阻止已建档选手无绑定隐式重估），隔离服装与靴面外观，并在中间缓存与 `results/result_binding_ref.json` 中写入加密溯源摘要。
- **实测样本、模型推断与研究取数边界。** 特写续接（`capture_flags & 65536`）和缺失曝光补间（`capture_flags & 8192`）的 `camera_count == 0`，仅用于在 `display_window` 内维持连续三维展示（`pose_available`），不进入任何统计。官网完整模型分析与严格科研取数保持分开。`capture_ok & (camera_count > 0)` 只是必要前提，不能单独授权逐量研究取数：`pose.npz`、`capture.csv`、`body.csv`、`skates.csv`、`hands.csv`、`events.json`、`summary.metrics` 与 `motion.*` 属于完整模型重建与回放诊断。公开研究数据包须按已验证的包内绑定与定义区分三种有效格式——不能仅凭文件名、运动员、`schema.research_scope` 或出现 `*_screen` 列推断取数方式：（1）通过 `schema.research` 或 `schema.research_scope` 绑定的逐量 `use_*` 表，按 `research_selection.csv` 各量的 `use_<量> == 1` 读取配套数值列（`0` 时读取 `why_<量>` 并记为空值 `null`，禁止拿原始姿态数组、`velocity_screen`、`*_glide_screen`、`0` 或相邻帧补作有效研究值）。`validation/selection.json` 中的 `interval_evidence` 若为字典，仅在 `use_interval` 为真且 `elapsed_s` 为与采样跨度一致的正有限数值时采用该时长。若为列表，记录只用于定位事件，`use_statistic` 必须为假，`elapsed_s` 不得有值；（2）通过 `validation/research_usage.json` 绑定的数据包，校验节目、版本及运动、筛选表、定义、`research_{values,runs,events}.csv` 六项摘要，按 `u` 读取 `validation/research_values.csv` 并结合 `map_value_to_screen` 仅返回已放行且非空的值，保留连续区间与完整覆盖事件各自用途而不新增汇总统计；（3）采用 `schema.research_scope.format = "screened_tables_v2"` 的筛选表数据包（如 `dzepka-sofiia-chongqing-2026-fs`），须由已验证的包内绑定连同 `validation/selection.json` 中的 `filtered_capture_columns`、`filtered_skate_columns` 共同识别：核验 `pose.npz`、`research_selection.csv`、`validation/selection.json`、`capture.csv`、`skates.csv`、`source_frames.csv`、`cameras.csv` 七项摘要及原生采样号 `u`，按 `research_selection.csv` 的 `*_screen`、`*_state`、`*_why` 核准对应筛选组（区分逐侧与共用筛选组）后，从 `capture.csv` 或分左右脚的 `skates.csv` 读取指定字段——**原始表格中存在数值也可能禁取，未放行（`0`）的科研值须返回 `null`**，禁止用诊断值、相邻帧或 `0` 补齐。绑定缺失、冲突或摘要不符一律拒绝，不退回旧示意掩码或回放诊断。切勿按原片帧序 `f` 直接差分，切勿跨缺口拼接求差，切勿据全片回放诊断计算研究用刃比例、滑移或受力。

详见 [docs/V2.zh-CN.md](docs/V2.zh-CN.md)（v2 与原生绑定规则）、[docs/METHODS.zh-CN.md](docs/METHODS.zh-CN.md)（方法与数据字典）和 [docs/REUSE.zh-CN.md](docs/REUSE.zh-CN.md)（按包读取示例与离线复验）。

## 仓库结构

| 路径 | 用途 |
|---|---|
| `run.py` | 命令行入口：`fetch`、`check`、`init`、`calibrate`、`solve`、`film`、`refresh`、`verify`、`batch …` |
| `ice/` | 解码、时钟、统一相机模型、实体与鞋刀绑定、感知适配、可微人体与冰刀拟合、运动学、导出和报告 |
| `ice/batch/` | 多赛事节目库管线：媒体切片、场馆配准、分阶段求解、验收和索引（[指南](ice/batch/README.zh-CN.md)） |
| `replay/` | 离线浏览器回放模板（Three.js 0.160.1，MIT，随附许可文本） |
| `examples/` | 仅依赖 NumPy 的 `results/` 读取示例：[`analyze.py`](examples/analyze.py)、[`blade_arcs.py`](examples/blade_arcs.py) |
| `tests/` | 单元测试、合成几何测试、数据集与场景核验及可选浏览器测试脚本 |
| `program.json`、`control.json`、`annotations/` | 参考节目的跟踪输入，绑定其切片 SHA-256 |
| `docs/` | 方法、v2 规则、复算指南、第三方声明和已匿名化个体身材明细的基线验收报告 |

## 数据格式

在本地构建的节目库或下载的单套节目数据包中，每套节目的导出位于 `results/`。主要文件如下：

| 文件 | 内容 |
|---|---|
| `pose.npz`、`schema.json` | 全部数组及其轴、单位、枚举、标志位、掩码、`camera_model`、`boot_dimensions_m`、`boot_sections_m`、可选 `entity_binding` 及 `research` / `research_scope` 摘要绑定（适用时含 `research_scope.format = "screened_tables_v2"`；`schema.json` 中 `"version": 2`） |
| `research_selection.csv`、`validation/selection.json` | 逐量研究准入（`use_<量>` / `why_<量>`、`map_value_to_screen` 筛选标记，或 `screened_tables_v2` 下的 `*_screen` / `*_state` / `*_why` 筛选组及 `filtered_capture_columns` / `filtered_skate_columns`）、配套开放数值列（或由 `validation/research_usage.json` 绑定的 `validation/research_{values,runs,events}.csv`，或映射至 `capture.csv` / `skates.csv` 的筛选字段）及对应格式定义的 `interval_evidence` / `complete_same_shot_radius` |
| `summary.json`、`events.json` | 来源与相机元数据、`body_scale`、绑定人体/鞋刀模型（`entity_binding` 或 `body_model` / `gear_scale`）、完整模型诊断汇总、动作窗口及可选核准步法表绑定 `steps.approved_footwork_table`（`footwork/events.json`） |
| `result_binding_ref.json` | 本地构建启用原生实体绑定时写出的溯源清单（`rinkscience.result_binding_ref/1.0`），将身体、鞋刀与外观哈希绑定至 `pose.npz`、`schema.json`、`summary.json` 和 `events.json`（含本机 `results_dir` 路径，保持在公开下载包之外） |
| `source_frames.csv`、`cameras.csv`、`capture.csv` | 分别按 `f`、`j`、`u` 每行一项（完整模型诊断表；在 `screened_tables_v2` 数据包中，`capture.csv` 同时作为 `filtered_capture_columns` 所列字段经 `research_selection.csv` 核准后的取值来源，未放行行对科研仍须作 `null`） |
| `body.csv`、`hands.csv`、`skates.csv` | 身体点、手部点和每只冰刀几何的世界坐标（米，完整模型诊断表；在 `screened_tables_v2` 数据包中，`skates.csv` 的左右脚行同时作为 `filtered_skate_columns` 所列字段经 `research_selection.csv` 核准后的取值来源，未放行行对科研仍须作 `null`） |
| `jumps.csv`、`spins.csv`、`steps.csv`、`glides.csv`、`spin_*.csv` | 完整模型动作与候选表（研究区间请按所在数据包的 `validation/selection.json` 或 `validation/research_{runs,events}.csv` 规则读取，详见 [docs/REUSE.zh-CN.md](docs/REUSE.zh-CN.md) 与 [docs/METHODS.zh-CN.md](docs/METHODS.zh-CN.md)） |
| `motion.glb`、`motion.trc`、`motion.c3d`、`markers.json`、`scene.json` | 供三维与生物力学软件使用的交换文件（仅覆盖展示窗，含展示续接与缺口补间） |
| `validation/` | 研究筛选定义、压刃可辨性、时序灵敏度与数值检查；在本地构建的节目库中，`logs/verification.json` 保存验收记录 |

坐标以米计，采用右手冰场坐标系：原点为冰场几何中心在冰面上的投影，+X 沿长边指向主机位画面右方，+Y 指向主机位远端，+Z 向上。glTF 文件使用 `(X, Z, −Y)`。

针对官网研究 ZIP 解压得到的 `<unzipped>/results` 目录，可直接运行通用 CLI [`examples/analyze.py`](examples/analyze.py)。它会按包内已验证的绑定与定义自动识别并校验全部三种有效科研数据包——逐量 `use_*` 表（`schema.research` / `schema.research_scope`）、`validation/research_usage.json` 配套表以及 `screened_tables_v2` 筛选表（由已验证的 `schema.research_scope` 及 `format = "screened_tables_v2"` 连同 `validation/selection.json` 的 `filtered_capture_columns`、`filtered_skate_columns` 共同识别，如 `dzepka-sofiia-chongqing-2026-fs`）——沿曝光时钟 `f → j → u` 取数，适用于金书贤 `jin-shuxian-ankara-2026-sp`、王一涵 `wang-yihan-chongqing-2026-sp`、Hana Bath `bath-hana-chongqing-2026-fs` 与 Sofiia Dzepka `dzepka-sofiia-chongqing-2026-fs` 等正式研究包。其中 `--frame` 指交付片帧号 `f`，`--time` 按交付片 PTS，`--u` 指原生采样号 `u`（网页回放序号和节目计时均不可直接替代）；`--u` 单点示例及支持格式下的 `--interval` 用法见 [docs/REUSE.zh-CN.md](docs/REUSE.zh-CN.md)。下以首发节目 `jin-shuxian-ankara-2026-sp`、运动版本 `2e2e64dde820` 为例：

```powershell
python examples/analyze.py --results <unzipped>/results --frame 450
python examples/analyze.py --results <unzipped>/results --frame 5748
```

- `--frame 450`（`f=450 → u=450`，`9.00 s`）：`research.sample` 中平面速度（`speed_mps = 0.4736703`）与右膝屈角（`R_knee_deg = 5.3367457`）开放可用，左膝未开放返回空值（`L_knee_deg = null`，`why = ["control"]`）。
- `--frame 5748`（`f=5748 → u=5753`，`pts_s = 114.96 s`，`motion_s = 115.06 s`）：平面速度（`why = ["cut", "window", "shot"]`）与右膝屈角（`why = ["cut", "hidden", "board", "proposals"]`）在 `research.sample` 中均返回 `null`；原始模型数值（`0.6769 m/s`、`26.82°`）仅保留在 `diagnostics.sample_raw_model` 供重建与回放诊断。

手写 Python 最小取数示例（仅需 Python 3.11 和 NumPy——**本例仅适用于金书贤 `jin-shuxian-ankara-2026-sp`（`2e2e64dde820`）的 50 Hz、`schema.research` 及字典式 `interval_evidence`**；王一涵 `wang-yihan-chongqing-2026-sp`（`schema.research_scope`）、Hana Bath `bath-hana-chongqing-2026-fs`（`validation/research_usage.json`）与 Sofiia Dzepka `dzepka-sofiia-chongqing-2026-fs`（`screened_tables_v2`）请直接使用上方通用 CLI [`examples/analyze.py`](examples/analyze.py) 并查阅 [docs/REUSE.zh-CN.md](docs/REUSE.zh-CN.md)）：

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

f = 450                                         # 交付片零基帧号
u = int(v2c[int(s2v[f])])                       # 50 Hz 物理采集时刻（有缺曝光或重叠切镜时 u != f）
row = rows[u]
speed_mps = float(row["speed_mps"]) if row["use_velocity"] == "1" else None
r_knee_deg = float(row["R_knee_deg"]) if row["use_R_knee"] == "1" else None
l_knee_deg = float(row["L_knee_deg"]) if row["use_L_knee"] == "1" else None
intervals = [
    x for x in definitions["interval_evidence"]["departure_return"]
    if x.get("use_interval") is True and x.get("elapsed_s") is not None
]
```

## 离线查看

在本机建好节目库后（`python run.py batch index`），用桌面 Chrome 或 Edge 打开 `library/index.html`，无需服务器。每套节目可选原片与模型并排、投影叠加或自由三维视角；`results/validation/visual/index.html` 提供逐帧对照图板。回放只在使用者自行提供本地视频时播放原片。本仓库与网站均不托管比赛视频。

## 本地核验与复算分级

- **纯 NumPy 读取与合成弧线检验（Python 3.11 + `numpy`，无需媒体、外部模型或自训权重）：**
  - 读取官网研究包解压目录 `<unzipped>/results` 的逐量研究值与隔离诊断：`python examples/analyze.py --results <unzipped>/results --frame 450`（`examples/blade_arcs.py --results <job>/results --out my_arcs` 用于含 `blade_proposals.npz` 的单节目 `film` / `ice.arcs` 导出）
  - 干净检出上的 80 条合成刀痕几何检验：`python -c "from tests.arc_numeric import synthetic; synthetic()"`
- **轻量导出环境命令行与离线验收（`pip install -r requirements-export.txt`，无需 PyTorch）：**
  - 命令行入口帮助检查（`run.py` 注册 `ice.batch.cli` 子命令时导入 `numpy` 与 `cv2`）：`python run.py --help` 与 `python run.py batch --help`
  - 在已构建或已解压项目的可写副本上复核导出数组、表格、相机重投影、刚性体段与鞋刀几何、研究取数绑定（`schema.research`、`schema.research_scope` 或 `validation/research_usage.json`）、可选核准步法表（`footwork/events.json`）及 C3D/TRC/GLB 交换文件（含 `Tracked athlete` 父节点动画变换）（`verify` 会在副本内写出 `results/validation/invariants.json`）：`python run.py verify <unzipped_copy>`（调用 `python -m tests.dataset --require-c3d`；同环境可另行运行 `python -m tests.scene` 与双项目对比 `python -m tests.repeat`）。
- **公开引擎可直接离线复核的范围与外部依赖边界：**
  - *凭公开 `results/` 解压目录即可直接复核：* `f → j → u` 时钟映射、研究摘要与逐行 `pose_sha12` 防误配绑定（`schema.research` / `schema.research_scope` 对应的逐量 `use_*` 表或 `screened_tables_v2` 筛选 `capture.csv` / `skates.csv` 表，或 `validation/research_usage.json` 配套 `research_values.csv`）、逐量筛选与区间/事件规则、核准步法表绑定（`footwork/events.json`）、三类相机重投影（`legacy_ptz`、`chongqing_sp26`、卷帘快门 `ankara_zf6pub`）、绑定刚性分节与鞋刀尺寸不变量、场地/围板边界以及 TRC/C3D/GLB 世界坐标变换与子帧网格净空。
  - *依赖未分发资料或单套节目专门研究的部分：* `run.py refresh` 依赖本地求解缓存 `work/` 与 PyTorch；从视频求解依赖使用者合法持有的比赛原片、`model-lock.json` 列出的 13 项第三方模型与外置自训刀端权重 `weights/blade_full_{124,329,647}.pt`；复现某套正式发布节目（如 `jin-shuxian-ankara-2026-sp`、`2e2e64dde820`）还依赖该场馆卷帘快门相机标定、同人同期身体与装备绑定档案、本片首尾续接与边界复核、逐量排除准则审计以及网站侧中立人偶显示转换器（不在本引擎仓内）。
- **离线 CPU 单元测试、合成相机检验与冻结状态重导出 `refresh`（需 PyTorch，可直接复用 [docs/REUSE.zh-CN.md](docs/REUSE.zh-CN.md) 第 3 节已验的完整环境）：**
  - 干净检出离线 CPU 单元测试与合成相机标定检查（无需媒体或任何模型权重；`ice.camera_model` 与原生绑定/自动求导测试需导入 `torch`）：`python -m unittest discover`、`python -m tests.planar`、`python -m tests.radial`
  - 含 `work/` 求解状态的项目冻结数值重导出：`python run.py refresh <project>`（不调用神经网络权重，但导入链 `ice.export → ice.kinematics → ice.cameras → ice.camera_model` 依赖 `torch`）。
- **从视频出发的完整管线：** 先按硬件安装 PyTorch，再运行 `pip install -r requirements-full.txt`、`python run.py fetch` 和 `python run.py check`（按 `model-lock.json` 下载并核对 13 项文件）。详见 [docs/REUSE.zh-CN.md](docs/REUSE.zh-CN.md)。
- **三份自训刀端权重（`weights/blade_full_{124,329,647}.pt`）：** 这三个小型热图网络（`ice/blade.py:EdgeNet`）由本项目训练，**不随仓分发**，未列入 `model-lock.json`，本仓库亦不就其另作分发授权承诺。运行 `solve`、`film`、`batch` 求解或场馆微调（`ice.batch.adapt`、`ice.batch.pool`、`ice.batch.boots`）均依赖它们。源码中已提供完整的网络结构与训练入口（`--retrain` / `python -m ice.blade train`），但复算参考权重需要使用者自行合法持有未随仓分发的参考节目原切片（SHA-256 `252f213a…dd199a4`）；详见 [docs/REUSE.zh-CN.md](docs/REUSE.zh-CN.md) 与 [docs/NOTICES.md](docs/NOTICES.md)。
- **多赛事建库与纯数据验收（`batch verify`、`batch accept`、`batch links`）：** 见 [ice/batch/README.zh-CN.md](ice/batch/README.zh-CN.md)。

## 文档

| 文档 | 内容 |
|---|---|
| [docs/METHODS.zh-CN.md](docs/METHODS.zh-CN.md) | 坐标、时钟、相机投影、运动学定义、`pose.npz` 字段与参考节目验证研究 |
| [docs/V2.zh-CN.md](docs/V2.zh-CN.md) | 展示窗、实测样本规则、场馆标定、统一相机模型、同人身体绑定与鞋刀比例分离 |
| [docs/REUSE.zh-CN.md](docs/REUSE.zh-CN.md) | 运行环境、离线核验、刀端权重训练路径、相机标定编辑器、处理新节目、故障排查 |
| [ice/batch/README.zh-CN.md](ice/batch/README.zh-CN.md) | 多赛事节目库管线、复核标注、验收与发布 |
| [docs/NOTICES.md](docs/NOTICES.md) | 外部模型、固定版本、自训权重边界、许可条件与媒体权利（中英对照） |
| [docs/V2_REPORT.md](docs/V2_REPORT.md) | 17 套基线节目的重拟合与纯数据验收报告（已隐去未成年选手个体身材明细） |

## 许可：代码、模型与数据区分

- **原创代码、模板、配置字典和文档：** 按 MIT License 发布，见 [LICENSE.md](LICENSE.md)。
- **第三方预训练模型与上游源码归档：** 不随仓分发，受各自上游许可约束，其中完整推理流程包含**限非商业用途**的组件（NAVER Multi-HMR 2）和有领域限制及致谢要求的组件（Meta DINOv3）。
- **本地自训刀端权重（`weights/*.pt`）与比赛音视频媒体：** 不随仓分发，不在本仓库 MIT 许可覆盖范围内。
- **派生节目结果数据：** 完整流程生成的派生结果受上游非商业研究条款约束。下载模型或再分发任何派生输出前，请先阅读 [docs/NOTICES.md](docs/NOTICES.md)。

## 引用

请注明节目页给出的节目 ID 与版本号，并保留证据等级说明。示例：

```text
RinkScience Lab (2026). RinkSpace, program jin-shuxian-ankara-2026-sp, version 2e2e64dde820.
https://rinksciencelab.org/program/jin-shuxian-ankara-2026-sp
Source code: https://github.com/RinkScienceLab/RinkSpace
```

## 联系、纠错与移除申请

标定偏差、时间轴错误或计算问题，可提交 GitHub Issue 或写信至 `contact@rinksciencelab.org`。选手本人、监护人、教练及相关权利人可通过同一地址申请更正或移除收录的节目。RinkScience Lab 是独立的非商业研究团队，不隶属于 ISU 或任何滑冰协会。
