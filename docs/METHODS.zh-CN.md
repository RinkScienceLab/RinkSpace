# 重建方法与研究数据字典

[English](METHODS.md) · **简体中文**

本文定义所有 RinkSpace 节目共用的坐标、时钟、字段与指标口径。读取 v2 节目库中的节目（`schema.json` → `"version": 2`）时，请先读 [V2.md](V2.zh-CN.md)，其中说明展示窗、实测样本掩码、场馆标定以及体型比例与装备比例的拆分。仓库总览见 [README](../README.zh-CN.md)。

文中的示例数值均来自**参考节目**：一套重庆 2026 青年组短节目，按最初的单片 `film` 流程处理，切片 SHA-256 为 `252f213a0aa3189f5b6df93698f63194588c4b641b41fd4d7e7d1dfc1dd199a4`。其他节目使用相同的坐标和字段定义，具体时刻、可用范围、帧率与尺寸请读取各自的 `results/summary.json`、`schema.json` 和 `markers.json`。

## 1　能从这段画面得到什么

1. **直接观测**包括转播图像、容器时间戳、切镜、冰场纹理和画面可见的技术字幕。画面中的动作名称与级别只用作标签。参考节目本身只使用了切片和这些画面字幕。v2 节目库另以 ISU 赛事公告中的名义 60 × 30 m 冰场作为先验，并以官方成绩单确定动作顺序和标签。公开的运动员身高从不参与拟合或标定，只出现在事后对比表中。
2. **图像测量**包括人工逐图判读的地标、靴刀与身体检查点，以及网络输出的框、关节、轮廓和刀端。原片 JPEG 缓存用于计算，同步播放来自未改写的 MP4。低分辨率、运动模糊、字幕、透视缩短和自遮挡会使同一处有多种合理解释。
3. **模型估计**包括场地与相机、关节深度、全身比例、鞋刀方向、接冰、动作阶段和拍摄时钟。三维回放使用着装示意人物。服装、脸、发型、刀架细节和场边设施只用于理解姿态和方向。手指以腕、掌与可辨指点为锚的参数模型近似。
4. **派生指标**包括路程、速度、刃倾、跳跃、旋转和步法候选。身体中心是加权代理点。接冰是一项几何判断，无法替代压力、力矩、受力分配或刃口接触测量。没有独立三维参考，无法给出整场绝对位置、关节角或刀刃角的可追溯精度。米制结果是单路转播、无现场测绘条件下的条件估计。所有运动学读数只作描述性参考，绝不替代 ISU 裁判判定（周数、用刃、级别、GOE）。

## 2　从一帧找到三维状态

三条时间轴的索引均从 **0** 开始。`f` 为原片显示序号，`j` 为去重后的机位观测序号，`u` 为按估计拍摄时间排序的采样序号。时间以秒计。下表中的数量和时间专指参考节目。其他节目按 `source_to_view[f]`、`view_to_capture[j]` 依次映射。相邻采集时刻间隔为 `1 / rate_hz` 秒，速率、平滑、积分和转数均以采集时钟计。原生 50 Hz 的间隔为 20 ms。切镜前后的多视角重叠与容器的周期重复分别处理，显示始终以原片 PTS 为准。v2 节目的可播放范围为 `display_window`，见 [V2.md](V2.zh-CN.md)。

仅靠等距 PTS 无法排除转播上游偶发的缺帧。逐镜头复核后，可以用 `acquisition_steps` 记录间隔异常的相邻视图。此时同一镜头内的 `u` 也可能跳号。两个视角虽在切口处重叠，真正同一采集时刻的帧仅取两者 `view_to_capture` 的交集。观测计数为零的 `u` 用于时序连续计算，不能当作接冰、关节或鞋刀的实测。先按映射索引，再用 `capture_ok` 和 `camera_count > 0` 限定有标定画面的时刻。在 `ice/clocking.py` 中，`Clock.exposures_for_u(u)` 完整保留切镜重叠处的全部 `(primary, secondary, ...)` `ExposureRecord`，缺失采集时刻显式记 `primary_source == -1` 并由 `safe_index` 阻断负索引误读。

| 索引 | 长度 | 对应文件 | 定义 |
|---|---:|---|---|
| `f` | 5,145 | `source_frames.csv` | 按显示时间戳 PTS 解码，包含转播重复画面。末帧 #5144，容器时长 171.5 秒 |
| `j` | 4,288 | `cameras.csv` | 根据缩略图差分检测到每 6 帧有 1 个重复。#4、#10 等归入前一幅，保留每个原片索引到观测的映射 |
| `u` | 4,286 | `capture.csv`、`body.csv` | 以 25 Hz 估计的拍摄时钟。`time[u] = u / 25`。切镜时可能重复或跳过采样 |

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

**切镜时延**　通过切口两边关键点射线和短时运动一致性比较，给高位全景和末段俯拍设置 `acquisition_offset = -2`，即相对前一类机位减 80 ms。由此推断 #2258 与 #2261、#2259 与 #2262、#4909 与 #4911、#4910 与 #4913 为四对共享状态。每对保留两套投影，世界轨迹只积分一次。这是推断，同步硬件时码未知。参见 `validation/clock_report.json` 与 `timing_sensitivity.json`。

**缺口**　#0–101 包括片头特写和叠化，没有可靠的米制世界坐标。可用部分从 #102，即 `u=85` 开始，至 `u=4285` 结束。`camera_count[u]=0` 的 `u=2017,2018` 没有原片帧，`primary_source=-1`。NPZ 和拍摄序列表对这两项保留补间和标记，以便连续绘图、求导与积分。含补间共 4,201 项，实拍可定位 4,199 项。有画面且已标定的 `j` 共 4,203 项。各时刻是否有原始观测，必须同时看 `capture_ok` 和 `camera_count`。

**不要对原片帧序直接差分**。`view_to_capture` 在切镜处可能回退。去重、折叠双机位后，按时间顺序平滑和求导。筛选样本时先在完整连续时窗内计算指标，再挑选输出。删除不好判读的行后重新连接，会把不连续的两段路径错误相连。默认路程包含两个缺口。只累计两端都有实拍图像的相邻线段，路程为 525.77 m。

## 3　冰场与相机

采用右手系。原点为场地几何中心在冰面上的投影。X 沿长边向主机位画面右方，Y 指向主机位远端，Z 向上。距离以米计，角度字段通常为度。速度沿水平面计，带 `3d` 的另按空间计算。参考节目的场地先验长 60、宽 30，拟合圆角半径约 8.554 m。**实际场地尺寸没有独立测量**。若全景与人体一起做比例因子 `s` 的相似缩放，纯透视重投影不变，距离和速度随 `s` 变化。人体尺度、地面和重力等先验只能部分约束这种不确定性。v2 中冰场与固定机位按场馆联合标定后冻结（见 [V2.md](V2.zh-CN.md)）；没有现场测绘时，绝对尺度仍是条件估计。

- 原片被分成特写、固定中心变焦云台、较低机位、高位移动机位和末段移动俯拍。`program.json` 的镜头范围是左闭右开，标定地标和运动先验见 `control.json`。全景与原片镜头名为 `wide`，用户选择的全场虚拟相机名为 `rink`，含义不同。
- 固定中心机位排除选手运动框和转播图层影响，跟踪静态特征，利用跨时段重访、围板底缘、地面纹理和控制点联合估计旋转、焦距、畸变与机位。移动段依据共用的场地参照、切口与冰面特征动态配准。`ice/recipe.py`、`calibrate.py`、`survey.py`、`moving.py` 和 `floor.py` 实现示例的专用配准。`ice/anchors.py` 另提供可复用的机位控制与求解。
- `cameras.csv` 每行含相机中心、旋转矩阵、等效焦距、径向系数和姿态。像素坐标以左上角为原点，向右、向下为正。分析画幅一律为 1,920 × 1,080。若使用其他 16∶9 分辨率，按宽高比例转换像素坐标。`legacy_ptz` 的主点设为 `(960,540)`，方形像素，不含滚动快门参数。相机轴依次向右、向下、向前。v2 节目在 `schema.json` 的 `calibration_canvas_px`、`camera_principal_px` 与 `camera_model` 中记录画幅、主点与当前相机模型（`ice/camera_model.py` 统一支持 `legacy_ptz`、带偏心主点与二阶径向畸变及冰下印刷折射分离的 `chongqing_sp26`，以及带逐行读出时延与单次速度补偿的卷帘快门模型 `ankara_zf6pub`；后两类模型会在 `pose.npz` 和 `cameras.csv` 中一并导出精确主点与专有相机参数数组）。

给定世界点 `X`、相机中心 `C`、世界到相机旋转 `R`、焦距 `F`、畸变系数 `k`，计算与 `ice/ptz.py` 一致的投影。只保留深度为正且标定可用的画面。

```python
v = (X - C) @ R.T
q = F * v[..., :2] / v[..., 2:3]
r = k * np.sum(q*q, axis=-1, keepdims=True) * 1e-6
pixel = np.array([960., 540.]) + q * 2 / (1 + np.sqrt(np.maximum(.01, 1 - 4*r)))
```

`row_sensitivity` 把身体中心投到冰面后将像点上下各扰动一行，再取两次冰面反投影间距的一半。它描述局部几何条件。特别是低角度机位，像素级扰动可能引起远大于其他机位的纵深差。

## 4　从图像恢复身体与双刀

### 观测与复核

1. `ice/detect.py` 在各镜头内关联 YOLOX 人体框，允许短时漏检。RTMW3D 和 ViTPose++ 对人框、翻转和变化裁切做多次推理。Multi-HMR 2 提供深度、躯干和肢体的可选初值。SAM 2.1 供轮廓约束。各模型均在本机运行，来源见 [NOTICES.md](NOTICES.md)。不同模型受相同图像与训练先验影响，模型之间有相关性。
2. 对靴刀另行定位。按原片逐图标记刀尾、刀齿和可见性，以三个小型热图网络和多种裁切推理。原片标注在 `annotations/blades.json`，权重在 `weights/`。训练所用的 768 个局部中 616 个可辨读。单独留出的 120 个局部中 91 个可读出两端。分开报告原始检测与全片优化后的刀端结果。即使局部没有参与训练，相邻时刻也可能相似，无法据此推出跨节目性能。
3. `ice/phase.py`、`flights.py` 与 `events.py` 从图像形成旋转相位、腾空和旋转候选。`annotations/review.json` 只对参考节目生效，记录动作窗口、原片字幕、局部支撑、遮挡和抓握关系等复核信息。程序将复核前自动帧和采用的边界同时保留。技术字幕可用于给动作命名和定位复核。圈数、时长和速度来自运动序列。
4. `ice/body.py`、`track.py`、`appearance.py`、`bootviews.py`、`orbit.py` 和 `observations.py` 在快速转身、双腿交叉和足部遮挡时比较侧别及朝向假设，融合不同来源。`image_observation`、`blade_observation` 等是参与拟合的图像目标。手工检查点和留出刀端另存，未作为投影目标输入求解。

### 几何与优化

- `ice/rig.py` 给出可微关节和刀身几何。优化变量包括整体的位置、相对中心的身体点、刀的长轴与上方向以及旋转相位修正。水平方向允许逐样本位移及多个间距的三次样条修正。重叠曝光共享状态。每次投影使用该画面的相机。
- `ice/fit.py` 组合稳健的关键点与刀靴残差、轮廓、身体比例、关节限制、骨段碰撞、抓握、接冰、转体参考系里的速度与二阶差分。跳跃内部以重力加速度 9.80665 m/s² 为软目标，起跳速度自由。不能再用同一条拟合曲线接近抛物线来证明尺度或起跳边界正确。不同阶段的权重、残差和步数以该模块及 `run.py` 为准。
- 初次优化使用 Adam 和分阶段 L-BFGS。重新关联模糊的观测，逐步加强骨长和接冰限制。放松第二只刀的接冰约束后重判支撑，再整体优化。`ice/finalize.py` 完成姿态整理。`ice/hands.py` 单独恢复手点，主要用于回放。手腕和手掌比远端指节有更多独立图像信息。不要把 42 个手点都当作清楚可见的测量。
- 身体中心 `centre` 是两耳、肩、肘、腕、髋、膝、踝的双侧均值加权和，权重依次为 0.082、0.205、0.044、0.028、0.355、0.176、0.110。该中心便于提取平稳的整体运动。个体体段质量和惯量未知，不能直接用来求关节力矩。

### 靴刀几何

两侧顺序均为选手的左、右。设 `F = forward` 为刀尾指向刀齿的单位向量，`U = up` 为正交化后的鞋面上方向，`g = gear_scale` 为装备比例（不是体型比例 `s = body_scale`）。下列几何量均是先验，无实物量尺。

```text
刀弧原点 = 踝 + g × (0.036 F − 0.126 U)
第 i 个弧点 = 刀弧原点 + g × (xᵢ F + zᵢ U)
x = [−0.1185, −0.068, 0, 0.065, 0.1185] m
z = [ 0.0050,  0.001, 0, 0.001, 0.0060] m
```

`schema.json` 的 `boot_dimensions_m` 等于模板乘 `g`。`g = 1` 时模板为 `rail = 0.237`、`ankle_up = 0.126`、`ankle_back = 0.036`、`tip_lift = 0.006`、`tail_lift = 0.005` m。`rail` 是刀跟到刀齿的等效弦长，不是厂商标称的刀长。启用原生实体绑定（`ice/binding.py`）时，`schema.json` 与 `summary.json` 的 `entity_binding`（以及 `results/result_binding_ref.json`）记录独立绑定的 `gear_scale`、`gear_m`、`rocker_5pt_local_m` 与刚性 `segments_m`；早期 v2 导出在 `summary.json` 顶层记录 `gear_scale` 与 `body_model`。没有 `gear_scale` 或 `entity_binding` 的导出按 `g = s` 处理；参考节目即属此类，身体与冰刀共用 `s = 1.0179976`。

`rocker` 包含这五个采样，`blade` 取两端，顺序为刀尾、刀齿。刀速使用两端中点，离冰间隙取弧点最小 Z。由刀弧上举，两端中点和刀弧原点略有差异。图像中的白靴、投影端点、三维刀弧、实际与冰面接触的刃线是不同的对象。模型未解析双刃沟槽、研磨半径和入冰深度。

## 5　运动学与技术指标

### 滑行与姿态

- `ice/kinematics.py` 在有效段内高斯平滑身体中心 XY，标准差 96 ms。`trajectory` 是这条水平轨迹，`distance` 为按相邻样本欧氏距离累加的弧长。`velocity` 取中心差分，端点取单边差分，`speed` 是速度向量模长。总体平均值用总路程除以首末有效采样的时差。峰值为平滑后最高单样本。`acceleration` 采用 145 ms 平滑后连续两次求导，`v_z` 采用 52 ms 平滑后求导。两者均不宜用来估算冲击力。
- 左右刀中点轨迹取 31 ms 平滑，刀速分为水平模长、三维模长、沿刀向与横向分量。横向以平面内刀向左侧为正。冰上路程只累计相邻两个采样均支持接冰的水平线段，单刀总路程另含离冰的三维运动。双刀周长、支撑路程与人体中心路程不能互换。
- `knee` 与 `elbow` 均为相邻肢段方向的夹角，伸直接近 0°。膝角按髋→膝与膝→踝计算，肘角按肩→肘与肘→腕计算。`trunk_tilt` 是髋中点到肩中点连线与竖直向上的夹角。角度并未根据个体骨骼解剖轴标定。
- 肩、髋分别取右侧指向左侧的单位向量，按 0.46 和 0.54 加权合成。用连续旋转相位辅助展开水平角 `yaw_unwrapped`，单位为弧度。`rps` 由展开角经 73 ms 高斯平滑、差分、除以 2π 得到。正向为从上向下看逆时针。肩髋不同步、身体水平或侧别难判时存在旋转相位误差。

### 支撑与用刃

- 当接冰先验大于 0.5 且最低刀弧点低于 14 mm，并处于可标定、非相应侧跪滑的样本时，`contact` 为真。求解中的接冰惩罚本身要求低间隙，故刀弧接近 Z = 0 只能检验约束执行。双刀时借助身体中心、加速度及两脚位置形成换脚顺序提示。它不提供左右脚承重比例。
- `pitch = asin(Fz)`。刀齿向下为负。`roll` 为 `atan2(−(U × F)z, Uz)`，右脚再反号，均转为度。两只脚统一正倾向外刃，负倾向内刃。`heading` 是水平刀向的展开方位角。脚部投影很小或几乎正对镜头时，这些角可能相差很大。
- `edge` 的 0–7 依次代表无测量、外刃倾向、内刃倾向、近平刃、刀齿、难判、离冰、刀尾。侧倾绝对值 ≤4° 是近平刃候选，超过 4° 而小于 7° 留为难判。还需通过相对刀端消融偏差、水平刀速 ≥0.72 m/s、横向运动、俯仰和影像支持的检查。例如横向速度绝对值超过 `max(0.92, 0.54 × |沿刀速度|)` 或俯仰绝对值超过 11° 时通常难判。有足够支持且俯仰达 −16° 或 +16° 时优先记为刀齿或刀尾。接近冰面而无稳定接冰的样本可保留难判。完整条件与覆盖顺序见 `classify_edges` 和 `Program.boots`。
- 对每个原判内外刃的画面，反转侧倾、保留刀向和弧中点，用同一相机对比两组刀端、鞋、踝在像面上的位移和残差。刀端接近旋转轴，投影位移可能远小于上一行关节的误差。这个反事实投影没有重拟合全身，也没有观察到真实刀刃受力。`edge_observability.csv` 可分辨哪些数据来自直接图像支持，哪些更依赖肢段先验。

### 跳跃、旋转和步法

- `ice/technique.py` 的起点与终点分别采用起跳与落冰接触参考采样，内部为腾空。时长按两者之差，不加一个采样。单个边界的不确定性按一个拍摄间隔展示，25 Hz 对应 40 ms。两个边界向相反方向变化时，时长差可达 80 ms。具体误差可能更大。
- 跳跃的水平跨度取两端中心 XY 的直线距离。入跳速度取起点前约 0.28 s 至起点的中位数，出跳取终点后约 0.25 s。进刃窗口在起点前约 0.43–0.09 s，出刃窗口在终点后约 0.08–0.39 s，均为临近滑行的概括。点冰跳的助跳脚与实际进刃脚可能不同。
- `center_rise_from_launch_m` 用离冰面最高的中心 Z 减起点 Z。`rise_above_chord_m` 取相对起落点高度连线的最大垂距。`ballistic_equal_height_m = 9.80665 × 时长² / 8` 只适用于简化的等高抛物线。`max_lower_blade_clearance_m` 是两刀较低者的最大离冰间隙。这四项不能混用。
- `rotation_turns` 取起落点躯干展开角差除以 2π。肩线、髋线、旋转相位另列。进出冰的预转和余转、躯干与刀向差异均可能造成与字幕标称周数不同。不能从这里直接推断欠周。
- 旋转区间内平均转速为绝对净圈数除以时长再乘 60，峰值取平滑转速绝对值的最大值。按支撑刀中点平滑 0.21 s 近似旋转中心，计算首末漂移、绕均值半径的第 90 百分位与扫过路程。换足及姿态由支撑、屈膝、躯干角度、自由腿和手脚距离分段，短暂过渡可能误分。
- `ice/steps.py` 先排除跳跃和持续旋转附近，再检测换脚、交叉换脚、前后转向、轴转、连续移动转体、同足换刃、刀齿和跪滑。候选可在时间上重叠。前后转向要求同足刀向大幅变化并出现沿刀速度反向，连续转体要求同向转体量超过约 1.12 圈和至少 0.45 m 路程。同足换刃还要求足够持续的两侧倾向、中间间隔、朝向变化和侧倾幅度满足条件。请以 `steps.csv` 的类型、侧别及焦点帧返回原片检查。
- 参考节目的接续步窗口来自原片复核。**候选数不能视为规则认定步数或等级**。`spin_phases.csv`、`spin_feet.csv` 和 `glides.csv` 可用来交叉检查区间边界、支撑变化及滑行段。

## 6　文件、数组与标志

文件路径相对于 `results/`。CSV 为 UTF-8 含 BOM，逗号分隔，首行是机器可读的列名。`_m`、`_mps`、`_mps2`、`_deg`、`_px`、`_s` 分别为米、米每秒、米每二次方秒、度、分析画面像素及秒。空格位、JSON 的 `null` 与 NPZ 的 `NaN` 表示缺失。逻辑值和标记为无量纲。脚部侧别以人体解剖方向为准。

| 文件 | 行的含义 | 主要内容 |
|---|---|---|
| `source_frames.csv` | 每个 `f` | 原始 PTS、重复、代表帧、`j`、`u`、相机、姿态与技术量 |
| `cameras.csv` | 每个 `j` | 主帧、镜头、可用性、相机中心、方向、焦距及畸变。R 按行展开 |
| `capture.csv` | 每个 `u` | 时刻、主画面、镜头数、补间、加权中心、平滑轨迹、运动与支撑 |
| `body.csv`、`hands.csv` | `u`，后者另分左右手 | 身体 25 点，双手各 21 点。每点三个世界坐标 |
| `skates.csv` | `u × 侧别` | 刀轴、刀弧、离冰、接冰、角度、刀速、沿刀与侧向分量、路程 |
| `jumps.csv`、`spins.csv`、`steps.csv` | 各个动作或候选 | 起止、焦点帧、PTS、拍摄时刻、分项指标。有些字段只对某一类动作有定义 |
| `glides.csv`、`spin_feet.csv`、`spin_phases.csv` | 区间 | 稳定滑行、旋转支撑、几何姿态 |
| `summary.json`、`events.json` | 整段节目 | 来源校验信息、场地、统计、动作层次、字幕与自动候选 |
| `pose.npz`、`schema.json` | 原始数组与字典 | 每项的轴、形状、类型和单位，点名、权重、旗标及枚举以字典为准 |
| `validation/*.json` | 独立主题 | 统计量、研究筛选、扰动设定、检查结果与程序测试。缺少某项通常表示没有请求该试验或没有相应参考 |

**每套 v2 节目都有的文件：**`pose.npz`、`schema.json`、`summary.json`、`events.json`、`source_frames.csv`、`cameras.csv`、`capture.csv`、`body.csv`、`hands.csv`、`skates.csv`、`jumps.csv`、`spins.csv`、`spin_feet.csv`、`spin_phases.csv`、`steps.csv`、`glides.csv`、`edge_observability.csv`、`research_selection.csv`、`markers.json`、`scene.json`、`motion.glb`、`motion.trc`、`motion.c3d` 和 `validation/`（本地启用原生实体绑定构建时另写出含本机 `results_dir` 的 `result_binding_ref.json`，该文件不随公开下载包分发）。

**运行对应专题模块（`ice.curvature`、`ice.supportstudy`、`ice.arcs`）或 `film` 配方时额外生成的文件：**`flight_curvature.csv`、`support_sensitivity.csv`、`step_sensitivity.csv`、`blade_arcs.csv` 和 `blade_proposals.npz`。

**只在参考节目研究中存在的文件：**`refits.npz`、`landmarks.csv`、`variants.npz`、`replication.csv`、`crossview.csv`、`boundary_refits.csv`、`review_effect.csv`、`sensitivity.csv`、`event_sensitivity.csv` 和 `automatic/`。

### 使用数组

- 以 `f` 为首轴的有 `pts`、`repeat`、`source_to_view` 和 `source_flags`。`source_flags` 含重复标志。以 `j` 为首轴的有 `view_to_source`、`view_to_capture`、`camera_*`、`shot`、`box`、投影 `*_uv`、原始观测 `*_observation` 及其权重、分散度和支持指数。`body_uv` 是回投值，`image_observation` 是图像目标。
- 以 `u` 为首轴的有 `time`、`primary_source`、`camera_count`、`capture_ok`、`body`、`hand`、`centre`、`blade`、`rocker` 和运动学量。`phase` 为 0–6，依次是特写或未知、滑行、跳跃、短腾空、旋转、接续步段、跪滑。`support` 为 0–9，依次是难判、左刀、右刀、双刀、腾空、左膝、右膝、双膝、手撑冰、坐冰（8 和 9 为 v2 新增）。`axis_foot` 为 0、1、2，表示非旋转、左、右。`review_support` 为 −1、0、1，表示未提供提示、左、右。各枚举的 0 含义不同。
- v2 节目另有 `view_count[u]`（映射到该采集时刻的画面数，含特写）、`pose_available[u]`（可用于三维展示，包含续接和缺口补间，不是实测掩码）、`lunge_contact`（深弓步中推断的新增接触，`skates.csv` 中也有）和 `knee_ice`（膝部触冰支撑）。具体规则见 [V2.md](V2.zh-CN.md)。
- `flags` 为可组合的位掩码。按位与测试，例 `(capture_flags & (4 | 2048 | 8192)) != 0` 找出切镜、缺口附近或补间样本。`view_flags` 作用于单个机位，`capture_flags` 取代表机位并补上缺口。重叠画面需用 `view_to_capture` 找到所有观测。

| 位值 | 名称 | 含义 |
|---:|---|---|
| 1 | `no_rink_solution` | 无有效场地定位 |
| 2 | `dissolve` | 叠化 |
| 4 | `near_cut` | 切镜邻域 |
| 8 | `low_angle` | 低机位 |
| 16 | `wide` | 高位全景 |
| 32 | `overhead` | 移动俯拍 |
| 64 | `pose_weak` | 身体证据较弱 |
| 128 | `blade_evidence_weak` | 至少一只刀证据较弱 |
| 256 | `contact_ambiguous` | 接冰状态有歧义 |
| 512 | `kneeling` | 跪滑 |
| 1024 | `timing_overlap` | 同一时刻多次观测 |
| 2048 | `near_capture_gap` | 拍摄缺口邻域 |
| 4096 | `repeat_of_source` | 转播重复画面 |
| 8192 | `interpolated_capture` | 拍摄时刻补间（缺口补间） |
| 16384 | `direction_ambiguous` | 接冰刀方向对观测选择敏感 |
| 32768 | `torso_angle_from_reviewed_clock` | 躯干角取自复核时钟 |
| 65536 | `closeup_continuation` | 特写续接（仅供展示） |
| 131072 | `cropped_lower_body_inferred` | 裁切画面中下肢主要由模型补全 |

### 动画和外部软件

`motion.trc` 和 `motion.c3d` 按 `markers.json` 的顺序记录 76 个**虚拟标记**，包括中心、骨盆和双肩中点、身体点、手部与刀弧点。TRC 单位为米，C3D 单位为毫米，无力平台或模拟量。参考节目中第一行 Frame 1 对应 `u=85`，TRC 时间归零，按 `u = Frame + 84` 换回拍摄时钟，第 1,933 和 1,934 行标为缺测。v2 节目的这些导出只覆盖展示窗，`u = first_u + 行号 − 1`（见 [V2.md](V2.zh-CN.md)）。C3D 按标记缺失语义读取，勿把占位坐标当成有效零点。

`motion.glb` 是可直接导入的骨架、运动轨迹、场地和虚拟相机动画，坐标变换为 `(X, Z, −Y)`，单位米，起点同 TRC。缺口样本隐藏人体。`scene.json` 含节点名、轴和时间说明。模型中的球、线段和摄像机不是皮肤网格或生物力学关节旋转。Web 回放另绘制着装示意人物和观赛界面，使用压缩数组，三维点量化至毫米，投影点常为 1/8 像素。重新分析时请直接读 NPZ。

## 7　参考节目上的验证研究

本节各项研究均在参考节目上完成，数值都属于参考节目，不能外推到其他节目。其中部分文件每套 v2 节目都会生成，另一些只属于这项研究（见第 6 节的两份清单）。

### 先核查图像，再讨论三维

- 拟合结果冻结后，按机位与动作从参考节目抽取 64 帧，在不看拟合叠加的裁切画面上独立判读。704 个待检查身体点中 604 个可读。比较时同类左右点按最近配对，重投影误差中位数 10.21 px，P90 为 25.20 px。该规则不会惩罚左右互换。91 个可读留出刀靴的 182 个端点，最终投影误差中位数 5.05 px，P90 为 12.95 px。标记者看过同一视频，缺少独立多人复标，模糊与不可辨的点倾向于被剔除。原始检测的误差和最终重建的误差分别查看 `blade_test_report.json`、`spot_report.json`。
- 另外抽查 160 个未使用已复核支撑及已标注画面的时刻。27 个无法辨认，92 个双脚太近或近水平。41 个能看出一脚明显较低，37 个可明确关联到投影，其中 36 个被判作唯一接冰脚。在 15 个可尝试鉴别解剖侧别的样本中有 12 个一致。`validation/contact_checks.json` 保留分歧。脚看起来较低不等于它正在承重。
- 四对推定同步的切镜画面中，另标出 28 对可见特征，通过两相机三角化和重建比较，位置差中位数约 6.5 cm，P90 约 12.6 cm。共享相机和同步假设，覆盖极少。数值不能外推为全片三维误差。详见 `overlap_check.json`。
- `flight_curvature.csv` 通过检测点的二维加权中心、近接冰刀端与相机推断深度，以二次曲线估计竖直加速度。没有加载优化后的三维中心或重力惩罚。四个主要跳跃的基线值约 9.5–9.8 m/s²，短腾空对时刻和几何误差尤其敏感。共同的相机、动作窗口与人体假设仍会传递偏差。

### 识别敏感性与时序误差

| 文件 | 操作 | 可解释的量 |
|---|---|---|
| `sensitivity.csv`、`event_sensitivity.csv`、`validation/stress.json` | 从相同状态继续优化，包含一个匹配对照和 14 组改动。扰动相机、焦距、鞋刀、肢段、踝、重力、手部约束、轮廓和刀端项 | 固定原时序与支撑时，由这些假设引起的变化。总路程约 525.16–527.10 m。未涵盖实际场地尺寸误差 |
| `validation/timing_sensitivity.json` | 保持三维位置，将切镜时钟改变一个采样后重新合并、插值、平滑、求导 | 只解释切口附近的计时影响 |
| `boundary_refits.csv`、`validation/boundary.json` | 每次将六段腾空的起跳和落冰各改 −1、0、+1 个拍摄时刻，按新边界重配腾空与接冰约束。另做 3Lz 的 −2、0 组合 | 9 × 6 + 1 = 55 组读数。`case=0` 为原边界的等预算续算，`case=9` 为额外对照，不进入九格范围。`fixed_*` 只在原解更改取值时刻。`boundary_*_wrms_px` 为原两端各 5 个采样上，与拟合输入的加权均方根像差 |
| `support_sensitivity.csv`、`step_sensitivity.csv` | 固定姿态和动作窗口，改变接冰分数、左右偏好与换脚代价，在 8 组条件下重新分类和一对一匹配候选 | 同足、同类型、焦点相隔不超过 0.16 s。全片 138 / 166、接续步窗口 46 / 56 个候选每次都能匹配 |
| `automatic/`、`review_effect.csv` | 保留原相机与图像推理，移除动作、支撑、遮挡及抓握复核后独立求解 | 4,199 个时刻有 49 个支撑判定变化。3Lz 起跳从 #2705 提前至 #2702，中心上升量由 38.7 变为 58.7 cm。该设置比 `case=9` 多移除了其他复核条件 |
| `variants.npz`、`replication.csv` | 原设置从头复算，另取 720p 的跳跃与结尾片段，以稀疏标定和无动作复核流程重算 | 各 `<case>_u` 直接索引主档 `u`。相同名称的其他后缀沿用主档单位和轴。片段改变多项条件。不同模型的一致或分歧不能单独决定哪个解正确 |

全片复算有 8 个支撑判定变化。路程 526.266 m，对照主结果 526.375 m。原片中 3Lz 对起跳点特别敏感。仅移动一个采样的重算，身体中心最高点离冰面约 1.292–1.310 m，从起跳高度算起的上升量为 0.303–0.488 m。转角也会随窗变化。各条件的物理可行性和图像证据强弱并不相同，这些范围均不代表统计置信区间。

在 `replication.csv` 中，`rerun` 为全片，`jump720` 和 `spin720` 为两个片段。`body_alert` 表示中心差大于 0.10 m、任一膝角差大于 25° 或速率差大于 0.50 m/s。`L_foot_alert` 与 `R_foot_alert` 只在两组均接冰时比较刀向和侧倾，阈值分别为 45° 和 15°。这些是寻找分歧用的提示。#5101 的两个解投回同一俯拍相机，25 个标记的像面间距中位数约 1.14 px，三维间距中位数约 30.4 cm，右膝屈曲约 4.7° 与 84.0°。单目深度歧义可远大于重投影差所暗示的量级。

### 筛选一个研究子集

官网完整模型分析与严格科研取数保持分开。完整模型导出（`pose.npz`、`capture.csv`、`body.csv`、`skates.csv`、`hands.csv`、`events.json`、`summary.metrics`、`motion.*`）用于三维重建与回放诊断，内含未经逐量放行或模型推断的状态；仅满足 `capture_ok & (camera_count > 0)` 不能单独授权逐量科研取数。在正式发布的 v2 节目研究数据包中，必须依据已验证的包内加密绑定与定义区分取数格式（见 [`examples/analyze.py`](../examples/analyze.py) 与 [REUSE.zh-CN.md](REUSE.zh-CN.md)），不能仅凭文件名、运动员、出现 `schema.research_scope` 或表中存在 `*_screen` 列就推断取数方式。绑定缺失、冲突（如 `schema.research` / `schema.research_scope` 与 `validation/research_usage*` 并存）或摘要/时钟不符时一律拒绝，不退回旧示意掩码或原始诊断表。查询参数中，`--frame` 指交付片零基帧号 `f`（按 `f → j → u` 映射），`--time` 按交付片 PTS 秒数定位（再按 `f → j → u` 映射），`--u` 直接指原生采样号 `u`；网页回放序号和节目计时均不可直接替代。禁止由全片回放遥测推算研究用刃比例、刀刃滑移或冰面反力。

1. **逐量 `use_*` 表格式（`per_quantity_v2`）。** 仅适用于通过 `schema.research` 或 `schema.research_scope` 绑定（校验 `pose_sha256`、`selection_sha256`、`definitions_sha256` 及可选逐行 `pose_sha12`）、且 `research_selection.csv` 含 `use_<量>` / `why_<量>` 列并与 `validation/selection.json` 中 `quantities` 对应的数据包：
   - 即便满足 `capture_ok & (camera_count > 0)`，某一物理量也只有在其对应的 `use_<量> == 1`（并满足同镜头依赖模板）时才进入研究；须直接读取 `research_selection.csv` 中由 `quantities.<量>.fields` 指明的配套列，双侧量按解剖侧别（`L_*` / `R_*`）分别列示。`use_<量> == 0` 时配套列为空白（`null`）并由 `why_<量>` 给出以 `|` 分隔的排除原因，禁止拿 `0`、原始 `pose.npz`、`velocity_screen`、`*_glide_screen` 或相邻帧填补。
   - 事件间隔仅在对应数据包于 `validation/selection.json` 提供 `interval_evidence` 时适用：字典式列表仅采用 `use_interval` 为真且 `elapsed_s` 为正有限数值的项目（`sensitivity_s` 为端点移动灵敏度范围，并非统计置信区间）；列表式条目中 `use_statistic == false` 且不含 `elapsed_s` 者仅作事件定位，不作时长统计。
2. **`validation/research_usage.json` 配套数值表格式（`research_usage_v2`）。** 适用于通过 `validation/research_usage.json` 绑定（不含 `schema.research` / `schema.research_scope` 与 `use_*` / `quantities`）的数据包，校验节目 ID、版本（对照 `pose.npz`）、原生采样号 `u` 对齐及六项 SHA-256 摘要（`pose.npz`、`research_selection.csv`、`validation/selection.json` 及 `validation/research_{values,runs,events}.csv`）：
   - `validation/research_values.csv` 中每个指标列（含 `L_*` / `R_*` 分侧列）均经 `validation/research_usage.json` 的 `map_value_to_screen` 对应至 `research_selection.csv` 中的二值筛选列；按原生 `u` 网格读取，仅当对应筛选标记为 `1` 且单元格非空时返回值，未放行单元格为空白（`null`），禁止补值。
   - `validation/research_runs.csv` 记录同镜头连续放行段（`u0..u1`），`validation/research_events.csv` 仅记录覆盖计数与全覆盖事件均值（非全覆盖均值留空）；两表用途分离，不新增汇总统计。
3. **筛选表格式（`screened_tables_v2`，如 `dzepka-sofiia-chongqing-2026-fs`）。** 适用于具备已验证的 `schema.research_scope` 绑定（`format = "screened_tables_v2"`）并同时在 `validation/selection.json` 定义 `filtered_capture_columns` 与 `filtered_skate_columns`（且不含 `use_*` / `quantities`）的数据包，校验七项摘要（`pose.npz`、`research_selection.csv`、`validation/selection.json`、`capture.csv`、`skates.csv`、`source_frames.csv`、`cameras.csv`）、完整敏感性元数据（`trial == false`、`stress_available == true` 与 12 组 `stress_cases`）以及 `pose.npz`、`research_selection.csv`、`capture.csv`（`U` 行）与 `skates.csv`（每个 `u` 按 `L`、`R` 顺序排两行，共 `2U` 行）之间的原生采样号 `u` 对齐：
   - **逐量筛选与取值来源：** `research_selection.csv` 中每个筛选组 `<组>` 均成套提供 `<组>_screen`（`0` / `1`）、`<组>_state`（放行为 `observed`，否则为 `inferred` / `unknown`）和 `<组>_why`（放行为空，禁取时列明阻断原因），并校验同镜头完整依赖窗（`complete_same_shot_radius`）。科研数值不重复存放在 `research_selection.csv` 中，而是在核准 `<组>_screen == 1`（且所在行满足 `calibrated == 1`、`observations == 1`、`camera_count == 1`）后，按 `filtered_capture_columns` 从 `capture.csv`、按 `filtered_skate_columns` 从 `skates.csv` 对应左右脚行读取指定字段。**由于 `capture.csv` 和 `skates.csv` 本身仍是完整模型表，原始数值存在也可能禁取（`<组>_screen == 0`）；未放行的科研值必须返回 `null`，禁止用诊断值、相邻帧或 `0` 补齐。**
   - **逐侧与共用筛选组：** `filtered_capture_columns` 中的列直接映射到共用筛选组（如 `speed`、`velocity`、`pose`、`support`、`flight`、`cumulative_distance` 等）或已带侧别前缀的筛选组（如 `L_knee`、`R_knee`、`L_edge`、`R_edge`、`L_roll`、`R_roll` 等）。`filtered_skate_columns` 中的基础组名按解剖侧别展开为 `L_<组>_screen` / `R_<组>_screen`（例如 `roll_out_deg` 对应 `L_roll` / `R_roll`，`xy_speed_mps` 对应 `L_blade_velocity` / `R_blade_velocity`），唯独共用筛选组 `cumulative_distance`（对应 `path_contact_xy_m`、`path_3d_m`）检查不带侧别前缀的 `cumulative_distance_screen`。
   - **区间边界（`--interval`）：** 仅支持 `screened_tables_v2` 格式数据包。`--interval FIELD FIRST_U LAST_U`（`filtered_capture_columns` 字段不加 `--side`，`filtered_skate_columns` 冰刀字段按需加 `--side L` 或 `--side R`）按原生采样号查询**含首尾**闭区间 `[FIRST_U, LAST_U]`，且仅允许**数值字段**（`support`、`phase`、`L_edge`、`R_edge`、`edge` 等类别列会被拒绝）。区间内从 `FIRST_U` 到 `LAST_U` 的每一个样本都必须已放行（非 `null`）且属于**同一镜头**；只要包含任一禁取样本或跨镜头，即整段拒绝，禁止剔除禁取点后继续计算。凡任一所需样本不满足条件时，整段动作或跨镜头汇总均保持不放行。

在早先未包含绑定研究格式（不带 `schema.research`、`schema.research_scope` 或 `validation/research_usage.json`，仅含基线示意掩码列）的参考节目 `film` 构建中，`research_selection.csv` 和 `validation/selection.json` 仅提供一组全片示意掩码示例（`examples/analyze.py` 返回 `research.available = false` 且不返回逐量研究值）：先排除双视角、插值和切镜附近画面，再要求身体支持指数 ≥0.53。求速度时额外要求完整的平滑与差分窗口处于同一镜头。4,199 个观测时刻保留 4,019 个姿态样本，速度可用 3,943 个。用刃额外检查足部指数、连续稳定接冰、移除刀端后的朝向、反向侧倾试验中的鞋与踝证据，以及各组扰动下的符号和阈值。保留 1,890 个单脚时刻，再排除腾空、持续旋转与速度 ≤0.75 m/s，得到 1,826 个滑行单脚时刻。左右刀可能在同一时刻各计一次。

这些屏蔽条件倾向保留光照良好、轮廓清楚和运动较平稳的区间，可能改变动作和机位分布。筛选前后都应报告分母，区分支撑复核状态。采样之间高度相关，不能把相邻的上千帧等同于上千个独立受试样本。需要验证绝对空间精度时，仍须另有实测场地、共同时间基准、同步多机位、独立关节点与刀身测量。载荷问题还需要可独立校准的受力测量。

### 按身体标记复算敏感性

`refits.npz` 保存对照和 14 组条件下的三维状态，可以脱离浏览器重新计算个体关节或刀端的差异。`case` 按条件排列，`control` 为等预算对照，使用相同初始化和计算量继续优化。`u` 为保留实拍图像且场地有效的采集序号，参考节目共 4,199 项。`body`、`blade`、`centre`、`forward`、`up`、`knee`、`roll`、`pitch`、`speed`、`rps` 和 `yaw_unwrapped` 的前两轴为条件和观测序号，剩余维度、单位和方向同 `pose.npz`。速度和转速在排除缺口前计算。数组是单精度。接冰假设和动作时钟保持不变。各组实际采用的参数见 `validation/stress.json`。

`landmarks.csv` 将 25 个身体标记和 4 个刀端各列一行，共 121,771 行。末四点为左刀尾、左刀齿、右刀尾、右刀齿。没有对手指逐点重拟合。`max_m` 比较每个方案与 `control` 中同一时刻同一点的场地坐标，取最大欧氏距离。`max_case` 标明方案。沿用该方案，将位移分解为顺着原标定相机指向对照点的有符号分量 `depth_component_m` 和正交分量的长度 `transverse_component_m`。正号代表远离相机。在推定有两台相机的时刻取 `primary_f` 对应的相机。`max_relative_m` 先分别扣除该时刻各自的身体中心，再取最大距离，`max_relative_case` 可来自另一种方案。所有方案都没有做旋转对齐。

例如，参考节目原片 #3997 跪滑期间，撤去两刀端的直接投影误差项后，右刀齿相对身体中心的位置改变约 21.47 cm。此时不能由大幅变化的刀身侧倾推出实际压刃。`validation/landmarks.json` 按机位和标记汇总。局部变化比场地位移小，只能说明许多变化来自整体平移，不能排除对所有条件都相同的偏差。相较于用一组阈值决定哪些数据正确，建议先结合研究问题选定标记和指标，再报告筛选标准、覆盖度与被排除时间段。

`sensitivity.csv` 的 `L_max_roll_deg` 与 `R_max_roll_deg` 是相对对照的环形角度差绝对值的最大值。`L_min_fitted_roll_deg` 与 `L_max_fitted_roll_deg` 是各方案连同主解中左刀侧倾角的数值范围，仅在主解接冰时提供。右刀同理。侧倾接近 ±180°、离冰、刀身近竖直时，不能把有符号最小值到最大值当作实际运动幅度。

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

### 切镜两侧分开求解

两次切镜中有四个推定重叠的采集时刻。为检验一个视角估出的姿态在另一个视角下能否成立，将每处切镜前后各 120 个不同画面分成两个片段。四个片段分别求解，每次只用该段的画面，不读取全片姿态、动作复核或另一侧的观测。冰刀网络另行训练，从原训练集中剔除四段及其附近共 107 个样本，余下 661 个。相机标定、体型先验及时间配对假设仍共用。`validation/crossview.json` 在 `training` 中保存了来源、模型摘要、原片帧号与八个解。`tests.crossview` 和 `ice.crossview` 的运行方式见 [REUSE.md](REUSE.zh-CN.md)。

交互页面 `results/crossview.html` 在本地项目文件夹中生成（不在仓库内），可以旋转两组骨架、对照原片标记、切换合用全部画面的结果。`crossview.csv` 每个标记有两个预测方向，共 28 组、56 行。`source_frame` 指用于计算的机位帧号，`target_frame` 是投影到的另一幅原片。`own_error_px` 和 `held_error_px` 分别为单机位解在本机位和另一机位与图像标记的距离，`joint_error_px` 使用全片联合解投到目标机位。`held_height_percent` 的分母为目标人物检测框高度。`swapped_error_px` 固定目标，改用同一切镜相邻时刻的源机位解（前后相差 40 毫秒），用来检验配对是否有帮助。

两侧单独估出的三维点间距 `mono_gap_m` 和标记视线最短间距 `ray_gap_m` 在正反两行重复，`mono_to_midpoint_m` 是当行源解到两条视线最近点中点的距离。两个机位都对同一个标记判断失误时，视线仍有可能相交。四个时刻的身体中心相差 7.8、11.2、11.5、13.3 厘米。标记点间距中位数 10.9 厘米，表示两组解互相偏离的幅度。

换机位的图像误差中位数为 11.83 像素，第 90 百分位为 48.01 像素。故意错开一拍后中位数为 35.65 像素，56 次中有 46 次按原配对更接近目标标记。分组看，滑行两对分别为 9.76、9.24 像素，旋转两对为 41.68、42.74 像素。两组标记数量、身体部位、运动速度和图像尺度都有差别。重复方向、相邻时刻和同一骨架的各点均相关。联合解用过两侧画面，误差中位数 5.54 像素只描述拟合情况。以上数据不能给出全片三维误差上界或实验室测量精度。

### 用刀端图像中点复核滑行弧线

交互页面 `results/arcs.html` 同样在本地项目文件夹中生成，可以查看单脚接冰采样，按相符、分歧、无刃向判断、条件敏感及窗口不足分类。点击时间条会选取相应刀侧最接近的接冰时刻。原片中的黄虚线是刀端检测，青线是全片三维解的投影，粉色十字是去掉当前画面后的中点预测。俯视图的两条轴使用相同尺度。选择沿行进方向显示时，向右是弧线在中央时刻的切向，向上是相对行进方向的左侧。切换为场地方向后，向右为 +X，向上为 +Y。俯视图不显示偏离对应三维刀位置超过 2.5 米的远点，并提示数量。用于复算的记录仍然保留。

**输入与对应**　`results/blade_proposals.npz` 的 `ids`、`uv`、`confidence` 和 `extent` 分别是机位画面对应的原片帧号、初次刀端网络集成推理的图像点、检测分数和局部方窗的像素边长。`uv[j,p]` 为第 p 个候选的刀尾和刀齿（两个 xy），候选侧别可能出错。`test` 每行存有留出标记的原片帧号、候选编号、刀尾 xy 和刀齿 xy。程序比较两个候选中点与主流程两只脚图像观测的距离，取总距离较小的排列。按方窗边长归一后，要求同侧距离小于 0.12，异侧比同侧至少远 0.08，两候选间隔超过 0.10，分数至少 0.25，且端点未超出画面。三维求解参与了图像点的脚侧关联与接冰窗口选择。回归直接读取最初网络输出的像素坐标，不读取拟合后的关节位置、刀身侧倾或刃向。

**回归**　只用同一镜头连续接冰、可标定、无叠化且只有一幅画面的滑行与接续步样本。中心两侧各取最接近 0.24 秒的整数个采样，参考节目为 6 个。至少 60% 的画面有可用刀端，两侧各至少两个，窗口首尾各三幅中至少一幅有效。检测中点高度先设为 0.0055 米乘装备比例（`summary.json` 中有 `gear_scale` 时取该值，否则取 `body_scale`）。用各幅的相机、焦距和径向畸变，将水平位置拟合为 `P(t) = P₀ + vt + at²/2`。`t` 以中央时刻为零，单位秒。按深度、检测分数、图像尺度及重投影残差做七次迭代加权最小二乘。回归速度是此短段的局部估计。逐帧时间窗会重叠，求路程仍请使用 `skates.csv`。

- 设 `T` 为半窗时长，左法线 `N = (−vy, vx) / |v|`。`bend_left_m = (a·N)T²/2` 是两端连线中点相对中央点沿左法线的位移。`signed_curvature_per_m = (a·N) / |v|²` 是带符号的瞬时曲率。速度不足 1 m/s 不列曲率。`radius_m` 仅对通过筛选的非零曲率取倒数绝对值。曲率半径对近直线的噪声特别敏感。
- `travel_cosine` 比较图像中刀尾指向刀齿的向量和预测速度投影，按检测分数与可见长度加权。正为向前，负为向后。将弯曲量乘该方向的符号，右刀再取反。正值对应向外侧弯，负值对应向内侧弯。`bend_side` 是弧线的描述。几何关系依赖于顺着刀向、侧滑较少的假设。双脚接冰、交叉步和刹车时须特别谨慎。
- `apparent_bend_px` 在同一中央相机中，将首、中、末三个拟合位置按无畸变投影比较，取中点到两端直线的垂距。要求其至少 2 像素且不低于中点观测残差中位数。另要求弯曲量绝对值至少 2 厘米，中央和周围采样的拟合速度分别至少为 1 和 0.6 m/s，方向余弦绝对值至少 0.65，可见刀长中位数至少 12 像素，残差中位数至多为 2 像素加中央方窗边长的 5%。
- `window_ok` 比较半窗 0.16、0.24 与 0.32 秒，要求弯曲与前后滑符号相同且短、长窗方向余弦绝对值至少 0.65。`omission_ok` 逐次移除一幅画面，`heights_ok` 用两种随时间二次变化的假设高度进行对照，分别在中央或两端增加 12 毫米。均检查两种方向符号是否改变。`screened` 要求通过基准条件和上述三项。`comparison` 在侧倾有内外判断时比较两者，`sensitive` 和 `unavailable` 均应保留为未定。
- `pixel3_ok` 和 `pixel6_ok` 单独测试对相关图像偏差的敏感性。设 `n` 为投影弦向的图像单位法线，每幅的两端同时加 `±A(2(t/T)²−1)n`，`A` 取 3 或 6 像素，重新求解。正负两种偏移都要保持弯曲和滑行方向。两项未加入 `screened`。偏移大小只代表试验条件。`central_test_error_px` 是抽去窗口中央画面重算后，与被抽去的检测中点的像素差。`manual_test_error_px` 与 `manual_joint_error_px` 分别比较抽帧预测、完整三维投影和留出标记。后者的三维解用过中央图像观测。

参考节目 5,168 个接冰采样中，2,277 个能拟合基准弧线，919 个通过筛选。2,848 个已有内外刃倾向的接冰采样中，764 个可与弧线比较，其中 749 个方向相符，15 个有分歧。再要求通过 ±6 像素试验，余下 520 个，其中 515 个相符。主机位贡献了 764 个中的 691 个。原始刀端中点在 91 处可读留出标记上的误差中位数为 3.16 像素。既有可用的中央检测，又能拟合且有留出标记的 34 处，抽帧预测与完整解的中位误差分别为 5.04 和 3.28 像素。这个子集、重叠窗口和相互依赖的处理步骤都限制了结论。不得把相符比例解释为用刃准确率。

分歧示例为 #2490 右刀。三维鞋刀为内刃倾向，弧线向外侧弯。低机位下，身体中心冰面投影处的图像纵向一像素约对应 20.5 厘米。窗口内由刀端得出的弯曲量约 94 厘米，中央相机可见弯曲仅 4.7 像素。改变检测位置 6 像素的试验能使符号反转。此类结果适合回看，不宜按局部半径计算生理负荷。

在有 NumPy 的 Python 3.11 环境中可运行 `python examples/blade_arcs.py --results <program>/results --out my_arcs`。5.5 毫米的中点高度乘以装备比例（优先取 `summary.json` 顶层或 `entity_binding` / `body_model` 内的 `gear_scale`，否则取 `body_scale`）。在干净检出环境中，`python -c "from tests.arc_numeric import synthetic; synthetic()"` 可直接离线验证 80 条已知运动轨迹、带畸变移动相机、坐标正反投影、前后滑方向、左右脚、缺测和留一；在含有 `./results/` 的已构建节目目录内运行 `python -m tests.arc_numeric` 会进一步核对导出表 `./results/blade_arcs.csv`。合成测试只用于验证实现。
