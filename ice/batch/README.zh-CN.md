# 多节目离线库（批处理管线）

[English](README.md) · **简体中文**

> [!NOTE]
> 本管线用本地持有的转播媒体构建多赛事节目库。原片路径只作为命令行参数传入，从不存储；
> 库中只保留文件名、摘要和时间区间。仓库不附带任何媒体、模型权重或已生成的节目库
> （`library/` 在本地构建）。验收只针对数据：按数值输出和回放数组核验，不需要浏览器收据。
> 另见 [v2 数据说明](../../docs/V2.zh-CN.md)、[方法](../../docs/METHODS.zh-CN.md)、
> [复用](../../docs/REUSE.zh-CN.md)和[仓库说明](../../README.zh-CN.md)。

从仓库根目录调用 `python run.py batch --help`。所有子进程将当前目录设为目标节目，
通过 `ICE_ASSET_HOME` 只读共享根目录的引擎、通用模型和模板。不要在仓库根目录直接执行
`python -m ice.scan` 等写缓存的模块。网页从 `library/index.html` 打开，无需服务器。
原片位置只在切片时用作命令行参数，库中只存文件名、摘要和区间。

`batch` 的动作：`status`、`media`、`decode`、`prepare`、`venue`、`register`、`stage`、`solve`、
`refresh`、`viewer`、`review`、`verify`、`browser`、`present`、`index`、`links`、`journey`、
`report`、`baseline`、`mirror`、`accept`、`slim`。`--segment` 默认为 `junior_women_sp`
（`slim` 默认处理全部小项）。

## v2 全库数据验收

已发布的节目库使用 `validation_scope = data`。单元测试发现包含 `ice.batch.test_pipeline`。
下面的命令覆盖两个赛事的三个小项，也复核首批锁定节目。它们不启动浏览器。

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

`verify` 重新写入验证记录。它要求 TRC、C3D、GLB 与姿态对应，读回鞋壳、钢刃、靴筒网格及动画切线，
并用曲率上界验证采样之间的间距。回放数组独立解码。`accept` 另核对原片、人工复核、索引、工程报告与链接。
首次发布前先按下文完成图板复核与索引、报告生成。

## v2 冻结感知重拟合

[数据说明](../../docs/V2.zh-CN.md)列出展示窗、标定复算、同人分节测量与验收条件。已完成感知的
`venue` 项目按下例运行。选中项需处于可写状态，`meta.json` 的 `cut_review` 需与原片哈希一致。

```powershell
$targets = @("--event", $event, "--segment", $segment, "--program", $slug)
python run.py batch stage @targets --stage fit --reuse-perception --calibrated --force
python run.py batch stage @targets --stage export --stage audit --force
python run.py batch verify @targets
```

第一步重建与相机和时钟有关的几何观测，检查缓存及求解代码的哈希。感知缺件会在启动前报错。
推理输出作为只读输入复用。场馆管线通过 `ice.util.get` 在内存解码所需画面，不写帧目录。
首次建库仍需完整推理以生成这些输入。

`--force` 从该阶段的第一条命令开始执行。`--calibrated` 从冻结的观测重建分节人体和初值，
依次完成拟合、接冰、约束求解与无钢刃观测对照。手部和最终导出跟随主解 `stance`。
求解日志保留每条命令、用时和摘要，可用 `python -m ice.batch.fitstats $project`
复算优化调用次数与局部覆盖率。对照求解单列，同一时刻多次局部修正只计一次覆盖。

对比表中的 `motion_quality` 固定旧版支撑腿样本和高置信像素目标。五帧窗口仅含同镜头、同原片帧、
单视角的实测滑行，剔除旧版背向刀及异常急转的邻域。局部坐标原点为左右髋中心，横轴随髋线的水平投影转动。
用相邻四帧三次插值预测中心帧，位置偏差以毫米计，钢刃方向和面法向偏差以度计。
分左右合并相距不超过 100 毫秒的同侧超限点，排除窗口会断开计数。位置阈值 5 毫米，角度阈值 0.5 度。
几何和碰撞检查仍覆盖完整交付窗口。

完成全部复核后运行 `python run.py batch slim --keep-perception --dry-run` 查看候选，
再去掉 `--dry-run` 执行。该模式保留推理和相机缓存。安卡拉首批锁定的 3 套按同一标准复核，
保持原交付批次。运行 `python -m ice.batch.bundle --event ankara_2026` 重建非首锁节目的增量运动数值包（`motion_bundle.zip` 与 `motion_bundle.json`），
加 `--verify` 可单独逐项核验文件和压缩包。

本地有 `V2_COMPARISON.csv` 和 `V2_COMPARISON.json` 时，运行 `python -m ice.batch.comparison`
核对节目集合、结果哈希、展示窗和新版实测数值，并校验 CSV 的每一列。对 `selected_turns`
里的复核片段，还会核对前后的脚别与片内帧号，在各自采集时钟上独立重算合格短窗、最大转角、
踝位移与扭转范围。保留了旧版目录时，加 `--baseline $previousLibrary` 可从两版姿态复算分节长度、
身高估计、刀向及相同像素上的重投影残差。旧目录须按原目录结构保留各套的 `meta.json`、
`results/pose.npz`、`results/schema.json` 和 `results/summary.json`。该核验无须读取模型权重。

对于保留了场馆静态平差记录的节目，`--baseline` 同时重算 `frozen_camera_checks`。
先匹配两版源曝光并取双方都实测的视图，再按复核后的采集时钟配对。用两套相机分别反投影旧版的
同一组关节点及刀端像素，核验同时交会、相邻切镜、足耳高度变化和固定直立姿态下的机位差。
只读两版交换结果，不需要旧的相机工作目录或原片解码。

如需在同一批节目后续重拟合后刷新两张表，先完成新版数据验收和图板复核，再运行下列命令。
未指定 `--rebuild-from` 时只读。

```powershell
python -m ice.batch.comparison --baseline $previousLibrary --rebuild-from library/V2_COMPARISON.json
python run.py batch index --event chongqing_gpf_2026
python run.py batch index --event ankara_2026
```

刷新只沿用基线标识、节目顺序、复核片段、档案编号和档案身高。先核对切片与基线姿态摘要，
重新测量每一套，再附加档案字段，写入 JSON 和 CSV 后读回复验。所有数值来自已完成的导出和验收记录。
场馆标定和人体求解均不读取对比文件。

v2 所有项目均在 `meta.json` 标明 `validation_scope` 为 `data`。对三个小项逐一执行 `verify`、
`index`、`report`、`index`、`links` 和 `accept`。回放按 `data.js` 二进制数组、姿态时间轴和
GLB 变换复核，无需浏览器收据。重庆原有切片标明 `media_check` 为 `packets`，按原片摘要、
逐包载荷和时间戳核对。安卡拉沿用逐帧解码比对和音轨核验。即使元数据已锁定，也复算当前回放数组和
鞋靴间隙。旧版浏览器记录不计入本次验收。

## 增加赛事或小项

1. 以小写字母、数字、连字符和下划线命名目录。场地几何或机位改变时，使用新的
   `library/venues/<venue_id>`。全新固定机位可按下文的联合标定流程提供测量资产。
   已有同场先验时可复用。旧场馆抽取器使用注册好的 main、low、wide、overhead 四路缓存。
   首次从同场基线抽取可运行 `batch venue --event <event_id> --baseline <已标定项目>`，
   保留后续增加的地标和机位。未标定的场馆仍需建立尺度、静态参考、冰面控制点和镜头先验。
   不要沿用另一场的相机中心。
2. 建立 `library/events/<event_id>/event.json`，提供 `schema`、`event_id`、`name`、
   `venue_id`、`venue` 及 `segments`。每个小项登记 `id`、`name`、`index`、`data`，
   其中后两项分别为相对于赛事目录的 `<segment_id>/index.html` 及 `<segment_id>/segment.json`。
   同一小项可有共享转播源，也可逐套指定来源。后者在 `segment.json` 标为 `source_scope=program`，
   每行保留该套独立的来源和切片信息。
3. 建立 `<segment_id>/<slug>/meta.json`，写入 `skater_name`、`slug`、三个所属 ID、
   `source_broadcast`、`source_audio`、`source_slice_s`、`appearance` 和 `status`。
   两个媒体对象各含文件名 `name` 和原始 `sha256`。音画同文件时两者相同，可以省略 `source_audio`。
   纯视频必须显式写入 `"source_audio": null`，省略键仍按合轨处理。分轨时另填实际音频文件名和摘要。
   新建的纯数据项目设置 `"validation_scope": "data"`。在赛事的小项条目中可用 `locked_metadata`
   将既有节目目录名映射到 `meta.json` 的 SHA-256，追加时先核对绑定，跳过旧节目的写入和封面生成。
   `source_slice_s` 使用原片显示秒数 `[start,end)`，`order` 可指定独立片源的显示顺序。
   状态初值为 `processing`。`catalog_frame` 可指定一帧作为封面。可选的 `cut_review`
   写入切片摘要、建议起止秒数、起姿、动作和收势代表帧、下一镜头类型及取舍说明，
   字段与本场新建节目的元数据一致。索引器从本节目输出生成 `links`、`review_summary`、
   `metrics_summary` 和 `checks`。禁止写入盘符或指向库外的链接。

<a id="capture-clock"></a>
## 片源与拍摄时钟

向 `--media-file` 传入一个完整文件名，指定一个 `--program`。
先逐 PTS 核对首尾。起点须是关键帧，终点是可独立截断的下一帧时间。接口精确到毫秒。
分轨输入用 `--media-root` 匹配两个文件名。重封装保留原始视频负载和顺序，同时平移 PTS 和 DTS。
有音频时保留覆盖起点的包及其负起始量。纯视频不补静音轨，实际流结构和声明必须一致。
`logs/media.json` 核对每个视频包及存在的音频包，记录源视频半开帧区间。
纯数据项目自动逐帧复核，其他项目可加 `--check-decode`。从原片首帧开始解码，
对照切片核对相对 PTS 和各平面像素，写入 `logs/decoded.json`。
`logs/audio_comparison.json` 给出波形相似度及分窗时延，纯视频记录 `skipped` 与 `no_source_audio`。
波形检查适合几分钟的节目和解码为平面浮点 PCM 的原音轨。静音窗不估时延。
重排视频还检查排序后的 PTS 连续性。片尾允许音频包跨过最后一帧。

```powershell
$py = '.\.venv\Scripts\python.exe'
$targets = @('--event',$event,'--segment',$segment,'--program',$slug)
& $py run.py batch media @targets --media-file $sourceFile --check-decode
# 分轨节目将上一行的 --media-file $sourceFile 换成 --media-root $originals
& $py run.py batch prepare @targets
```

查看 `work/cadence.json` 的全片判定、局部扫描、原片帧数和有效采样数。
有稳定重复周期才折叠周期帧。局部报告供复核，混合时钟要先分段。
原生 50 fps 无重复时逐帧求解，速度和转速按 20 ms 计算。
在 30 fps 上每 6 帧有 1 个重复的转播仍用 25 Hz 求解。回放均按原始 PTS 定位。
`acquisition_offset` 表示镜头首帧相对于去重视图序号的偏移，以有效采样为单位。
切口间隔为 1 +（新镜头首帧偏移）−（旧镜头末帧偏移）。
为 0 时两帧共用同一采集时刻，为负时有更多重合。核查关节射线、轮廓极值及扣除
整体偏移后的相对运动，保留相互冲突的证据。插值缺口和同刻多视角在导出中保留标记。
`capture.csv` 中的 `rotation_clock_turns` 是从首个有效采集时刻开始累积的有向参考转数。
同一动作的两个端点相减，与 `events.json` 的同名字段对应。平滑导数 `rotation_clock_rps` 以周每秒计。
`torso_unwrapped_turns` 是双肩和双髋横轴的水平朝向，身体侧倾、变姿时可能短暂反摆。
`torso_heading_index` 表示估计该朝向的图像和几何条件，补间及特写留空，参考时钟接续处记 0。

已知镜内有缺失时，可在对应镜头中按递增顺序写 `acquisition_steps`。每项为
`[原片帧号, 与上一个有效视图相隔的采集步数]`。例如 `[[411,2],[530,3]]`
表示抵达 411 帧时跨过一个时刻，抵达 530 帧时再跨过两个。余下步长仍为 1，
直至新切镜按自己的首帧偏移重新计时。转播短暂停帧且能从背景与人体同时确认时，
可将停帧的步长显式设为 0。每帧仍有独立 PTS 和视图索引，但共用同一次采集和 PTZ 姿态。
停帧结束的间隔仍须根据位移复核。静止动作不能据此自动折叠。
采用静态机位联合标定时，先完成 `register`、`inspect`，再在节目工作目录运行
`python -m ice.batch.spacing`，按背景平移和变焦、去掉背景运动的人体位移筛选候选。
核对原片、缓存与前后动作，注意加速和微动可能误判。复核后才写入镜头、重做相机配准和后续求解。
程序不会依据候选自动改钟。

## 同场计算

以下命令在 PowerShell 中使用已安装依赖的解释器，示例选择一套节目。省略 `--program`
会依转播顺序处理本小项所有适用节目。重算流程自动排除镜像。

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

- 将 `$originals` 设为源媒体目录。此例使用 1080p、30 帧/秒、毫秒 PTS、独立
  AAC 轨及可直接解码的 VP9 关键帧。先用 `ice.batch.media.survey` 检查边界，取左闭右开的
  原转播 PTS。已有切片只作逐包核对。新切片生成 `ice-project.json`，项目配方为 `venue`。
- 在 `prepare` 前写入本节目的 `program.json`，含 `sha256`、`dimensions`、`appearance`、
  `views` 等。逐镜头给出 `id`、`type`、连续覆盖原片的半开 `range` 和以有效采样为单位的
  `acquisition_offset`。按需填写 `opening_dissolve`、`box_edits`、`panel_x_px` 与
  `reference_frame`、`floor_controls`。开场特写不参与绝对坐标测量。检查出画和遮挡，尤其是
  远景跳跃和俯拍。配准完成后核对切镜前后、背景留出误差及 `work/sync_audit.json`，
  在 `clock_review` 记录时延取舍。传统四路缓存流程中已有右端机位应使用默认固定中心。
  `--enroll-right` 只用于全组联合重估该中心，随后所有相关节目都要重新配准。
- `inspect` 提供初始候选。相机时钟复核后，若原片、人物框、模型输入与执行参数未变，
  `difficult` 会逐个核对七组旋转裁片的选帧和输出长度。全部相同才保留图像检测记录，
  `--force` 总是重做。时钟修订后的三维拟合和导出仍需重新运行。

  **复核标注。** 核看原片后编写 `annotations/review.json`，绑定本节目的 SHA-256。
  完整复核用 `complete_events`，列出 `score_graphics`、`flights`、`spins` 和
  `step_review`。帧号从 0 起，起跳和落冰为最后、最先接触帧，动作约束两端均包含。
  L/R 表示选手本人左右。按画面填写 `observed_support`、`knee_slide`、`hand_ice`、
  `pose_relations` 等。只有能追踪穿越的关节才填写 `image_order`。
  格式为 `[首帧, 末帧, 关节, 坐标轴, 侧别]`，`x` 标画面靠左侧，`y` 标靠上侧。
  可选 `ankle`、`knee`、`hip`、`shoulder`、`elbow`、`wrist`、`ear`。肘腕、膝踝、眼耳各自一起换侧。
  肩和髋可单独校正。双踝重合时可沿两膝的投影顺序追踪交叉。

  在同一已标定镜头内，若能从遮挡前后追清哪一侧挡住另一侧，用 `occlusion_order`
  记录 `[首帧, 末帧, 关节, 近侧]`。关节可选 `knee`、`ankle`、`shoulder`、`elbow`、`wrist`。
  落冰扫腿中游离脚经过支撑腿膝前时，可用 `ankle_knee` 指定近侧踝在对侧膝前方。
  使用肢体尺寸决定软约束间距，不把可见性标注当作深度观测。

  对转体跳空中双踝交叠稳定的部分，可用 `held_air` 记录 `[首帧, 末帧]`。它只限制在旋转坐标系内
  双踝的相对速度，区间必须在同一跳腾空内部，不能覆盖起落和打开动作。
  `held_spin` 只填原片中姿态基本不变的旋转局部区间 `[首帧, 末帧]`。
  初值利用同一镜头旋转中的投影，由投影方程的最小特征值筛除深度不可靠的更新。
  求解时在随身体旋转的坐标中约束肢体速度及约 160、360 毫秒间隔的相对位移，
  不约束圈数，不跨越腾空、空缺时刻和换姿过程。`pose_relations` 可用对侧 `shoulder` 作收臂参照。
  对能逐帧辨清双手合拢的区间，可填 `[首帧, 末帧, "L_palm", "R_palm", 模板间距米]`。
  该项只约束双手中指掌指关节之间的距离，不指定肘的朝向，也不判定手指接触。
  蹲转中手臂换姿、游离靴仍固定时可单列 `held_skate`，填 `[首帧, 末帧, 游离侧]`。
  它只限制两踝相对位移与游离靴转向，要求对侧支撑、一段连续旋转及无腾空。
  手掌靠近鞋带的参照点用 `L_laces` 或 `R_laces` 表示，区别于握住刀身。

  双足大一字等动作可为左右脚分别填相互重叠的 `observed_support`，两刀都需贴冰。
  单侧字段 `review_support` 保留最后列出的参考脚，双刀接触看 `contact`，不推断载荷。
  `visible_free` 仅用于确认离冰的脚，另一脚须有明确支撑记录。启用 `segment_clearance` 时，
  接触分类完成后对这只脚的最低刀点使用 14 毫米的软间距约束。擦冰与离冰无法区分时留空。
  `above_knee` 用于游离脚踝在图像上高于对侧膝、却被检测器误配到支撑脚的区间。
  两者都采用含首尾帧的 `[首帧, 末帧, 侧别]`。

  `limb_review` 中的 `[起,止,"L","extend_far"]` 或 `extend_near` 适用于同镜头内
  已核对另一脚支撑、自由腿伸直并靠近视线方向的情况。须包含在同侧 `visible_free` 区间内。
  远近相对于同侧髋。用踝部观测射线与髋部可达球面作初值，保留屈膝和投影残差。
  `lift_far` 用于远侧屈膝抬腿，不要求伸直。未观测处仅插初值，不增添图像坐标。
  同一数组的 `reach_near` 和 `reach_far` 用于从前后帧确认的展臂，远近相对于同侧肩。
  尚不能断定远近时可用 `reach`，只软约束屈肘。手腕误检到衣料或另一只手时，
  `wrist_occluded` 关闭该段该侧的腕和掌根观测，保留低权重肘观测。

  `outline_omissions` 的 `[起,止,"L","leg"]` 或 `arm` 用于原片可见而分割漏掉的肢体。
  仅在指定侧、指定时段解除相应肢体的轮廓外惩罚，保留轮廓覆盖项和原始观测。
  若腕、踝有可分辨的对应检测，则保留其稳健重投影约束。成品图集可对照分割边界、裁框和肢体投影。

  `boot_occluded` 抑制遮住的单侧靴刀观测，`toe_steps` 允许有图像证据的点冰步抬跟，
  两者同样按原片闭区间填写。`pick_contact` 只用于已标注抬跟且能确认刀齿触冰的片段，不推断承重。
  若确认踝点低于画面下缘，可在 `boot_occluded` 中附加第四项 `"below"`。仅在已标定的
  单个镜头内填写。此时移除下腿、鞋靴的外轮廓限制，保留可见膝点，踝点纵坐标只受下缘单侧约束。
  挡板、衣物或对侧腿遮住的鞋仍用三项形式，单独裁掉刀尖时不要据此标记踝点出画。
  若起身或点步时刀尾明显高举，可在 `toe_steps` 附加第四项 `"steep"`，
  对大俯角加软约束，按俯角调整靴侧倾的约束。接冰需要另有 `pick_contact` 等证据。

  若原片能辨清刀尖刀尾的相对方向，可在单一已配准镜头内用 `rail_order` 记录
  `[起,止,"L" 或 "R","x" 或 "y","tip" 或 "heel"]`，最后一项为画面靠左或靠上的端点。
  融合后的刀端检测若在已标轴上顺序相反，且间隔同时超过 3 像素及模板 35 毫米的投影尺度，
  将该次该脚的刀端拟合权重置零，保留原像点。两端近乎重合时仍保留观测权重。
  启用 `segment_clearance` 后，起跳前或落冰后 120 毫秒内，支撑刀有同镜头连续三次曝光的
  清晰、方向一致的低倾角检测时，末轮保留其图像方向约束。排除提踵、腾空、旋转和叠化。
  该项不要求刀身在三维空间水平。抬跟时若两轴都能判读，且连续三帧实测方向吻合、投影长度接近刀长，
  最后一步可对弱检测保留投影分量的软下限。撤去刀刃观测的对照试验也会撤去此下限和支撑刀图像方向约束。
  `rail_order` 不指定深度或接冰状态。正对镜头或两端难分时留空。

  跪滑、坐冰或低弓步后腿确认冰鞋侧面贴冰时，按 `[首帧, 末帧, "L" 或 "R"]` 写入 `boot_slide`，
  让靴侧靠近冰面，解除该侧刀刃直立和强制至少一刀着冰的假设。它不表示测得了载荷。
  若可辨明鞋尖向下、鞋面擦冰，可将第四项设为 `"toe"`。此时放宽侧躺朝向约束，仍区别于刀齿点冰。
  对跪姿中能辨明下肢已定、上半身继续运动的区间，可另填 `settled_kneel` 的 `[首帧, 末帧]`。
  只约束下肢相对髋部的形状和靴朝向，不固定绝对位置。须有同侧膝触冰记录，且不跨腾空、旋转或不可见区。
  如静止持续跨越标定好的切镜，先以两靴都可见的姿势初始化被遮挡段，再联合约束相对形状。
  两个机位共用的采集时刻只计一次。若膝或靴已经转动，应当分开标记。

  **滑行姿态。** 根据上一步两端点在采集时间前后各 40 毫秒的位移，按较慢一端的速度及连续接触程度
  抑制过大俯角。旋转、腾空、点冰步和无场地定位区段不适用。另一刀可能接冰时减弱约束，
  单次拟合内权重固定。

  **体型比例。** `results/validation/body_scale.json` 保存体型缩放和分节骨长。筛选上身近直立、
  近乎平刀的支撑腿，以冰面和踝点定距，用相机射线与局部深度差还原髋、膝、踝。
  同一曝光内先合计股骨和胫骨长度。每个机位每侧至少 8 个样本，按组取总长及股骨占比的中位数。
  伸展样本充足时提高髋踝跨度的权重。各组稳健加权，小样本连续收缩至模板，腿长倍率限于 0.96–1.10。
  同一人的多套节目可共用 `annotations/segment_pool.json` 内的分节估计，或通过 `ice-project.json` 的 `entity_binding`（`require_entity_binding: true`）显式绑定同人同期的 `BodyRevision` 与独立的 `GearRevision`，见
  [v2 方法](../../docs/V2.zh-CN.md)。v2 与绑定导出中的冰刀与鞋靴尺寸均跟随 `gear_scale` / `gear_m`，而非体型比例
  （见 [v2 数据说明](../../docs/V2.zh-CN.md)）。

  **间距与抓握。** `grip_fit=wrap` 启用掌指到有限刀段的抓握约束。`segment_clearance=true`
  增加肢段与鞋刀间距约束，同时限制腕部与同侧肩过近及肩腕距离的急变。拟合时把相邻采集时刻六等分，
  在五个内点检查肢段、头部、躯干和鞋刀的直线插值，并在迭代阶段之间更新过近线段的分离方向。
  插值只供间距约束，跳过缺帧，不作为新观测导出。同时启用两项时，还会按采集时间限制手掌在
  刀架局部坐标中的滑动。

  `head_passes` 限同镜头中连续出现的头相对髋的水平正峰，中间必须有反向摆动。
  在已复核周期内，若肩髋横轴接近竖直，水平角改用时钟及两端方位衔接。
  标志位 32768 与 `events.json` 中的 `yaw_bridges` 标明影响范围和原始转数。
  开启 `segment_clearance` 后，末步垂直校正还会计算侧倒冰靴的椭圆截面下缘，
  以及躯干、肢体和手指各标记点的最低处。观测帧逐帧整体竖直平移，关节相对位置不变。
  校正量见 `work/ground.json`。对标定有效的缺帧，用插值踝点及正交化的冰鞋方向恢复等长刀轨与鞋面点，
  再按最低点整体抬升。`schema.json` 的 `gap_lift_m` 只记需要上移的采集序号和米数，
  `tests.dataset` 根据 `boot_sections_m` 逐个时刻独立复算最低点，并核查刀长、朝向、踝点和刀身的几何关系。
  图集清单的 `diagnostics.spin_direction` 单独用头部中心、双肩、双髋的平面坐标拟合逐时刻转角。
  在 160 毫秒窗口内，相对整段旋转方向低于 −0.2 周/秒的区间会进入图集复核。
  该值用于发现遮挡时的错误反转，变姿和编排中的反向动作要与原片比对。
- 复用 `ice.skate_labels` 的时间留出划分。审计读取 `annotations/blades.json` 及绑定摘要的
  `blade_protocol.json`。有独立的 `checks.json` 和 `support_checks.json` 时会额外评估。
  场馆专用鞋刀权重由 `blade_profile`、`boot_profile` 选择，默认使用根目录原权重。
- `solve` 接续各阶段，包括困难帧、拟合、核心导出、图集和数值校验。检查点和日志分别在
  `work/run_*.json`、`logs/`。单独重跑使用 `stage --stage <阶段名> --force`。
  模型或算法代码变动后，从受影响的阶段强制重算。仅重做导出和审计可用 `refresh`。
  变更动作标注后应重新运行 `solve`。全流程不写根目录基线。
- `meta.json` 中可选的 `illustration` 对象使用六位 sRGB 色值，基础字段为
  `bodice`、`skirt`、`trim`、`seam`、`accent`、`piping`。可加 `boot_cover`、
  `upper_L`、`upper_R`、`fore_L`、`fore_R` 指定包鞋袜和袖子。浅发时另给
  `hair`、`highlights` 和 `brows`。仅用于区分示意模型，和参与观测的 `appearance`
  分开。可用 `gloves` 着色手套，`costume` 与 `illustration` 并列，接受 `drop`（裙长，米）
  和 `asymmetry`（不对称量，米），并读取色板中的 `hem`、`flower` 和 `leaf`。
  仅更新姓名和显示配色时，`batch viewer` 可从根目录模板重新生成本节目的回放外观，
  保留原来的 `data.js`。发布时用 Python 重新核对数组、链接及工程报告。

## 联合标定与本场鞋刀模型

`venue.json` 设为 `registration=surveyed_ptz` 时，`batch register` 读取本场共同测量的固定中心、
冰面尺寸和上沿高度，按切片摘要匹配 `controls` 中的文件及其摘要。每镜头以首帧号加下划线为前缀，
`id` 绑定机位，`knots` 存帧号、三角度（弧度）、焦距自然对数及径向系数，
`rays` 存帧号、静态像点和对应的两个射线角度及留出标志，`ice` 存冰面线或圆的检验点。
控制文件由本场联合标定提供。新镜头要先补测，不能按节目顺序套用。
`ice.batch.rail` 针对蓝色上沿，`ice.batch.survey` 用本节目全速光流和围板约束细化，
在 `work/camera_test.json` 报告留出像差。机位确有平移时应改用 `moving` 或 `floor` 控制。
近景报局部姿态，可在 `local_body` 指明可见范围，不能算入全场距离。

联合测量的镜头控制只用于初始化。若改变采集间隔、镜头配准或场地参数，
在所有目标片导出后运行 `python -m ice.batch.atlas EVENT SEGMENT --rebuild`。
它只针对 `surveyed_ptz`，从成品相机矩阵、解码帧和静态特征缓存重建图谱和正射图。
先在临时目录核对特征逐点投影，通过后更新该场馆。节目编号取 `atlas_index`，
与小项排序无关。键值为节目编号乘以 100000 再加原片帧号，每套帧号须小于 100000。
不带 `--rebuild` 时仅用成品、控制文件和场馆资产核验，可在无工作缓存时运行。
特征回投检查的是图谱与相机版本的一致性。实际图像残差请看 `camera_test.json` 的留出项。

场馆适配先冻结每套的 `blades_test.json` 和协议，保存根目录通用基础权重（`weights/blade_full_{124,329,647}.pt`，不随仓分发，获取与训练边界见[复用指南](../../docs/REUSE.zh-CN.md)）的表现，再按时间留空划分训练、
验证和测试。各套来自不同原片时可用 `python -m ice.batch.pool EVENT SEGMENT PROFILE`
在本场合并训练，只按验证集选择权重。使用新名称，训练器不覆盖已有模型。
在 `ice-project.json` 指定 `blade_profile`，需要在鞋靴特写裁剪中也使用时再设
`use_blades_on_boot_crops=true`，从 `inspect` 开始重做后续阶段。

重配准后如需在完全相同的裁片上复测，保存初测的 `ids`、`proposal`（每帧两个图像中心）、
`extent`（每帧边长）和切片 `sha256` 到 `annotations/blade_proposals.npz`。
在项目文件中填写此压缩包的 `blade_proposals_sha256`。加载时检查摘要、视图顺序和形状，
审计时逐项核对集成的输入。仅用于同一切片、同一图像缓存下的对照。

## 发布和验收

查看每套的 `results/validation/visual/index.html`，对疑点回查原片及相邻帧。
修订、重算后重新审阅。最终用 `batch review @targets --note $finding` 记录本次观察，
多条可重复传入 `--note`。命令核对原片、姿态、复核标注、清单及每页图像，不会自动生成结论。
数值有效性按数组的 `camera_ok`、`capture_ok` 及 `camera_count` 检查。回放从原片帧出发，
依次查 `source_to_view` 与 `view_to_capture`，不要把重复帧和跨镜头重叠当作独立采样。

```powershell
& $py run.py batch verify @targets
& $py run.py batch index --event $event
& $py run.py batch report --event $event --segment $segment
& $py run.py batch index --event $event
& $py run.py batch links
& $py run.py batch accept --event $event --segment $segment
```

每套单独执行 `verify`。`tests.dataset` 按 NPZ 定义的名称还原身体、手指与冰刀共 76 个标记，
与 TRC 逐行对齐，再检查 C3D 和 GLB。TRC 行号及 `markers.json` 的 `missing_rows` 从 1 起算，
减 1 后加 `first_u` 得到采集序号。GLB 隐藏时刻在 `scene.json` 的 `hidden_u` 中直接使用采集序号。
场馆流程用 Python 检查 C3D、TRC、GLB、NPZ 和回放数组，
在姿态导出后按实际采集顺序复算肢段、双刀、鞋靴及抓刀距离。间距检查也覆盖补间和特写续接。
抓刀按手和刀的配对统计，逐帧取指骨到有限刀轨的最短距离。结果及输入摘要记在 `logs/verification.json`。
其中 `geometry.interframe` 对相邻时刻的线性轨迹先做八等分检查，再用端点相对速度上界验证区间内的间距。
无法排除越界时继续二分，仍不能确定的区间记入 `unresolved` 并阻止通过。原片帧为 −1 时查采集序号。
刀向由骨盆系沿大小腿输运至踝部，再与可信的屈膝平面平滑融合。即使完全伸膝，也保留脚尖方向约束。
初值用整段方向消歧，求解时联合限制轴向转速和稳态滑行侧滑。`verification.json` 的 `axial`
记录相对骨盆的短窗转向检查及背向样本数。

松刀时若屈膝方向在水平面内发生强烈反转，且多帧可见的膝、踝与画面明显不符，先以松手前大腿的
纵深方向为参考，在关节投影射线上按原肢段长度重估游离腿的初值。只在同一镜头、同一旋转、
对侧单足支撑且采集连续时启用。切镜、重叠曝光或观测不足时跳过。

开启 `segment_clearance` 的末轮求解会重新检查手臂深度初值。肘部在镜头前后两种位置可能产生相同投影。
若连续画面中的关节检测和多种增强视图的三维估计都支持伸臂，分别考虑保留原姿态、翻转上臂或前臂
沿肩部视线的分量。逐镜选取时序连贯的初值，保留掌腕相对位置，再共同拟合全身。已标注的抓握、支撑、
手臂遮挡和伸臂，腾空、叠化、重复采集及切镜与缺帧相邻处保持原初值。消融试验从已拟合姿态开始。
单目视频不能唯一确定肘和腕距相机的距离。

高速滑行时，远端机位的纵深观测可能对一个像素的误差就很敏感。对于开启 `segment_clearance`
且已完成触冰推断的末轮求解，使用初始轨迹、机位高度和焦距估计该风险。仅沿视线快速滑行时，
软约束相邻两段水平弦速的变化。每段约 0.22 秒，按采集时钟取点。失去标定、腾空、旋转、低弓步和手、
膝、鞋面或坐姿触冰区间不参与。单项峰速仍是估计值。

在同样的末轮初值处理中，用两耳中点、鼻、左右耳构造面部坐标系，以肩线和肩髋连线构造躯干坐标系。
若两者的相对转角短时越过 130°，只在单个镜头、单视角且采集连续时，尝试从前后相对转角回到 90°
以内的两个姿态插入旋转向量初值。最长区间为 0.60 秒。保留头部中心和脸部点间距离，随后重新拟合，
角度阈值只用于挑选初值。

`geometry.contacts` 检查标注的起落脚、支撑、点冰、游离脚和跪滑状态。同一视图的两脚分开计数。
点冰检查刀齿端是否为最低点且在接触容差内。按分镜偏移和例外步长逐项重建采集映射。
这些线段检查不能确定皮肤或衣物表面有无接触。双刀离冰且手掌支撑的倒立动作可用 `hand_support`
填写含两端的帧号对，必须逐帧有 `hand_ice` 掌部触冰依据。支撑码 8 表示手撑冰，4 表示腾空。
骨盆承重用 `seated` 的帧号对记录，支撑码 9。可同时标手、膝或鞋面接冰，不能再指定刀刃承重或倒立。
缺图处支撑码一律为 0，即使该采集时刻在腾空区间内也不根据插值补造支撑观测。

完成整个小项后再生成工程报告及索引。`index --event` 刷新指定赛事和全库入口，只读合并其他已发布小项。
无参数 `index` 只补缺失小项和重建入口。`links` 始终遍历全库。轻量回放供人工抽查，
纯数据项目按数值与回放数组验收。需要完整播放证明的节目另外生成浏览器记录。
