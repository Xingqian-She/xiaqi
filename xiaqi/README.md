# 自对弈与训练运行手册

宿主机从[常用命令](../README.md#跑通自对弈与训练)开始。容器内把 `python launch.py` 换成 `python -m xiaqi` 即可运行实验及维护命令。仅宿主入口提供 [`try`](../tryout/README.md)、`prepare`、`test`、无实验名的 `doctor` 和两个查看服务。宿主使用仓库的 `runs/`，容器内隔离测试可另设 `XIAQI_RUNS_DIR`、`XIAQI_ENGINE` 和 `XIAQI_REPLAY`。

## 谁负责什么

要改变训练或补采顺序，直接读 [`run_schedule`](runtime/scheduler.py)。只想判断重启后下一项任务，执行 `python launch.py try plan`，再看[接续位置](runtime/position.py)。

```mermaid
flowchart LR
    CLI["launch.py / python -m xiaqi"] --> Run["runtime/lifecycle.py 实验生命周期"]
    Run --> Schedule["runtime/scheduler.py 选任务"]
    Pos["runtime/position.py 已提交进度"] --> Schedule
    Plan["plan.py 固定循环"] --> Pos
    Budget["runtime/budget.py 时钟和数量"] --> Schedule
    Schedule --> Collect["collect.py 采棋"] --> Client["engine/client.py ⇄ C++"]
    Schedule --> Train["train.py 一步更新"] --> Client
    Client --> Delivery["delivery.py 完局核对"] --> DB["database/store.py 逐盘提交"]
    DB --> Pool["refill.py 回填和追加"] --> Client
    Run --> Saves["experiment/checkpoints.py 发布快照"]
```

调度器持有实验写锁，子进程继承锁。一次只运行一项采棋或训练，控制命令可在任务中提交。接收循环把完局交给唯一的提交工作者，先核对棋盘尺寸、模型步数和版本，再按完局顺序逐盘提交。核对数目后再入池。棋规和标签只在 C++ 解释。[协议](../src/engine/协议.md) · [数据库](database/README.md)

## 选择棋盘尺寸

复制 [small.toml](configs/small.toml)，把副本中 `[selfplay]`、采集阶段和训练 `batches` 里三处 `board_size` 都改成 **9、11、13、15、17、19** 之一，使用整数。模板默认 9 路。`resume` 核对原配置，更换计划请用新实验名。直接调用引擎时可以[按请求切换尺寸](#按尺寸配置自对弈)。棋盘边长为 N 时，pass 是 N²，策略宽度为 N²+1。默认手数上限为 2N²+1，模板显式设置的 `max_moves = 6` 在六种尺寸上都生效。[动作表](../src/go_env/README.md#棋盘尺寸与动作) · [配置预检](../src/engine/settings.cpp)

例如把副本存为 `small-19.toml`，只改成 `board_size = 19`，在仓库根目录运行以下命令。

```sh
python launch.py new demo-19 --config small-19.toml --mode mixed --steps 1 --show-games 1
python launch.py resume demo-19 --mode mixed --steps 1 --show-games 1
python launch.py resume demo-19 --mode mixed --steps 1 --show-games 1
python launch.py doctor demo-19 --verify
python launch.py viewer demo-19
```

每轮采 2 盘，计划训练 2 步。每步从本实验的同尺寸池抽 4 个窗口，分成两块各 2 行。下表给出前三条命令的预期结果。

| 运行 | 本次采棋 | 保存的模型步数 | 本轮剩余训练步数 |
| --- | --- | ---: | ---: |
| 新建 | 第 0 步权重采 2 盘 | 1 | 1 |
| 首次续训 | 从库回填 2 盘，只做剩余更新 | 2 | 0 |
| 再次续训 | 使用刚加载的第 2 步权重再采 2 盘 | 3 | 1 |

在 `events.jsonl` 核对 `committed` 和 `collection` 的 `board_size`、`model_step`、`model_version`。第二轮采棋版本须与上一步的 `train_metrics` 和重启后的 `loaded` 一致。复盘页每轮可看一盘。在构建好的开发环境中，可用一条命令对六种尺寸分别运行[跨进程验收](runtime/board_size_test.py)，实验和数据库均在临时目录。

```sh
docker compose run --rm -T dev ctest --test-dir build -R '^collection[.]board_size$' --output-on-failure
```

## 多个经验池共存

单池配置 `[pool]` 只接收 `selfplay.board_size` 对应的棋谱。要从同一实验库回填多个尺寸，在新实验的 [small.toml](configs/small.toml) 副本中，把整个 `[pool]` 段替换成下面三段。两种写法互斥。

```toml
[[pools]]
board_size = 9
komi = 7.0
target_windows = 8
min_train_windows = 4

[[pools]]
board_size = 13
target_windows = 3
min_train_windows = 2

[[pools]]
board_size = 19
target_windows = 8
min_train_windows = 4
```

每种尺寸只能声明一次，须包含默认尺寸。每池要求 `1 ≤ min_train_windows ≤ target_windows`。目标和门槛均按实走起点计，整盘保留可略超目标。保留原 `[[plan]]` 时，混合模式只采 9 路，每步只从 9 路池抽 4 个窗口。未选中的池即使为空也不阻止本步训练。

`[training]` 的默认批量用于未指定 `batches` 的引擎请求及单尺寸基准，默认池须能容纳它。[计划](#编写循环计划)的每个训练阶段显式选择一个或多个池，各池容量须能满足所有选中它的阶段。

[回填](runtime/refill.py)按最新 `game_id` 逐页读取，直到所有池分别达到目标或读完。受管实验在写库前核对有效规则，回填时逐盘复核。读到未声明尺寸、贴目、手数上限或劫规则不符的棋谱时，报告棋谱 ID 和字段并停止训练。引擎的 [`status` 和 `add_games`](../src/engine/协议.md#状态查询) 都返回各池的盘数、起点数和就绪状态。需要核对逐盘明细时，向 `status` 传 `include_games=true`。

在构建好的环境中运行[三池验收](runtime/refill_test.py)。测试在临时库写入三个尺寸的短谱，给 13 路追加一盘 3 手棋，核对原来的两盘各 2 手棋被整盘淘汰，9 路仍有 8 个起点，19 路仍有 2 个起点。再分别以每页 1、2、10 盘重开引擎和数据库，按池对照相同 ID 和手数。

```sh
docker compose run --rm -T dev ctest --test-dir build -R '^engine[.]xiaqi[.]runtime[.]refill_test$' --output-on-failure
```

## 按尺寸配置自对弈

在上面的[多池示例](#多个经验池共存)中，把 `[selfplay]` 段替换成以下内容。继续使用 `small.toml` 里的 CPU 小模型。先写公共参数，再只写各尺寸需要修改的字段。

```toml
[selfplay]
board_size = 9
max_moves = 2
max_depth = 3
segment_length = 5
parallel_games = 2
encoder_batch_size = 2
decoder_batch_size = 2
encoder_batch_threshold = 4
encoder_max_wait_rounds = 8
fixed_budget = 4
board_impl = "reference"
mcts_selection = "full"
inference_cache = "branch_a"

[selfplay.by_size."13"]
segment_length = 2

[selfplay.by_size."19"]
segment_length = 1
budget_mode = "mixed"
fast_budget = 2
slow_budget = 8
slow_probability = 1.0
parallel_games = 1
encoder_batch_size = 1
decoder_batch_size = 1
```

| 尺寸 | 搜索段长 | 每手预算 | 并行盘数 | 默认策略门槛 |
|---|---:|---|---:|---:|
| 9 路 | 5 | 固定 4 | 2 | 1 |
| 13 路 | 2 | 固定 4 | 2 | 1 |
| 19 路 | 1 | 混合 2 和 8，本例总选慢搜 | 1 | 8 |

`segment_length` 为正整数，决定搜索每隔几手重新编码真实棋盘。`max_depth` 限制整树深度，`training.unroll` 和训练请求的 `unroll` 控制训练展开长度，三者独立。以上数值用于短局验收。

**继承规则。** 引擎先按目标尺寸构造默认值，再应用公共字段和该尺寸的覆盖项。省略两层的 `max_moves` 时，9 路上限为 163 手，19 路为 723 手。显式写在公共段的 2 手上限则对所有未覆盖的尺寸生效。也可给默认尺寸添加 `[selfplay.by_size."9"]`，其他尺寸不会继承它。

除选择尺寸的 `board_size` 外，棋规、预算、深度、温度、根噪声、认输、并行、缓存和性能统计等所有自对弈选项都能单独覆盖。表名用已声明池的十进制边长，表内不能再写 `board_size` 或 `by_size`。启动时逐个检查合并后的参数。混合预算要求 `0 < fast_budget < slow_budget`，设置终温时须满足 `0 ≤ temperature_end ≤ temperature`。

[引擎请求示例](../src/engine/README.md#按请求选择采棋尺寸)展示如何在同一进程切换尺寸。[TOML 读取](experiment/config.py)仅合并显式字段。调度、复盘和基准从引擎的 [status.settings](../src/engine/协议.md#状态查询) 读取各尺寸实际规则、预算模式和并发盘数。基准和换色对弈使用默认尺寸，离线估值可跨尺寸。所有尺寸的配置都参与实验身份核对。

## 潜空间模型

[`first_train.toml`](configs/first_train.toml) 使用宽度 512、8 头、前馈宽度 1408。表征、动力学和预测层数由 `representation_layers`、`dynamics_layers`、`prediction_layers` 分别指定为 12、6、2。`latent_tokens=4` 指每一手和 ROOT 各占四个向量。`value_hidden_dim=256` 是价值头的隐藏宽度。启动预检和 `status.settings.model` 回显全部规格。完整档和纯权重均使用 `XIAQI-7`。已有实验沿用原配置和完整检查点。改变模型规格请另建实验，其他格式仍用对应版本读取。[模型架构](../docs/模型架构.md) · [验收记录](../docs/验收/潜空间模型/README.md)

训练的 `unroll=5` 会读出 ROOT 加五手。搜索的 `segment_length=5` 在第五手非终局时重新看盘，从新的 ROOT 开始。两者分别配置。`training.unroll` 为必填项，`selfplay.segment_length` 默认 5。

## 自对弈推理合批

在 `[selfplay]` 里设置下表中的参数，也可以在 `[selfplay.by_size."19"]` 等表中单独覆盖。一次采棋请求下多少盘由 `run.games_per_task` 决定，`parallel_games` 控制同时进行的盘数。推理批量只约束一次前向的行数，搜索预算和训练批量各自独立。

| 字段 | 默认值 | 用途 |
| --- | ---: | --- |
| `encoder_batch_size` | 32 | 每次最多编码多少个未命中的局面 |
| `decoder_batch_size` | 32 | 每次动力学与预测合批最多处理多少项已就绪的同类请求 |
| `encoder_batch_threshold` | 4 | 编码队列达到多少项就发出，实际取该值和编码上限的较小值 |
| `encoder_max_wait_rounds` | 8 | 为凑批最多让其他盘先推进几轮，0 表示当轮处理 |

前三项为正整数，最后一项为非负整数。上例中公共编码上限为 2，19 路覆盖为 1，因此 9 路和 13 路满 2 项就发，19 路有 1 项就发。无其他盘可推进时立即处理，单盘也能运行。要与零等待对照，可把门槛设为 1、等待设为 0。

[各盘怎样推进](../src/selfplay/README.md#跨盘合批) · [查看实际批量与等待](../src/engine/协议.md#合批统计) · [小模型实测](../docs/实验记录.md#小模型跨盘合批)

## 编写循环计划

每个实验固定一份有序的 `[[plan]]`，单尺寸也一样。按文件顺序循环，至少有一个训练阶段。可以先训练、连续采同一尺寸，或在一轮末尾安排采集。换计划时用新实验名执行 `new`。完整示例见 [small.toml](configs/small.toml) 和 [plan_demo.toml](configs/plan_demo.toml)。

```toml
[[plan]]
kind = "collect"
board_size = 9
min_games = 3

[[plan]]
kind = "collect"
board_size = 19
min_games = 2

[[plan]]
kind = "train"
steps = 2
batches = [
  { board_size = 9, batch_size = 4, mini_batch_size = 2 },
  { board_size = 19, batch_size = 4, mini_batch_size = 1, unroll = 0 },
]
```

- **采集**按 `run.games_per_task` 分配整批。示例每批 2 盘，9 路最低 3 盘，第二批也要收齐，实际保留 4 盘。连续采集共用同一份权重。每个阶段只计入分配给它的开局，过去的棋谱、其他阶段多收的盘数和独立采棋均不能抵扣。
- **训练**按阶段的 `steps` 指定完整更新次数。每一步把 `batches` 依次交给[同一个训练器](../src/training/README.md#多个尺寸完成一次更新)。每个尺寸最多出现一次，分别指定窗口数和能整除它的分块大小。可逐池覆盖 `unroll` 和 `min_policy_visits`，详见[选池协议](../src/engine/协议.md#训练与指标)。示例每步分 2 + 4 块反向，最后统一更新一次。
- **分开训练**时把上例拆为「采 9 路 → 只训 9 路 2 步 → 采 19 路 → 只训 19 路 2 步」。两个训练阶段的 `batches` 各保留相应的一项。19 路使用 9 路更新两步后的权重。另见[9 路和 13 路的跨循环验收](runtime/scheduler_test.py)。
- **补采**由引擎逐池检查起点数。每个所选池须同时满足开训门槛和本步抽样量。混合模式按顺序只给有缺口的尺寸补一整批，再检查缺口。零手完局计盘但不提供起点，补采整批仍无起点且缺口未消除时报告错误。建实验前会校验所有阶段，拒绝超出容量、分块不整除或重复选池的计划。

## 复现联合训练与续训

在仓库根目录用新实验名运行。示例关闭认输，每盘最多 2 手。每次只做一个完整更新，`doctor --verify` 会实际加载快照并核对库中的接续位置。

```sh
python launch.py new plan-demo --config xiaqi/configs/plan_demo.toml --steps 1 --show-games 1
python launch.py doctor plan-demo --verify
python launch.py resume plan-demo --steps 1
python launch.py resume plan-demo --steps 1
python launch.py doctor plan-demo --verify
```

以下为 [CPU 短局配置](configs/plan_demo.toml)的实测结果。两列数量均按 9 路、19 路的顺序列出。

| 本次运行 | 新提交盘数 | 本步抽取窗口 | 全局步 | 下一项 |
| --- | ---: | ---: | --- | --- |
| 新建 | 4、2 | 4、4 | 0 → 1 | 第 1 轮联合训练第 2 步 |
| 首次续训 | 0、0 | 4、4 | 1 → 2 | 第 2 轮采 9 路 |
| 再次续训 | 4、2 | 4、4 | 2 → 3 | 第 2 轮联合训练第 2 步 |

在构建好的开发环境中运行下列[跨进程测试](runtime/scheduler_test.py)，可重复核对同尺寸两次采集、两种循环、切换模式、联合反向中途 Ctrl+C、单池补采和引擎异常退出。

```sh
docker compose run --rm -T dev ctest --test-dir build -R '^collection[.]plan$' --output-on-failure
```

## 采棋、训练与混合运行

| 模式 | 数量参数 | 无时长也无显式数量时 | 如何推进 |
| --- | --- | --- | --- |
| `mixed` | `--steps` | `run.steps` | 按计划循环，直到完成指定数量的更新 |
| `train` | `--steps` | `run.steps` | 优先完成已就绪的计划步，遇到未完成采集时按下一训练阶段的取样方案额外更新。缺起点则列出各池缺口并失败退出 |
| `collect` | `--games` | `run.games_per_task` | 独立计数，提交后可供回填，不推进混合计划。尾批可少于整批 |

只采棋时可用 `python launch.py resume plan-demo --mode collect --board-size 19 --games 3` 指定已声明的池。省略 `--board-size` 时使用 `selfplay.board_size`。混合和纯训练的尺寸由计划确定。

`new` 安装一次配置，目录须为空。可用 `--init-only` 单独创建第 0 步。`resume` 使用原配置和数据库。运行时模式优先于配置。`--show-games` 只用于有采棋的模式，0 关闭展示，默认规则见[复盘手册](viewer/README.md#数据流与保留)。

`--duration 8.5h` 从容器内进入 `run_experiment` 起按单调时钟计时，包含校验、建库、模型加载、回填、采棋、训练和周期保存。宿主准备镜像、编译、容器启动不计入。仅指定时长时屏蔽默认数量。与显式数量共用时任一到达即结束。可以用 `s`、`m`、`h`，支持正小数。最终摘要统计到关闭数据库和日志为止。

**到点与前台 Ctrl+C 走同一收尾流程。** 已经开始的新实验初始化会先建立可恢复的第 0 步。其余情形在准备或当前回填页结束后停止，采棋通过 `stop_task` 在下一次推理推进结束时释放所有并行局，已交付的完局排空提交，舍弃未完局。训练完成当前整步，包括 AdamW 更新与必要的归档。写盘中等结果，避免半步和重复保存。最后核对步数与恢复点，排空辅助输出，关库、释放锁并打印摘要。耗时可能因当前操作、最终写盘或重试超过目标。人工只支持前台 Ctrl+C，勿以停止容器代替。成功退出码 0，核心故障非零。

**接续位置由两处记录共同决定。** [四种中断的核对方法](runtime/README.md#四个恢复检查)说明哪些状态需要分开检查。 完整检查点的 `model_step` 统计全部成功更新，`plan_steps` 只统计计划内的更新。[计划定位](plan.py)从后者算出下一步及其前面的连续采集。[定位函数](runtime/position.py)按权重版本、循环、阶段和阶段内步号查[数据库](database/README.md)，先补齐未完成的批次，包括训练前已经分配的补采批次。若同一阶段两批各 2 盘，第二批只提交 1 盘，重启时只补那 1 盘。若训练阶段的 2 步已保存 1 步，重启时只做第 2 步。

**中途改用纯训练时**，如已有一组采集尚未完成，额外更新只增加 `model_step`。权重改变后恢复混合模式，要从这一组连续采集的开头重采。之前的棋谱仍可参与抽样。若纯训练没有成功更新，原来的采集进度保留。若重启回到较早的完整检查点，其他权重版本留下的棋谱同样可以回填，不能抵扣本阶段的任务。

## 采棋告警和计时

**正式训练。** [first_train.toml](configs/first_train.toml) 用快速棋盘、全量选边、分支缓存 A 和 CUDA Graph，仍为 32 盘并发。新建实验时直接用这份模板即可。想和原来的设置对照，在副本里改成 `board_impl = "reference"` 和 `cuda_graphs = false`。[各组合的适用场景与成绩](../docs/验收/自博弈加速/README.md#选择实现)

**三项独立选择。** 在 `[selfplay]` 统一指定，在 `[selfplay.by_size."13"]` 等表中单独覆盖。下表列出省略字段时的行为。[small.toml](configs/small.toml) 和 [plan_demo.toml](configs/plan_demo.toml) 使用这些设置。贴目用 `komi = 7.0`，省略 `max_moves` 时按尺寸取 `2N² + 1`。更改贴目或上限会改变训练数据，做速度对照时保持一致。

| 配置项 | 对照和加速方式 | 省略时 |
| --- | --- | --- |
| `board_impl` | `reference` 逐点试走，`fast` 跳过已证明合法的试走。实走、计分和位置超级劫规则相同 | `reference` |
| `mcts_selection` | `full` 逐边打分，`ranked_root` 在真实根只比较已访问边和最优未访问边，保留全部着法 | `full` |
| `inference_cache` | `full_prefix` 完整重算，`root_projection` 仅复用真实根投影，`branch_a` 另按节点保留动力学自注意力 K/V 和最终 Z | `branch_a` |

三种模式均可另配 H₀ 缓存。旧配置中 `use_kv_cache` 的 `true`、`false` 分别对应 `branch_a`、`full_prefix`，同一张表内只能写一个缓存字段。旧实验按原配置续训。核对缓存实际使用时，查看 `encoder_cache.fixed` 的 `requested`、`actual` 和 `fallback_reason`。显存不足以容纳固定池时会告警并退回完整前缀。[显存预检](../src/model/cache_budget.cpp)

`cuda_graphs = true` 可与 `root_projection` 或 `branch_a` 搭配，省略时关闭。它将同一段网络前向录好后重复执行，单次请求开始时需准备工作区。搭配 `full_prefix` 时应关闭。CPU 或显存不足时按实际可用方式运行。`graph.rows` 是真实根后缀的重放行数，其他小批量另计。查看 `graph.fallback_reason` 了解回退原因。[适用批量和释放边界](../src/model/README.md#用-cuda-graph-重放网络前向)

正式调度在每次采棋时请求[首轮前的 Encoder 预算](../src/engine/协议.md#采集与导入)。在 `events.jsonl` 按 `run_id`、`request_id` 找 `event="encoder_cache"`，查看回收前后的设备空闲量、每槽容量及生效上限。若配置已开启，但额度为零或均分后每槽放不下一行，终端立即告警，并在 `kind="encoder_cache_warning"` 中记录原因。本批继续直接推理。主动配置 `encoder_cache_bytes = 0` 不触发该告警。

有完局提交时，`collection_health` 记录缓存上限、命中率、每秒实走手数和实际认输率。请求了 CUDA Graph 却整批退回普通前向时，批末的终端和 `warnings` 会说明原因。单次输入超出已录制尺寸时只对该次使用普通前向。同尺寸的完整批次达到并发数后，若缓存可用且请求数至少一万次、命中率低于 50%，或吞吐低于上个完整批次的一半，也会告警。补采和中断产生的短批不更新吞吐基准。上述告警都不改变搜索预算。

**计时。** 每次采棋的 `collection` 及整次运行的 `finish` 或 `failure` 在原计时边界同时记录单调耗时 `seconds` 和系统时间差 `wall_seconds`。`clock_delta_seconds` 等于前者减后者，正值表示单调计时更长。系统结束时间早于开始时间，或差值绝对值超过 5 秒与单调耗时的 0.1% 中较大者时，终端提示偏差。系统时间不可用时仅保留单调计时。

**连续采棋与训练。** 在仓库根目录运行 `python -m xiaqi.throughput runs/实验名/events.jsonl`。只读日志，无需打开数据库或启动引擎。每条 `collection` 以单次请求为单位，包含最后一盘提交。`last_four_seconds`、`last_one_seconds` 从倒数第五、第二盘提交算到本批结束。`drain_seconds` 是收到引擎最终回复后至提交工作者排空的时间。这些区间互相重叠。

只合并相同条件下 `status=complete` 的记录，用实走总手数或达标总手数除以总秒数。达标按该尺寸采棋默认门槛计算，另行指定的训练批次门槛须从棋谱重新统计。`slots` 是实际并发槽数。`backups_per_move` 只取实走，`root_backups` 还包含认输前最后一次搜索。核对正式吞吐时关闭 `profile_search`。`fallback` 表示回退，`incomplete_or_other_size` 包括补缺、提交不全和盘数与 `games_per_task` 不同的请求。[计时条件和复测方法](../docs/验收/自博弈加速/README.md)

`first_update` 从本次日志 `start` 计至首次更新的 `plan_update`，包含建库或恢复，起点在新配置预检之后。`cycle` 是同一进程中相邻两个计划末步之间的区间，列出期间的采棋状态。另列保存请求数 `save_requests` 和权重导出请求数 `export_requests`。核对保存条件和更新数后再比较。没有单调时间的旧运行标为 `unavailable`。同一文件中若含独立测速，用 `run_id` 切段，测速段单列 `reason=benchmark`，后续 `resume` 从自己的 `start` 计时。旧测速按专有事件辨认，无法识别的无起点日志仍报错。[边界用例](throughput_test.py)

时限、周期保存和吞吐都沿用单调时钟。整次运行从进入调度函数计到关库，终端总耗时还含排空日志。采棋从创建交付对象计到提交队列排空。起止对照不能确定哪种时钟更准，也可能漏掉区间内相互抵消的跳时。[测量实现](events.py) · [模拟时钟](runtime/budget_test.py) · [采棋、中断和恢复测试](runtime/collection_test.py)

## 自动认输

`[run]` 可选 `resign_policy="auto_v1"`，缺省 `"fixed"` 沿用原 selfplay 段。自动模式要求所有声明尺寸的 `resign_turns=3`。每批首次请求前，[GameStore](database/store.py) 查询最近 16 个同尺寸、同目标盘数且有完整试算的批次，排除来源步数更高的批次。关闭时看全部自然完局，开启后只看随机豁免组。历史日志和未核对完整的批次不参与。已有固定策略的未完成批次原样补齐。

[decide](resignation.py) 对四档分别累计胜、和、负。开局前持久化整批决策。补采时根据未提交开局映射请求内名单，[完局交付](runtime/delivery.py) 在写库前用整批开局号拒绝名单外的认输。触发方后胜或后和都算误判。至少 4 批，每次触发平均少搜至少 5 手，统计时从 `saved_moves` 减去已完成搜索的触发手。按 2% 误判目标，用[精确二项单侧上限](https://www.itl.nist.gov/div898/software/dataplot/refman2/auxillar/exacbino.htm)筛选。四档共用 5% 显著性水平，单档比较下尾概率是否不超过 0.0125，零误判至少需 217 次触发。此筛选不保证下一批误判率。

开启或放宽需同一档在相邻两个窗口都合格，当前档不合格立即收紧或关闭。合格档优先节省总手数多者，并列优先更严格者。用独立随机源无放回选定最多五分之一开局可认输，其余强制完局。每批允许名单在数据库持久化，补采仅将仍缺少的开局映射到本次序号。详见[统计与中断测试](resignation_test.py)。

在 `events.jsonl` 查 `resign_decision` 的阈值、各档误判数和可节省搜索手数，实际认输率见[采棋统计](#采棋告警和计时)。

## 实验目录与续训

| `runs/实验名/` 下的内容 | 用途及保留规则 |
| --- | --- |
| `config.toml`、`experiment.json`、`postgresql/`、`.writer.lock` | 原配置、实验身份与配置摘要、棋谱和采集批次、写锁。保留原位 |
| `checkpoints/latest.json` 及其指向的 `state-步数-随机标识.pt` | 唯一默认续训入口及完整训练状态。必须一起保留 |
| `weights/step-000000.pt`、`weights/step-*.pt` | 第 0 步和周期 FP32 权重，仅推理、评估或收藏。建议保留第 0 步，停机后可移动。发布需要同目录硬链接支持。手动与自动导出均校验并复用同一版本，同一实验、同一步数的其他版本已占用主名时加版本后缀。归档损坏或身份冲突时拒绝覆盖 |
| `events.jsonl`、`tensorboard/` | 运行诊断与曲线，可缺失 |
| `viewer/`、`resignation.jsonl` | 最近五批展示、未完成批次的诊断片段和长期试算，独立于棋谱 |

[首训配置](configs/first_train.toml) 使用空间/深度 RoPE **24/14**，配置字段以模板为准。`[run]` 中 `steps=100` 只作为缺省任务量，`page_size=64` 控制回填。`checkpoint_interval_seconds=7200` 按实际耗时触发，采棋时允许在推理调度轮之间保存，整步执行中顺延到步末。没有新更新就不重复写大文件，已过期时首次完成更新即可保存。成功发布才重置周期。退出补存未发布更新。`archive_interval_steps=100` 每百步另导出权重，0 关闭周期归档。第 0 步单独导出。配置摘要绑定引擎参数、整批盘数和有序计划。实验目录只支持匹配的数据库与检查点格式，不自动迁移已有实验。

完整文件含模型、AdamW、学习率、步数、训练采样器、权重身份、训练所见棋谱水位和计划内累计步数。[二进制格式](../src/checkpoint/README.md) 在同目录创建唯一候选，刷盘并回读校验。调度器核对候选的步数、权重版本、棋谱水位与计划内累计步数，原子替换索引并重读，最后回收原索引指向的文件。默认不扫描编号，不回退，也不依赖权重目录。[当前模型](../src/model/README.md)的 77,863,168 个 FP32 参数本身占 311,452,672 字节。第 0 步导出的模型段实测 311,532,928 字节，另有 1,024 字节文件头。完整文件还含训练段，大小随已建立的优化器历史变化，可用 `inspect` 查看实际字节数。保存期间需同时容纳新旧两份，另留归档、库与日志空间。开始下一步前检查余量，归档不足优先留给完整保存。

## 故障和手动恢复

1. 日志、复盘、TensorBoard 或历史导出失败会警告，可继续业务。普通日志采用有界队列，写失败短暂重试，长期失败时本次停用。曲线从恢复步 S 的下一步隐藏旧分支。展示引用的路径可能已被回收，按 `model_version` 区分同一步的不同权重。
2. 提交异常停止派发，排空已交付的完局，连接中断按业务键另连核对，禁止盲目重发。导入拒绝、余量不足或其他业务失败也停止，可信引擎尽量补存。检查错误中的棋谱 ID 和原因，修复后再续训。
3. AdamW 改写失败或数值异常、步数不一致、协议损坏或断管时禁止发布可疑进度。写盘失败在 1 秒、3 秒后重试。无时限的交互终端可按提示修复后回车再试。定时或非交互任务最终失败时明确报错退出，保留上次确认点和可能完整的候选。
4. 断电或重启后先停写，备份实验目录，执行下列命令。`inspect` 即使索引损坏仍能列出文件。`doctor NAME` 只核对配置和索引，`--verify` 会实际加载完整文件并开库核对。只在需要切换恢复点时运行 `recover`，将示例路径换成检查过的候选。该命令核对身份、步数、内容与库后切换索引，保留其他候选。确认后再续训。

```sh
python launch.py inspect model-a
python launch.py doctor model-a --verify
python launch.py recover model-a --snapshot checkpoints/state-000120-0123456789abcdef0123456789abcdef.pt
python launch.py doctor model-a --verify
python launch.py resume model-a --mode mixed --duration 8.5h
```

`python launch.py export model-a` 可在停机时再次导出**当前**权重。完整文件均不可用时，只能找回同实验完整备份。历史权重不能恢复 AdamW 和采样流。不要重命名旧文件伪装当前进度，勿用空库覆盖损坏的库。所有维护命令都要取得实验锁。

## 随机性与恢复边界

LibTorch 用 `engine.seed` 初始化模型，`Trainer` 独立持有同种子起步的 `mt19937_64`。每次窗口无放回抽样和每行八对称共用试用副本，只在整步成功时提交。固定配置、同一构建和相同的有序池内容，恢复得到相同窗口与对称序列。模型和优化器按数值容差对照，不承诺跨设备浮点逐位一致。

自对弈由 `selfplay_seed`（默认 `seed`）和数据库预先提交的 `collection_id` 派生。未完成的请求也消耗编号，重启不从同一批开局重新取随机数。展示独立抽样。数据库与文件分开提交，已提交棋谱可能来自比恢复点更新的模型，保留并按最新 ID 回填。池内容变化后，随机流从检查点接续，但不会复现原训练样本或未保存的模型更新。

## 读取实验日志

[ModelState](experiment/checkpoints.py) 同时记录已确认的 `model_step`、`model_version`、`plan_steps` 和 `game_id`。最后一项是训练前可见的全库水位，含未参与这一步的尺寸，后续采棋不推进它。完整更新的回执通过校验后才整体更换在线状态。保存时四项须与候选一致，恢复以已发布的 `latest.json` 为准。

`events.jsonl` 逐行记录 UTC 时间和 `run_id`。用 `request_id` 关联 `send`、`receive` 和回执。`loaded` 表示加载来源，`collection_seed` 关联计划位置、尺寸、批次与请求序号，`committed` 关联本地棋局和 `game_id`，`commit_error` 与 `collection` 核对异常。`train_metrics.batches` 逐池列出实际窗口数、展开、策略门槛、各头有效数与损失。`plan_update` 记录阶段、步号、`advance` 和 `plan_steps`，额外更新的 `advance` 为假。`finish` 或 `failure` 记录结果。逐手诊断和棋谱正文另存。若异常退出留下残行，人工核对时可按完整行阅读。`xiaqi.throughput` 需要每行都是合法 JSON，不能由不完整的区间推断整轮耗时。恢复进度以索引和数据库为准。长期运行注意数据库、日志、权重和曲线的磁盘增长。

## 接口与测试

| 问题 | 从这里进入 | 如何核对 |
| --- | --- | --- |
| 启动与试用 | [宿主命令](../launch.py) · [共享参数](cli.py) · [试用工具](../tryout/README.md) | [路径与端口](../launch_test.py) · [真实隔离](../tryout/smoke.py) |
| 改调度、中断、补采或计步 | [运行模块](runtime/README.md) · [调度循环](runtime/scheduler.py) | [纯定位](runtime/position_test.py) · [跨进程调度](runtime/scheduler_test.py) · [前台停止](runtime/lifecycle_test.py) |
| 保护身份、恢复与导出 | [实验模块](experiment/README.md) · [离线维护](maintenance.py) | [写锁和索引](experiment/config_test.py) · [回执和磁盘故障](runtime/budget_test.py) |
| 引擎请求和独立复盘 | [引擎与复盘](engine/README.md) · [棋谱库](database/README.md) | [协议](../src/engine/protocol_test.py) · [提交](runtime/collection_test.py) · [六尺寸](runtime/board_size_test.py) |
| 读取输出 | [事件日志](events.py) · [复盘](viewer/README.md) · [曲线](metrics/README.md) | [复盘与故障](viewer/viewer_test.py) · [指标回读](metrics/writer_test.py) |
| 分开测量 | [连续采训](throughput.py) · [固定根](search_benchmark.py) · [整盘基准](benchmark.py) | [基准与重试](benchmark_test.py) · [复现命令](../docs/实验记录.md#复现命令) |

新测速先[预检配置](experiment/benchmark.py)。整盘基准要写新的报告，输入请用没有 `[benchmark]` 的原始 TOML。固定根文件是二维非负整数动作数组，每个并发槽一条未终局的历史。文件不可读、结构错误或数量不符时尚未写入实验身份，修正后可用同名重试。棋规合法性由引擎在执行时检查，已安装的实验使用新的名字重测。

[整盘基准](benchmark.py) 按默认尺寸的并发盘数建独立批次，每次请求都在数据库保留新序号，后续 `resume` 从下一个序号开始。带 `measured.toml` 的整盘基准若有未登记请求号的棋谱，拒绝继续采集或混合运行，保留原库和快照。基准按引擎配置计时，不运行调度器的自动认输校准。更新使用默认训练批量，记录全库水位，计划步数保持 0。需要训练但整组无可抽起点时停止补采并报错。`--updates 0` 只采集，保存第 0 步。只测根的 [search_benchmark](search_benchmark.py) 不建棋谱库。

每组 `timed_games.seconds` 从发出请求起算，包含完局入库与整组收尾，独立复盘另做。`last_four_seconds`、`last_game_seconds` 分别从尚余四盘、一盘时的完局提交计到整组结束，整组盘数不足时从请求开始计。以上均用单调时钟。`windows` 是实走手数，`qualified_moves` 是其中达到策略门槛的手数，对应的每秒速率均以整组耗时为分母。`policy_labels` 和 `value_labels` 还计入滑动窗口的重复覆盖。

## 离线评估与换色对弈

先用独立实验采集并冻结留出棋谱。测试集按整盘划分，使用不同的采棋种子。以下命令在容器的 `/workspace` 运行，`model-a` 和 `model-b` 表示有完整最新快照的训练实验，`test-games` 是另一次采集的实验。评测期间各实验须空闲。

```sh
python -m xiaqi.evaluate model-a test-games --games 32
python -m xiaqi.match model-a model-b test-games --pairs 8 --plies 6 --budget 64
```

[评测准备](experiment/holdout.py)先核对实验 ID、实际规则和所选留出棋谱。报告包含配置摘要、模型快照与版本、初始化和采棋种子、所用棋谱 ID。采棋种子相同会告警。程序在各模型的现存实验库按尺寸和实走手数筛选，再通过独立复盘比较整盘动作，忽略访问数，跳过零手局。命中会拒绝常规报告，即使该盘未必实际抽样过。查重可能扫描全库，无法证明历史数据、对称变换或相同局面相互独立。

`--diagnostic` 显式放行整盘重叠，报告 `mode=diagnostic`，并给出留出 ID 到实验库示例 ID 的 `overlap`。仅估值时还可用此模式分析同尺寸规则差异，冲突尺寸见 `rule_conflicts`。常规评测标为 `mode=holdout`，仍需自行冻结独立留出集。换色对弈始终要求双方与选中开局使用同一套规则。

[价值评估](evaluate.py) 加载最新快照的模型段，逐盘调用 [`value_probe`](../src/engine/value_probe.cpp)。观测和动作按该盘的 `board_size` 解释，允许评估其他尺寸的完整棋谱。每个实走前的局面权重相同，长局贡献更多。`value_brier` 是 `((v − target) / 2)²` 的平均值，和棋折算为半胜。零手认输不产生评估局面。留出集没有可评估局面时报错。

[换色对弈](match.py) 同时加载两份权重，按从新到旧只看最多 `4 × pairs` 盘，选实走手数严格大于 `plies` 的棋谱，按尺寸和前 `plies` 手去重。候选不足会报错。每个入选开局换色两局。双方实验和所有选中的开局棋谱须同尺寸，冲突时在开始搜索前报告 `board_size` 错误。两方统一用确定性 `search_and_play`，段长 5，关闭根噪声、认输和温度采样，双方贴目与手数上限设置须一致。返回左方折算胜率、平均净分、快照身份和每盘的 `board_size` 与实走序列。小样本用来发现异常，评估棋力还需要多种子和更多配对开局。

改变模型、预算或训练字段会影响 `config_hash`，直接改 `runs/<实验名>/config.toml` 会被一致性校验拒绝。对照实验在创建前生成各自配置，保留原始实验目录和快照。
