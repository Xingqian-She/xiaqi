# 常驻自对弈与训练引擎

Python 启动 `xiaqi_engine EXPERIMENT_DIR SETTINGS_JSON`，在同一进程内使用在线模型完成自对弈和训练。引擎持有训练器、独立的训练与采棋随机数发生器，以及按需创建的经验池。Python 管理实验目录、PostgreSQL 和事件日志。[可运行的实验示例](../../xiaqi/README.md)

`selfplay.board_size` 指定采棋、训练和单手评估的默认尺寸，缺省 9 路，允许[六种奇数边长](../go_env/README.md#棋盘尺寸与动作)。[单尺寸跨进程测试](../../xiaqi/runtime/board_size_test.py)核对采集、续训和新权重再采集。

通过 [`[[pools]]` 配置](../../xiaqi/README.md#多个经验池共存)声明多个尺寸后，`add_games` 可以在同一页交错导入不同尺寸的已提交棋谱。引擎用 [`ReplayPools`](../replay_buffer/README.md#多个尺寸共用棋谱库) 逐盘分发，`status` 返回各池状态。[回执与尺寸校验](protocol_test.py) · [多池重启测试](../../xiaqi/runtime/refill_test.py)

[客户端](../../xiaqi/engine/README.md)按请求编号区分中间事件和最终回执。[控制通道](server.cpp)在同一把锁下决定处理排队命令、推进完整一步或一轮推理、断管退出。开始更新后收到停止，要等该步所有尺寸的反向和一次 AdamW 完成。训练资格由 [`Trainer::require_training`](../training/trainer.h) 决定，只读权重的异常映射为 `training_state_required`。输入错误、引擎故障与正常停止的区别见[协议](协议.md)。

## 按请求选择采棋尺寸

使用[按尺寸配置自对弈](../../xiaqi/README.md#按尺寸配置自对弈)的 TOML 示例，依次发送下面的 JSONL。等每个请求结束后再发下一条。同一进程、同一权重依次采 9 路、探测并采 19 路、再采默认 9 路。

```jsonl
{"request_id":"s1","command":"selfplay","board_size":9,"games":2}
{"request_id":"p1","command":"search_probe","board_size":19,"prefixes":[[]]}
{"request_id":"s2","command":"selfplay","board_size":19,"games":2}
{"request_id":"s3","command":"selfplay","games":2}
```

[Settings::selfplay_for](settings.h) 只允许已配置池的尺寸，采棋和探测都可在首次导入前运行。每次任务从[预检通过的配置](settings.cpp)取得自己的规则和搜索参数。`game_finished.game.board_size` 和最终回执的 `board_size` 指本次采棋尺寸。`status` 的顶层尺寸仍为默认值。完局交付、提交和 `add_games` 导入分别进行。

[真实引擎测试](multi_selfplay_test.py)覆盖段长切换、中断、六种棋规默认值和两池联合更新。按上例的前两批棋谱各取 4 个起点，9 路展开 2 手，19 路展开 0 手，核对 10 个策略标签和 14 个胜负标签。

```sh
docker compose run --rm -T dev ctest --test-dir build -R '^engine[.]src[.]engine[.]multi_selfplay_test$' --output-on-failure
```

## 指定训练池

用 [`train.batches`](协议.md#训练与指标) 从已配置的池中任选一个或多个。下面的请求需要 9 路和 19 路各有至少 4 个起点且都已就绪。9 路展开 5 手，19 路展开 2 手，分 6 块完成[一次更新](../training/README.md#多个尺寸完成一次更新)。

```jsonl
{"request_id":"t1","command":"train","steps":1,"batches":[{"board_size":9,"batch_size":4,"mini_batch_size":2,"unroll":5},{"board_size":19,"batch_size":4,"mini_batch_size":1,"unroll":2}]}
```

省略 `batches` 时只训练默认池。各池的策略门槛按本池预算推导，可逐项指定 `min_policy_visits`。显式选池只影响本次请求。可在已构建的环境中运行以下测试，用真实 CPU 引擎核对选池、门槛、缺口和进度。[请求解码](settings.cpp) · [会话](session.cpp) · [测试数据与回执](joint_train_test.py)

```sh
docker compose run --rm -T dev ctest --test-dir build -R '^engine[.]src[.]engine[.]joint_train_test$' --output-on-failure
```

[`value_probe`](value_probe.cpp) 按输入棋谱的尺寸复盘，用深度 0 的训练窗口逐手评估价值。[`eval_move`](session.cpp) 使用单盘确定性搜索，终局时返回实际胜负和净目数。[命令契约](协议.md#采集与导入) · [离线评估与比赛](../../xiaqi/README.md#离线评估与换色对弈)

## 管道用例

启动前 `xiaqi_engine --check SETTINGS_JSON [TRAIN_BATCHES_JSON]` 校验配置并向标准输出写出与 [status.settings](协议.md#状态查询) 相同的生效参数。可选参数是按训练阶段排列的 `batches` 数组列表。[预检入口](../../xiaqi/experiment/config.py)传入计划中所有训练阶段，逐一调用 `read_batches` 和 `training_deficits` 检查选池、容量与分块，不创建模型或抽样。引擎接收 UTF-8 JSONL，诊断写 stderr。下面请求写出当前完整训练候选，再复用该文件退出。调用方核对回执后通过[发布接口](../../xiaqi/experiment/checkpoints.py)选择默认恢复点。

```jsonl
{"request_id":"p0","command":"save"}
{"request_id":"p1","command":"save_and_quit"}
```

具体命令、事件字段和完整对话见[协议参考](协议.md)。其中包括[完局与入池](协议.md#采集与导入)、[分深度训练指标](协议.md#训练与指标)、[在途对局查询](协议.md#状态查询)和[退出时的消息顺序](协议.md#正常退出与中断)。

## 独立复盘

[xiaqi_replay](replay_main.cpp) 从 stdin 读取一批已提交的 `games` 行，每行都要提供棋盘尺寸、贴目和实际手数上限。[9 至 19 路的六种奇数棋盘](../go_env/README.md#棋盘尺寸与动作)可以混排，无须启动数据库或加载模型。与 `add_games` 共用 [game_from_row](game_json.h) 和[棋谱解码](game_json.cpp)，按 [replay_game](../game_replay/README.md) 核验。

在已构建的开发容器内，从项目根目录运行以下 Python 示例。

```python
from xiaqi.engine.replay import replay

games = [
    dict(game_id=n, model_step=0, board_size=n, komi=7, ko_rule="positional",
         max_moves=1, move_count=1, end_reason="move_limit", black_result=result,
         record_text="81 81:3 0:1")
    for n, result in [(9, -1), (11, 1), (13, 1), (15, 1), (17, 1), (19, 1)]
]
for game in replay(games):
    print(game["board_size"], game["moves"][0]["vertex"], game["black_margin"])
```

按面积计分，空盘双方都没有面积，只有一颗黑子时整盘都算黑方面积。上例将同一个动作 81 解释为以下六行。

```text
9 pass -7.0
11 E8 114.0
13 D7 162.0
15 G6 218.0
17 O5 282.0
19 F5 354.0
```

stdout 按输入顺序返回每盘的 T+1 帧棋盘和执子方、T 手动作编号与 GTP 坐标、访问计数、终局原因、黑方胜负和实际净目数（认输为空）。每帧有 N² 个字符，按从 A1 起的动作编号排列。复盘错误时整批退出非零并写 stderr，Python 抛出 `ValueError`。[Python 契约](../../xiaqi/engine/replay.py) · [混合尺寸和错误用例](../../xiaqi/engine/replay_test.py)

## 入口与代表性测试

| 要核对的行为 | 契约 | 实现 | 测试 |
| --- | --- | --- | --- |
| `engine_main` 启动引擎，输入线程收件，执行线程在调度轮或完整更新之间处理命令 | [线程与进程入口](server.h) | [派发与回执](server.cpp) | [并发、busy 和退出回执](protocol_test.py) |
| `read_settings` 校验配置和预算门槛，`import_games` 导入已提交棋谱，`metric_fields`、`finished_fields` 转换事件字段 | [配置](settings.h) · [回执](protocol.h) | [配置解析](settings.cpp) · [字段与逐盘回执](protocol.cpp) | [开训门槛与部分导入](protocol_test.py) · [实际标签数和完局提交](../../xiaqi/runtime/collection_test.py) |
| `value_probe` 独立复盘并分块读取每手前的价值 | [估值契约](value_probe.h) | [逐手估值](value_probe.cpp) | [实走与目标](protocol_test.py) |
| `Session` 持有一轮任务，管理权重、池、优化器和恢复点 | [会话契约](session.h) | [采集、加载和保存](session.cpp) | [只读权重、资源释放与恢复](protocol_test.py) |

`selfplay` 建立采集上下文时自动把已有的设备优化器暂存于主存，结束后释放本轮缓存。回执的 `simulations` 按已实走各手累计，`root_backups` 还包含认输前最后一手的回传。用 `search_probe` 对同一批实走历史各搜一手，返回相同口径的[实际批量、等待轮数和触发原因](协议.md#合批统计)，以及深度分布和显存读数。[协议与统计](协议.md#采集与导入) · [测量方法](../../docs/实验记录.md#复现命令)

在 [`selfplay` 公共表或尺寸表](../../xiaqi/README.md#采棋告警和计时) 中选棋盘、选边和推理缓存。两种请求共用生效配置。`--check` 在建库前检查取值与同表冲突，显存回退在任务创建后记录。实际根与试走叶的实现次数见 [`profile_search` 回执](协议.md#采集与导入)。
