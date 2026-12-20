# 常驻自对弈与训练引擎

Python 启动 `xiaqi_engine EXPERIMENT_DIR SETTINGS_JSON`，在同一进程内使用在线模型完成自对弈和训练。引擎持有训练器、独立的训练与采棋随机数发生器，以及按需创建的经验池。Python 管理实验目录、PostgreSQL 和事件日志。[可运行的实验示例](../../xiaqi/README.md)

`selfplay.board_size` 固定采棋、单池训练和单手搜索的尺寸，缺省 9 路，允许[六种奇数边长](../go_env/README.md#棋盘尺寸与动作)。[单尺寸跨进程测试](../../xiaqi/board_size_test.py)核对采集、续训和新权重再采集。

通过 [`[[pools]]` 配置](../../xiaqi/README.md#多个经验池共存)声明多个尺寸后，`add_games` 可以在同一页交错导入不同尺寸的已提交棋谱。引擎用 [`ReplayPools`](../replay_buffer/README.md#多个尺寸共用棋谱库) 逐盘分发，`status` 返回各池状态。运行 `train` 时只检查和使用采棋尺寸对应的池。[回执与尺寸校验](protocol_test.py) · [多池重启测试](../../xiaqi/pool_test.py)

[`value_probe`](value_probe.cpp) 按输入棋谱的尺寸复盘，用深度 0 的训练窗口逐手评估价值。[`eval_move`](session.cpp) 使用单盘确定性搜索，终局时返回实际胜负和净目数。[命令契约](协议.md#采集与导入) · [离线评估与比赛](../../xiaqi/README.md#离线评估与换色对弈)

## 管道用例

启动前 `xiaqi_engine --check SETTINGS_JSON` 只运行同一套配置解析和参数检查，未知键会报错。引擎接收 UTF-8 JSONL，诊断写 stderr。下面请求写出当前完整训练候选，再复用该文件退出。调用方核对回执后通过[发布接口](../../xiaqi/checkpoints.py)选择默认恢复点。

```jsonl
{"request_id":"p0","command":"save"}
{"request_id":"p1","command":"save_and_quit"}
```

具体命令、事件字段和完整对话见[协议参考](协议.md)。其中包括[完局与入池](协议.md#采集与导入)、[分深度训练指标](协议.md#训练与指标)、[在途对局查询](协议.md#状态查询)和[退出时的消息顺序](协议.md#正常退出与中断)。

## 独立复盘

[xiaqi_replay](replay_main.cpp) 从 stdin 读取一批已提交的 `games` 行，每行都要提供棋盘尺寸、贴目和实际手数上限。[9 至 19 路的六种奇数棋盘](../go_env/README.md#棋盘尺寸与动作)可以混排，无须启动数据库或加载模型。与 `add_games` 共用 [game_from_row](game_json.h) 和[棋谱解码](game_json.cpp)，按 [replay_game](../game_replay/README.md) 核验。

在已构建的开发容器内，从项目根目录运行以下 Python 示例。

```python
from xiaqi.replay import replay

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

stdout 按输入顺序返回每盘的 T+1 帧棋盘和执子方、T 手动作编号与 GTP 坐标、访问计数、终局原因、黑方胜负和实际净目数（认输为空）。每帧有 N² 个字符，按从 A1 起的动作编号排列。复盘错误时整批退出非零并写 stderr，Python 抛出 `ValueError`。[Python 契约](../../xiaqi/replay.py) · [混合尺寸和错误用例](../../xiaqi/replay_test.py)

## 入口与代表性测试

| 要核对的行为 | 契约 | 实现 | 测试 |
| --- | --- | --- | --- |
| `engine_main` 启动引擎，输入线程收件，执行线程在推理批或完整更新之间处理命令 | [线程与进程入口](server.h) | [派发与回执](server.cpp) | [并发、busy 和退出回执](protocol_test.py) |
| `read_settings` 校验配置和预算门槛，`import_games` 导入已提交棋谱，`metric_fields`、`finished_fields` 转换事件字段 | [配置与字段](protocol.h) | [配置解析](settings.cpp) · [字段与逐盘回执](protocol.cpp) | [开训门槛与部分导入](protocol_test.py) · [实际标签数和完局提交](../../xiaqi/collection_test.py) |
| `Session` 持有一轮任务，管理权重、池、优化器和恢复点 | [会话契约](session.h) | [采集、加载和保存](session.cpp) | [只读权重、资源释放与恢复](protocol_test.py) |

`selfplay` 建立采集上下文时自动把已有的设备优化器暂存于主存，结束后释放本轮缓存。回执的 `simulations` 按已实走各手累计，`root_backups` 还包含认输前最后一手的回传。用 `search_probe` 对同一批实走历史各搜一手，返回相同口径的批数、样本数、深度分布和显存读数。[协议与统计](协议.md#采集与导入) · [测量方法](../../docs/实验记录.md#复现命令)
