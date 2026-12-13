# 常驻自对弈与训练引擎

Python 启动 `xiaqi_engine EXPERIMENT_DIR SETTINGS_JSON`，在同一进程内使用在线模型完成自对弈和训练。引擎持有训练器、独立的训练与采棋随机数发生器，以及按需创建的经验池。Python 管理实验目录、PostgreSQL 和事件日志。[可运行的实验示例](../../xiaqi/README.md)

离线诊断由 [score_probe](score_probe.cpp) 复用真实复盘、训练窗口和分差损失。[eval_move](session.cpp) 使用单盘确定性搜索。两者只面向评测，引擎的常规自对弈不会计算完整分布。[命令契约](协议.md#采集与导入) · [校准与比赛](../../xiaqi/README.md#离线校准与换色对弈)

## 管道用例

启动前 `xiaqi_engine --check SETTINGS_JSON` 只运行同一套配置解析和参数检查，未知键会报错。引擎接收 UTF-8 JSONL，诊断写 stderr。下面请求写出当前完整训练候选，再复用该文件退出。调用方核对回执后通过[发布接口](../../xiaqi/checkpoints.py)选择默认恢复点。

```jsonl
{"request_id":"p0","command":"save"}
{"request_id":"p1","command":"save_and_quit"}
```

具体命令、事件字段和完整对话见[协议参考](协议.md)。其中包括[完局与入池](协议.md#采集与导入)、[分深度训练指标](协议.md#训练与指标)、[在途对局查询](协议.md#状态查询)和[退出时的消息顺序](协议.md#正常退出与中断)。

## 入口与代表性测试

轮末展示使用独立的 [xiaqi_replay](replay_main.cpp)。向 stdin 写一次已提交的 `games` 行数组，即可从 stdout 读取对应的棋盘、执子方历史、动作编号与 GTP 坐标、访问计数和分差。复盘错误时整批退出非零并写 stderr。与 `add_games` 共用 [game_from_row](game_json.h) 和[棋谱解码](game_json.cpp)，按 [replay_game](../game_replay/README.md) 核验，无须加载模型。[Python 调用](../../xiaqi/viewer/archive.py) · [提子、停一手与认输用例](../../xiaqi/viewer/viewer_test.py)

| 要核对的行为 | 契约 | 实现 | 测试 |
| --- | --- | --- | --- |
| `engine_main` 启动引擎，输入线程收件，执行线程在推理批或完整更新之间处理命令 | [线程与进程入口](server.h) | [派发与回执](server.cpp) | [并发、busy 和退出回执](protocol_test.py) |
| `read_settings` 校验配置和预算门槛，`import_games` 导入已提交棋谱，`metric_fields`、`finished_fields` 转换事件字段 | [配置与字段](protocol.h) | [配置解析](settings.cpp) · [字段与逐盘回执](protocol.cpp) | [开训门槛与部分导入](protocol_test.py) · [实际标签数和完局提交](../../xiaqi/collection_test.py) |
| `Session` 持有一轮任务，管理权重、池、优化器和恢复点 | [会话契约](session.h) | [采集、加载和保存](session.cpp) | [只读权重、资源释放与恢复](protocol_test.py) |

`selfplay` 建立采集上下文时自动把已有的设备优化器暂存于主存，结束后释放本轮缓存。回执的 `simulations` 按已实走各手累计，`root_backups` 还包含认输前最后一手的回传。用 `search_probe` 对同一批实走历史各搜一手，返回相同口径的批数、样本数、深度分布和显存读数。[协议与统计](协议.md#采集与导入) · [新模型对照](../../docs/实验记录.md#完整配对采棋)
