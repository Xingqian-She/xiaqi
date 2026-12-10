# 常驻自对弈与训练引擎

`xiaqi_engine EXPERIMENT_DIR SETTINGS_JSON` 在一个实验内持有 `Trainer`、训练及采棋的独立 RNG 和按需建立的 `ReplayBuffer`。Python 从实验 TOML 提取引擎配置并启动子进程，可选 `[selfplay]` 配置搜索和合批。协议采用 UTF-8 JSONL，诊断写到 stderr。[启动与线程契约](server.h) · [可运行示例](../../xiaqi/README.md)

```jsonl
{"request_id":"p0","command":"save"}
{"request_id":"p0","ok":true,"result":{"path":"checkpoints/step-000000.pt","model_step":0}}
```

| 命令 | 当前行为 |
| --- | --- |
| `selfplay` | `games` 为本次完局目标。采集前自动将已创建的 AdamW 暂存到 CPU。每盘发 `game_finished`，含进程内唯一的 `local_game_id`、原始棋谱和 `fast_moves/slow_moves`。最后释放整轮缓存，回报实际完局数和权重步数。 |
| `add_games` | 接收带数据库 ID 的整盘，返回 `accepted/duplicates/rejected/status`。JSON 字段解码后，棋谱校验、去重与淘汰由 `ReplayBuffer::add_games` 完成。 |
| `train` | `steps` 为本次正数更新数。只读权重返回 `training_state_required`。池达到 `ready` 且够一个完整 batch 时，每步调用一次 `Trainer::sample_and_train`。门槛不足返回池状态、零步和原步数。 |
| `status`、`list_games` | 前者返回 `task`（`selfplay/train/null`）、`model_step`、`pool`、`pool_allocated`、`optimizer_location`、`min_policy_visits`、`last_checkpoint` 和 `last_save_error`。后者返回当前在途对局的 `local_game_ids`。 |
| `unload_optimizer`、`unload_replay_buffer` | 前者按 `cpu` 或 `disk` 调用训练器的暂存或卸载接口。后者销毁池及去重记录，直接返回空池的 `game_count/window_count/ready`，可重新导入相同 ID。 |
| `load_checkpoint`、`save` | 相对路径基于实验根。加载分 `resume` 和 `weights`。保存路径用实际全局步数，至少六位。 |
| `save_and_quit` | 完成当前推理批或优化器步，先交付该批完局或该步指标，再交付业务回执，按需补存。`saved` 表示本次退出是否实际写盘。补存失败保留命令通道供重试。 |

输入线程接收命令，唯一的执行线程访问模型和池。活动任务中的互斥命令返回 `busy`，查询、保存和退出在推理批或完整更新之间处理。每条可识别请求有一个最终回执。无有效请求 ID、重复 ID 或无法解析的输入回报 `request_id=null`。命令管道提前关闭时结束进程，重启从完整文件恢复。[边界调度实现](server.cpp) · [真实管道用例](protocol_test.py) · [采集与退出测试](../../xiaqi/collection_test.py)

`train_metrics` 事件含所属 `request_id`、全局 `model_step`、本步 `learning_rate`、`total_loss`、`gradient_norm`、`clipped`。`heads.policy/value/score` 各含 `full` 和从 ROOT 开始的 `by_depth`，每项含 `mean` 和 `count`。有分差标签时还含 `score_mae_points`。这些值来自同一次完整更新的 `TrainMetrics`。[字段转换](protocol.cpp) · [指标定义](../training/loss.h)

`selfplay` 回执含 `completed_games/model_step/simulations/prepared_roots/cache_bytes`。模拟数为已实走各手的根回传次数之和。CUDA 上另含本次采集的峰值已分配、峰值保留及析构后的已分配字节数。采集结束后训练可重新使用这些释放的显存。[任务生命周期](session.cpp) · [缓存布局](../model/README.md#分支推理与槽位)

`Session` 只在成功完整加载、写盘或磁盘卸载后取得当前配套恢复点，完成新更新后清除关联。退出复用前通过快照标识和两段校验和核对文件。本进程最近写成的文件直接由 `Trainer::last_checkpoint()` 提供。刚从第 120 步载入时，`last_checkpoint` 可为 `null`，正常退出仍能返回载入路径和 `saved=false`。[会话契约](session.h) · [恢复与保存实现](session.cpp) · [命令示例](<../../MuZero 相关文档/引擎命令协议.md>)
