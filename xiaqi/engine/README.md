# 调用引擎与独立复盘

| 想做什么 | Python 入口 | 依据 |
| --- | --- | --- |
| 在同一进程里发请求、接收事件、等待最终结果 | [`open_engine`、`EngineClient.request`、`result`](client.py) | [JSONL 协议](../../src/engine/协议.md) · [真实进程](../../src/engine/protocol_test.py) |
| 一批合法前缀各搜索一手，核对回传与缓存计数 | [`probe_roots`、`check_cache`](probe.py) | [按尺寸探测](../../src/engine/multi_selfplay_test.py) · [固定根命令](../search_benchmark.py) |
| 不加载模型，核对棋谱动作、盘面、终局与净目 | [`replay`](replay.py) | [最小调用](../../src/engine/README.md#独立复盘) · [六种尺寸](replay_test.py) |

## 引擎请求

在一个 asyncio 事件循环使用客户端。`request` 用请求编号分发消息。`on_event` 按收到顺序同步执行，返回的最终消息保留 `ok`、`result` 或 `error`。常规调用用 `result(reply)` 提取成功值，失败保留编号、错误码与原因。训练和采棋还须核对中间事件及最终计数，详见[调度](../runtime/README.md)。

正常关闭前等 `save_and_quit` 的最终回执。退出上下文会关闭管道、排空输出、等待进程。协议错误或意外断管让等待者收到异常。调试采棋或训练时优先用临时实验。需要定位正式运行里调用的是哪套参数时，看 [`status.settings`](../../src/engine/settings.h) 和回执中的实际执行统计。

## 两个二进制

默认在仓库 `build/src/engine/` 下找 `xiaqi_engine` 和 `xiaqi_replay`。隔离测试可设 `XIAQI_ENGINE` 和 `XIAQI_REPLAY`。需要这两个程序时请先[构建](../../README.md#构建和测试)，在开发容器运行。单独的 [try 环境](../../tryout/README.md)不挂载正式构建目录。只想探索棋规或搜索时可以直接用 `try go_env`、`try search_move`，不必启动引擎。
