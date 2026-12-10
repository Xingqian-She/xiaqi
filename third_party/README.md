# 第三方参考

## MiniZero

`third_party/minizero/` 是 MiniZero 的 Git 子模块，固定到 `3db2d41`，采用 Apache 2.0 许可证。xiaqi 的引擎独立实现，以下是可供对照的 MiniZero 源码。 [上游提交](https://github.com/rlglab/minizero/commit/3db2d41901057c7da5726cd961d070f01197636f) · [许可证](minizero/LICENSE)

| 内容 | 源码 |
| --- | --- |
| 围棋规则、计分与观测 | [围棋环境](minizero/minizero/environment/go/go.cpp) |
| PUCT 选路、访问统计与回传 | [MCTS](minizero/minizero/actor/mcts.cpp) |
| MuZero 的根推理和叶子推理 | [搜索与模型交互](minizero/minizero/actor/zero_actor.cpp) |
| 多局自对弈、合批与命令处理 | [自对弈进程](minizero/minizero/actor/actor_group.cpp) |
| MiniZero 的 GTP 终端，供可选人机对弈参考 | [终端命令](minizero/minizero/console/console.cpp) |

新检出可以用 `git submodule update --init -- third_party/minizero` 获取参考源码。
