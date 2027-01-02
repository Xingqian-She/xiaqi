# 实验身份与恢复点

[建立或恢复实验](../README.md#实验目录与续训) · [调度与中断](../runtime/README.md) · [手动选档](../README.md#故障和手动恢复)

## 建立实验

1. [`locked_experiment`](files.py) 在运行根下按单个目录名取独占写锁。锁内才可安装配置、选档、开库。引擎和关库进程继承锁，写入者冲突时立即报错。
2. [`parse_config`](config.py) 解析原始 TOML，提取运行选项与[计划](../plan.py)。`RunConfig.selfplay_for` 只合并显式字段。`validate_engine` 通过 `--check` 核对各尺寸与所有训练阶段，从 [C++ 配置](../../src/engine/settings.h) 取得实际生效参数。
3. [`read_config`](files.py) 用已经预检的同一份字节安装 `config.toml` 和 `experiment.json`。实验 ID 区分同配置的独立实验。`config_hash` 含引擎、模型、优化器、训练、池、采棋、每批盘数和原始计划。运行时长与本次数量不改变身份。续训重算并核对，拒绝直接修改原训练或搜索参数。

两条测速命令共用 [`benchmark_settings`](benchmark.py)。完整采训先拒绝已有 `[benchmark]` 的配置，固定根先核对输入文件、二维动作数组与并发槽数。通过后才安装配置，合法落子和终局由 C++ 核对。[错误输入和同名重试](../benchmark_test.py)

## 核对发布

| 要判断的事 | 应读的对象 |
| --- | --- |
| 引擎实际完成了哪一步 | [`ModelState`](checkpoints.py) 的 `model_step` 和 `model_version`。相同步数可能对应不同权重 |
| 计划走到了哪里 | `plan_steps`，再结合相同版本的[已提交开局](../runtime/position.py) |
| 训练已见的棋谱水位 | `game_id`。之后提交的棋谱独立保留，重启时重新回填 |
| 下次正常启动会读哪个文件 | `checkpoints/latest.json` 指向的完整 [`Snapshot`](checkpoints.py)，还要核对配置、快照 ID 及文件内的进度 |

[C++ 文件层](../../src/checkpoint/README.md)先生成并验证候选。[`Saves.save` 和 `publish`](checkpoints.py) 对照已确认的在线状态，刷新目录、原子替换索引并重读，之后才回收上一次自动管理的文件。引擎写文件失败和 Python 发布失败分开处理。`latest` 遇到损坏索引会报错，不扫描步号自行回退。`weights/` 中的导出仅供推理。

[`doctor`、`inspect`、`recover`、`export`](../maintenance.py) 与调度共用写锁和选档逻辑。[留出集与评估引擎](holdout.py) 只加载快照的权重部分，统一核对实验身份、实际规则与整盘重叠。[锁与原子替换](config_test.py) · [保存重试](../runtime/budget_test.py) · [故障和续训](../runtime/lifecycle_test.py) · [评估边界](../evaluate_test.py)
