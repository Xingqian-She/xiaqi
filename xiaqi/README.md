# 自对弈与训练实验

从仓库根目录构建后，运行 `docker compose run --rm dev bash` 进入交互容器。以下命令在容器的 `/workspace` 中执行。实验保存在宿主仓库的 `runs/<实验名>/`，容器退出后可重新打开。

## 从空实验到第一次续训

新建一个 CPU 小模型实验。第一次 `save` 写出 `checkpoints/step-000000.pt`。空库会报告还缺 4 个起点并正常退出。

```sh
export OMP_NUM_THREADS=1
python -m xiaqi new demo --config xiaqi/configs/small.toml
```

用同一个实验锁与数据库接口提交两盘已知棋谱。每盘两手，两次 pass 后按贴 7 目白胜。每次 `append_game` 返回一盘已提交的数据库 ID。

```sh
python - <<'PY'
from xiaqi.database import open_database
from xiaqi.experiment import locked_experiment

game = dict(model_step=0, board_size=9, komi=7.0, ko_rule="positional",
            max_moves=163, move_count=2, black_result=-1, end_reason="two_passes",
            record_text="81 81:1\n81 81:1")
with locked_experiment("demo") as experiment, open_database(experiment) as store:
    for _ in range(2):
        print(store.append_game(game))
PY
python -m xiaqi resume demo --steps 3
python -m xiaqi resume demo --checkpoint checkpoints/step-000003.pt --steps 1
```

第一条续训命令回填 4 个起点，退出时写成第 3 步。第二条显式载入该档，回填原库并完成第 4 步。可在 `runs/demo/events.jsonl` 中按 `run_id` 查看各次启动，再按 `request_id` 对照事件、逐盘结果与最终回执。[数据库接口](database/README.md) · [真实进程验收](run_test.py)

## 启动与中断

| 入口 | 行为 |
| --- | --- |
| `new NAME [--config FILE] [--steps N]` | 优先使用实验内准备好的 `config.toml`。新目录复制所选配置，默认采用首训配置。已有正式检查点时提示续训。已有本实验棋谱库时打开原库。 |
| `resume NAME [--checkpoint PATH] [--steps N]` | 读取原配置和原库，按文件名数字选最新档。显式路径以实验根为基准，解析后须在本实验的 `checkpoints/` 内。发现旧档、坏档或文件内步数不符时报告文件并停止。 |
| `--steps N` | N 是本次新增的正数步。默认用 `[run].steps`。按全局步数到 `save_interval` 的倍数时分段保存，完成本次目标后退出补存。 |
| 第一次前台 Ctrl+C | 调度器可在 `train` 或 `selfplay` 运行中发送 `save_and_quit`。引擎完成当前更新或推理批，依次交付指标或完局、任务回执和退出回执。Python 排空输出并关库。 |
| 保存失败 | 报告原因和可恢复的文件。交互终端保留子进程，修复后按回车重试。无交互终端时 CLI 以非零状态结束。 |

`[engine]` 选择设备和随机种子，`[model]`、`[optimizer]`、`[training]`、`[pool]` 及可选的 `[selfplay]` 交给 C++。有自对弈配置时按预算推导策略门槛，原只训练配置沿用其 `min_policy_visits`。`[run].page_size` 控制每次回填的盘数。`XIAQI_RUNS_DIR` 可指定实验父目录，`XIAQI_ENGINE` 可指定引擎可执行文件。重启从完整检查点和数据库中已提交的棋谱继续，采样序列可以变化。[小模型配置](configs/small.toml) · [首训配置](configs/first_train.toml)

## 阅读与复查

- `locked_experiment`、`read_config`、`select_checkpoint` 定义目录独占、配置安装和选档。[实验契约](experiment.py) · [选档用例](experiment_test.py)
- `open_engine` 在独立会话启动引擎。`EngineClient.request` 返回所属请求的最终回执，`trace` 接收期间的消息。[管道接口](engine_client.py) · [引擎模块](../src/engine/README.md)
- `refill_from_database` 在启动或释放池后分页回填。`run_experiment` 顺序组织启动、训练和保存。[调度流程](run.py) · [前台 Ctrl+C 和恢复用例](run_test.py)

在宿主仓库运行 `docker compose run --rm -T dev ctest --test-dir build -L step5 --output-on-failure` 复查本步。

## 采集与混合运行

| 模式 | 本次目标 | 对局与权重 |
| --- | --- | --- |
| `--mode collect --games N` | 共提交 N 盘，按 `games_per_round` 分批 | 新实验先保存第 0 步。随后只载入权重，不创建优化器和经验池，正常退出 `saved=false` |
| `--mode train --steps N` | 从原库回填并新增 N 个完整更新 | 每次更新检查池已就绪且足一批，未达标报告还缺几个起点 |
| `--mode mixed --steps N` | 按轮采集，达到 N 个新增更新时结束 | 逐盘 COMMIT，核对整批导入回执，达标后更新。本轮训练后的内存权重直接用于下一轮 |

新首训实验默认 `mixed`，每轮 160 盘、6 次更新，本次默认 100 次更新。小配置及缺少 `run.mode` 的既有实验默认 `train`。续训保留实验原 TOML，可用 `--mode` 选择本次工作。纯采集的默认目标是一轮。混合或纯采集重启时，调度器用已提交的最新 `game_id` 区分采棋随机流，并记录实际种子。模型初始化与训练采样沿用原配置。[配置与选档](experiment.py) · [调度](run.py) · [逐盘交付](collection.py)

```sh
python -m xiaqi new go-loop --config xiaqi/configs/small.toml --mode mixed --steps 3
python -m xiaqi resume go-loop --mode collect --games 4
python -m xiaqi resume go-loop --mode train --steps 1
```

引擎按每个真实根独立抽预算。固定模式的策略门槛为 1，混合模式取 `slow_budget`（首训 400），若显式设置不同的 `training.min_policy_visits` 会在启动时报错。混合模式初期可以连续多轮只采棋，直到达到 `min_train_windows` 且起点够一批。前台 Ctrl+C 会排空当前推理批的完局，逐盘核对事务，随后记录退出回执。提交失败、结果待核实或复盘拒绝会终止该轮训练，错误和成功入库的 ID 分别保留在日志。[实际中断和提交故障测试](collection_test.py)

首训短测可用下面的命令在独立的新实验目录复现。它从同一第 0 步权重对照完整前缀与缓存，随后计时完整对局和 3 次更新，生成 `events.jsonl` 与可用于新实验的 `measured.toml`。`--fill-budget 8` 只用于计时对局之外的补池棋谱，开训门槛和正式批量保持原值。[计时程序](benchmark.py) · [首训实测](<../MuZero 相关文档/施工顺序.md#6-自对弈训练闭环>)

```sh
OMP_NUM_THREADS=1 python -m xiaqi.benchmark calibration --fill-budget 8
```
