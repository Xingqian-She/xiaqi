# 自对弈与训练运行手册

按[首页的构建步骤](../README.md#构建和测试)准备引擎。在**宿主机的仓库根目录**执行 `docker compose run --rm dev bash` 进入交互容器。下文的 Python 命令在容器的 `/workspace` 运行，默认把实验保存在宿主仓库的 `runs/<实验名>/`。

## 采棋、训练与混合运行

从新名字开始。用 CPU 小模型跑通混合模式，直到从第 0 步新增 3 次更新。如果已经做过首页的 `loop-demo` 示例，可以直接从下面两条 `resume` 命令接着走。

```sh
export OMP_NUM_THREADS=1
python -m xiaqi new loop-demo --config xiaqi/configs/small.toml --mode mixed --steps 3
```

```sh
python -m xiaqi resume loop-demo --mode collect --games 4
python -m xiaqi resume loop-demo --mode train --steps 1
```

第一条续采用第 3 步权重提交 4 盘，第二条续训回填已提交棋谱，完成并保存第 4 步。三种模式共用同一 CLI。

| 本次模式 | 运行过程 |
| --- | --- |
| `collect` | `--games N` 为本次完局数，默认采一轮。只加载推理权重，逐盘提交，正常退出回执为 `saved=false`。新实验先保存第 0 步。 |
| `train` | `--steps N` 为本次新增更新数。按页从数据库回填，池就绪且足一批才训练。空库或起点不足时报告还缺多少个起点并收尾。 |
| `mixed` | 每轮采集、逐盘提交、导入，达标后最多更新 `train_steps_per_round` 次，再用更新后的内存权重采棋。达到本次新增更新数后退出。 |

首训模板默认 `mixed`，每轮 160 盘、最多 6 次更新，本次默认 100 次。小配置及缺少 `run.mode` 的旧实验默认 `train`。两份配置分别规定设备、规模、采样与预算。快慢预算的策略门槛由引擎推导，旧的只训练配置沿用自身的门槛。[小模型配置](configs/small.toml) · [首训配置](configs/first_train.toml) · [预算与计时实测](../docs/实验记录.md)

## 复盘与训练曲线

在 `new` 或 `resume` 的 `mixed`、`collect` 模式下加 `--show-games N` 选择本次每轮展示的盘数。省略时取 8 和完整轮盘数减 1 中的较小值，首训每轮抽 8 / 160，小配置抽 1 / 2。0 关闭详情，仍记录全轮认输试算。显式值大于或等于完整轮盘数会报错。尾轮不足时照常采集，提示跳过展示。

两个查看服务均可独立重启。[宿主机启动命令](../README.md#查看已完成的棋局和训练曲线) · [逐手估值、阈值与保留规则](viewer/README.md) · [TensorBoard 指标和续训](metrics/README.md)

## 实验目录与续训

```text
runs/loop-demo/
  config.toml
  checkpoints/step-000003.pt
  postgresql/
  events.jsonl
  viewer/index.json
  viewer/<run_id>-<轮号>.json
  resignation.jsonl
  tensorboard/
```

`new NAME` 安装所选配置，省略 `--config` 时使用首训模板。已有实验内配置时读取原文件。Python 取得实验独占锁后打开该实验的 PostgreSQL，并让引擎在采棋或训练前保存第 0 步。已有正式检查点时使用 `resume NAME`。

`resume` 复用原配置和棋谱库，按文件名的数字步数选最新完整档，也可以用 `--checkpoint checkpoints/step-000003.pt` 明确选择该实验的最新档。路径以实验根为基准。缺文件、选择旧档或与文件内步数不符会报告具体错误。每到全局 `save_interval` 的倍数例行保存，结束时补存。需要单独存放实验时可设置 `XIAQI_RUNS_DIR`，指定引擎文件可用 `XIAQI_ENGINE`。[选档与配置契约](experiment.py) · [检查点读写](../src/checkpoint/README.md)

第一次前台 Ctrl+C 会让调度器发出退出请求。引擎完成当前优化器步或推理批，交付本批完局或指标，按需保存。Python 排空回执、核实提交并关库。交互终端遇到保存失败会报告最近恢复点，修复后可在原进程按回车重试。若进程被强停，按已写成的检查点、库中实际提交的棋谱重新开始，采样序列可能改变。[退出回执](../src/engine/协议.md#正常退出与中断) · [真实中断与重开测试](run_test.py)

## 用双停棋谱验证只训练

这组示例用第二个新实验名 `demo`。先按小配置默认的只训练模式启动。空库报告还缺 4 个起点，留下第 0 步检查点。在同一容器中，通过公开数据库接口提交两盘相同的双停棋谱，共得到 4 个落子前起点。

```sh
export OMP_NUM_THREADS=1
python -m xiaqi new demo --config xiaqi/configs/small.toml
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

`append_game` 每次返回一个已提交 ID。两次续训分别保存第 3、4 步。双停后贴 7 目白胜，棋规复盘同时给出原始净分差。[棋谱格式](database/棋谱格式.md) · [数据库读写接口](database/README.md)

## 读取实验日志

每次启动有新的 `run_id`，所有记录带 UTC 时间，并追加到同一份 `events.jsonl`。先按 `run_id` 选一次启动，再按 `request_id` 将一次命令的发送、事件和最终回执对应起来。`model_step` 表示权重版本或完成的全局步数，需结合该条事件的类型阅读。

| 要核对什么 | 在日志中怎样找 |
| --- | --- |
| 从哪一档启动或恢复 | `kind=start` 含配置、工作模式和目标。`kind=loaded` 含路径、加载模式和文件内步数。 |
| 某盘是否入库 | 由 `event=game_finished` 的 `local_game_id` 找同请求的 `kind=committed`，取得持久 `game_id`。提交故障见 `commit_error`，任务汇总见 `collection` 的 `received/committed/completed_games`。 |
| 回填和入池 | `kind=send` 的 `add_games` 记录本页 ID，同请求回执给出接收、重复、拒绝项和 `status.window_count`。 |
| 更新与标签 | `event=train_metrics` 每个完整更新一条。三头的 `full` 和 `by_depth` 分别给出均值和有效计数，深度 0 是 ROOT。空项均值和计数均为零。另有实际学习率、裁剪前梯度范数、裁剪标记，有有效分差标签时记录以目计的 MAE。 |
| 正常退出时有没有写盘 | 按 `save_and_quit` 的请求 ID 看最终回执的 `saved` 和适用的 `path`。进程意外中断时，日志中最后一条指标可能晚于最后写成的检查点。 |

例如读出前面 `loop-demo` 每次更新的实际学习率和根策略损失，可在同一容器中执行以下命令。

```sh
python - <<'PY'
import json
import os
from pathlib import Path

log = Path(os.environ.get("XIAQI_RUNS_DIR", "runs")) / "loop-demo" / "events.jsonl"
with log.open(encoding="utf-8") as events:
    for line in events:
        row = json.loads(line)
        if row.get("event") == "train_metrics":
            root_policy = row["heads"]["policy"]["by_depth"][0]
            print(row["run_id"], row["request_id"], row["model_step"], row["learning_rate"], root_policy)
PY
```

## 接口与测试

- [RoundPublisher 与 Archive](viewer/archive.py) 负责轮末复盘与保留，[create_app](viewer/server.py) 提供只读 API。[TrainingWriter](metrics/writer.py) 将 `train_metrics` 写到 TensorBoard。[采棋与页面测试](viewer/viewer_test.py) · [曲线回读测试](metrics/writer_test.py)
- `locked_experiment`、`read_config`、`select_checkpoint` 负责实验锁、配置和选档。[公开契约与实现](experiment.py) · [选档用例](experiment_test.py)
- `EngineClient.request` 关联请求与回执，`GameDelivery` 逐盘交付并核对提交结果。[子进程接口](engine_client.py) · [提交边界](collection.py) · [混合运行与故障用例](collection_test.py)
- `run_experiment` 组织新建、续训、调度和退出，`refill_from_database` 按页回填，`EventLog` 负责落盘。[调度与日志实现](run.py) · [前台退出用例](run_test.py)
- 引擎和调度测试的 CTest 标签为 `step5`，真实进程的自对弈闭环用 `step6`。`xiaqi.search_benchmark` 在独立实验中复用同一份第 0 步权重，分阶段测固定局面、完整采棋、缓存容量和单步训练。[构建和测试](../README.md#构建和测试) · [计时与轨迹回放](search_benchmark.py) · [复现命令](../docs/实验记录.md#复现命令)
