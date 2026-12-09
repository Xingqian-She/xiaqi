# 只训练实验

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
| 第一次前台 Ctrl+C | 调度器可在 `train` 尚未返回时发送 `save_and_quit`。引擎完成当前更新，先交付指标与训练回执，随后交付退出回执。Python 排空输出并关库。 |
| 保存失败 | 报告原因和可恢复的文件。交互终端保留子进程，修复后按回车重试。无交互终端时 CLI 以非零状态结束。 |

`[engine]` 选择设备和随机种子，`[model]`、`[optimizer]`、`[training]`、`[pool]` 交给 C++。用 `min_policy_visits` 设置策略标签的搜索访问门槛。`[run].page_size` 控制每次回填的盘数。`XIAQI_RUNS_DIR` 可指定实验父目录，`XIAQI_ENGINE` 可指定引擎可执行文件。重启从完整检查点和数据库中已提交的棋谱继续，采样序列可以变化。[小模型配置](configs/small.toml) · [首训配置](configs/first_train.toml)

## 阅读与复查

- `locked_experiment`、`read_config`、`select_checkpoint` 定义目录独占、配置安装和选档。[实验契约](experiment.py) · [选档用例](experiment_test.py)
- `open_engine` 在独立会话启动引擎。`EngineClient.request` 返回所属请求的最终回执，`trace` 接收期间的消息。[管道接口](engine_client.py) · [引擎模块](../src/engine/README.md)
- `refill_from_database` 在启动或释放池后分页回填。`run_experiment` 顺序组织启动、训练和保存。[调度流程](run.py) · [前台 Ctrl+C 和恢复用例](run_test.py)

在宿主仓库运行 `docker compose run --rm -T dev ctest --test-dir build -L step5 --output-on-failure` 复查本步。
