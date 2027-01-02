# 实验专用 PostgreSQL

`open_database(experiment, create=False)` 在实验独占锁内打开 `postgresql/`，退出时先关连接再停止实例。镜像使用 PostgreSQL 16 和 Psycopg 3。在默认容器中由 `postgres` 系统用户执行 `initdb` 和 `pg_ctl`。每个实例通过自己的私有 Unix socket 提供本地连接。[实例与读写契约](store.py) · [games 表](schema.sql)

`create=True` 允许在空位置初始化集群，并在空库中建表。已存在的棋谱库按原目录打开。续训发现缺库、损坏的目录或缺少所需字段时报告错误。负责关库的子进程继承同一把实验锁。调度器被单独强停时，管道关闭会触发关库，待引擎和关库进程都退出后其他容器才可取得写锁。[数据库进程生命周期](server.py) · [非正常退出验收](../runtime/lifecycle_test.py)

`GameStore.append_game(game)` 为每盘开启独立事务。输入是含 `record_text` 和元信息的映射，数据库分配 `game_id`，提交成功后返回该 ID。`GameStore.pages(page_size)` 从最新 ID 开始，以前一页的最小 ID 为游标降序读取已提交整盘。棋谱的逐手合法性由 C++ 入池时复盘核对。[字段与正文](棋谱格式.md) · [提交失败、分页与重开用例](store_test.py)

各尺寸共用一张 `games` 表和同一组 ID。每页可包含多种尺寸。[回填](../runtime/refill.py)将整页交给引擎，核对逐盘回执，并在全部已配置的池分别达到容量目标或读尽时停止。某个尺寸缺少棋谱时，可能需要读完整个库。[多池配置与测试](../README.md#多个经验池共存)

```python
from xiaqi.database.store import open_database
from xiaqi.experiment.files import locked_experiment

with locked_experiment("demo") as experiment, open_database(experiment) as store:
    for page in store.pages(10):
        print([(row["game_id"], row["move_count"]) for row in page])
        break
```

## 计划位置、采集批次与请求

`experiment` 单行绑定格式 4、实验 ID 与配置摘要，包括计划和每批盘数。普通训练和基准使用独立目录。一个计划循环可包含多个阶段，一个采集阶段可分配多批，一批中断后可用多个请求补齐。[表结构](schema.sql) · [计划定位](../runtime/position.py)

- `new_round` 在 `rounds` 分配批次，保存权重身份、全局步、尺寸、目标盘数与展示名单。计划位置由循环 `cycle`、阶段 `stage`、阶段内训练步号 `train_step` 组成。采集阶段步号为 0，因缺口补采时用即将执行的步号。独立采棋的这三项均为空。
- `find_round` 按权重版本和计划位置读取最后一批，按库内开局序号计算缺口。该位置的批号 `batch` 从 1 开始，前一批未收齐时拒绝新开。即使尺寸和步数相同，也不能跨阶段、跨版本顶替进度。
- 调度与整盘基准共用 `reserve`，在请求发送前独立提交 `collection_id`，即使没有完局也不再使用。棋谱按 `(round_id, opening)` 唯一入库，并核对批次的尺寸与全局步。`resolve` 在新连接上按业务键核对完整棋谱，连接失败不会自动重发。

`latest_game_id` 提供训练开始前可见的全库水位，包含未抽样的尺寸，`validate_progress` 核对水位行并报告来自更高全局步的棋谱数。恢复按最新已提交 ID 回填，保留比模型更新的棋谱。调度器持有连接，采集期间交给一个提交工作者串行使用，提交队列排空后才恢复其他查询。[中断和提交不明测试](../runtime/collection_test.py) · [回填接口](../runtime/refill.py) · [恢复点与批次核对](../runtime/scheduler_test.py)

开启自动认输时 [GameStore.resignation](store.py) 按需创建附表 `resign_rounds`。同尺寸、同目标盘数的完整批次用于校准。每批的豁免名单只抽一次，每次请求排空并核对后调用 `record_trials` 合并试算。恢复时如已提交棋谱多于已核对统计，跳过这一批校准，已提交棋谱仍可训练。[名单与恢复测试](../resignation_test.py)
