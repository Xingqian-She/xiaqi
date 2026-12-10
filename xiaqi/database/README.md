# 实验专用 PostgreSQL

`open_database(experiment, create=False)` 在实验独占锁内打开 `postgresql/`，退出时先关连接再停止实例。镜像使用 PostgreSQL 16 和 Psycopg 3。在默认容器中由 `postgres` 系统用户执行 `initdb` 和 `pg_ctl`。每个实例通过自己的私有 Unix socket 提供本地连接。[实例与读写契约](store.py) · [games 表](schema.sql)

`create=True` 允许在空位置初始化集群，并在空库中建表。已存在的棋谱库按原目录打开。续训发现缺库、损坏的目录或缺少所需字段时报告错误。负责关库的子进程继承同一把实验锁。调度器被单独强停时，管道关闭会触发关库，待引擎和关库进程都退出后其他容器才可取得写锁。[数据库进程生命周期](server.py) · [非正常退出验收](../run_test.py)

`GameStore.append_game(game)` 为每盘开启独立事务。输入是含 `record_text` 和元信息的映射，数据库分配 `game_id`，提交成功后返回该 ID。`GameStore.pages(page_size)` 从最新 ID 开始，以前一页的最小 ID 为游标降序读取已提交整盘。棋谱的逐手合法性由 C++ 入池时复盘核对。[字段与正文](<../../MuZero 相关文档/棋谱数据库.md>) · [提交失败、分页与重开用例](store_test.py)

```python
from xiaqi.database import open_database
from xiaqi.experiment import locked_experiment

with locked_experiment("demo") as experiment, open_database(experiment) as store:
    for page in store.pages(10):
        print([(row["game_id"], row["move_count"]) for row in page])
        break
```

`GameStore.latest_game_id()` 返回最近已提交的主键，空库返回 0，供调度器区分同一权重的后续采棋随机流。恢复时仍通过 `pages` 逐盘回填并核对可采样起点。[从空实验开始](../README.md#从空实验到第一次续训) · [采集强停后的真实回填](../collection_test.py)
