# 实验打包与恢复

从仓库根目录运行 `python launch.py pack model-a`。内部复用实验写锁、配置校验、检查点加载和数据库水位核对。文件传输与返回本机的命令见[云端续训手册](../cloud/README.md)。

- [write_bundle](bundle.py) 在工作盘临时目录用 PostgreSQL 16 的 [pg_dump](https://www.postgresql.org/docs/16/app-pgdump.html) 创建一致快照，读取整个导出文件验证，再把数据库、实验身份与配置、完整状态及索引、训练日志、曲线、试算和已有复盘打到一个 tar。日备份不递归包含历史归档。采棋期间可同时提交新棋谱，导出快照之后的完局由下一份备份覆盖。没有完整回执的统计片段不参加认输校准。
- 调度层通过 `run.archive_on_checkpoint=true` 启用日备份和退出归档，周期用 `checkpoint_interval_seconds`。写入时计算 SHA-256，刷盘并回读，原子发布后清理超过两份的旧包。单机的 `checkpoints/latest.json` 仍只选择当前训练状态。完整模型、优化器和采样器不随归档数重复加载。网盘同步由[独立进程](../cloud/sync.py)处理。
- [pack 与 restore](transfer.py) 只处理一个实验。迁移包额外含第 0 步权重（若存在）、源码和启动文件。恢复先核对文件名的 SHA-256，拒绝路径越界、链接与重名，在新目录初始化空集群，以 [pg_restore](https://www.postgresql.org/docs/16/app-pgrestore.html) 单事务恢复。加载模型并核对身份和进度后再发布目标目录。校验和只检查完整性，务必使用可信来源。
- [往返测试](backup_test.py) 覆盖独立恢复、保留剩余步数、跨进程认输统计、坏包和重复导出。
