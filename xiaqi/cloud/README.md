# 在 Docker 主机上续训

以下以实验 `model-a` 为例。新建实验前，在配置的 `[run]` 中启用 `archive_on_checkpoint = true`，用 `checkpoint_interval_seconds` 指定备份周期。

选择能通过 Docker 使用 NVIDIA GPU 的 Linux 主机。把持久备份盘挂载到主机，确保它可写，且和本地工作盘位于不同的文件系统。下文以 `/mnt` 为挂载点，使用其他路径时相应替换。

## 从本机到云端

1. 停止本机实验，等摘要显示数据库正常关闭。在项目根目录执行下方第一条命令。若已拿到本次生成的上传包，可以直接使用。再次打包会生成带编号的目录，上传时仍可命名为 model-a。不要在两台机器上同时推进同一个实验。
2. 将命令输出的整个目录复制到备份盘，保留文件名，确认启动脚本位于 `/mnt/model-a/start.sh`。目录中包含源码、实验身份、校验清单和一份含 PostgreSQL 棋谱及第零步权重的完整备份。无需复制其他实验、Docker 镜像或运行中的数据库目录。同步程序将备份盘上的项目目录限制在 40 GB 以内。
3. 在目标主机的终端执行第二条命令。**将占位符换成主机使用截止时间**，按北京时间填写，精确到分钟。脚本会提前一小时收尾。等到显示「后台容器已启动」后再断开 SSH。

```powershell
python launch.py pack model-a
```

```bash
bash /mnt/model-a/start.sh --until "YYYY-MM-DD HH:MM"
```

工作目录为主机本地的 `$HOME/xiaqi-work/model-a`，首次运行时预检要求至少 75 GB 可用空间。主机需要 Bash、常用 Linux 工具、Docker CLI、NVIDIA Container Toolkit、BuildKit 和可用的软件源。镜像从 Docker Hub 构建，失败再用 GHCR，容器内编译并实测 CUDA 张量，核验实验与数据库后才开始混合训练。脚本不开公网端口，训练结束后不会自动释放主机。

## 查看和重启

```bash
cd "$HOME/xiaqi-work/model-a/project"
tail -n 30 training.log
cat runs/model-a/cloud-status.json
ls -lh /mnt/model-a/backups /mnt/model-a/weights
```

训练日志会打印每次采棋的步数、Encoder 缓存额度、命中率、速度、认输盘数及异常。备份盘轮询间隔约一分钟。状态文件中 `sync=0` 表示本次同步成功，1 表示备份或挂载异常，2 表示还有纯权重待传。结束时核对日志的训练摘要、正常关库、`final=true`、`sync=0` 和备份盘上的文件。首次日备份前备份盘只有初始上传包。

正常运行不用手动停。确实需要提前收尾时用 `docker kill --signal=SIGINT xiaqi-model-a` 只发送一次中断信号，等待数据库和同步完成。SSH 断开无需重启。若机器重启，在同一工作盘执行 `bash /mnt/model-a/start.sh`，沿用原截止时间。已存在的进程、冲突的上传包、较旧的工作盘或损坏的恢复点会明确报错。若工作盘为空，脚本优先从备份盘恢复最新的完整包。更换主机后需要重新传入截止时间。

程序在截止前一小时停止发起训练，排空完局和当前更新，再保存最新状态。备份盘不可用时，主机继续训练，在工作盘轮换最近两份完整备份并单独保留各期权重，恢复连接后补传。最终同步失败时会重试至截止前两分钟。**实例释放后本地 SSD 数据可能丢失。** 如有未同步提示，需在释放前从工作盘的 `runs/model-a/backups` 和 `runs/model-a/weights` 取回文件。

## 返回本机继续训练

从备份盘的 `model-a/backups` 取回文件名中时间戳最大的完整 tar，保留原文件名。只恢复自己生成的可信备份。以下示例假设文件已放到仓库的 `tmp/return` 目录，目标实验名必须未使用。

```powershell
$backup = Get-ChildItem -LiteralPath 'tmp/return' -Filter 'backup-*.tar' | Sort-Object Name -Descending | Select-Object -First 1
python launch.py restore model-a-return --from $backup.FullName
python launch.py doctor model-a-return --verify
python launch.py resume model-a-return --mode mixed --duration 8h
```

恢复不需要单独下载 `weights`。按日留存的纯权重只用于分析和比较。初始上传包也可以按同样方式恢复。

## 开发入口

[启动脚本](start.sh) · [恢复来源选择](prepare.py) · [截止时间和后台任务](job.py) · [同步和容量控制](sync.py) · [时钟、故障和补传用例](cloud_test.py)。若正在阅读上传包中的副本，代码位于 source.tar 的 xiaqi/cloud 目录中。
