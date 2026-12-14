#!/usr/bin/env bash
# 在 Docker 可使用 NVIDIA GPU 的 Linux 主机上执行。工作盘与备份盘分开，重复启动复用工作盘。
set -euo pipefail
fail() { printf '启动失败，%s\n' "$*" >&2; exit 1; }
drive=$(cd -- "$(dirname -- "$0")" && pwd -P)
cd "$drive"
[[ -r SHA256SUMS && -r experiment ]] || fail "请上传完整打包目录"
name=$(cat experiment)
[[ $name =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || fail "实验名须以英文字母或数字开头，其余字符可用英文字母、数字、点、下划线或连字符"
work="$HOME/xiaqi-work/$name"
mkdir -p "$work"
exec 9>"$work/.launch.lock"
flock -n 9 || fail "已有启动任务"
[[ $(stat -c %d "$work") != "$(stat -c %d "$drive")" ]] || fail "网盘与工作盘未分开，请检查 /mnt 挂载"
probe=$(mktemp "$drive/.write-test.XXXXXXXX")
printf 'ok' > "$probe"
unlink "$probe"
id=$(sha256sum SHA256SUMS | cut -d ' ' -f 1)
if [[ -e "$work/package" ]]; then
    [[ $(cat "$work/package") == "$id" ]] || fail "工作盘已有其他上传包，拒绝覆盖"
fi
if [[ $# == 2 && $1 == --until ]]; then
    [[ $2 =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}\ [0-9]{2}:[0-9]{2}$ ]] || fail "请输入北京时间 YYYY-MM-DD HH:MM"
    until_epoch=$(date -d "$2 +0800" +%s)
    if [[ -f "$work/until" && $(cat "$work/until") != "$until_epoch" ]]; then
        fail "禁止改变已有租期，重启时省略 --until"
    fi
elif [[ $# == 0 && -f "$work/until" ]]; then
    until_epoch=$(cat "$work/until")
else
    fail '首次使用 bash start.sh --until "YYYY-MM-DD HH:MM"'
fi
[[ $until_epoch =~ ^[0-9]+$ && $until_epoch -gt $(date +%s) ]] || fail "截止时间无效或已过期"
if [[ ! -f "$work/until" && $until_epoch -le $(($(date +%s) + 3600)) ]]; then
    fail "首次启动至少需要一小时收尾余量"
fi
container="xiaqi-$name"
docker info >/dev/null
if docker container inspect "$container" >/dev/null 2>&1; then
    fail "$container 已存在，请查看 $work/project/training.log"
fi
nvidia-smi --query-gpu=name,memory.free,driver_version --format=csv
if [[ ! -d "$work/project" ]]; then
    [[ $(df -PB1 "$work" | awk 'END {print $4}') -ge 75000000000 ]] || fail "工作盘可用空间不足 75 GB"
    sha256sum -c SHA256SUMS
    printf '%s\n' "$id" > "$work/package"
    stage=$(mktemp -d "$work/.source.XXXXXXXX")
    tar -xf source.tar --no-same-owner -C "$stage"
    chmod 755 "$stage"
    mv -T "$stage" "$work/project"
fi
printf '%s\n' "$until_epoch" > "$work/until"
project="$work/project"
image="xiaqi/muzero-dev:go9-$id"
if ! docker image inspect "$image" >/dev/null 2>&1; then
    export DOCKER_BUILDKIT=1
    docker build -t "$image" "$project/docker" ||
        docker build --build-arg PYTORCH_REGISTRY=ghcr.io -t "$image" "$project/docker"
fi
args=(--init --gpus all -e OMP_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1
      -v "$project:/workspace" -v "$drive:/drive" -w /workspace)
docker run --rm "${args[@]}" --entrypoint bash "$image" -ec '
    python -c "import torch; print(torch.__version__,torch.cuda.get_device_name(),torch.cuda.mem_get_info()); torch.ones(1,device=\"cuda\").cpu()"
    pg_dump --version
    pg_restore --version
    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
    cmake --build build --parallel 2 --target xiaqi_engine xiaqi_replay
    python -m xiaqi.cloud.prepare "$1" "$2"
    python -m xiaqi doctor "$1" --verify
' init "$name" "$id"
[[ $(date +%s) -lt $until_epoch ]] || fail "准备期间已到期"
docker run --rm -d --name "$container" --stop-timeout 3600 "${args[@]}" \
    --entrypoint bash "$image" -ec \
    'exec python -u -m xiaqi.cloud.job "$1" "$2" >> training.log 2>&1' job "$name" "$until_epoch"
echo "后台容器 $container 已启动。查看进度 tail -f $project/training.log"
