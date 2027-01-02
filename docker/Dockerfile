ARG PYTORCH_REGISTRY=docker.io
FROM ${PYTORCH_REGISTRY}/pytorch/pytorch:2.13.0-cuda13.2-cudnn9-devel

RUN mkdir -p /etc/postgresql-common/createcluster.d \
    && echo 'create_main_cluster = false' > /etc/postgresql-common/createcluster.d/xiaqi.conf \
    && apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential cmake ninja-build catch2 nlohmann-json3-dev postgresql-16 python3-psycopg \
    && ln -s /usr/lib/postgresql/16/bin/initdb /usr/local/bin/initdb \
    && ln -s /usr/lib/postgresql/16/bin/pg_ctl /usr/local/bin/pg_ctl \
    && python -c 'import psycopg, tomllib' \
    && rm -rf /var/lib/apt/lists/*

# Ubuntu 的 posix_local 会在 prefix 下追加 local，将包安装至 /usr/local。
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --prefix /usr tensorboard fastapi uvicorn httpx
RUN python -c 'from torch.utils.tensorboard import SummaryWriter; import fastapi, uvicorn, httpx'

# 仅调整核对过的 PyTorch 脚本。升级或重新打包后先保留原诊断，避免误改其他警告。
RUN --mount=type=bind,source=torch-cmake.patch,target=/tmp/torch-cmake.patch <<'SH'
set -eu
cd "$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')"
if grep -Fxq 'set(PACKAGE_VERSION "2.13.0")' Torch/TorchConfigVersion.cmake && sha256sum -c <<'CHECK'
1c897333f430614d51c4c7c98bd3331846f0284148aa951da138d352fbe21e22  Caffe2/public/cuda.cmake
81111bdb552866c9aa134b36fc00173e0560acbaf2e943016b066a43606051b9  Torch/TorchConfig.cmake
CHECK
then
    patch --batch --fuzz=0 -p1 < /tmp/torch-cmake.patch
else
    echo "Xiaqi: PyTorch CMake files changed. Keeping original warnings. Review docker/torch-cmake.patch." >&2
fi
SH

WORKDIR /workspace
