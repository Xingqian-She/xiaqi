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

WORKDIR /workspace
