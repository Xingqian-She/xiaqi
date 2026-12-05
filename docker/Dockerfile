ARG PYTORCH_REGISTRY=docker.io
FROM ${PYTORCH_REGISTRY}/pytorch/pytorch:2.13.0-cuda13.2-cudnn9-devel

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential cmake ninja-build catch2 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
