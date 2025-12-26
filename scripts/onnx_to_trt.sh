#!/usr/bin/env bash
set -euo pipefail

# Converts ONNX -> TensorRT engine using NVIDIA TensorRT container.
# Requirements: Docker, NVIDIA Container Toolkit, and a GPU.
#
# Usage:
#   bash scripts/onnx_to_trt.sh artifacts/model.onnx artifacts/model.plan

ONNX_PATH="${1:?ONNX path required}"
TRT_PATH="${2:?Output .plan path required}"

WORKDIR="$(pwd)"
ONNX_ABS="${WORKDIR}/${ONNX_PATH}"
TRT_ABS="${WORKDIR}/${TRT_PATH}"

mkdir -p "$(dirname "${TRT_ABS}")"

docker run --rm --gpus all -v "${WORKDIR}":/workspace -w /workspace   nvcr.io/nvidia/tensorrt:24.07-py3   trtexec --onnx="${ONNX_PATH}" --saveEngine="${TRT_PATH}" --fp16
