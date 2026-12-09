#!/usr/bin/env bash
set -euo pipefail

IMAGE="ai-dev:cu12"
NAME="ai-dev"
WORKSPACE="$(pwd -P)"
SHM_SIZE="${SHM_SIZE:-8g}"

exec docker run -d \
    --name "$NAME" \
    --hostname "$NAME" \
    --restart unless-stopped \
    --pull=never \
    --init \
    --shm-size "$SHM_SIZE" \
    -e NVIDIA_VISIBLE_DEVICES=void \
    -e TZ=Asia/Shanghai \
    -v "$WORKSPACE:/workspace" \
    -w /workspace \
    --entrypoint /usr/bin/sleep \
    "$IMAGE" infinity
