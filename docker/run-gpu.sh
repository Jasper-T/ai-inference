#!/usr/bin/env bash
set -euo pipefail

IMAGE="ai-dev:cu12"
NAME="ai-dev"
WORKSPACE="$(pwd -P)"
SHM_SIZE="${SHM_SIZE:-8g}"
GPU="${GPU:-all}"

if [[ "$GPU" == all ]]; then
    GPU_REQUEST=all
elif [[ "$GPU" =~ ^[0-9]+$ ]]; then
    GPU_REQUEST="\"device=$GPU\""
elif [[ "$GPU" =~ ^\[([0-9]+(,[0-9]+)*)\]$ ]]; then
    GPU_REQUEST="\"device=${BASH_REMATCH[1]}\""
else
    printf 'Invalid GPU value %s. Use all, a single index (0), or a list ([0,1]).\n' "$GPU" >&2
    exit 1
fi

exec docker run -d \
    --name "$NAME" \
    --hostname "$NAME" \
    --restart unless-stopped \
    --pull=never \
    --init \
    --gpus "$GPU_REQUEST" \
    --shm-size "$SHM_SIZE" \
    -e TZ=Asia/Shanghai \
    -v "$WORKSPACE:/workspace" \
    -w /workspace \
    --entrypoint /usr/bin/sleep \
    "$IMAGE" infinity
