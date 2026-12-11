#!/bin/bash
# 第三轮网关串行队列: 等 M2 消融结束后依次跑 R5-02 (模型四配置) 与 R2-04 (盲测集五组)。
# 单进程串行, 每个阶段并发=1 (本机内存紧张时多线程会在 OpenSSL 握手阶段段错误)。
set -u
cd "/Users/liuqiyuan/Documents/Research/横向/外规内化/Policy-Comparison"
LOGDIR="artifacts/local/queue"
mkdir -p "$LOGDIR"

echo "waiting for m2 ablation pid ${1:-none}..."
while kill -0 "${1:-0}" 2>/dev/null; do sleep 20; done
echo "m2 done at $(date)"

echo "=== R5-02 mixed oracle (model, four configs) ==="
.venv/bin/python -u scripts/run_m5_mixed_oracle.py \
  --backend pipechina-glm \
  --alignment semantic \
  --semantic-endpoint http://127.0.0.1:19011 \
  --cache-dir artifacts/local/m5/llm_cache \
  --out artifacts/local/m5/mixed_oracle.json \
  > "$LOGDIR/mixed_oracle.log" 2>&1
echo "mixed oracle exit=$? at $(date)"

echo "=== R2-04 blind set (five groups) ==="
.venv/bin/python -u scripts/run_m2_blind.py \
  --backend pipechina-glm \
  --review-backend pipechina-deepseek \
  --groups free,registry,registry+review,E6,E7 \
  --concurrency 1 \
  --cache-dir artifacts/local/m2/llm_cache \
  --out artifacts/local/m2/blind.json \
  > "$LOGDIR/blind.log" 2>&1
echo "blind exit=$? at $(date)"

echo "=== queue finished at $(date) ==="
