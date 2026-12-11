#!/bin/bash
# 第三轮网关串行队列 (第二批): 等第一批队列 (R5-02 混合 oracle + R2-04 盲测) 结束后,
# 跑 R1-03 六臂 LLM 判定 (A B C S H D) + 真实三批三序 (--incremental)。
#
# 为什么串行: 网关 limitParallel=5, 本机并发跑多个重负载会互相限流;
# 且判定单次约 20s, 必须靠缓存 + 并行判定才跑得完。
set -u
cd "/Users/liuqiyuan/Documents/Research/横向/外规内化/Policy-Comparison"
LOGDIR="artifacts/local/queue"
mkdir -p "$LOGDIR"

echo "waiting for gateway queue pid ${1:-none}..."
while kill -0 "${1:-0}" 2>/dev/null; do sleep 30; done
echo "queue1 done at $(date)"

echo "=== R1-03 six arms with LLM judge (A B C S H D) ==="
.venv/bin/python -u -m policy_comparison.ontology.experiments \
  --gold artifacts/m1/gold_m1.json \
  --split test \
  --judge llm \
  --provider glm \
  --arms A B C S H D \
  --semantic-endpoint http://127.0.0.1:19011 \
  --cache-dir artifacts/local/m1/llm_cache \
  --judge-workers 4 \
  --out artifacts/local/m1/llm_six_arms.json \
  --raw-out artifacts/local/m1/llm_six_arms_raw.json \
  > "$LOGDIR/m1_six_arms.log" 2>&1
echo "m1 six arms exit=$? at $(date)"

echo "=== R1-03 incremental three batches three orders ==="
.venv/bin/python -u -m policy_comparison.ontology.experiments \
  --gold artifacts/m1/gold_m1.json \
  --split test \
  --judge llm \
  --provider glm \
  --arms A B C S H D \
  --semantic-endpoint http://127.0.0.1:19011 \
  --cache-dir artifacts/local/m1/llm_cache \
  --judge-workers 4 \
  --incremental \
  --out artifacts/local/m1/llm_six_arms_incremental.json \
  > "$LOGDIR/m1_six_arms_incremental.log" 2>&1
echo "m1 incremental exit=$? at $(date)"

echo "=== queue2 finished at $(date) ==="