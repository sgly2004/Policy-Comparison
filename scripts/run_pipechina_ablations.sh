#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.." || exit 2
python=.venv/bin/python
if (( $# == 0 )); then
    set -- m2 m5 m1
fi
providers=(pipechina-glm)
for module in "$@"; do
    case "$module" in
        m2) providers=(pipechina-glm pipechina-deepseek) ;;
        m5|m1) ;;
        *) printf 'unknown module: %s\n' "$module" >&2; exit 2 ;;
    esac
done

mkdir -p artifacts/local/acceptance
out=$(mktemp -d artifacts/local/acceptance/pipechina-run.XXXXXX) || exit 2
printf 'run artifacts: %s\n' "$out"
failed=0

"$python" - "${providers[@]}" <<'PY' 2>&1 | tee "$out/gateway-probe.log"
import sys

from policy_comparison.compiler.backends import build_pipechina_backends
from policy_comparison.compiler.ports import LLMRequest

backends = build_pipechina_backends()
for name in sys.argv[1:]:
    if name not in backends:
        raise SystemExit(f"{name}: missing credential")
    backend = backends[name]
    backend.timeout = 20
    try:
        result = backend.chat(LLMRequest(system="Reply only with OK.", user="OK", max_tokens=16, tag="gateway-probe"))
    except Exception as exc:
        raise SystemExit(f"{name}: {type(exc).__name__}: {exc}") from None
    print(f"{name} model={result.model} probe_tokens={result.usage.total_tokens}")
PY
probe_status=${PIPESTATUS[0]}
(( probe_status == 0 )) || exit "$probe_status"

run() {
    local name=$1
    shift
    printf '%s started\n' "$name"
    "$python" "$@" > "$out/$name.log" 2>&1
    local result=$?
    printf '%s exit=%s log=%s/%s.log\n' "$name" "$result" "$out" "$name"
    (( result == 0 )) || failed=1
}

for module in "$@"; do
    case "$module" in
        m2) run m2-real-model scripts/run_m2_experiment.py --backend pipechina-glm \
            --review-backend pipechina-deepseek --concurrency 3 --out "$out/m2.json" ;;
        m5) run m5-real-model scripts/run_m5_experiment.py --backend pipechina-glm \
            --groups A,B,C,D --out "$out/m5.json" ;;
        m1) run m1-real-model -m policy_comparison.ontology.experiments \
            --gold artifacts/m1/gold_m1.json --split test --judge llm --provider glm \
            --out "$out/m1.json" --raw-out "$out/m1-raw.json" ;;
    esac
done
exit "$failed"
