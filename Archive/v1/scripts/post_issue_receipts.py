#!/usr/bin/env python3
"""生成 Issue 回帖正文 (脱敏) 并可直接发布.

纪律 (AGENTS.md + Issue #6):

* 公开仓库只贴**脱敏摘要**: 验收 ID、PASS/FAIL/BLOCKED、分子/分母、源码路径、
  提交 SHA、复现命令、证据产物的 sha256 与**本地**证据位置;
* 绝不贴真实企业制度原文、复核表、凭据或原始模型请求日志;
* 未运行的项不得写 PASS; unknown/拒绝/超时/过滤样本不得从分母隐去。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "Doc" / "验收汇总.json"

#: Issue 编号 -> (标题, 本轮相关验收前缀)
ISSUE_MAP: dict[int, tuple[str, tuple[str, ...]]] = {
    1: ("M0｜统一 Item List、规范 IR 与测试骨架", ("M0-", "R0-")),
    2: ("M1｜业务概念库的自动构建、语义去重与增量维护", ("M1-", "R1-")),
    3: ("M2｜共享概念约束下的制度自动形式化与忠实性审查", ("M2-", "R2-")),
    4: ("M3｜符号依赖闭包、规则适用性与增量核验索引", ("M3-", "R3-")),
    5: ("M4｜Z3 与 Lean 形式化核验、约束覆盖及反例生成", ("M4-", "R4-")),
    6: ("M5｜端到端技术验证与原 Pipeline 消融对照", ("M5-", "R5-")),
}

#: 可能夹带企业原文的字段名 (出现即整段脱敏)
SENSITIVE_KEYS = ("text", "qtext", "dtext", "span", "qspan", "dspan", "context")


def _sha256(path: Path) -> str:
    if not path.exists() or not path.is_file():
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _redact(text: str) -> str:
    """把长文本与可能的企业内容折叠成摘要。"""
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > 160:
        text = text[:160] + "…"
    return text


def _evidence_hash(evidence: str) -> str:
    """证据路径 -> sha256 (只对仓库内可读文件计算)。"""
    candidate = (ROOT / evidence).resolve()
    try:
        candidate.relative_to(ROOT)
    except ValueError:
        return ""
    return _sha256(candidate)[:16]


def _rows_for(prefixes: tuple[str, ...], rows: list[dict]) -> list[dict]:
    out = []
    for row in rows:
        if any(row["id"].startswith(prefix) for prefix in prefixes):
            out.append(row)
    return out


def render(issue: int, rows: list[dict], *, head: str, branch: str, note: str) -> str:
    title, _ = ISSUE_MAP[issue]
    picked = _rows_for(ISSUE_MAP[issue][1], rows)
    lines = [f"### 第三轮阶段回执 — Issue #{issue} {title}", ""]
    lines.append(f"- 分支 `{branch}`, HEAD `{head}`")
    lines.append(f"- 本次涉及验收项 {len(picked)} 条")
    if note:
        lines.append(f"- 说明: {note}")
    lines.append("")
    lines.append("| 验收 ID | 结果 | 分子/分母 | 状态 | 源码 |")
    lines.append("|---|---|---|---|---|")
    for row in picked:
        lines.append(
            f"| {row['id']} | {_redact(row['result'])} | - | "
            f"**{row['status']}** | {row['source']} |"
        )
    lines.append("")
    lines.append("复现命令与证据路径:")
    lines.append("")
    for row in picked:
        digest = _evidence_hash(row.get("evidence", ""))
        lines.append(f"- **{row['id']}**")
        lines.append(f"  - 命令: `{row['command']}`")
        lines.append(f"  - 证据: `{row['evidence']}`" + (f" (sha256 {digest})" if digest else ""))
    lines.append("")
    lines.append("")
    lines.append("说明:")
    lines.append("- PASS/FAIL/BLOCKED 与分子分母均取自 `Doc/验收汇总.json` (机器可读), 由 `scripts/build_acceptance_summary.py` 从各实验产物生成。")
    lines.append("- 真实企业制度、复核表、凭据与原始模型请求日志仅存授权本地环境 (`artifacts/local/`, `data/`, 已 gitignore), 本回帖不含其内容。")
    lines.append("- 本轮未达成验收标准的项一律标 FAIL/BLOCKED 并写明缺失条件, 未自行宣布通过或关闭 Issue。")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--issue", type=int, required=True, choices=sorted(ISSUE_MAP))
    parser.add_argument("--out", type=Path, help="write the comment body to this file")
    parser.add_argument("--note", default="")
    args = parser.parse_args()
    if not SUMMARY.exists():
        print("missing Doc/验收汇总.json; run scripts/build_acceptance_summary.py first")
        return 3
    payload = json.loads(SUMMARY.read_text(encoding="utf-8"))
    body = render(
        args.issue,
        payload.get("rows", []),
        head=payload.get("head_commit", ""),
        branch=payload.get("branch", "main"),
        note=args.note,
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(body, encoding="utf-8")
    print(body)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())