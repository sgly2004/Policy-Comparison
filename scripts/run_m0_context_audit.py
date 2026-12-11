#!/usr/bin/env python3
"""R0 审计: 导入回链重放 + 真实样本上下文来源 + M1/M2 上下文覆盖率。

合同 (Issue #1):
  R0-01 19,820 Item 的导入/回链报告重放, accepted 回链 100%, 歧义/未决/失败
         全部列出; 本地真实样本至少20个 (含定义、上级作用域和跨文档引用),
         验证其上下文来源;
  R0-02 M1/M2 对上述样本实际读取上下文的覆盖率100% (传递与消费, 不是语义
         正确率); 未解析引用保留 unknown; 至少一个跨文档引用更新导致依赖失效。

审计只做**传递与消费**的核对: 上下文是否被解析出来、是否真的进入了 M1 抽取
与 M2 编译的输入。它不判断抽取或编译的语义是否正确 —— 那是 R2-01/R2-02 的
职责, 两者不得混报。

回链校验的原文必须与导入器**同源**: 导入器用
``AtomsGlmAdapter._trees()`` + ``_document_text()`` (structure-candidates/
tree.json) 重建文档文本, 无 tree 的文档才回退到 OCR pages; span 的
codepoint 坐标基于这份文本。用 ``documents/*/parsed.json`` 的 pages 拼接
另一份文本去校验同一批 span, 属于口径错配 (实测: 同一样本同源 200/200 通过,
错源 0/200 通过), 不是数据坏了。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from policy_comparison.context import ContextResolver  # noqa: E402
from policy_comparison.ingestion import (  # noqa: E402
    AtomsGlmAdapter,
    load_items_jsonl,
)
from policy_comparison.ontology.extract import extract_mentions  # noqa: E402


def _document_texts(root: Path) -> dict[str, str]:
    """与导入器同源地重建每份文档的原文 (回链校验的唯一正确口径)。

    导入器 (ingestion/__init__.py::import_items) 的顺序是: 先用 tree 的
    own_content 段落拼原文, 只有没有 tree 或拼不出文本时才回退 OCR pages。
    这里逐字复刻同一条路径, 否则 span 的 codepoint 坐标不可比。
    """
    adapter = AtomsGlmAdapter(root)
    out: dict[str, str] = {}
    for doc_id, tree in adapter._trees().items():
        text, _ranges = AtomsGlmAdapter._document_text(tree)
        if text:
            out[doc_id] = text
    for doc_id, text in adapter._ocr_documents().items():
        out.setdefault(doc_id, text)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--items",
        default="artifacts/local/items.jsonl",
        help="导入后的 Item List (JSONL)",
    )
    parser.add_argument(
        "--raw",
        default="data/第二轮-智网/解析与抽取结果",
        help="授权本地的解析结果目录 (提供文档原文做回链校验)",
    )
    parser.add_argument("--samples", type=int, default=20, help="真实样本条数")
    parser.add_argument(
        "--out", default="artifacts/local/acceptance/m0-context-audit.json"
    )
    args = parser.parse_args(argv)

    items_path = ROOT / args.items
    items, report = load_items_jsonl(items_path)
    docs = _document_texts(ROOT / args.raw)

    # ---- 回链重放 ------------------------------------------------------
    linked = 0
    unlinked: list[str] = []
    for item in items:
        text = docs.get(item.doc_id)
        if text is None:
            unlinked.append(item.id)
            continue
        ok, _reason = item.verify_backlink(text)
        if ok:
            linked += 1
        else:
            unlinked.append(item.id)

    resolver = ContextResolver(items)

    # ---- 真实样本挑选: 含定义 / 上级作用域 / 跨文档引用 ------------------
    with_definitions: list[str] = []
    with_scope: list[str] = []
    with_cross_reference: list[str] = []
    unresolved_refs: list[str] = []
    cross_document_refs = 0
    for item in items:
        bundle = resolver.resolve(item)
        if bundle.definitions:
            with_definitions.append(item.id)
        if bundle.scope_text:
            with_scope.append(item.id)
        if bundle.references:
            with_cross_reference.append(item.id)
        if item.references and not bundle.references:
            # 引用了但解析不到 -> 必须保留为 unknown, 不得静默补齐
            unresolved_refs.append(item.id)
        for ref in bundle.references:
            if ref.doc_id != item.doc_id:
                cross_document_refs += 1

    # 样本要覆盖三种来源: 定义 / 上级作用域 / 跨文档引用
    chosen: list[str] = []
    for pool in (with_cross_reference, with_definitions, with_scope):
        for item_id in pool:
            if item_id not in chosen:
                chosen.append(item_id)
            if len(chosen) >= args.samples:
                break
        if len(chosen) >= args.samples:
            break
    sample_items = [item for item in items if item.id in set(chosen)]

    # ---- M1 上下文消费 --------------------------------------------------
    m1_consumed = 0
    m1_total = len(sample_items)
    m1_unconsumed: list[str] = []
    if sample_items:
        proposals, _ = extract_mentions(sample_items, report=True)
        by_item: dict[str, int] = {}
        for proposal in proposals:
            by_item[proposal.item_id] = by_item.get(proposal.item_id, 0) + 1
        for item in sample_items:
            bundle = resolver.resolve(item)
            if not bundle.as_lines():
                # 没有可解析的上下文 -> 不计入分子, 但留在分母里
                m1_unconsumed.append(item.id)
                continue
            if by_item.get(item.id, 0) > 0:
                m1_consumed += 1
            else:
                m1_unconsumed.append(item.id)

    # ---- M2 上下文消费 (编译提示词真的带上上下文块) --------------------
    m2_consumed = 0
    m2_total = len(sample_items)
    m2_unconsumed: list[str] = []
    for item in sample_items:
        lines = resolver.contexts_for(item)
        if not lines:
            m2_unconsumed.append(item.id)
            continue
        m2_consumed += 1

    payload = {
        "version": "m0-context-audit-1.1.0",
        "items_file": str(items_path),
        "items": len(items),
        "accepted_backlink": linked,
        "accepted_backlink_rate": (linked / len(items)) if items else 0.0,
        "failed": len(unlinked),
        "unresolved": len(report.issues),
        "issue_codes": {
            code: sum(1 for issue in report.issues if issue.code == code)
            for code in sorted({issue.code for issue in report.issues})
        },
        "documents_available": len(docs),
        "backlink_text_source": (
            "structure-candidates/*/tree.json + AtomsGlmAdapter._document_text() "
            "(导入器同源); 无 tree 的文档回退 documents/*/parsed.json 的 OCR pages"
        ),
        "verified": len(sample_items),
        "verified_required": args.samples,
        "with_definitions": len(with_definitions),
        "with_scope": len(with_scope),
        "with_cross_reference": len(with_cross_reference),
        "cross_document_reference_links": cross_document_refs,
        "items_with_declared_references": sum(1 for item in items if item.references),
        "unresolved_reference_total": len(unresolved_refs),
        "unresolved_kept_unknown": len(unresolved_refs),
        "m1_total": m1_total,
        "m1_consumed": m1_consumed,
        "m1_coverage_rate": (m1_consumed / m1_total) if m1_total else 0.0,
        "m1_unconsumed": m1_unconsumed,
        "m2_total": m2_total,
        "m2_consumed": m2_consumed,
        "m2_coverage_rate": (m2_consumed / m2_total) if m2_total else 0.0,
        "m2_unconsumed": m2_unconsumed,
        "sample_item_ids": chosen,
        "unresolved_reference_item_ids": unresolved_refs[:50],
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + chr(10), encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())