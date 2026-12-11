"""The shared fixtures of the V2 test suite.

The tests never call a real model: the mock client of this module is a
test double, and it is only allowed in the unit and the integration
tests.  The formal end to end run uses the real gateway.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from policy_comparison.core.source import AtomicClause  # noqa: E402
from policy_comparison.core.types import Side  # noqa: E402


@pytest.fixture
def clause() -> AtomicClause:
    """One atomic clause with a threshold and an obligation."""
    text = (
        "## 第二章 采购方式\n\n### 第十条\n"
        "采购金额在100万元以上的货物和服务项目，应当采用公开招标方式采购。\n"
    )
    return AtomicClause(
        item_id="doc1:pro0010:entry0001:atom0000",
        side=Side.EXTERNAL,
        doc_id="doc1",
        doc_version="v1",
        article_path=("第二章 采购方式", "第十条"),
        text=text,
        brief_summary="公开招标的金额门槛。",
        mandatory_obligations=(
            "采购金额在100万元以上的货物和服务项目，应当采用公开招标方式采购。",
        ),
        conditional_requirements=("采购金额在100万元以上",),
        thresholds=("金额>=100万元",),
        content_hash="h" * 64,
        doc_title="测试管理办法",
    )


@pytest.fixture
def mock_client():
    """A client that answers with a fixed payload and records the calls."""
    from policy_comparison.io.clients import LLMClient

    class MockClient(LLMClient):
        def __init__(self, payload=None):
            super().__init__(provider="glm")
            self.payload = payload or {}
            self.calls = []

        def chat(self, messages, **kwargs):
            self.calls.append({"messages": messages, **kwargs})
            return {
                "answer": json.dumps(self.payload, ensure_ascii=False),
                "parsed": self.payload,
                "identity": "mock",
                "replayed": False,
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                "model": "mock",
            }

    return MockClient
