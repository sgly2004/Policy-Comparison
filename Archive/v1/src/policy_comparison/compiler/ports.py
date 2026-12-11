"""抽象端口：模型后端与概念库提供者 (Issue #3).

模型接口必须可注入：真实运行固定 model / prompt 版本，单元测试不依赖任何
密钥。后端必须自报 `real`，实验脚本据此拒绝把确定性桩冒充真实模型。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Protocol, runtime_checkable

from ..schemas import Concept, RegistrySnapshot


@dataclass(frozen=True)
class LLMRequest:
    """一次模型调用请求。"""

    system: str
    user: str
    json_schema: Optional[dict[str, Any]] = None
    temperature: float = 0.0
    max_tokens: int = 4096
    top_p: float = 1.0
    seed: Optional[int] = None
    # 供复现与审计使用的标签，例如 "compile" / "review"
    tag: str = ""


@dataclass(frozen=True)
class LLMUsage:
    """token 用量。网关未返回时为 0，不臆造。"""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass(frozen=True)
class LLMResponse:
    """一次模型调用响应。"""

    text: str
    model: str
    usage: LLMUsage = field(default_factory=LLMUsage)
    latency_ms: float = 0.0
    raw: Optional[dict[str, Any]] = None


@runtime_checkable
class LLMBackend(Protocol):
    """可注入的模型后端。"""

    #: 后端标识 (例如 "pipechina-glm")
    name: str
    #: 具体模型名，实验报告中必须固定
    model: str
    #: 是否为真实模型；False 表示测试用确定性桩
    real: bool

    def chat(self, request: LLMRequest) -> LLMResponse:
        ...


@runtime_checkable
class RegistryProvider(Protocol):
    """概念库提供者 (M1 的输出)。"""

    def snapshot(self) -> RegistrySnapshot:
        ...

    def retrieve(self, text: str, limit: int = 12) -> tuple[Concept, ...]:
        """按文本检索候选概念 (供 registry-constrained 编译使用)。"""
        ...


class SnapshotRegistryProvider:
    """把一个固定的 RegistrySnapshot 包装成 RegistryProvider。"""

    name = "snapshot"

    def __init__(self, snapshot: RegistrySnapshot) -> None:
        self._snapshot = snapshot

    def snapshot(self) -> RegistrySnapshot:
        return self._snapshot

    def retrieve(self, text: str, limit: int = 12) -> tuple[Concept, ...]:
        from .candidates import retrieve_candidates

        return retrieve_candidates(self._snapshot, text, limit=limit)
