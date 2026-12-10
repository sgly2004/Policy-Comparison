"""M2: 制度自动形式化编译器 (Issue #3).

本包把一个 Item 编译成 M0 规定的 typed Norm / Expr AST：

    draft (LLM 结构化输出)  ->  确定性 AST 编译  ->  类型/来源校验

LLM 只负责"读懂中文条款并给出受约束的草稿"，AST、类型、单位、来源锚点
全部由确定性代码生成，模型不得直接写 AST，也不得凭空造词。

子模块：

* ports      -- LLMBackend / RegistryProvider 抽象
* units      -- 单位归一化 (金额统一到分)
* draft      -- 草稿 Schema、受约束 JSON Schema、解析
* candidates -- 候选概念检索
* compile    -- 草稿 -> typed Norm 的确定性编译与校验
* evaluate   -- typed AST 的接地求值器 (行为案例)
* review     -- 双向独立审查与修订
* metrics    -- 关键槽 P/R/F1、行为一致率、遗漏/幻觉/unknown 统计
* backends   -- HTTP(OpenAI 兼容) 与测试用确定性后端
* prompts    -- 固定版本的编译器 / 审查器提示词
"""
from __future__ import annotations

from .compile import CompileResult, compile_draft
from .pipeline import PipelineResult, compile_item
from .draft import CompileDraft, DraftNorm
from .ports import (
    LLMBackend,
    LLMRequest,
    LLMResponse,
    LLMUsage,
    RegistryProvider,
)

__all__ = [
    "CompileDraft",
    "CompileResult",
    "PipelineResult",
    "DraftNorm",
    "LLMBackend",
    "LLMRequest",
    "LLMResponse",
    "LLMUsage",
    "RegistryProvider",
    "compile_draft",
    "compile_item",
]
