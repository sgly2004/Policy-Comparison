# V1 归档说明（MIGRATION）

本目录保存 V1 的完整实现与文档，作为历史证据与可复用参考保留。V1 的
M0–M5、E1–E7 与 Issue #1–#7 已由用户明确结束（superseded / not planned），
**不表示旧验收达标**。V2 的执行合同是
[Doc/V2-Architecture.md](../Doc/V2-Architecture.md)、总任务
[#8](https://github.com/sgly2004/Policy-Comparison/issues/8) 与四模块
[#9](https://github.com/sgly2004/Policy-Comparison/issues/9) /
[#10](https://github.com/sgly2004/Policy-Comparison/issues/10) /
[#11](https://github.com/sgly2004/Policy-Comparison/issues/11) /
[#12](https://github.com/sgly2004/Policy-Comparison/issues/12)。

## 目录内容

| 路径 | 内容 | V2 中的地位 |
|---|---|---|
| `src/policy_comparison/` | V1 的摄取、编译器、求解器、Lean 后端、评估脚本 | **不**是运行时依赖；V2 不 import 本目录 |
| `Doc/` | V1 的本体、形式契约、验证计划与参考 | 历史参考；V2 以 `Doc/V2-Architecture.md` 为准 |
| `lean/` | Lean 4 工程（V1 的可判定子集验证） | V2 不使用 Lean 双后端；本轮合同只要求 Z3 真实求解器 |
| `scripts/` | V1 的实验、消融与回执脚本 | 历史证据脚本；V2 的运行入口只有 `policy_comparison.cli` |
| `.github/workflows/verification.yml` | V1 的 CI | 已归档；V2 的 CI 是 `.github/workflows/v2-ci.yml` |

## 与 V2 的差异

V1 是「条款召回 + LLM 初审 + Agent 复核」，输出是差异描述；V2 是
「语义编译 + 确定性求解 + 统一优化」，输出是可复核的模型反例与未决项。
两者的输出不可直接比较：V2 只在输出冻结之后把旧结果作为**候选**对照表
的一列，对应关系一律标记为 `pending`，业务正确性由外部验收者判定。

## 复用与许可

V2 实际复用 V1 的以下部分（许可证与来源保留在本仓库根目录的许可证声明中）：

- `Archive/v1/src/policy_comparison/ingestion` 的原文锚定思路：
  `source_span` 仍是半开 Unicode 码点区间，`verify_backlink` 的回链检查
  语义被 V2 的 `core/source.py` 沿用；
- V1 `compiler/review.py` 的结构化 patch / 重新编译思路：V2
  `optimize/patches.py` 采用「copy-on-write 试用快照 + 门禁 + 前后 diff」
  的事务形态；
- V1 `ontology/registry.py` 的版本与证据管理思路：V2 的
  `KnowledgeSnapshot` 保留 `revision`、`parent_hash` 与证据链；
- V1 `solver/ir.py`、`z3_backend.py`、`background.py` 的编码语义
  （激活/义务/禁止/许可、实体案例变量、金额以分计价）：V2
  `verify/encode.py` 在其上叠加 V2 的规则结构。

**归档不是运行时依赖**：V2 的迁移与新骨架在同一可运行提交中完成，
V2 的包不 import `Archive/v1`。

## 数据与产物

V1 的真实数据、历史复核表与运行产物仍留在授权本地环境
（`data/`、`artifacts/local/`，均已 git-ignore），**未删除、未上传**。
公开仓库只包含脱敏摘要与 hash。
