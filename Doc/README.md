# Policy-Comparison 文档索引（V2）

本文件是 V2 的文档入口。V1 的文档已随 V1 实现归档到
[`Archive/v1/Doc/`](../Archive/v1/Doc)，归档说明见
[`Archive/v1/MIGRATION.md`](../Archive/v1/MIGRATION.md)。

## 1. 执行合同

| 文件 | 作用 |
|---|---|
| [`V2-Architecture.md`](V2-Architecture.md) | V2 的架构、数学边界、阶段顺序与证据要求（本轮合同） |
| [`../AGENTS.md`](../AGENTS.md) | 工程执行规范：执行—独立验收—修复循环、可靠性硬门、验收回执格式 |
| [`../README.md`](../README.md) | 仓库入口：安装、CLI、阶段顺序、证据约定、数据边界 |

GitHub Issue 是逐项验收合同：
[#8 总任务](https://github.com/sgly2004/Policy-Comparison/issues/8)、
[#9 M1 形式化](https://github.com/sgly2004/Policy-Comparison/issues/9)、
[#10 M2 归一](https://github.com/sgly2004/Policy-Comparison/issues/10)、
[#11 M3 核验](https://github.com/sgly2004/Policy-Comparison/issues/11)、
[#12 M4 优化](https://github.com/sgly2004/Policy-Comparison/issues/12)。

## 2. 一句话的问题定义

对每一条外规原子义务：**内规体系是否承接了它；若未承接，差异在哪、什么情形
下差、证据是什么。** 输出是可复核的模型反例与未决项，不是结论。

## 3. 模块与接口

```
formalize/   M1  一次调用联合输出 Concepts + Rules，条件/义务/行为/例外直接编码进公式
canonicalize/ M2  候选召回 + 关系判断 + 安全归一 → KnowledgeSnapshot K0
verify/      M3  类型化 AST → Z3；等价核验（M3.1）与合规核验（M3.2）
optimize/    M4  证据检索 → 诊断 → 补丁事务 → 真实重检；敏感性分析
```

共享记录（`core/records.py`）：

| 记录 | 方向 | 说明 |
|---|---|---|
| `LocalBundle` | M1 → M2/M3 | 一次形式化的结果：概念与规则 |
| `KnowledgeSnapshot` | M2/M4 → M3/M4 | 共享知识库的不可变版本视图（K0/Kf/Kfinal） |
| `CheckResult` | M3 → M4/report | 一次核验查询的结果（sat/unsat/unknown/unsupported） |
| `DiagnosticIssue` / `Patch` | M3 → M4 | 诊断问题与可复用共享知识修订 |

## 4. 数学边界（不可协商）

- SAT(B ∧ I ∧ A_E ∧ ¬R) 只是在**给定模型**中存在一个违反 R 的情形，
  是**候选缺口**，不是「公司违规」。
- UNSAT(B ∧ I ∧ A_E ∧ ¬R) 只是**给定模型**下的蕴含，不是「业务合规」。
- 冲突（内规禁止外规要求）与缺口是两种不同的 disposition，先判冲突再判缺口。
- 外规要求**不得**被当作求解假设；否则会产生空真与假覆盖。
- 许可、禁止、构成性规则、例外、不可适用目标各有独立语义。
- 反例消失**不是**接受修订的理由；修订必须有独立证据（原文可核对的引文）。

## 5. 阶段顺序（合同）

```
freeze → formalize A → canonicalize (K0) → formalize B (registry hint)
      → verify equivalence (F0) → fidelity loop (Kf)
      → verify equivalence final (Ff) → verify compliance (C0, 在 Kf 上)
      → business loop (Kfinal) → verify compliance final (Cfinal) → report
```

V2-G08：**忠实性优化先于首次合规检查**。role B 携带 `hint=registry K0`
（只有名称、类别、定义、类型），**看不到** role A 的规则与结论。

## 6. 运行产物与证据

一次运行 = 一个不可变 `run_id` + 一个独占目录：

```
artifacts/local/runs/<run_id>/
  store.sqlite      事件、步骤、产物索引、writer 租约
  events.jsonl      append-only 事件流
  artifacts/        阶段产物（K0/Kf/Kfinal、核验结果、诊断、补丁、报告）
  requests/         每次真实请求/响应的独立记录
  solver/           SMT-LIB
  reports/          report.json、review_packet.jsonl、correspondence.json
```

约定：单一 writer（租约被接管后旧进程写盘被拒）、产物不覆盖（重跑写新版本
并记 supersede）、失败/unknown/unsupported 全保留、业务标签只在输出冻结后
用于对照且一律 `pending`。

## 7. 当前状态（2026-12-11）

- V2 骨架、四模块、唯一 CLI 入口、证据落盘与运行隔离：**已实现**，91 项
  单元/集成/回归测试全绿（真实 Z3 后端，无需密钥与网络）。
- 开发预检（冻结采购域之外的 18 条真实条款，四模块 + 两轮优化）：
  **冻结与阶段顺序已跑通**，模型调用阶段被**外部网络阻塞**——模型网关
  `maas.pipechina.com.cn` 在本机 TLS 握手后被重置（Clash 规则为 DIRECT，
  对端证书为 `api-edge.icloud.com`），18 条角色 A 形式化全部记录为
  `llm.error` 并失败，未降级、未伪造结果。网络恢复后重跑即可。
- 正式冻结域全量运行（1878 条，两轮）、验收回执表、审查包：**待用户审核后**
  执行；业务正确性由用户与外部验收者判定，本仓库不自报 precision/recall。

