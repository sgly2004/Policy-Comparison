# 开源项目与技术参考

参考链接用于定位实现，不代表已证明适合中文企业制度。Coding Agent 首先读相应项目 README、源码和测试，记录实际 commit SHA、入口、可复用组件、许可证及适配/不复用原因到模块交付说明。不需要移植整个系统；许可不兼容则独立实现接口。以下仓库均为已确认存在的参考，具体文件位置以实际 checkout 为准。

| 项目 | 参考价值 | 对应模块 |
|---|---|---|
| [OLAF](https://github.com/merlin-intelligence/olaf) | Agentic ontology building；概念构建、查询、修复与合并，重点看 MCP 工具契约和本体存储 | M1 |
| [Graphiti](https://github.com/getzep/graphiti) | 增量知识图谱，实体候选召回、消歧、去重、版本更新；重点查 node resolution/dedup 实现，不将实体共指直接等同概念等价 | M1/M3 |
| [DeepOnto](https://github.com/KRR-Oxford/DeepOnto) | BERTMap/BERTSubs 等本体对齐及包含关系学习，参考匹配候选、层级和评估 | M1 |
| [OntoGPT](https://github.com/monarch-initiative/ontogpt) | schema-guided extraction、grounding 至既有概念标识符 | M1/M2 |
| [iText2KG](https://github.com/AuvaLab/itext2kg) | 批处理与增量实体/关系整合 | M1 |
| [OntoLearner](https://github.com/sciknoworg/OntoLearner) | 本体学习任务分解与评估 | M1/M5 |
| [legal-math-modeling](https://github.com/laubeing-droid/legal-math-modeling) | [规范 schema](https://github.com/laubeing-droid/legal-math-modeling/blob/main/docs/spec/canonical_legal_schema.md)、[DDL 最小内核](https://github.com/laubeing-droid/legal-math-modeling/blob/main/docs/spec/ddl_minimal_core.md)：义务/禁止/许可/构成性、事实准入、例外与优先级。项目明确不证明自然语言映射正确 | M0/M2/M4 |
| [lean-cn-law](https://github.com/YinkaiYu/lean-cn-law) | [法条到 Lean 声明映射](https://github.com/YinkaiYu/lean-cn-law/blob/main/docs/legal-mapping.md)：可执行算术、有限边界反例、来源回链和开放纹理区分；不把定理数量视为全部条文语义覆盖 | M2/M4 |
| [Z3](https://github.com/Z3Prover/z3) / [Z3 Guide](https://microsoft.github.io/z3guide/) | SMT、模型、unsat core、增量求解 | M4 |
| [Lean 4](https://github.com/leanprover/lean4) / [Lean reference](https://lean-lang.org/doc/reference/latest/) | 类型系统、可判定片段、证明/反例证书的内核核查 | M4 |

另一个工业类比：AWS Zelkova/Automated Reasoning 的 policy comparison，通过约束求解比较访问策略的允许行为集合；它针对已形式化的访问策略，并不解决我们的自然语言规范语义映射。参考 [AWS policy validation](https://docs.aws.amazon.com/IAM/latest/UserGuide/access-analyzer-policy-validation.html)（非开源实现，不作为代码依赖）。

建议复用优先级：M1 首读 OLAF、Graphiti、OntoGPT，DeepOnto 作为对齐算法参考；M2 首读 OntoGPT 与两个法律形式化项目；M4 直接调用 Z3 SDK、Lean 标准工具；M3 从明确的 AST 依赖关系实现，不需要先部署大型图数据库。