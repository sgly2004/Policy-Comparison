# M1 业务概念库：构建、对齐、修订

## 目标

将 Item List 中的业务语义映射为共享的可组合符号。不要将完整规定或任意长短语存为概念。不要求一次获得完美本体；可确定的结构完整性与需要实证的语义完整性分开。

## 模型

Concept: {id, kind, canonical_name, definition, scope, signature, aliases[], evidence[], status, revision, replaced_by?}
kind ∈ {entity_type, role, object_type, action, event, predicate, attribute, relation, individual}; predicate/attribute/action 均有参数类型、返回类型、单位/维度（如适用）。identity 不由名称决定；同名不同义使用不同 ID。原文词面独立保存 Mention: {item_id, span, surface, context, concept_id?, candidate_ids[], status}。
Relation: {id, type, lhs, rhs, guard?, argument_mapping?, evidence[], status, revision}。type ∈ {equivalent, subclass, implies, disjoint, related, unknown}。只有 validated 的逻辑边进入 B；related 用于候选扩展而不产生逻辑公理；候选关系不得直接进入求解器。等价要求同类型、同参数语义、同作用域或明确限定条件；单向蕴含不等于等价。企业事实另建表，不从无文本提及推导不存在。

## 批量构建

1. 并行读取 Item 原文、定义章节、继承的章节作用域、引用上下文；输出候选词面、最小语义单元、定义、参数签名、来源 span、未知部分；结构化输出用 JSON Schema。
2. 对全部候选建立分类型索引：精确/别名、字符/词法检索、Embedding；合并候选集而非单用 Top-K。比较名称、定义、参数、适用范围及上下文。高频泛词不得成为强匹配依据。聚类只用于提出候选，不将传递的相似关系当作等价。
3. 对候选边进行 LLM 多类判定，输出 equivalent/subclass/implies/disjoint/related/unknown 及证据、反例或区分依据。仅有业务专家标注、显式定义或经独立复核的证据才能晋升为 validated（PoC 可将复核分开统计）；矛盾或不确定边进入队列。不能强迫二选一。例：资金来源已落实 vs 预算已下达 ≠ 同义；同一词“审批”可能有不同受事、阶段，参数化优先。
4. 全局图修复：仅对已验证、同 scope、参数对齐的等价边做 union-find；合并前检查簇内 disjoint、签名冲突及多义性，不允许桥接误合并。子类 DAG 环、蕴含环、互斥矛盾、孤立及重复别名分别检查；互相蕴含不自动合并（仍需同一语义边界）。保存 canonical ID、历史 alias 和重定向。选择最具来源和定义质量的代表；决策及输入顺序可复现。
5. 冻结 registry snapshot；M2 编译时不得自由造符号。若缺失概念生成 Proposal，回到注册表审核；编译失败和未绑定 span 留存。执行第二轮独立覆盖检查，统计新概念发现率、漏抽、错绑；达到预算或无可接受改动即停，未解决的明确标记。

## 增量维护

apply_items(snapshot, changed_items) -> RegistryDelta(new/merged/split/updated/deprecated, impacted_ids, pending)；增量召回全库候选，新增概念先暂存，批次原子提交。历史引用通过 redirect 解析；拆分不得盲目 redirect，必须重绑定原 Mention。保留旧快照和版本哈希；删除条款只撤销证据，不直接删除仍被其他来源引用的概念；逻辑边证据失效时降级并触发依赖重算。定期全局去重，避免顺序依赖。对同一批数据至少测试三种输入顺序（固定种子）；报告聚类差异及结论差异。

## 模块接口与存储

extract_mentions(items) -> list[MentionProposal]
retrieve_candidates(proposal, snapshot) -> list[Candidate]
classify_relation(a,b,context) -> RelationProposal
reconcile(proposals, snapshot) -> RegistryDelta
resolve(symbol_id, snapshot) -> Concept | Unknown
SQLite 保存 concept/alias/mention/relation/evidence/revision/redirect 表；向量索引可选本地实现，禁止用字符串相等代替语义对齐；可导出 JSONL/OWL（OWL 不要求首轮）。接口由 M0 契约统一。参考 OLAF、Graphiti、DeepOnto、OntoGPT（见 04）。

## 实验与验收

对至少 100 个脱敏/合成 mention（覆盖 ≥50 个 canonical concept；若实际样本不足说明）双人或独立人工 gold 标注概念绑定/关系；包含同义、近义非等价、包含、互斥、同名多义、新概念、复合表达、跨条款定义等。冻结 test 前按文档/概念族分组，避免同义泄漏。A 精确/别名，B Embedding，C 混合召回 + LLM 判定，D C + 全局修复。报告候选 recall@K、pairwise precision/recall/F1、B-cubed F1、错误合并率、漏绑定率、unknown 率、增量与批量差异、tokens/成本/耗时；拒绝项计入分母，另报已判定精度。目标（非已有结果）：gold 等价对候选 recall@20≥95%，已决等价 precision≥95%；未知率与全量召回同时披露。结构硬门：100% accepted 引用有效 ID，非法等价/签名冲突与无来源逻辑边不得进入求解。若未达成，给出失败分布与最小修复，不用调整 test 或只报告成功样例。