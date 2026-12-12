# Policy-Comparison V2：规范系统核验与反例驱动语义精化
状态：V2.1（2026-12-11，用户确认后的实施合同）；旧 M0–M5、#7 历史验收不再作为本轮执行合同。基线 2030a922b20db3970686a6a176162a719386a08e。

## 1. 目标与不变量
只有四个核心模块：①原子条款的局部联合形式化（概念+规则）；②全局概念归一化；③数学核验（独立形式化等价+内外规系统比较）；④统一 Optimizer（反例调查及有证据的语义修订）。原始制度解析/原子化是现成输入，不重新做。背景业务知识是②/④的产物，依赖索引是可选性能实现而非核心模块。先直接使用全域规则集合、Z3；测得瓶颈后才做可证明等价的切片。Lean 历史代码保留，不要求本轮双后端；NL2FOL 多阶段、训练、全排列消融、完整人工 Gold 本体/IR 均不作为联调前置条件。
本轮目标是实现真实、可反复运行的完整链路，并比较真实差异；不将局部 fixture 指标当研究结论。论文中已验证的方法直接参考，不重复大规模验证方法选择。不用旧系统假 Gold、候选对、硬编码业务案例来构建自动知识库。实际模型/Embedding/solver、真实输入、完整证据是硬门。

## 2. 架构及迁移
在同一集成分支上迁移：git mv 旧 src/policy_comparison、tests、scripts、lean、旧 Doc 下 M0–M5 设计/报告及旧 workflow 到 Archive/v1/ 对应相对路径（新 V2 文档、当前 AGENTS、README、有效数据配置不移动）。记录旧基线 commit、迁移清单、旧产物位置；旧实验数据、原始请求、用户本地 data/ 与 artifacts/local/ 不删除、不上传、不覆盖。旧报告明确历史而非当前证据。若历史文件已存在则使用非冲突目录。新 src/policy_comparison 重建同名包，active pyproject/testpaths 仅指向新代码；Archive 不在运行 import path；严禁 from Archive import 或动态 sys.path 加载旧模块。归档与新骨架至少在同一可运行提交完成，不先破坏主分支。先建立迁移分支，本地回归与完整集成后合入 main。旧源码可复制并适配，不要求重写已可靠的数学、数据基础。逐文件记录复用与测试；上游外部源码遵循许可证/署名，未许可直接复制则复现算法而非复制代码。

目录（核心文件职责必须按下表，不自行增加并行框架）：
```
src/policy_comparison/
  __init__.py
  cli.py                       # Typer: inventory/freeze/run/resume/report/verify-run
  config.py                    # Pydantic RunConfig, model/encoder/solver/optimizer settings
  pipeline.py                  # 唯一生产编排器；依赖注入，状态机/轮次
  core/
    source.py                  # 直接复用现有 Item/SourceRef；只读已有原子化产物
    types.py                   # Type/Signature/ScopedSymbol/LocalID/CanonicalID
    logic.py                   # Expr discriminated union、Norm、Definition、Relation、Fact、语义版本
    records.py                 # LocalBundle/KnowledgeSnapshot/CheckResult/Issue/Patch/Result
    validate.py                # 类型/单位/来源/变量/引用校验
    rewrite.py                 # AST 遍历、alpha-normalize、符号替换、参数映射、hash
  io/
    corpus.py                  # 现成 AtomsGlmAdapter/ContextResolver 薄适配；inventory/freeze
    baseline.py                # 旧结果/复核表只读；仅评价阶段读取
    run_store.py               # 唯一持久化/恢复、事务、事件、hash
    clients.py                 # 真实 LLM / embedding / reranker、完整身份缓存
  formalize/
    schema.py                  # 单次联合输出 LocalBundle schema
    prompts.py                 # 独立 system+few-shot，版本固定
    compiler.py                # 输出->typed AST；确定性类型、单位、span 验证
    service.py                 # Formalizer.formalize(ItemContext, role, registry_hint=None)
  canonicalize/
    candidates.py              # 全局 name/definition embedding、BM25、类型过滤、跨簇补召
    judge.py                   # LLM 批量关系/别名判断，原文证据，允许 unknown
    reconcile.py               # 约束合并、冲突检查、定义/关系验证、参数映射
    service.py                 # Canonicalizer.build/extend -> immutable KnowledgeSnapshot
  verify/
    encode.py                  # typed AST -> Z3，统一语义、模态/例外/优先级
    solver.py                  # SAT/UNSAT/UNKNOWN，witness/core/artifacts/replay
    equivalence.py             # 两个独立条款规则集合的双向蕴含/区分反例
    compliance.py              # 全域内规 vs 每个外规约束/权利/适用性
    service.py                 # Verifier.reformalize / check_equivalence / check_compliance / recheck
  optimize/
    sensitivity.py             # 假设性候选关系/绑定的结果敏感性；不写入主知识库
    evidence.py                # 依据反例查询原文/定义/组织证据；检索用于诊断
    diagnose.py                # LLM 分类诊断，具体业务情形，结构化 patch proposal
    patches.py                 # 事务校验、修订、回归、commit/reject/rollback
    service.py                 # Optimizer.run_round，终止、重检、共享知识版本
  reporting/
    report.py                  # 真实核验结果和证据回链、before/after
    evaluate.py                # 新旧结果对照包、客观运行统计；外部验收后才计算业务指标
configs/v2-procurement.yaml    # 单一主线配置
tests/{unit,integration,regression}/
```
核心依赖方向：core 不依赖业务模块；io 仅依赖 core；formalize/canonicalize/verify/optimize 经 core contract + 注入端口交互；pipeline 是唯一顶层调度；reporting 不反向影响生成。optimizer 通过接口调用 canon/verify，不另造求解器和编译器。禁止脚本复制生产逻辑。保留必要 __init__.py。可增少量纯辅助文件，但不得引入其他并列主线。

复用清单（旧路径以基线 commit 固定）：
- ingestion/__init__.py::AtomsGlmAdapter、context.py、schemas.py::Item/SourceSpan/EvidenceRef、hashing.py：迁入 core/source/io/corpus，保证原始数据不丢。无需再做解析/原子化。
- schemas.py 的 ValueType/Signature/Expr/Norm/Relation、builder.py、validation.py、compiler/units.py、compiler/draft.py 和 compile.py 中 AST/数值/来源校验：迁入 core + formalize/compiler，修改为接受局部符号声明，避免旧 strict_registry 拒绝尚未归一的概念。所有被支持的表达式经同一校验；不复制旧 prompt 驱动分阶段流程。
- compiler/backends.py、ontology/llm.py、ontology/semantic_service.py、ontology/bm25.py：复用真实网关/语义服务客户端，修复超时/缓存/失败语义；不能把字符哈希称为语义 Embedding。
- ontology/reconcile.py::UnionFind/_clusters_conflict、registry.py 的证据/版本概念：仅借用安全簇合并机制，不复用顺序式 OntologyBuilder、RuleExtractor、手写词典判断作为生产方法。
- solver/ir.py、solver/z3_backend.py、solver/background.py、solver/protocol.py：复用实际 Z3 转换/回放及 B 的逻辑准入；复核原 matched_rules 的 modality/同动作过滤，不允许它隐式将全域内规缩减为目标同类规则，规范语义和优先级需显式。Lean 后端留 Archive。旧 run_m4_real_cases.py、E1–E7、mixed_oracle、旧汇总脚本留 Archive；禁止继承旧状态/伪真值。
- evaluation/realdomain.py 中原文/历史 id 关联及 side 校验可复用；不沿用标签驱动的输入选择/固定采样 gate。

## 3. 共享数据契约（JSON/Pydantic；版本与哈希必填）
1. 现有原子条款 JSON 是唯一主输入：直接读取已有 Item ID、摘要/义务、原文回链、章节路径；提供对应原文及必要父级/定义/引用上下文（原文优先）。SourceRef: doc_id/version, item_id, article_path, span(start,end,basis), quote/hash。ItemContext 仅为薄读取视图，不重新解析制度、抽取条款、生成语义摘要或构造第二套 Item 数据。已有 adapter 能读取就直接迁移，不另造数据处理框架。非规范条款仍有 disposition。
2. LocalBundle 的语义输出仅两类：concepts[] 与 rules[]；另有 item_id/source_hash/model/prompt_hash/role(A|B), unresolved[], status(complete|partial|non_normative|failed) 等工程元数据。Concept: local_id=(item_id,role,ordinal), kind(entity_type/entity/predicate/action/attribute/event/enum), name, concise_definition, signature(有序具名参数类型、返回类型、单位), scope/validity, source_refs。可形式化定义、事实、逻辑关系用 rules[] 中的类型化逻辑式表达，保留来源与适用范围；无明确定义不强行 iff。禁止独立输出自然语言条件、义务、行为、例外摘要或语义 frame，禁止追加语义分解调用。
3. Rule: rule_id/source_refs/side, kind(norm|definition|relation|fact), modality(O/F/P/constitutive 或非规范逻辑类型), binders, formula(typed Expr), validity, unresolved；条件、行为、例外直接编码在公式里（如 forall x: Procurement(x) ∧ Amount(x)>1000000 ∧ ¬Emergency(x) ⇒ O(Approve(GM,x))；O 语义由规范编码器实现，不断言事实已发生）。Expr 支持精确数值、var、apply、and/or/not/implies/compare/add/sub 等；必要时结构化表示时序、例外优先级、授权和作用域，不能重复生成自然语言槽位。若复用旧 Norm 的 activation/consequent/exception 字段，只作为同一形式化公式的内部确定性编译表示，不是 LLM 二次抽取任务；不能丢失模态、多个义务、例外或量词。未知不等于 false；权限不是义务。参数/单位/作用域不匹配显式处理。
4. KnowledgeSnapshot: revision,parent_hash,source_manifest_hash, canonical_symbols[], local_to_canonical[每个 local_id -> id + argument_mapping + status + evidence], definitions[], relations[], B_facts[], I_norms[], E_norms[], unresolved[], pending_semantics[], provenance。PendingSemantic: id、涉及概念/规则、候选解释（等价/蕴含方向/不同绑定/定义等）、scope/参数映射、来源、状态及依赖。它是候选假设，不是 B 的公理；不要求 M2 解决所有关系。B 仅来源支持的定义、事实、关系（含明确共同适用的业务背景）；外规 E 或待证明要求不得作为 B 公理偷渡。外规中构成性定义须按来源/适用范围分类，不能以共享背景强行改变内规约束。局部未决概念保留独立身份，不强合并，不假设同名同义。独立形式化 B 版不写入主 A 规则集，只有经审查 patch 才更新。
5. CheckResult: query_id,type(equivalence|coverage|conflict|protected_permission|applicability|consistency), snapshot_hash, all_input_rule_ids, formula_hash, status(sat/unsat/unknown/unsupported/error), disposition, witness/unsat_core, replay_status, source_refs, limitations。B 一致/激活/内规可满足性先检；SAT 仅模型中的候选缺口；UNSAT 仅给定模型蕴含，不能无条件宣称业务正确。
6. DiagnosticIssue: kind(formalization_disagreement|cross_policy_counterexample|background_inconsistent|unresolved|semantic_sensitive), phase(fidelity|compliance), snapshot_hash, origin query, witness + 对两候选的真值、证据、涉及 symbols/rules；Patch: patch_id, base_hash, operations(merge/split/rebind/add_or_revise_definition/relation/revise_norm/mark_unknown), reason, source_refs, expected affected IDs, regression_check IDs, status。禁止自由编辑全库、无证据新增公理或仅凭反例消失接受修订。

## 4. 主线执行顺序（先忠实性，再内外规核验；两个循环共享 Optimizer）
```
manifest = freeze(existing atomic items, no historical labels)
A = map(formalize(item, role=A), ALL items)
K0 = canonicalize.build(A)
V = map(formalize(item, role=B, hint=registry K0), ALL items)
# V 不可看 A 的规则或旧结果；允许新概念；V 独立保存，不写入 A 主规则
alignment = canonicalize.extend_readonly(K0, V)
F0 = verify.check_equivalence(K0, V, alignment)
Kf, Ff = optimize_loop(phase=fidelity, K0, F0, V)
# 先处理形式化分歧；无证据/预算未决保留，并标记受影响结论
C0 = verify.check_compliance(Kf, all internal rules, all external targets)
Kfinal, Cfinal = optimize_loop(phase=compliance, Kf, C0, V)
# 每次 patch 后重检受影响的形式化等价和制度结果；必要时回到 fidelity
report(K0, Kf, Kfinal, F0, Ff, C0, Cfinal, all issues/patches)
export_review_packet(report, baseline and historical review data)
# 仅在最终自动输出冻结后读取旧标签；Coding Agent 不给业务正确性结论
```
M2 首先确认有证据的归一化和明确逻辑定义；不能确定的绑定/关系记录为 pending_semantics，不为全库补齐所有关系。M3.1 的所有可比较条款做独立数学等价验证；不等价生成区分性反例，未对齐/缺规则/不可比较输出诊断。Optimizer 先修复形式化忠实性问题，再开始 M3.2 正式全域核验。不能因某条未决而停掉所有其他目标；未决影响的结论必须降级为候选/unknown，并保存原因。C0 是忠实性修订后的业务核验基线，不冒充未优化 K0 的业务结果。接受共享修订后，重新校验两版映射与原始独立 V（不得把 A 的答案直接改写进 V 制造一致）；允许新一次盲审，须独立存档，既有分歧/候选解释不得删除。

### 4.1 统一 Optimizer：三类优化对象、两类反例来源
- 概念归一化：merge/split/rebind；同义、同名异义、不同参数绑定，只有有证据的等价才能全局合并。
- 逻辑关系补全：增补/修订定义、等价/包含/蕴含/互斥、适用范围和独立业务事实；不得把待证明外规或其义务偷渡进 B。
- 条款建模修订：根据独立形式化的区分性反例或业务反例，修正 Rule 的逻辑、模态、阈值、例外、缺漏义务。真实差异和未决是诊断终态，不是第四种优化操作。
触发：M2 的 pending 只记录；M3.1 的不等价/必要符号未对齐/缺失表达触发忠实性诊断；M3.2 的 SAT 反例、背景/内规矛盾、影响结论的未决知识触发业务诊断。两个循环复用 optimize/evidence.py、diagnose.py、patches.py、service.py。形式化分歧不等于政策冲突。相同根因合并调查，所有 actionable 有状态；不以反例消失为优化奖励。无证据不能改变主知识；保留真实差异、未决。每阶段初始 3 轮配置，按授权预算继续有证据的可执行修复；无进展、重复 snapshot 或证据不足停止该问题，其余继续；预算不足明确阻塞而非宣称达标。

### 4.2 按核验影响触发语义补全（optimize/sensitivity.py）
针对当前核验 query、关联反例或未决符号，从候选库/相关原文/名称定义检索构造可解释的有限候选假设。先检查当前 B、适用性、I 的可满足性；对每个候选绑定/关系在临时副本上分别不采用和采用（或枚举互斥替代解释），实际重新编码同一 query，记录 SAT/UNSAT/UNKNOWN、结论类别及 witness；不采用关系不等于断言其否定。禁止将假设写进正式 K；禁止用不一致、空真或超时作为敏感性证据。关系能改变结果或解除不可比较即优先调查；同一候选影响更多 query 时优先级更高（记录影响集合，不只计数反例）。如果在已测试的合理候选模型中结论相同，可暂缓补全，状态 deferred_under_tested_models，不能声称所有未知均无影响。对同一 query 相关的候选组合，在预算内检查联合假设（例如 r1 与 r2 单独无影响但共同影响）；记录已检查组合、排除依据、未检查空间及预算，若未充分覆盖则 sensitivity_unresolved，不能标为稳健结论。没有枚举全部合理解释时，只能报告相对于已测试模型的结果；假设性计算不证明任何关系真实。对于背景完整、实际支持规则已蕴含目标的情况，不需要为当前查询穷尽无关关系；如后续修改可能撤销已采用的定义或映射，仍需重新核验。
必须有正负回归：相关 r 改变结论、无关 r 不改变结论、两个候选联合才改变结论、不一致假设不产生空真、未知/超时不可当不敏感、试验快照不污染正式 K。无需另起大规模消融；同一真实主线记录触发、调查、暂缓和未决。对直接形式化错误（如 AND/OR）无需先假设概念关系，直接根据区分性反例调查。

### 4.3 本轮业务审查后的契约变化（commit e1e59a7 / 603310f 及后续）

外部业务审查逐条读了 18 条预检的真实产物后，发现三处执行链断裂。本轮据此改动契约的四处：

1. **诊断一定看到问题所指的那条规则。** 诊断载荷按知识库顺序截断到 12 条，恰好把被诊断的外规目标截掉；模型因此反复报告"目标公式未提供"。现在问题所指的规则排在首位且不被截断，词表同时给出独立版（B 版）规则 id 与"真实存在但尚未绑定"的局部符号 id（`bindable_local_ids`）。

2. **独立版是一级修订目标，修订写入工作知识状态。** 知识库只含 A 版规则，因此对真实存在的 B 版规则的修订此前被拒为"规则不存在"。`KnowledgeSnapshot.independent_norms` 承载已被接受的独立版修订，进入快照 hash；原始产物保持不变；等价核验读取修订后的规则，修正后的第二版读法真正进入比较。

3. **类型检查只有一套口径，且未通过类型检查的规则不进入共享状态。** 比较运算必须检查两个操作数的类型（把时长量与裸数值比较是类型错误）；M1 编译、M2 改写、编码器与补丁事务适用同一口径。未通过类型检查的规则在进入 K0 时即被标记为不支持（`unsupported_norms`），不再留在共享状态里等待别的修订去发现。既已存在于快照中的错误不得被记作本次修订引入的错误。

4. **核验语义：适用范围不是独立义务，敏感性不推迟已由原文决定的修订。**
   * 外规自身的适用范围声明是该外规其他义务的**生效条件**，不作为要求内规重述的独立目标；若合同另行要求内规具备覆盖范围，那是单独的范围承接检查。
   * 敏感性分析只用于给未知关系排序，不推迟已被诊断为形式化错误（且有原文引证）的问题；未产生结果的查询也不能被"结果未变"为由暂缓。

## 4.5 双路形式化的独立性表述（外部审查裁定，2026-12-12）

本方法采用双路形式化机制，对同一制度原文分别生成两套规则表达。主形式化过程在局部上下文中构建概念与规则，验证形式化过程可以参考共享概念库，但不读取主形式化生成的具体规则及公式。

两路形式化分别调用模型、独立生成并保存结果，随后通过数学等价核验识别语义分歧。

使用异构模型能够进一步降低共同错误的风险，但不是方法运行的必要条件。本次正式实验采用同一基础模型，保留两路生成过程与规则内容的隔离，不假设两次形式化错误在统计意义上独立。数学等价用于检测表达一致性，不单独作为原文忠实性的充分证据。

三种独立性的区分：

| 独立性 | 含义 | A/B 同用 DS 后 |
| --- | --- | --- |
| 执行独立 | 分别发起请求，不复用对方的形式化结果 | 保留 |
| 信息独立 | B 不读取 A 的具体规则、公式及推理过程 | 部分保留（B 可读取共享概念库） |
| 模型异质性 | 使用不同模型，减少共同错误模式 | 不再具备 |

本次正式全量的模型配置：role_a、role_b、judge 均为 deepseek；provider 并发上限 5（限流属于 key 而非 provider，两把 key 内容相同）；流水线 concurrency 5。请求身份含 provider/model/messages/temperature/schema，缓存按 role 分目录，故 B 版不会重放 A 版。

研究证据分项记录，不得混为一谈：数学核验发现形式化分歧、自动修订形式化规则、修订后数学反例消失，三项已有真实案例；跨制度概念与逻辑知识补全的真实数据效果尚未验证；区分真实制度差异与伪差异等待正式实验评价。

## 5. 真实测试范围（统一一次端到端，不再每模块各用一套样本）
本轮首选**采购与供应商管理完整业务域**。工作规模目标约 1,000 条既有原子 Item（建议 600–1,500，非裁剪上限），包含内外规、定义/范围/组织权限和实际跨文档承接。先只读取已存在的 102 文档/19,820 Item 清单及文本，按文档主题“采购/招标/供应商/评标”初选，再补与采购审批、权限、资金、合同有明确适用或引用关系的完整文档或完整适用章节；不能靠关键词排除支撑条款。freeze 前提交 doc/section 级纳入排除理由、内外侧数量、所有 Item IDs/hash；不得先看旧结果或业务标签选范围。保留完整相关内规及上下文，不能任意截断到1000。若实际完整域较大，选语义闭合的“供应商准入/评审/处罚”子域（完整相关文档/章节）并向用户说明边界，或经预算授权跑完整域。若数量小于建议范围，按相邻真实采购主题补足而不是造数据；如果无法满足报告实际清单和原因，不凭空补样。最终冻结精确 N、N_I、N_E；**所有 N 条 Item 经过 A/B 形式化，所有 N_E 外规规范参与比较；全部内规约束进入求解**。不限只挑30条目标、不预设pair。历史报告有33条采购相关复核对，实际可比数量及其中正差异须在本地验证，可能少于33；仅评价阶段用于交集，不作输入/筛选条件。全域不是法律意义上的完备证明，文档缺口/未知事实必须显式。
开发预检：从冻结范围之外或标记独立开发集的 12–20 条实际 Item（完整上下文，内外侧，含条件/阈值、义务、权限、例外、定义、跨条款）完整跑四模块，核查每阶段真实产物；只是启动门，不替代正式全量运行。集成完成后固定版本，正式冻结集不调参；修复要新 run、保留前一轮，不把后验调优当独立测试。
估算依据：旧真实模型 free 64条 165,813 tokens，约2591 tokens/条；两次独立形式化 1000条约 5.18M tokens，未计归一化与优化；实际以 preflight 实测 token/时延/失败率估算。不要盲跑所有历史消融；只跑一次主线初始与优化后（复用已存响应），不为评估再重复模型调用。若需大于已授权资源，先保全证据、提交具体成本与用户需要决定的事项。
评价：不要求预制 Gold IR/本体。Coding Agent 只负责工程验证与提交完整外部审查包，不自行做最终业务判断、不给新方法的 confirmed/false 标签、不自报业务 precision/recall 达标，也不额外跑一套 LLM judge 给最终结果打分。Optimizer 内部语义诊断仍属于生产算法，须保留但不得当外部评价。最终自动结果冻结后，对照已有历史 LLM 输出及业务复核：按业务差异身份（外规原文、适用场景、义务/条件/方向、承接内规证据集合）生成候选对应表、旧有标签原样转录及来源、可能共同/新增/遗漏、无法比较项；对应关系未确认标 pending。提交全部候选差异、全部未决及覆盖/失败分母、原文/章节引用、I/E/B 公式与实际 witness、K0/Kf/Kfinal、每次 patch、对照清单、审查入口（review_packet.jsonl、可读 Markdown/表格及本地完整产物索引/hash）。敏感材料只在授权环境或用户直接上传给外部验收者，不上传 GitHub。由 ChatGPT 独立阅读提交的实际证据进行业务审查；需要企业内部事实时请用户/业务人员确认。外部审查回填后才计算 confirmed/all、confirmed/(confirmed+false)、旧已确认差异覆盖率、有效发现数比、共同/新增/遗漏；非绝对召回率。既有业务效果目标仍为参考（precision≥90%、旧已确认差异覆盖≥90%、有效发现量不低于旧方法），不作为 Coding Agent 自评或反复调参前置门；工程与业务验收分开，外部反馈后再决定修复。所有数据及原始记录保留，不以减少输出提高指标。公开 benchmark 后续再做。

## 6. 执行/保存硬门（取代旧 #7 的孤立任务，所有模块共用）
RunStore: immutable run_id、原子/事务写入、append-only events、manifest(源码 commit/dirty diff hash、输入文档/Item hash、配置/模型/provider/prompt/schema/encoder版本、split、命令、预算)、逐次 request/response/usage/error、逐 Item 局部结果、candidate/judge 记录、snapshot、每 query SMT2/witness/core/status、每轮 patch、最终 report。SQLite WAL/transaction 或独占 atomic fsync rename；不同 run 独占目录，禁止晚写覆盖。resume 仅匹配完整 fingerprint，逐步骤 ID/状态对账，已完成不重做，失败保留尝试记录。缓存按完整请求身份、真实模型/采样/schema/version 区分，成本分新调用与重放；无静默降级。产物存 artifacts/local/runs/<run_id>/，敏感原文、模型请求/密钥不公开，logs redacted。
CLI: inventory --data-root; freeze --config --data-root --out; run --config --manifest --run-root; resume --run-dir; report --run-dir; verify-run --run-dir。每条命令有明确退出码；运行完整不等于效果达标。verify-run 从 raw artifact 重算 coverage、hash、所有 Item/target 状态、solver actual calls 和 replay，不从旧 summary 继承 PASS。本地自动测试覆盖真实负例、不同输入导致不同 IR、参数/单位/作用域、同名异义、同义不同名、错误合并、双向等价/不等价、无适用、背景矛盾、跨规则联合、真实缺口保留、崩溃恢复/并发/错配/缺失组；模型 mock 仅单测，正式端到端必须真实服务。
提交前独立审查执行路径、原始数据/请求/输出及指标，验收报告逐 ID 列结果和证据，不允许测试数量/exit=0/文件存在代替验证。数据已保存后方可停止旧进程；用户未授权的资源不得消耗。代码错误立即修复，不能当外部阻塞。输出完成条件见各模块 Issue。执行顺序：总 Issue 的 archive+contracts+store+CLI 骨架先行，四个模块按 contract 并行开发/依赖联调，预检后立即全量执行；以实际完整结果为主线，不以单模块各自“完成”为目标。
