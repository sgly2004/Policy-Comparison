# Policy-Comparison V2：规范系统核验与反例驱动语义精化
状态：新一轮实施合同；旧 M0–M5、#7 历史验收不再作为本轮执行合同。基线 2030a922b20db3970686a6a176162a719386a08e。

## 1. 目标与不变量
只有四个核心模块：①原子条款的局部联合形式化（概念+规则）；②全局概念归一化；③数学核验（独立形式化等价+内外规系统比较）；④统一 Optimizer（反例调查及有证据的语义修订）。原始制度解析/原子化是现成输入，不重新做。背景业务知识是②/④的产物，依赖索引是可选性能实现而非核心模块。先直接使用全域规则集合、Z3；测得瓶颈后才做可证明等价的切片。Lean 历史代码保留，不要求本轮双后端；NL2FOL 多阶段、训练、全排列消融、完整人工 Gold 本体/IR 均不作为联调前置条件。
本轮目标是实现真实、可反复运行的完整链路，并比较真实差异；不将局部 fixture 指标当研究结论。论文中已验证的方法直接参考，不重复大规模验证方法选择。不用旧系统假 Gold、候选对、硬编码业务案例来构建自动知识库。实际模型/Embedding/solver、真实输入、完整证据是硬门。

## 2. 架构及迁移
在同一集成分支上迁移：git mv 旧 src/policy_comparison、tests、scripts、lean、旧 Doc 下 M0–M5 设计/报告及旧 workflow 到 Archive/v1/ 对应相对路径（新 V2 文档、当前 AGENTS、README、有效数据配置不移动）。记录旧基线 commit、迁移清单、旧产物位置；旧实验数据、原始请求、用户本地 data/ 与 artifacts/local/ 不删除、不上传、不覆盖。旧报告明确历史而非当前证据。若历史文件已存在则使用非冲突目录。新 src/policy_comparison 重建同名包，active pyproject/testpaths/CI 仅指向新代码；Archive 不在运行 import path；严禁 from Archive import 或动态 sys.path 加载旧模块。归档与新骨架至少在同一可运行提交完成，不先破坏主分支。先建立迁移分支，CI 与完整集成后合入 main。旧源码可复制并适配，不要求重写已可靠的数学、数据基础。逐文件记录复用与测试；上游外部源码遵循许可证/署名，未许可直接复制则复现算法而非复制代码。

目录（核心文件职责必须按下表，不自行增加并行框架）：
```
src/policy_comparison/
  __init__.py
  cli.py                       # Typer: inventory/freeze/run/resume/report/verify-run
  config.py                    # Pydantic RunConfig, model/encoder/solver/optimizer settings
  pipeline.py                  # 唯一生产编排器；依赖注入，状态机/轮次
  core/
    source.py                  # Item/SourceRef/Context/CorpusManifest（复用原 Item）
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
    service.py                 # Verifier.reformalize / compare_all / recheck
  optimize/
    evidence.py                # 依据反例查询原文/定义/组织证据；检索用于诊断
    diagnose.py                # LLM 分类诊断，具体业务情形，结构化 patch proposal
    patches.py                 # 事务校验、修订、回归、commit/reject/rollback
    service.py                 # Optimizer.run_round，终止、重检、共享知识版本
  reporting/
    report.py                  # 真实核验结果和证据回链、before/after
    evaluate.py                # 新旧差异归并/相对覆盖/审查包/成本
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
1. SourceRef: doc_id/version, item_id, article_path, span(start,end,basis), quote/hash。ItemContext: Item.text、已有原子义务摘要（若有）、父级范围、定义及必要引用片段，均有 SourceRef。Context 不得覆盖原文。非规范文本仍要有 disposition。
2. LocalBundle: item_id/source_hash/model/prompt_hash/role(A|B), local_symbols[], definitions[], relation_proposals[], norm_drafts[], unresolved[], status(complete|partial|non_normative|failed)。LocalSymbol: local_id=(item_id,role,ordinal), kind(entity_type/entity/predicate/action/attribute/event/enum), name, concise_definition, signature(有序具名参数类型、返回类型、单位), scope/validity, source_refs。复杂命名概念可有 Definition(symbol, args, expr, direction iff|implies|implied_by, scope, evidence); 无明确定义不强行 iff。义务不能变成无来源的事实。
3. Expr: literal 精确整数/有理数、var、apply(symbol,args)、and/or/not/implies/compare/add/sub 等支持片段，参数与主体绑定；所有节点有 evidence。Norm: rule_id/source_refs/side, binders, scope, condition, modality(O/F/P/constitutive), consequent, exceptions, priority_refs, validity, unresolved。保留多个义务、时间顺序和授权；不同模态不靠布尔标签抹平。未知不等于 false；权限不是义务。参数名/单位/作用域不匹配必须显式处理，不得猜测换算。
4. KnowledgeSnapshot: revision,parent_hash,source_manifest_hash, canonical_symbols[], local_to_canonical[每个 local_id -> id + argument_mapping + status + evidence], definitions[], relations[], B_facts[], I_norms[], E_norms[], unresolved[], provenance。B 仅来源支持的定义、事实、关系（含明确共同适用的业务背景）；外规 E 或待证明要求不得作为 B 公理偷渡。外规中构成性定义须按来源/适用范围分类，不能以共享背景强行改变内规约束。局部未决概念保留独立身份，不强合并，不假设同名同义。独立形式化 B 版不写入主 A 规则集，只有经审查 patch 才更新。
5. CheckResult: query_id,type(equivalence|coverage|conflict|protected_permission|applicability|consistency), snapshot_hash, all_input_rule_ids, formula_hash, status(sat/unsat/unknown/unsupported/error), disposition, witness/unsat_core, replay_status, source_refs, limitations。B 一致/激活/内规可满足性先检；SAT 仅模型中的候选缺口；UNSAT 仅给定模型蕴含，不能无条件宣称业务正确。
6. DiagnosticIssue: kind(formalization_disagreement|cross_policy_counterexample|background_inconsistent|unresolved), snapshot_hash, origin query, witness + 对两候选的真值、证据、涉及 symbols/rules；Patch: patch_id, base_hash, operations(merge/split/rebind/add_or_revise_definition/relation/revise_norm/mark_unknown), reason, source_refs, expected affected IDs, regression_check IDs, status。禁止自由编辑全库、无证据新增公理或仅凭反例消失接受修订。

## 4. 主线状态机（唯一入口，真实调用）
```
freeze(input corpus, no historical labels) -> manifest
A = map(formalize(item, role=A), ALL items)          # 一次联合 LLM 生成概念+规则
K0 = canonicalize.build(A)                          # 汇总全局，统一概念，程序化 rewrite
B = map(formalize(item, role=B, hint=registry K0), ALL items)
# B 不可看 A 规则或旧核验/业务标签；允许新符号。只对齐 B 的符号，不把 B 的规范混入 A。
alignment = canonicalize.extend_readonly(K0, B)
checks0 = verify.equivalence(A, B, alignment, background=K0)
checks1 = verify.compliance(K0, all internal rules, all external targets)
queue = diagnostics(checks0, checks1)
while queue has actionable issue and within declared rounds/cost:
    proposals = optimizer.diagnose(queue, evidence)
    Knext = optimizer.validate_and_commit(K, proposals) # 原文/定义+回归，拒绝或回滚
    checks = verify.recheck(Knext, impacted) # 首轮默认全量重检
    save immutable snapshot, patches, all checks and costs
    if no accepted evidence-backed change or repeated snapshot/issue: stop with unresolved
report(final and initial, all targets, all outputs, evidence)
evaluate_against_old_output(report, baseline and review data) # 最后才读取旧标签
```
不要把 optimizer 当成“让所有反例消失”：真实缺口输出；事实/规则不足输出未决；形式化分歧是待诊断，不是政策冲突。B 版独立性与概念对齐需记录；两个 LLM 等价不是正确性证明。初次全量查询后允许选择是否对未决/真实缺口再调查，不得选择性漏报。若语义关系会影响已通过的结论，重新核验所有受影响的目标；本轮可以全量重检以保证正确，不强制开发增量索引。
默认 optimizer 3 轮全局迭代作为首轮明确预算，记录所有未决；每轮优先归并同根因问题、处理每个 actionable 诊断一次，不限制只处理头几条。3轮后若还有可修复问题，按剩余问题与预算继续推进/给用户具体资源申请，不能以轮次上限宣布业务达标。每次运行前明确 API 预算及调用估计，不能超授权。无进展/循环/证据不足即停止该问题并记录，其他继续。

## 5. 真实测试范围（统一一次端到端，不再每模块各用一套样本）
本轮首选**采购与供应商管理完整业务域**。工作规模目标约 1,000 条既有原子 Item（建议 600–1,500，非裁剪上限），包含内外规、定义/范围/组织权限和实际跨文档承接。先只读取已存在的 102 文档/19,820 Item 清单及文本，按文档主题“采购/招标/供应商/评标”初选，再补与采购审批、权限、资金、合同有明确适用或引用关系的完整文档或完整适用章节；不能靠关键词排除支撑条款。freeze 前提交 doc/section 级纳入排除理由、内外侧数量、所有 Item IDs/hash；不得先看旧结果或业务标签选范围。保留完整相关内规及上下文，不能任意截断到1000。若实际完整域较大，选语义闭合的“供应商准入/评审/处罚”子域（完整相关文档/章节）并向用户说明边界，或经预算授权跑完整域。若数量小于建议范围，按相邻真实采购主题补足而不是造数据；如果无法满足报告实际清单和原因，不凭空补样。最终冻结精确 N、N_I、N_E；**所有 N 条 Item 经过 A/B 形式化，所有 N_E 外规规范参与比较；全部内规约束进入求解**。不限只挑30条目标、不预设pair。历史报告有33条采购相关复核对，实际可比数量及其中正差异须在本地验证，可能少于33；仅评价阶段用于交集，不作输入/筛选条件。全域不是法律意义上的完备证明，文档缺口/未知事实必须显式。
开发预检：从冻结范围之外或标记独立开发集的 12–20 条实际 Item（完整上下文，内外侧，含条件/阈值、义务、权限、例外、定义、跨条款）完整跑四模块，核查每阶段真实产物；只是启动门，不替代正式全量运行。集成完成后固定版本，正式冻结集不调参；修复要新 run、保留前一轮，不把后验调优当独立测试。
估算依据：旧真实模型 free 64条 165,813 tokens，约2591 tokens/条；两次独立形式化 1000条约 5.18M tokens，未计归一化与优化；实际以 preflight 实测 token/时延/失败率估算。不要盲跑所有历史消融；只跑一次主线初始与优化后（复用已存响应），不为评估再重复模型调用。若需大于已授权资源，先保全证据、提交具体成本与用户需要决定的事项。
评价：不要求预制 Gold IR/本体。将新旧结果以业务差异身份（外规原文、适用场景、义务/条件/方向、承接内规证据集合）归并，不用字符串 pair 作为唯一匹配。历史已人工确认的真实差异 P_old 与新方法确认差异 P_new，在同一输入范围/问题定义下报告 intersection、old-only、new-only、|intersection|/|P_old|（旧已知差异覆盖率）、|P_new|/|P_old|（有效发现数比，非绝对 recall）、增益及无法比较条目。旧未经人确认输出不能当真值；新发现生成完整可审查表，所有候选差异独立核查；标 confirmed/false/uncertain/pending + 理由/来源/reviewer_kind（model vs human），模型审查仅估计，不伪装业务标注。统计 confirmed/全部审查（保守）与 confirmed/(confirmed+false)、unknown/pending 分母、全目标状态及自动覆盖率。不能通过 abstain 或只输出少数差异提高指标。没有人工审查不阻塞 Pipeline 运行或生成对照包，业务真实性由用户/业务复核后确认。
本轮建议效果目标（不是预设实验结果）：新差异中人工确认比例 >=90%（若未获人工审查只能报告模型审查估计）、已确认旧差异覆盖 >=90%、确认有效差异数 >=原方法，新增真实差异如实报告，不要求捏造新发现。若指标未达，先按错误证据修复可定位问题，完整重跑；若方法负结果，完整保留并提交用户决定，不再自动开大规模消融。工程验收与业务效果分离。公开基准 LCR-CN 等留待主线结果成立后，本轮不以此阻塞。

## 6. 执行/保存硬门（取代旧 #7 的孤立任务，所有模块共用）
RunStore: immutable run_id、原子/事务写入、append-only events、manifest(源码 commit/dirty diff hash、输入文档/Item hash、配置/模型/provider/prompt/schema/encoder版本、split、命令、预算)、逐次 request/response/usage/error、逐 Item 局部结果、candidate/judge 记录、snapshot、每 query SMT2/witness/core/status、每轮 patch、最终 report。SQLite WAL/transaction 或独占 atomic fsync rename；不同 run 独占目录，禁止晚写覆盖。resume 仅匹配完整 fingerprint，逐步骤 ID/状态对账，已完成不重做，失败保留尝试记录。缓存按完整请求身份、真实模型/采样/schema/version 区分，成本分新调用与重放；无静默降级。产物存 artifacts/local/runs/<run_id>/，敏感原文、模型请求/密钥不公开，logs redacted。
CLI: inventory --data-root; freeze --config --data-root --out; run --config --manifest --run-root; resume --run-dir; report --run-dir; verify-run --run-dir。每条命令有明确退出码；运行完整不等于效果达标。verify-run 从 raw artifact 重算 coverage、hash、所有 Item/target 状态、solver actual calls 和 replay，不从旧 summary 继承 PASS。CI 自动测试覆盖真实负例、不同输入导致不同 IR、参数/单位/作用域、同名异义、同义不同名、错误合并、双向等价/不等价、无适用、背景矛盾、跨规则联合、真实缺口保留、崩溃恢复/并发/错配/缺失组；模型 mock 仅单测，正式端到端必须真实服务。
提交前独立审查执行路径、原始数据/请求/输出及指标，验收报告逐 ID 列结果和证据，不允许测试数量/exit=0/文件存在代替验证。数据已保存后方可停止旧进程；用户未授权的资源不得消耗。代码错误立即修复，不能当外部阻塞。输出完成条件见各模块 Issue。执行顺序：总 Issue 的 archive+contracts+store+CLI 骨架先行，四个模块按 contract 并行开发/依赖联调，预检后立即全量执行；以实际完整结果为主线，不以单模块各自“完成”为目标。
