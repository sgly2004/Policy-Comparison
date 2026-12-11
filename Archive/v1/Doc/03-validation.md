# M3/M5 工程与验证计划

## 工程结构（建议）

    src/policy_comparison/
      schemas.py        # Item, Concept, Norm, Expr, Fact, Result
      ingestion/        # Item JSONL adapter, source anchor
      ontology/         # registry, extractor, matcher, reconcile
      compiler/         # LLM extraction, AST validator, fidelity
      indexing/         # dependency and scope, snapshots
      solver/           # z3 backend, result classification
      evaluation/       # runners, metrics, artifacts
    lean/               # 独立 Lean 4 project
    tests/fixtures/     # 公开、合成 fixtures
    data/local/         # gitignored 私有输入
    artifacts/local/    # gitignored 私有输出

Python 3.11+、Pydantic v2、SQLite、pytest、z3-solver；模型供应商通过接口注入，使用环境变量，本地模拟 provider 可运行 CI，无 API key 也能跑 deterministic tests。依赖版本锁定。CLI（可由 argparse/Typer 实现）：validate-items、build-ontology、compile、index、check、update、evaluate。JSONL 输出、结构化错误与记录版本，不建 UI 或服务。

## M2 规范编译验证

输入 Item+registry snapshot+引用/定义上下文；输出 0..n rules、mention bindings、unresolved spans、proposal。LLM 只生成 JSON AST；先校验 schema、类型、单位、签名、变量绑定、来源 span，再独立语义审核。审核对每个原文义务/例外/范围/逻辑连接词做双向核对：原文是否推出 AST，AST 是否引入无来源语义；对边界条件构造最小正负案例；不只依赖 round-trip。审核模型不要看到目标外规对比结论和测试 gold。明确拒绝的规则不参与自动定性。保留原输出、审核、修订、模型版本和 token（私有内容仅本地）。输入多句/跨条款、AND/OR、否定、例外、工作日、权利许可、定义和引用均有 fixture。

至少 60 个独立 gold Item（真实允许时脱敏，否则合成另报），人工标注关键语义槽和行为测试；对比自由抽取 vs registry-constrained vs 加独立审核；指标：AST 结构通过、语义槽 precision/recall、行为判定一致率、关键条件丢失/幻觉、unknown、费用、时延。结构有效性必须 100%（accepted）；建议语义目标关键槽 F1≥90%，行为一致≥90%，报告所有失败及未知，不把拒绝项当正确。测试集不用于改 prompt。

## M3 依赖闭包

建立 symbol→rules、rule→symbols、relation 两端、explicit references、scope hierarchy、exceptions/priority、carrier、source revision 的双向索引。查询目标原子规则，从其所有符号/作用域/例外开始 BFS 到固定点，扩展同义/子类/蕴含/互斥及参数映射、背景事实、有关内规、引用与优先级依赖；纳入新规则即继续展开其符号。泛化 scope 不能直接忽略。可证明不相交时才剪枝，unknown 保留；related 仅召回候选，不能自动当逻辑关系。允许使用完整小域内规作为 fallback/oracle；与 full-query SAT/UNSAT 及 witness 重放对比。需注意：无符号重叠的独立矛盾也会令全库无解，故全域/分区 consistency 独立检查。生产若未证明 slice 保真，记录 completeness=unknown，不得认证全局一致。
incremental: Item 或 concept/edge/fact 更新→差异集→旧新图反向依赖并集→失效规则、切片和结果；删除、合并、拆分、例外及上位目标变更必须覆盖。增量与全量重算在同一 snapshot 对拍，结果一致（witness 不要求完全相同但均合法）。

## M5 实验

预先冻结公开合成 fixtures（≥40 个查询，覆盖下述每类至少 2 个变体）及 gold，所有单测可运行；真实业务另取一个采购/审批领域的完整相关制度及组织事实（授权本地导入），尽可能包含 ≥30 个已复核案例、独立采样 ≥30 个未被旧系统发现的目标（其中一致/缺口/不适用均有）。如数据不可得，仅报告合成结果与真实验证阻塞，不伪造 baseline/标签；复核历史输出只能评估误报，不能作为召回率金标准。按文档/概念族拆分开发与 test，保留 unknown 和专家分歧。

基线 A：原有 Pipeline（有可复现代码和数据时）或明确标明近似的文本检索+LLM；B：A+企业事实/作用域；C：共享概念库+依赖聚合+LLM判定；D：C+IR solver。另设 gold ontology + auto IR、auto ontology + gold IR、gold IR + full vs slice，定位上游误差。统一语料、任务、模型预算、结果分类；不能用不同数据直接比精度。指标：明确冲突及遗漏分别报告 precision/recall/F1、误报减少、真实问题保留率、新发现（人工复核）、unknown/自动覆盖率、证据回链率、概念/编译质量、solver status、成本/时间、增量更新耗时。提供 raw predictions、混淆矩阵、逐例归因与运行命令；无真实 gold 不声称真实准确率。建议阶段门：合成确定性 fixture 100% 通过；slice/full 结论一致；已验证自动结论精度目标≥90%，同时报告 recall/coverage（目标非已有成果）；实测未达标可交付负结果，不能宣布上线。

## 合成测试矩阵（不使用客户原文）

T01 同义概念；T02 近义非等价；T03 同名多义；T04 子类约束传播；T05 业务领域互斥；T06 组织角色不存在（有证据）；T07 组织事实未知；T08 I=A∧C/E=A；T09 I=A/E=A∧B；T10 I=A∧C/E=A∧B；T11 I1→中间条件→I2→E；T12 完全无关；T13 阈值放宽且闭开边界；T14 阈值加严；T15 共同内规填补缺口；T16 例外授权；T17 原则上且例外未知；T18 许可不等于义务；T19 显式许可与禁止；T20 保障权利受限；T21 沉默非许可；T22 指定载体缺口；T23 任意载体承接；T24 I 内部矛盾/空真；T25 B 矛盾；T26 OR 非 AND；T27 only-if；T28 时间起算/单位；T29 概念 split/delete；T30 跨文档引用与优先级；T31 solver timeout/unsupported；T32 约束独立矛盾；T33 增量与全量；T34 不完整 slice 反例；T35 上位直接适用不要求重述。覆盖类和 expected 多维 status 由独立 gold 冻结，不能从待测程序生成。

## 交付约束

每个模块提交源码、单测/fixture、可执行命令、机器可读 metrics 与失败样例，记录 commit/model/version/seed。所有外部源码先读实际实现并核对许可；优先复用适配，禁止根据项目名字臆造功能。只把合成/公开可授权数据提交 Git。真实数据与模型请求日志须保护，不写进 issue 或公开 CI。