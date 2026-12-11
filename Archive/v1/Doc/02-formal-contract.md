# M0/M2/M4 统一 IR 与形式化核验契约

## 输入与来源

Item {id, side: external|internal, doc_id, doc_version, article_path, text, source_span, context, references[], effective_from?, effective_to?, authority?, scope_hint?, content_hash}。source_span 使用原文 Unicode codepoint 半开区间或明确的段落坐标；必须可回链。Item 可含多项规范，原子化不丢 AND/OR、限定词、共指及例外。外部文件可通过 adapter 导入；JSONL 为交换格式。所有逻辑节点携带 provenance（item_id+span 或明确的背景证据）。禁止把外规本身作为 B 或 I 的默认约束，否则循环证明。背景 B 必须为独立事实/定义；外规授权/例外/效力规则可参与编译目标但须标明来源。

## 类型与表达

MVP 采用有类型、有限业务实体/事件槽位的无量词实例化片段：Bool、有限 Enum、Int、精确有理数（金额优先最小货币单位）、有界时间点/时长、显式未知；只支持线性算术、布尔连接、等式、比较、有限集合/关系。参数通过 typed symbol_id 绑定，变量同名不等于同对象，事件身份、角色、阶段、时点均须统一。有限量化必须有明确枚举域；域不全时只能给 bounded result。首轮不支持一般递归、任意高阶/非线性、无法确定的自然语言裁量、未经定义的工作日历与开放量化；返回 unsupported/unknown，不静默弱化。

Expr 为 tagged AST: literal | var | apply(symbol_id,args) | not | and | or | implies | eq | lt | le | gt | ge | add | sub | mul_const；每个节点有 type 和 evidence。Rule {rule_id, item_ids[], side, modality, binders[], scope:Expr, condition:Expr, consequent:Expr, exceptions[], priority_refs[], carrier?, interpretation_status, unresolved[], revision, evidence[]}。modality ∈ obligation, prohibition, permission, constitutive。exceptions 记录条件、授权及被覆盖的具体 rule；无证据优先级则 unknown，不采用“所有更具体规则必然优先”。carrier/mandatory_transposition 等字段保留指定制度承接的证据，不凭空赋值。
Facts {id, expr, evidence, status, validity}; OntologyRelation 与 facts 的 validated 子集构成 B。absence of evidence 不是 evidence of absence；不设世界封闭默认。

### 示例（完全合成，简化版）

    {"rule_id":"E1","side":"external","modality":"obligation",
     "scope":{"op":"apply","symbol_id":"purchase","args":[{"op":"var","name":"p"}]},
     "condition":{"op":"gt","args":[{"op":"apply","symbol_id":"amount","args":[{"op":"var","name":"p"}]},{"op":"literal","value":100000000,"unit":"fen"}]},
     "consequent":{"op":"apply","symbol_id":"approved_by_gm","args":[{"op":"var","name":"p"}]},
     "exceptions":[],"interpretation_status":"candidate"}
此示例省略 source/binder/revision 字段；实际 schema 必须校验。内规对应 200 万元门槛，反例可为 150 万元且未审批；补一条在 100–200 万元必须审批的规定后，反例应消失。

## 编译语义

定义 active = scope ∧ condition ∧ ¬effective_exception（只有经验证的例外/优先级可计算）。
义务 active → consequent；禁止 active → ¬consequent；构成性规则 active → consequence（仅在来源支持方向时，禁止擅自双向）。许可不是必须发生、也不是其他情形均禁止：独立存储为 permission(active, action, entitlement_kind)，MVP 检测显式许可与上位禁止/义务之间的冲突见下文；无法判定其法律效果则 unknown。不得把所有原始条款逐字当公理，例外与有效性先解析，冲突优先关系须有来源。
复合结论中的 A∧B 可按相同 active 拆为两个目标；A∨B 不得拆成两个义务；“只有 A 才 B” 是 B→A；“除非 X” 要保留例外；“原则上”缺例外边界即 unknown。时间比较使用明确的起算事件、单位和闭/开区间。

## 求解协议

compare(target_external_rule_id, snapshot, slice, options) -> CheckResult:
{target_id, snapshot_hash, scope, model_bounds, applicability, satisfiable_baseline, coverage, permission_conflict, carrier_gap, disposition, solver_status, witness?, support_rule_ids[], unresolved[], provenance[], proof_ref?, timing}
所有结果带 query hash、求解器版本、IR 版本、超时、源条款 ID。

对每个目标外规 E_i，A_i 为其有效触发条件，R_i 为所需条件（禁止取 ¬action）。I 为相关有效内规约束合取，B 为独立背景与定义。依次：
1. SAT(B) 与 SAT(B∧A_i)：前者无解为背景矛盾，后者无解仅在背景范围充分且可验证时判 not_applicable；否则 unknown。
2. SAT(B∧I)：无解为 internal_inconsistent，提取 unsat core。不得返回 covered。
3. SAT(B∧I∧A_i)：若无解，需区分合法禁止触发事件（目标下的 vacuous coverage，另报限制）与内规/背景矛盾或应保障权利被禁止；不直接当全面一致。
4. SAT(B∧I∧A_i∧¬R_i) = SAT(B∧I∧¬E_i)。SAT → model_gap，输出可读 witness；UNSAT → modeled_covered，提供 core/证明依赖；timeout/unknown → unknown。若 slice 不完备或语义 unresolved，结论只能 conditional/unknown（不能认证整体）。
5. 显式冲突：在共享可实现的 scope/active 下，检验内规强制的动作/状态是否与外规要求不相容（如内规义务与外规禁止），以及内规明确许可的动作是否可违反外规约束。许可查询需把许可条件、许可动作与除目标许可之外的有效内规约束合取；若 I 自身禁止该动作，则标记内规许可/禁止不一致或权限优先待确认，而非简单忽略。内规沉默不算明确许可。外规保障性许可/权利与内规禁止的反向检查同样需独立处理；一般酌情许可是否不可收紧不能机械断言。
6. 真正的 omission 需明确承接义务、适用性和完整制度集合，检查指定 carrier 或任意合规 carrier；model_gap 且无明确承接证据仅为 gap/potential。若上位直接适用且无需重述，不自动判遗漏。

最终 disposition ∈ {covered_in_model, model_gap, explicit_conflict_candidate, omission_candidate, strengthened_in_model, not_applicable, inconsistent, unknown, unsupported}；可多维同时输出，不将所有情况压成二分类。“确认”由证据及业务审核决定。B/I/E 的所有未决项按依赖传播；无关未决不阻塞，但不能假装完整。

## 后端

Z3: Python z3-solver，类型检查后由确定性 AST compiler 生成表达式，命名 assumptions/tracked assertions；sat 返回序列化 model（仅报告有意义变量并重放验证），unsat 返回可重放的 query/core（core 不是独立证明）。固定版本/参数，设置超时，保留 SMT-LIB。不要让 LLM 自写 solver 程序或作为最终裁判。
Lean: 独立 lake 项目，IR→Lean 的有限子集（Bool/有限枚举/有界数值、小范围 linear arithmetic），生成命题及可检查证明或反例证书；使用 decidable/decide/omega 等实际支持策略，无 sorry、无任意 axiom、无把目标断言为假设。没有找到证明 ≠ false；有限枚举仅证明定义域内。Z3 与 Lean 在共享片段用相同 fixture 对拍；若无法实现某 fragment 记录 unsupported。PoC 不以 Lean 成功编译作为原文忠实性的证据。
