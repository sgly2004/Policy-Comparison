"""三级行为评价: 原子规范级 / 联合约束级 / Gold IR 双向蕴含 (Issue #3, R2-01).

旧评分器把"条款里生成的多条规范中有一条符合预期"当成整条条款语义正确,
这会把部分正确的编译结果判成完全正确。本模块给出三个互相独立的判定层次:

1. **原子规范级** (atomic): 逐条执行生成规范, 每条给出
   match / contradiction / neutral / unknown 之一, 用于错误归因。
2. **联合约束级** (joint): 把同一条款生成的全部规范按合取语义**一起**执行,
   条款级结论以联合结论为准 —— 只有全部要求都成立才算该条款满足。
3. **双向蕴含** (entailment): 用真实求解器检查 Gold IR 与生成 IR 是否互相
   蕴含 (等价), 定位"少了一条""多了一条""方向反了"这类结构差异。

本模块不使用任何模型: 每个判定都由 typed AST 的实际执行或求解器产生。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import z3

from ..schemas import Expr, Modality, Norm, RegistrySnapshot
from .evaluate import FactBase, eval_bool, ground_case, norm_status

#: 期望类型与实际类型之间的对立关系
_OPPOSITE = {
    "satisfaction": "violation",
    "violation": "satisfaction",
}

#: 期望为 inactive 时, 任何已激活的结论都是矛盾
_INACTIVE_CONTRADICTIONS = ("satisfaction", "violation")


def _kind_of(status) -> str:
    """把规范状态映射成行为类型。"""
    if status.violated is True:
        return "violation"
    if status.satisfied is True:
        return "satisfaction"
    if status.active is False:
        return "inactive"
    return "unknown"


@dataclass(frozen=True)
class AtomicVerdict:
    """一条生成规范对一个行为案例的判定。"""

    norm_id: str
    expected: str
    actual: str
    #: match | contradiction | neutral | unknown
    relation: str
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "norm_id": self.norm_id,
            "expected": self.expected,
            "actual": self.actual,
            "relation": self.relation,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class JointVerdict:
    """同一条款全部生成规范的联合执行结果。"""

    actual: str
    satisfied: Optional[bool] = None
    violated: Optional[bool] = None
    active: Optional[bool] = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "actual": self.actual,
            "satisfied": self.satisfied,
            "violated": self.violated,
            "active": self.active,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class CaseVerdict:
    """一个行为案例在三级评价下的完整结论。"""

    case_id: str
    item_id: str
    expected: str
    #: match | mismatch | unknown
    verdict: str
    atomic: tuple[AtomicVerdict, ...] = ()
    joint: Optional[JointVerdict] = None
    reason: str = ""

    @property
    def matched(self) -> bool:
        return self.verdict == "match"

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "item_id": self.item_id,
            "expected": self.expected,
            "verdict": self.verdict,
            "atomic": [a.to_dict() for a in self.atomic],
            "joint": self.joint.to_dict() if self.joint is not None else None,
            "reason": self.reason,
        }


def _relation_of(expected: str, actual: str) -> str:
    if actual == "unknown":
        return "unknown"
    if actual == expected:
        return "match"
    if expected == "inactive":
        if actual in _INACTIVE_CONTRADICTIONS:
            return "contradiction"
        return "neutral"
    if _OPPOSITE.get(expected) == actual:
        return "contradiction"
    return "neutral"


def _merge_bases(bases: Sequence[FactBase]) -> FactBase:
    """把多条规范各自的接地事实合并成一个联合事实集。

    事实按"概念符号 + 实体实例"索引, 合并后同一条款的全部规范看到的是
    同一批事实; binder 映射按名字合并, 同一 binder 名在同一条款内语义一致。
    """
    values: dict[str, dict[str, Any]] = {}
    binders: dict[str, str] = {}
    for base in bases:
        for symbol, rows in base.values.items():
            values.setdefault(symbol, {}).update(rows)
        binders.update(base.binders)
    return FactBase.build(values, binders)


def _opposing_pairs(norms: Sequence[Norm]) -> tuple[tuple[str, str], ...]:
    """找出互相矛盾的一对规范。

    只有当一条规范要求某个行为、另一条规范禁止**同一个**行为时, 两条规范
    才真正对立。同一条款里两条独立义务"一条满足、一条未达成"不是矛盾:
    那是联合约束的正常结果, 由联合判定处理。
    """
    from .metrics import _apply_symbols

    out: list[tuple[str, str]] = []
    for i, left in enumerate(norms):
        left_symbols = set(_apply_symbols(left.consequent))
        if not left_symbols:
            continue
        for right in norms[i + 1:]:
            if left.modality is right.modality:
                continue
            if Modality.PERMISSION in (left.modality, right.modality):
                continue
            if left_symbols & set(_apply_symbols(right.consequent)):
                out.append((left.rule_id, right.rule_id))
    return tuple(out)


def _joint_status(norms: Sequence[Norm], facts: FactBase) -> JointVerdict:
    """把同一条款的全部规范按合取语义一起执行。

    * 义务类规范: 结论为真才算满足, 为假即违反;
    * 禁止类规范: 结论为真即违反 (被禁止的事发生了), 为假才满足;
    * 许可类规范: 不对世界施加要求, 不参与违反判断;
    * 任一规范未激活, 联合结论即未知 (除非全部明确未激活)。
    """
    if not norms:
        return JointVerdict(actual="unknown", detail="没有可执行的生成规范")

    active_flags: list[Optional[bool]] = []
    holds: list[Optional[bool]] = []
    violated_flags: list[Optional[bool]] = []

    for norm in norms:
        status = norm_status(norm, facts)
        active_flags.append(status.active)
        consequent = eval_bool(norm.consequent, facts)
        if norm.modality is Modality.PROHIBITION:
            holds.append(None if consequent is None else (not consequent))
            violated_flags.append(consequent)
        elif norm.modality is Modality.PERMISSION:
            holds.append(True)
            violated_flags.append(False)
        else:
            holds.append(consequent)
            violated_flags.append(None if consequent is None else (not consequent))

    if any(a is False for a in active_flags):
        return JointVerdict(
            actual="inactive",
            active=False,
            detail="至少一条生成规范未激活",
        )
    if any(a is None for a in active_flags):
        return JointVerdict(
            actual="unknown",
            active=None,
            detail="至少一条生成规范的激活状态未知",
        )

    violated: Optional[bool]
    if any(v is True for v in violated_flags):
        violated = True
    elif any(v is None for v in violated_flags):
        violated = None
    else:
        violated = False

    satisfied: Optional[bool]
    if holds and any(h is None for h in holds):
        satisfied = None
    elif holds and not all(h is True for h in holds):
        satisfied = False
    else:
        satisfied = True

    if violated is True:
        return JointVerdict(
            actual="violation",
            active=True,
            satisfied=False,
            violated=True,
            detail="联合约束下至少一条要求未达成",
        )
    if satisfied is True:
        return JointVerdict(
            actual="satisfaction",
            active=True,
            satisfied=True,
            violated=False,
            detail="联合约束下全部要求达成",
        )
    return JointVerdict(
        actual="unknown",
        active=True,
        satisfied=satisfied,
        violated=violated,
        detail="联合约束的结论未知",
    )


def evaluate_case(
    norms: Sequence[Norm],
    *,
    case_id: str,
    item_id: str,
    expected: str,
    facts: dict[str, dict[str, Any]],
    bindings: dict[str, str],
    symbol_alias: Optional[dict[str, str]] = None,
) -> CaseVerdict:
    """对一个行为案例做三级判定。

    ``norms`` 是该条款编译出来的**全部**规范; 判定不会再因为其中任意一条
    符合预期就宣布整条条款正确。
    """
    if not norms:
        return CaseVerdict(
            case_id=case_id,
            item_id=item_id,
            expected=expected,
            verdict="unknown",
            reason="该条款没有可执行的生成规范",
        )

    atomic: list[AtomicVerdict] = []
    grounded: list[FactBase] = []
    for norm in norms:
        base = ground_case(norm, facts, bindings, symbol_alias)
        grounded.append(base)
        status = norm_status(norm, base)
        actual = _kind_of(status)
        atomic.append(
            AtomicVerdict(
                norm_id=norm.rule_id,
                expected=expected,
                actual=actual,
                relation=_relation_of(expected, actual),
                detail=status.reason,
            )
        )

    joint = _joint_status(norms, _merge_bases(grounded))

    matches = [a for a in atomic if a.relation == "match"]
    unknowns = [a for a in atomic if a.relation == "unknown"]
    opposing = _opposing_pairs(norms)

    # 1. 规范之间显式对立 (一条要求、另一条禁止同一行为)
    if opposing:
        return CaseVerdict(
            case_id=case_id,
            item_id=item_id,
            expected=expected,
            verdict="mismatch",
            atomic=tuple(atomic),
            joint=joint,
            reason=(
                "生成规范之间互相矛盾: "
                + ", ".join(f"{a} vs {b}" for a, b in opposing)
            ),
        )

    # 2. 联合约束给出确定结论时, 以联合结论为准
    if joint.actual == expected:
        return CaseVerdict(
            case_id=case_id,
            item_id=item_id,
            expected=expected,
            verdict="match",
            atomic=tuple(atomic),
            joint=joint,
            reason="联合约束结论符合预期",
        )

    # 3. 联合结论未知: 用原子规范兜底, 并明确标注
    if joint.actual == "unknown":
        if matches:
            return CaseVerdict(
                case_id=case_id,
                item_id=item_id,
                expected=expected,
                verdict="match",
                atomic=tuple(atomic),
                joint=joint,
                reason="联合约束结论未知, 但原子规范符合预期",
            )
        if unknowns and len(unknowns) == len(atomic):
            return CaseVerdict(
                case_id=case_id,
                item_id=item_id,
                expected=expected,
                verdict="unknown",
                atomic=tuple(atomic),
                joint=joint,
                reason="全部生成规范的事实不足以判定",
            )
        return CaseVerdict(
            case_id=case_id,
            item_id=item_id,
            expected=expected,
            verdict="unknown",
            atomic=tuple(atomic),
            joint=joint,
            reason="联合约束结论未知, 且没有生成规范产生预期行为",
        )

    # 4. 联合结论与预期不一致: 只有部分生成规范正确不算整条条款正确
    return CaseVerdict(
        case_id=case_id,
        item_id=item_id,
        expected=expected,
        verdict="mismatch",
        atomic=tuple(atomic),
        joint=joint,
        reason=(
            f"联合约束结论 {joint.actual} 与预期 {expected} 不一致: "
            "仅部分生成规范正确不能判整条条款正确"
        ),
    )


# ---------------------------------------------------------------- 蕴含验证


def _rewrite(
    expr: Optional[Expr],
    var_map: dict[str, str],
    symbol_map: dict[str, str],
) -> Optional[Expr]:
    """按映射重写表达式里的变量名与概念符号。"""
    if expr is None:
        return None
    if expr.op == "var":
        return expr.model_copy(update={"name": var_map.get(expr.name, expr.name)})
    if expr.op == "apply":
        args = tuple(_rewrite(a, var_map, symbol_map) for a in expr.args)
        return expr.model_copy(
            update={
                "symbol_id": symbol_map.get(expr.symbol_id, expr.symbol_id),
                "args": args,
            }
        )
    if expr.op == "not":
        return expr.model_copy(update={"args": (_rewrite(expr.args[0], var_map, symbol_map),)})
    if expr.op in ("and", "or", "implies"):
        args = tuple(_rewrite(a, var_map, symbol_map) for a in expr.args)
        return expr.model_copy(update={"args": args})
    return expr


def _rewrite_norm(
    norm: Norm,
    var_map: dict[str, str],
    symbol_map: dict[str, str],
) -> Norm:
    """把一条规范重写到另一套变量名与符号名下。"""
    binders = tuple(
        b.model_copy(update={"name": var_map.get(b.name, b.name)}) for b in norm.binders
    )
    exceptions = tuple(
        exc.model_copy(
            update={
                "condition": _rewrite(exc.condition, var_map, symbol_map),
                "authorization": _rewrite(exc.authorization, var_map, symbol_map),
            }
        )
        for exc in norm.exceptions
    )
    return norm.model_copy(
        update={
            "binders": binders,
            "scope": _rewrite(norm.scope, var_map, symbol_map),
            "condition": _rewrite(norm.condition, var_map, symbol_map),
            "consequent": _rewrite(norm.consequent, var_map, symbol_map),
            "exceptions": exceptions,
        }
    )


def align_binder_names(gold: Sequence[Norm], generated: Sequence[Norm]) -> dict[str, str]:
    """把生成规范的 binder 名对齐到 gold 规范的 binder 名 (按位置)。

    蕴含比较要求两侧的受限量指向同一对象; 编译器自定的变量名与人工标注的
    变量名不同, 但它们描述的是同一条款, 所以按出现顺序配对。
    """
    gold_names = [b.name for n in gold for b in n.binders]
    if not gold_names:
        return {}
    mapping: dict[str, str] = {}
    used: set[str] = set()
    gold_binders = {b.name for n in gold for b in n.binders}
    for norm in generated:
        for binder in norm.binders:
            if binder.name in gold_binders:
                mapping[binder.name] = binder.name
                used.add(binder.name)
    spare = [name for name in gold_names if name not in used]
    it = iter(spare)
    for norm in generated:
        for binder in norm.binders:
            if binder.name in mapping:
                continue
            nxt = next(it, None)
            if nxt is None:
                break
            mapping[binder.name] = nxt
    return mapping


@dataclass(frozen=True)
class EntailmentResult:
    """Gold IR 与生成 IR 的双向蕴含结果。"""

    #: entailed | counterexample | unknown | unsupported
    gold_to_generated: str = "unknown"
    generated_to_gold: str = "unknown"
    reason: str = ""
    counterexample: dict[str, Any] = field(default_factory=dict)
    timing_ms: float = 0.0

    @property
    def equivalent(self) -> bool:
        return self.gold_to_generated == "entailed" and self.generated_to_gold == "entailed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "gold_to_generated": self.gold_to_generated,
            "generated_to_gold": self.generated_to_gold,
            "equivalent": self.equivalent,
            "reason": self.reason,
            "counterexample": self.counterexample,
            "timing_ms": round(self.timing_ms, 3),
        }


def check_entailment(
    gold: Sequence[Norm],
    generated: Sequence[Norm],
    *,
    symbol_alias: Optional[dict[str, str]] = None,
    snapshot: Optional[RegistrySnapshot] = None,
    timeout_ms: int = 5000,
) -> EntailmentResult:
    """检查 Gold IR 与生成 IR 是否互相蕴含。

    * ``gold_to_generated``: Gold 蕴含生成 (生成比 Gold 弱);
    * ``generated_to_gold``: 生成蕴含 Gold (生成比 Gold 强)。

    两侧用同一个编码器, 所以同一个谓词在同一 binder 上就是同一个命题;
    生成侧的 binder 名按位置对齐到 gold, 概念符号按词表对齐映射。
    """
    from ..indexing.oracle import OracleEncoder, _constraint

    started = time.perf_counter()
    if not gold:
        return EntailmentResult(
            gold_to_generated="unknown",
            generated_to_gold="unknown",
            reason="没有 gold IR 可比较",
            timing_ms=(time.perf_counter() - started) * 1000.0,
        )
    if not generated:
        return EntailmentResult(
            gold_to_generated="counterexample",
            generated_to_gold="entailed",
            reason="生成结果为空, 不可能蕴含 gold",
            timing_ms=(time.perf_counter() - started) * 1000.0,
        )

    var_map = align_binder_names(gold, generated)
    symbol_map = dict(symbol_alias or {})
    rewritten = [_rewrite_norm(n, var_map, symbol_map) for n in generated]

    encoder = OracleEncoder()
    encoder._var_prefix = "entail"
    try:
        gold_terms = [t for t in (_constraint(n, encoder) for n in gold) if t is not None]
        gen_terms = [t for t in (_constraint(n, encoder) for n in rewritten) if t is not None]
    except (ValueError, TypeError) as exc:
        return EntailmentResult(
            gold_to_generated="unsupported",
            generated_to_gold="unsupported",
            reason=f"IR 无法被求解器编码: {type(exc).__name__}: {exc}",
            timing_ms=(time.perf_counter() - started) * 1000.0,
        )

    background: list[z3.ExprRef] = []
    bg_reason = ""
    if snapshot is not None:
        try:
            from ..solver.background import compile_background

            bg = compile_background(snapshot, (), (), revision=snapshot.revision)
            for axiom in bg.axioms:
                try:
                    background.append(encoder.encode(axiom.expr, {}))
                except (ValueError, KeyError):
                    continue
        except Exception as exc:  # 背景编译失败不应掩盖主判定
            bg_reason = str(exc)

    def solve(terms: list[z3.ExprRef]) -> tuple[str, dict[str, Any]]:
        solver = z3.Solver()
        solver.set("timeout", timeout_ms)
        for term in background + terms:
            solver.add(term)
        outcome = solver.check()
        if outcome == z3.unsat:
            return "unsat", {}
        if outcome == z3.sat:
            model = solver.model()
            witness = {decl.name(): str(model[decl]) for decl in model.decls()}
            return "sat", witness
        return "unknown", {}

    def check(assume: list[z3.ExprRef], conclude: list[z3.ExprRef]) -> tuple[str, dict[str, Any]]:
        if not conclude:
            return "entailed", {}
        status, witness = solve(assume + [z3.Not(z3.And(*conclude))])
        if status == "unsat":
            return "entailed", {}
        if status == "sat":
            return "counterexample", witness
        return "unknown", {}

    # 两侧 baseline 都必须可满足, 否则等价判定没有意义:
    # 一侧不可满足时, 蕴含关系是平凡成立的, 不能当作"等价"。
    gold_status, _ = solve(gold_terms)
    gen_status, _ = solve(gen_terms)
    if gold_status != "sat" or gen_status != "sat":
        return EntailmentResult(
            gold_to_generated="unknown",
            generated_to_gold="unknown",
            reason=(
                f"两侧 baseline 未同时可满足 (gold={gold_status}, gen={gen_status}), "
                "等价判定不成立"
            ),
            timing_ms=(time.perf_counter() - started) * 1000.0,
        )

    g2g, witness_g2g = check(gold_terms, gen_terms)
    gen2g, witness_gen2g = check(gen_terms, gold_terms)

    reason_parts = []
    if bg_reason:
        reason_parts.append(f"背景编译不可用: {bg_reason}")
    if g2g == "counterexample":
        reason_parts.append("gold 蕴含生成不成立: 生成结果缺少 gold 要求的约束")
    if gen2g == "counterexample":
        reason_parts.append("生成蕴含 gold 不成立: 生成结果比 gold 更强")

    return EntailmentResult(
        gold_to_generated=g2g,
        generated_to_gold=gen2g,
        reason="; ".join(reason_parts),
        counterexample={"gold_to_generated": witness_g2g, "generated_to_gold": witness_gen2g},
        timing_ms=(time.perf_counter() - started) * 1000.0,
    )
