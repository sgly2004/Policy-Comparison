"""草稿 -> typed AST 的确定性编译 (Issue #3).

这是 M2 的核心：模型只产出受约束草稿，本模块负责把草稿翻译成 M0 的
Norm / Expr AST，并保证

* 所有符号必须绑定到概念库或本次显式提出的新概念；
* 每个表达式节点都带来源锚点，且锚点必须能在 Item.text 中逐字回链；
* 单位归一化 (金额 -> 分)，跨单位比较拒绝而不是隐式换算；
* 类型、签名、作用域、例外、引用全部经过 validation.check；
* 无法精确表达的部分保留为 unresolved，不吞掉也不擅自弱化。
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Optional, Sequence

from ..schemas import (
    Binder,
    Carrier,
    Concept,
    ConceptKind,
    EvidenceRef,
    ExceptionSpec,
    Expr,
    ExprTypeKind,
    InterpretationStatus,
    Modality,
    Norm,
    ParamSpec,
    RegistrySnapshot,
    Signature,
    SourceSpan,
    Unresolved,
    ValueType,
)
from ..validation import validate_norm
from .draft import (
    Atom,
    AndAtom,
    BinderAtom,
    BoolAtom,
    CompareAtom,
    ConceptAtom,
    ImpliesAtom,
    NotAtom,
    NumberAtom,
    OrAtom,
    StringAtom,
    TrueAtom,
    CompileDraft,
    DraftNorm,
    NewConcept,
    ProposedParam,
)
from .units import normalize_unit, value_type_for

COMPILER_VERSION = "m2-compiler-1.2.0"

BOOL = ValueType(kind=ExprTypeKind.BOOL)


class CompileError(Exception):
    """草稿无法编译成合法 AST。携带原因，转成 unresolved。"""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(reason)
        self.reason = reason
        self.detail = detail


@dataclass(frozen=True)
class Binding:
    """一条符号绑定记录 (可审计: 谁被绑到了什么概念)。"""

    draft_id: str
    role: str
    surface: str
    concept_id: str
    origin: str
    evidence: str = ""


@dataclass(frozen=True)
class ConceptProposal:
    """新概念提议 (必须走 M1 的提议/验证流程)。"""

    name: str
    kind: ConceptKind
    definition: str
    params: tuple[ProposedParam, ...]
    evidence: str
    proposal_id: str = ""
    draft_id: str = ""


@dataclass
class CompileResult:
    """一次编译的完整结果。"""

    item_id: str
    rules: tuple[Norm, ...] = ()
    rejected: tuple[Norm, ...] = ()
    bindings: tuple[Binding, ...] = ()
    unresolved: tuple[Unresolved, ...] = ()
    proposals: tuple[ConceptProposal, ...] = ()
    draft: Optional[CompileDraft] = None
    effective_snapshot: Optional[RegistrySnapshot] = None
    errors: tuple[str, ...] = ()
    version: str = COMPILER_VERSION

    @property
    def accepted(self) -> tuple[Norm, ...]:
        return self.rules

    def to_dict(self) -> dict:
        from ..schemas import Side

        def dump(norms):
            out = []
            for n in norms:
                out.append(
                    {
                        "rule_id": n.rule_id,
                        "item_ids": list(n.item_ids),
                        "side": n.side.value,
                        "modality": n.modality.value,
                        "interpretation_status": n.interpretation_status.value,
                        "rule_count": 1,
                    }
                )
            return out

        return {
            "item_id": self.item_id,
            "version": self.version,
            "accepted_rules": dump(self.rules),
            "rejected_rules": dump(self.rejected),
            "bindings": [
                {
                    "draft_id": b.draft_id,
                    "role": b.role,
                    "surface": b.surface,
                    "concept_id": b.concept_id,
                    "origin": b.origin,
                    "evidence": b.evidence,
                }
                for b in self.bindings
            ],
            "unresolved": [
                {"id": u.id, "reason": u.reason, "detail": u.detail}
                for u in self.unresolved
            ],
            "proposals": [
                {
                    "proposal_id": p.proposal_id,
                    "name": p.name,
                    "kind": p.kind.value,
                    "definition": p.definition,
                    "evidence": p.evidence,
                }
                for p in self.proposals
            ],
            "errors": list(self.errors),
        }


def _proposal_id(name: str) -> str:
    return "prop_" + hashlib.sha1(name.encode("utf-8")).hexdigest()[:10]


def _param_type(p: ProposedParam) -> Optional[ValueType]:
    if p.type_kind == "entity":
        return ValueType(kind=ExprTypeKind.ENTITY_TYPE)
    if p.type_kind == "rational":
        unit, kind = normalize_unit(p.unit)
        if kind is not ExprTypeKind.RATIONAL or not unit:
            return None
        return ValueType(kind=kind, unit=unit)
    if p.type_kind == "duration":
        unit, kind = normalize_unit(p.unit)
        if kind is not ExprTypeKind.DURATION or not unit:
            return None
        return ValueType(kind=kind, unit=unit)
    if p.type_kind == "int":
        return ValueType(kind=ExprTypeKind.INT)
    if p.type_kind == "enum":
        if not p.domain:
            return None
        return ValueType(kind=ExprTypeKind.ENUM, domain=tuple(p.domain))
    return None


def proposal_to_concept(p: ConceptProposal) -> Optional[Concept]:
    """把提议转换成候选 Concept (status=CANDIDATE，不进入正式概念库)。"""
    params: list[ParamSpec] = []
    for spec in p.params:
        vt = _param_type(spec)
        if vt is None:
            return None
        params.append(ParamSpec(name=spec.name, type=vt))
    sig = Signature(params=tuple(params), returns=BOOL) if p.params else None
    return Concept(
        id=p.proposal_id or _proposal_id(p.name),
        kind=p.kind,
        canonical_name=p.name,
        definition=p.definition,
        signature=sig,
        status=InterpretationStatus.CANDIDATE,
    )


def anchor_quote(text: str, quote: str) -> tuple[Optional[SourceSpan], str]:
    """把原文引文锚定到 codepoint 区间。

    找不到引文时返回 (None, 原因)。这是来源检查的核心：引文必须逐字命中。
    """
    if not quote or not quote.strip():
        return None, "引文为空"
    start = text.find(quote)
    if start >= 0:
        return SourceSpan(start=start, end=start + len(quote), basis="codepoint"), ""
    # 退一步：忽略空白差异再找一次
    squashed = "".join(text.split())
    squashed_quote = "".join(quote.split())
    if squashed_quote:
        idx = squashed.find(squashed_quote)
        if idx >= 0:
            # 把压缩后的偏移映射回原文
            offset = 0
            seen = 0
            for i, ch in enumerate(text):
                if seen == idx:
                    offset = i
                    break
                if not ch.isspace():
                    seen += 1
            offset = min(offset, len(text))
            end = offset
            seen = 0
            for i in range(offset, len(text)):
                if not text[i].isspace():
                    seen += 1
                if seen == len(squashed_quote):
                    end = i + 1
                    break
            else:
                end = len(text)
            return SourceSpan(start=offset, end=end, basis="codepoint"), ""
    return None, f"引文未能在原文中逐字定位: {quote[:40]!r}"


class _Ctx:
    """一次草稿编译的上下文。"""

    def __init__(
        self,
        item,
        concepts: dict[str, Concept],
        proposals: dict[str, Concept],
        strict: bool = True,
    ) -> None:
        self.item = item
        self.concepts = concepts
        self.proposals = proposals
        self.strict = strict
        self.current_draft_id = ""
        self.binder_types: dict[str, ValueType] = {}
        #: binder 名称 -> 声明级引文 (变量引用的来源锚点)
        self.binder_evidence: dict[str, EvidenceRef] = {}
        self.bindings: list[Binding] = []
        self.unresolved: list[Unresolved] = []
        self.errors: list[str] = []
        self._uid = 0

    def new_unresolved(self, reason: str, detail: str = "", span: Optional[SourceSpan] = None) -> Unresolved:
        self._uid += 1
        return Unresolved(id=f"U{self._uid}", reason=reason, detail=detail or None, span=span)

    def evidence_for(self, quote: str) -> EvidenceRef:
        """把模型给出的引文锚定到原文。

        两种失败必须分开记账:

        * 引文非空但无法在原文中逐字定位 -> "来源锚定失败", 整条规则拒收
          (这是模型编造了出处, 属于忠实性错误);
        * 模型根本没给引文 -> "缺少逐字引文", 记为 unresolved 并保留显式
          说明, 节点仍带 item_id 级别的来源, 规则不因此被拒收, 但状态
          降级为 candidate。Doc/02 允许 "item_id+span 或明确的背景证据"。
        """
        if not quote or not quote.strip():
            return self.unattributed("模型未提供逐字引文")
        span, reason = anchor_quote(self.item.text, quote)
        if span is None:
            self.unresolved.append(self.new_unresolved("来源锚定失败", reason))
            return EvidenceRef(item_id=self.item.id, context=quote or None, note="引文未定位")
        return EvidenceRef(item_id=self.item.id, span=span)

    def unattributed(self, note: str) -> EvidenceRef:
        """模型未给出引文时的来源标记: 不伪造 span, 记 unresolved。"""
        self.unresolved.append(self.new_unresolved("缺少逐字引文", note))
        return EvidenceRef(item_id=self.item.id, note=note)

    def retype_proposal(self, symbol_id: str, new_type: ValueType) -> None:
        """按用法更新提议概念的返回类型。

        草稿 schema 没有"概念返回类型"字段, 提议概念的返回类型只能由用法
        推断。校验器还会拿概念签名再验一次节点类型, 所以签名必须同步更新,
        否则节点改了类型、签名没改, 规则仍会被类型校验拒收。
        """
        concept = self.proposals.get(symbol_id)
        if concept is None or concept.signature is None:
            return
        signature = concept.signature.model_copy(update={"returns": new_type})
        updated = concept.model_copy(update={"signature": signature})
        for table in (self.proposals, self.concepts):
            for key, value in list(table.items()):
                if value is concept:
                    table[key] = updated


def _atom_to_expr(atom: Atom, ctx: _Ctx, path: str) -> Expr:
    """把草稿原子编译成 typed AST。失败抛 CompileError。"""
    if isinstance(atom, TrueAtom):
        return BoolAtomExpr(ctx, atom)
    if isinstance(atom, BoolAtom):
        ev = ctx.evidence_for(atom.evidence)
        return _lit(atom.value, BOOL, ev)
    if isinstance(atom, NumberAtom):
        ev = ctx.evidence_for(atom.evidence)
        unit, kind = normalize_unit(atom.unit)
        if unit is None:
            raise CompileError("未知单位", f"{path}: unit={atom.unit!r}")
        vt = value_type_for(unit, kind)
        if vt is None:
            raise CompileError("单位不支持", f"{path}: {atom.unit!r}")
        if kind is ExprTypeKind.RATIONAL:
            from .units import money_in_fen

            converted = money_in_fen(atom.value, atom.unit) if atom.unit in ("yuan", "元", "万元", "亿元", "rmb", "cny") else atom.value
            if converted is None:
                raise CompileError("金额换算失败", f"{path}: {atom.value} {atom.unit}")
            value = int(converted)
        elif kind is ExprTypeKind.INT:
            value = int(atom.value)
        else:
            value = atom.value
        return _lit(value, vt, ev)
    if isinstance(atom, StringAtom):
        ev = ctx.evidence_for(atom.evidence)
        vt = ValueType(kind=ExprTypeKind.ENUM, domain=(atom.value,))
        return _lit(atom.value, vt, ev)
    if isinstance(atom, BinderAtom):
        vt = ctx.binder_types.get(atom.name)
        if vt is None:
            raise CompileError("变量未声明", f"{path}: binder {atom.name!r}")
        # 变量引用本身不是原文片段, 它的来源是 binder 声明。
        # 原子自带引文时按引文校验 (必须逐字命中), 否则继承声明的引文。
        if atom.evidence:
            ev = ctx.evidence_for(atom.evidence)
        else:
            ev = ctx.binder_evidence.get(atom.name)
            if ev is None:
                ev = ctx.unattributed(f"变量 {atom.name!r} 既没有自带引文, 其声明也没有引文")
        return _var(atom.name, vt, ev)
    if isinstance(atom, ConceptAtom):
        return _concept_to_expr(atom, ctx, path)
    if isinstance(atom, CompareAtom):
        left = _atom_to_expr(atom.left, ctx, f"{path}.left")
        right = _atom_to_expr(atom.right, ctx, f"{path}.right")
        left, right = _retype_proposal(ctx, left, right)
        _check_comparable(left, right, path)
        ev = ctx.evidence_for(atom.evidence)
        from ..builder import cmp as _cmp

        return _cmp(atom.op, left, right, (ev,))
    if isinstance(atom, AndAtom) or isinstance(atom, OrAtom):
        args = tuple(_atom_to_expr(a, ctx, f"{path}.args[{i}]") for i, a in enumerate(atom.args))
        if not args:
            raise CompileError("布尔连接缺少参数", path)
        for index, arg in enumerate(args):
            if arg.type.kind is not ExprTypeKind.BOOL:
                raise CompileError(
                    "布尔连接的操作数必须是布尔值",
                    f"{path}.args[{index}]: {arg.type.kind.value}",
                )
        ev = ctx.evidence_for(atom.evidence)
        from ..builder import and_, or_

        if len(args) == 1:
            return args[0]
        return (and_(*args, evidence=(ev,)) if isinstance(atom, AndAtom) else or_(*args, evidence=(ev,)))
    if isinstance(atom, NotAtom):
        arg = _atom_to_expr(atom.arg, ctx, f"{path}.arg")
        if arg.type.kind is not ExprTypeKind.BOOL:
            raise CompileError(
                "否定的操作数必须是布尔值", f"{path}.arg: {arg.type.kind.value}"
            )
        ev = ctx.evidence_for(atom.evidence)
        from ..builder import not_

        return not_(arg, (ev,))
    if isinstance(atom, ImpliesAtom):
        left = _atom_to_expr(atom.left, ctx, f"{path}.left")
        right = _atom_to_expr(atom.right, ctx, f"{path}.right")
        for label, arg in (("left", left), ("right", right)):
            if arg.type.kind is not ExprTypeKind.BOOL:
                raise CompileError(
                    "蕴含的两端必须是布尔值",
                    f"{path}.{label}: {arg.type.kind.value}",
                )
        ev = ctx.evidence_for(atom.evidence)
        from ..builder import implies

        return implies(left, right, (ev,))
    raise CompileError("不支持的原子类型", f"{path}: {type(atom).__name__}")


def BoolAtomExpr(ctx: _Ctx, atom: TrueAtom) -> Expr:
    ev = ctx.evidence_for(atom.evidence)
    return _lit(True, BOOL, ev)


def _lit(value, vt: ValueType, ev: EvidenceRef) -> Expr:
    from ..builder import lit

    return lit(value, vt, (ev,))


def _var(name: str, vt: ValueType, ev: EvidenceRef) -> Expr:
    from ..builder import var

    return var(name, vt, (ev,))


def _concept_to_expr(atom: ConceptAtom, ctx: _Ctx, path: str) -> Expr:
    concept = ctx.concepts.get(atom.symbol) or ctx.proposals.get(atom.symbol)
    if concept is None:
        raise CompileError("概念未入册", f"{path}: symbol={atom.symbol!r}")
    if ctx.strict and atom.symbol in ctx.proposals and atom.symbol not in ctx.concepts:
        raise CompileError(
            "受约束模式只允许绑定已入册概念",
            f"{path}: symbol={atom.symbol!r} 是本次新提议的概念",
        )
    args = tuple(_atom_to_expr(a, ctx, f"{path}.args[{i}]") for i, a in enumerate(atom.args))
    sig = concept.signature
    if sig is None:
        if args:
            raise CompileError("概念无签名但带参数", f"{path}: {atom.symbol!r} args={len(args)}")
        ret = BOOL
    else:
        if len(sig.params) != len(args):
            raise CompileError(
                "参数个数与签名不符",
                f"{path}: {atom.symbol!r} expects {len(sig.params)} got {len(args)}",
            )
        for i, (p, a) in enumerate(zip(sig.params, args)):
            if not p.type.compatible_with(a.type):
                raise CompileError(
                    "参数类型不符",
                    f"{path}.args[{i}]: {atom.symbol!r} wants {p.type.kind.value} got {a.type.kind.value}",
                )
        ret = sig.returns
    ev = ctx.evidence_for(atom.evidence)
    from ..builder import apply as _apply

    ctx.bindings.append(
        Binding(
            draft_id=ctx.current_draft_id,
            role="symbol",
            surface=atom.symbol,
            concept_id=concept.id,
            origin="registry" if atom.symbol in ctx.concepts else "proposal",
            evidence=atom.evidence,
        )
    )
    return _apply(concept.id, args, ret, (ev,))


def _retype_proposal(ctx: _Ctx, left: Expr, right: Expr) -> tuple[Expr, Expr]:
    """提议概念的返回类型只能由用法推断 (草稿 schema 没有返回类型字段).

    自造属性概念若参与与数值字面量的比较, 返回类型必须与字面量一致, 否则
    "采购金额 > 200万元" 这种正确的抽取会被类型检查拒收 —— 那不是模型的
    语义错误, 是编译器缺了推断通道。这里只对齐类型, 不做任何数值换算:
    单位仍然必须一致, 不一致照旧拒收。
    """
    numeric = (ExprTypeKind.RATIONAL, ExprTypeKind.DURATION, ExprTypeKind.INT)
    if (
        left.op == "apply"
        and left.symbol_id in ctx.proposals
        and left.type.kind is ExprTypeKind.BOOL
        and right.type.kind in numeric
    ):
        ctx.retype_proposal(left.symbol_id, right.type)
        return left.model_copy(update={"type": right.type}), right
    if (
        right.op == "apply"
        and right.symbol_id in ctx.proposals
        and right.type.kind is ExprTypeKind.BOOL
        and left.type.kind in numeric
    ):
        ctx.retype_proposal(right.symbol_id, left.type)
        return left, right.model_copy(update={"type": left.type})
    return left, right


def _check_comparable(left: Expr, right: Expr, path: str) -> None:
    lk, rk = left.type.kind, right.type.kind
    if lk is ExprTypeKind.UNKNOWN or rk is ExprTypeKind.UNKNOWN:
        raise CompileError("存在未知类型，无法比较", path)
    if lk is ExprTypeKind.BOOL or rk is ExprTypeKind.BOOL:
        # 布尔值没有大小: 允许它通过会让求解器后端在编码时崩溃, 而且语义上
        # 也不成立。accepted IR 必须是 100% 类型可检查的 (M2-01)。
        raise CompileError(
            "布尔值不可比较", f"{path}: {lk.value} vs {rk.value}"
        )
    if lk is ExprTypeKind.ENUM or rk is ExprTypeKind.ENUM:
        if not left.type.compatible_with(right.type):
            raise CompileError("枚举域不一致", path)
        return
    if lk in (ExprTypeKind.RATIONAL, ExprTypeKind.DURATION) or rk in (
        ExprTypeKind.RATIONAL,
        ExprTypeKind.DURATION,
    ):
        if left.type.unit != right.type.unit:
            raise CompileError(
                "单位不一致，拒绝隐式换算",
                f"{path}: {left.type.unit} vs {right.type.unit}",
            )
        return
    if lk is not rk:
        raise CompileError("类型不一致", f"{path}: {lk.value} vs {rk.value}")


def _set_current_draft_id(ctx: _Ctx, draft_id: str) -> None:
    ctx.current_draft_id = draft_id


def compile_draft(
    item,
    draft: CompileDraft,
    snapshot: RegistrySnapshot,
    strict_registry: bool = True,
) -> CompileResult:
    """把草稿编译成 typed Norm 列表。

    strict_registry=True 时，只允许绑定到概念库中已存在的概念；模型自行
    提出的新概念只登记为 proposal，并使相关规则带 unresolved。
    """
    concepts = snapshot.concept_map()
    proposals: dict[str, Concept] = {}
    proposal_records: list[ConceptProposal] = []
    for nc in draft.new_concepts:
        pid = _proposal_id(nc.name)
        rec = ConceptProposal(
            name=nc.name,
            kind=nc.kind,
            definition=nc.definition,
            params=nc.params,
            evidence=nc.evidence,
            proposal_id=pid,
        )
        proposal_records.append(rec)
        concept = proposal_to_concept(rec)
        if concept is None:
            continue
        concepts[concept.id] = concept
        proposals[nc.name] = concept
        proposals[pid] = concept

    ctx = _Ctx(item, concepts, proposals, strict=strict_registry)
    _set_current_draft_id(ctx, "")

    rules: list[Norm] = []
    rejected: list[Norm] = []
    all_unresolved: list[Unresolved] = []

    for dn in draft.norms:
        _set_current_draft_id(ctx, dn.draft_id)
        local_unresolved: list[Unresolved] = []
        try:
            norm = _compile_one_norm(dn, item, ctx, snapshot)
        except CompileError as exc:
            all_unresolved.append(ctx.new_unresolved(exc.reason, f"{dn.draft_id}: {exc.detail}"))
            rejected.append(
                Norm(
                    rule_id=f"{item.id}#{dn.draft_id}",
                    item_ids=(item.id,),
                    side=item.side,
                    modality=dn.modality,
                    consequent=_lit(False, BOOL, EvidenceRef(item_id=item.id, note="编译失败占位")),
                    interpretation_status=InterpretationStatus.REJECTED,
                    unresolved=(ctx.new_unresolved(exc.reason, exc.detail),),
                )
            )
            continue

        report = validate_norm(norm, snapshot_with(snapshot, concepts), known_item_ids=[item.id])
        if report.issues:
            detail = "; ".join(f"{i.code.value}:{i.message}" for i in report.issues[:6])
            norm = norm.model_copy(
                update={
                    "interpretation_status": InterpretationStatus.REJECTED,
                    "unresolved": norm.unresolved
                    + (
                        ctx.new_unresolved(
                            "类型/来源校验未通过",
                            detail,
                        ),
                    ),
                }
            )
            rejected.append(norm)
            all_unresolved.extend(norm.unresolved)
            continue

        rules.append(norm)
        local_unresolved.extend(norm.unresolved)

    all_unresolved.extend(ctx.unresolved)
    effective = snapshot_with(snapshot, concepts)

    return CompileResult(
        item_id=item.id,
        rules=tuple(rules),
        rejected=tuple(rejected),
        bindings=tuple(ctx.bindings),
        unresolved=tuple(all_unresolved),
        proposals=tuple(proposal_records),
        draft=draft,
        effective_snapshot=effective,
        errors=tuple(ctx.errors),
    )


def snapshot_with(snapshot: RegistrySnapshot, extra: dict[str, Concept]) -> RegistrySnapshot:
    """把候选概念合并进快照 (用于类型检查)。"""
    if not extra:
        return snapshot
    existing = snapshot.concept_map()
    merged = dict(existing)
    changed = False
    for cid, concept in extra.items():
        if cid not in merged:
            merged[cid] = concept
            changed = True
    if not changed:
        return snapshot
    return RegistrySnapshot(
        revision=snapshot.revision,
        concepts=tuple(merged.values()),
        mentions=snapshot.mentions,
        relations=snapshot.relations,
        facts=snapshot.facts,
        snapshot_hash=snapshot.snapshot_hash,
    )


def _compile_one_norm(dn: DraftNorm, item, ctx: _Ctx, snapshot: RegistrySnapshot) -> Norm:
    unresolved_start = len(ctx.unresolved)
    binding_start = len(ctx.bindings)
    binder_types: dict[str, ValueType] = {}
    binders: list[Binder] = []
    ctx.binder_evidence = {}
    for db in dn.binders:
        concept = ctx.concepts.get(db.concept) or ctx.proposals.get(db.concept)
        if concept is None:
            raise CompileError("变量类型概念未入册", f"{db.name}: {db.concept!r}")
        # 草稿的 kind 词表有 9 种, 只有 3 种能充当"可量化对象"的类型:
        # 实体类型、角色、客体类型 (合同/发票/文件这类东西也是可逐个枚举的).
        # 只认 2 种会让自由抽取组把"合同"声明成 object_type 时整条规则被拒收,
        # 那是类型词表缺口, 不是模型的语义错误。
        if concept.kind not in (
            ConceptKind.ENTITY_TYPE,
            ConceptKind.ROLE,
            ConceptKind.OBJECT_TYPE,
        ):
            raise CompileError(
                "变量类型必须是实体类型",
                f"{db.name}: {db.concept!r} kind={concept.kind.value}",
            )
        vt = ValueType(kind=ExprTypeKind.ENTITY_TYPE)
        binder_types[db.name] = vt
        if db.evidence:
            # 声明级引文必须逐字命中: 否则整条规则拒收 (来源锚定失败)。
            binder_ev = ctx.evidence_for(db.evidence)
        else:
            binder_ev = ctx.unattributed(f"变量 {db.name!r} 的声明没有引文")
        ctx.binder_evidence[db.name] = binder_ev
        binders.append(
            Binder(
                name=db.name,
                type=vt,
                concept_id=concept.id,
                evidence=(binder_ev,),
            )
        )
    ctx.binder_types = binder_types

    scope = _atom_to_expr(dn.scope, ctx, f"{dn.draft_id}.scope") if dn.scope is not None else None
    condition = (
        _atom_to_expr(dn.condition, ctx, f"{dn.draft_id}.condition") if dn.condition is not None else None
    )
    consequent = _atom_to_expr(dn.consequent, ctx, f"{dn.draft_id}.consequent")

    exceptions: list[ExceptionSpec] = []
    for de in dn.exceptions:
        cond = _atom_to_expr(de.condition, ctx, f"{dn.draft_id}.{de.id}.condition")
        auth = (
            _atom_to_expr(de.authorization, ctx, f"{dn.draft_id}.{de.id}.authorization")
            if de.authorization is not None
            else None
        )
        exceptions.append(
            ExceptionSpec(
                id=de.id,
                condition=cond,
                authorization=auth,
                covers_rule_ids=tuple(de.covers),
                evidence=(ctx.evidence_for(de.evidence),) if de.evidence else (),
            )
        )

    carrier = None
    if dn.carrier_concept:
        cconcept = ctx.concepts.get(dn.carrier_concept) or ctx.proposals.get(dn.carrier_concept)
        if cconcept is None:
            raise CompileError("承接载体未入册", dn.carrier_concept)
        carrier = Carrier(
            concept_id=cconcept.id,
            item_ids=(item.id,),
            evidence=(ctx.evidence_for(dn.carrier_evidence),) if dn.carrier_evidence else (),
        )
        ctx.bindings.append(
            Binding(
                draft_id=dn.draft_id,
                role="carrier",
                surface=dn.carrier_concept,
                concept_id=cconcept.id,
                origin="registry" if dn.carrier_concept in ctx.concepts else "proposal",
                evidence=dn.carrier_evidence,
            )
        )

    unresolved: list[Unresolved] = []
    for reason in dn.unresolved:
        unresolved.append(ctx.new_unresolved("模型标注无法精确表达", reason))
    local_unresolved = ctx.unresolved[unresolved_start:]
    del ctx.unresolved[unresolved_start:]

    # 来源检查: 引文无法逐字锚定的规则不得进入 accepted IR。
    evidence_failures = [
        u for u in local_unresolved if u.reason in ("来源锚定失败", "条款引文未定位")
    ]
    if evidence_failures:
        raise CompileError(
            "来源锚定失败",
            "; ".join((u.detail or u.reason) for u in evidence_failures[:4]),
        )
    unresolved.extend(local_unresolved)

    # 新提议的概念尚未入册: 使用它的规则必须保留未决，不得当作已确认语义。
    proposal_bindings = [b for b in ctx.bindings[binding_start:] if b.origin == "proposal"]
    for b in proposal_bindings:
        unresolved.append(
            ctx.new_unresolved(
                "使用了本次新提议的概念，尚未入册",
                f"{b.surface} -> {b.concept_id}",
            )
        )

    status = (
        InterpretationStatus.VALIDATED
        if not unresolved and not any(e.span is None for e in _collect_evidence(consequent))
        else InterpretationStatus.CANDIDATE
    )

    rule_evidence = []
    if dn.evidence:
        span, reason = anchor_quote(item.text, dn.evidence)
        if span is None:
            raise CompileError("条款引文未定位", reason)
        else:
            rule_evidence.append(EvidenceRef(item_id=item.id, span=span))
    else:
        raise CompileError("缺少条款引文", "草稿未给出 evidence")

    return Norm(
        rule_id=f"{item.id}#{dn.draft_id}",
        item_ids=(item.id,),
        side=item.side,
        modality=dn.modality,
        binders=tuple(binders),
        scope=scope,
        condition=condition,
        consequent=consequent,
        exceptions=tuple(exceptions),
        priority_refs=tuple(dn.priority_refs),
        carrier=carrier,
        interpretation_status=status,
        unresolved=tuple(unresolved),
        evidence=tuple(rule_evidence),
    )


def _collect_evidence(expr: Expr) -> list[EvidenceRef]:
    out: list[EvidenceRef] = list(expr.evidence)
    for a in getattr(expr, "args", ()) or ():
        if hasattr(a, "op"):
            out.extend(_collect_evidence(a))
    return out
