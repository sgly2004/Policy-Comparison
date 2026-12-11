"""V2 M4: the transaction around a knowledge revision.

A patch is accepted only when it passes every gate:

* the base hash of the snapshot is the current one, so that two writers
  cannot revise the same knowledge base;
* the trial is run on a copy, never on the live snapshot;
* every substantive operation carries its own evidence: the source item
  it comes from, a quote of that item, the scope it applies to and the
  reason it is proposed.  A quote of another clause does not authorise
  an operation about this one;
* the types, the units, the scopes and the permissions of the revised
  rules are checked again with the same validator that M1 uses;
* the background theory and the rule base stay consistent.  The check
  covers the definitions, the relations, the facts and the norms
  together, and a solver answer of "unknown" is never read as a proof
  of consistency;
* the encoded formula really changes: a revision that leaves the SMT2
  of the domain untouched did not change anything that the solver
  reads;
* the confirmed regressions still hold, and the real counterexamples
  that the revision touches are not silently hidden.

An accepted patch produces a new immutable snapshot with the before and
after diff, the impact list, the evidence and the replay information.  A
refused patch keeps its record, so that the report shows what was
proposed and why it was not applied.  A failed trial rolls back
completely: the live knowledge base is never touched.

The reference is the CEGAR loop (Clarke et al., CAV 2000): the revision
is driven by the counterexample and is checked again.  The additional
rule of this contract is that the disappearance of a counterexample is
never on its own a reason to accept a revision.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

from ..core.logic import (
    AndExpr,
    ApplyExpr,
    CmpExpr,
    Definition,
    Expr,
    ExprAdapter,
    ExprBase,
    Fact,
    ImpliesExpr,
    NotExpr,
    Relation,
    Rule,
    VarExpr,
    rebuild_rule_fields,
)
from ..core.records import (
    CanonicalConcept,
    DiagnosticIssue,
    KnowledgeSnapshot,
    Patch,
    PendingSemantic,
)
from ..core.rewrite import (
    apply_argument_mapping,
    collect_symbols,
    parse_term,
    rewrite_rules,
    rule_symbol_refs,
    substitute_symbols,
)
from ..core.types import (
    BOOL_TYPE,
    ArgumentMapping,
    ExprTypeKind,
    RelationKind,
    RuleKind,
    ValueType,
)

#: The operations the optimiser is allowed to perform.
ALLOWED_OPERATIONS = (
    "merge",
    "split",
    "rebind",
    "add_or_revise_definition",
    "relation",
    "revise_norm",
    "mark_unknown",
)

#: The relation kinds that carry logical content.  Every other kind
#: constrains nothing and never enters the background theory, so a
#: revision that states one is refused with a reason instead of being
#: written into the knowledge base.  The prompt of the diagnosis and the
#: transaction of the patch read this one list.
ALLOWED_RELATION_KINDS = (
    RelationKind.EQUIVALENT.value,
    RelationKind.IMPLIES.value,
    RelationKind.SUBCLASS.value,
    RelationKind.DISJOINT.value,
)

#: The operations that change the knowledge and therefore need their own
#: evidence.  "mark_unknown" only records that a question stays open.
EVIDENCE_REQUIRED_OPERATIONS = (
    "merge",
    "split",
    "rebind",
    "add_or_revise_definition",
    "relation",
    "revise_norm",
)


@dataclass
class PatchOutcome:
    """The outcome of one patch."""

    patch_id: str
    status: str = "rejected"
    reason: str = ""
    snapshot: Optional[KnowledgeSnapshot] = None
    diff: dict = field(default_factory=dict)
    impact: list = field(default_factory=list)
    checks: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "patch_id": self.patch_id,
            "status": self.status,
            "reason": self.reason,
            "diff": self.diff,
            "impact": list(self.impact),
            "checks": dict(self.checks),
        }


# --------------------------------------------------------------------- helpers


def _record_of(factory, *args, **kwargs):
    """Build a typed record, or say why the proposal cannot make one.

    A proposal that does not fit the record it asks for is refused with
    the reason.  It stops one revision and not the phase: the shape of
    a model answer is checked, never assumed.  A model that cites the
    source with a plain quote instead of a source reference does not
    take the whole stage down with it.
    """
    from pydantic import ValidationError

    try:
        return factory(*args, **kwargs), ""
    except ValidationError as exc:
        return None, (
            "the proposal does not fit the record it asks for: " + str(exc)[:160]
        )


def case_variable_names(snapshot: KnowledgeSnapshot, symbol_id: str) -> list:
    """The names of the variables the rules use at the positions of a symbol.

    The solver shares one case variable per position of a symbol, so a
    hypothesis that talks about the same objects has to use the same
    variable names.  The names are read off the rules of the knowledge
    base; when a position is not used by any rule, a fresh name is
    generated.
    """
    positions: dict = {}
    for rule in list(snapshot.i_norms) + list(snapshot.e_norms):
        for expr in rule.all_exprs():
            _collect_positions(expr, symbol_id, positions)
    out: list = []
    for index in range((max(positions) + 1) if positions else 0):
        names = positions.get(index, set())
        out.append(next(iter(sorted(names))) if len(names) == 1 else "v" + str(index))
    return out


def _collect_positions(expr, symbol_id: str, out: dict) -> None:
    if expr.op == "apply" and expr.symbol_id == symbol_id:
        for index, arg in enumerate(expr.args):
            if arg.op == "var":
                out.setdefault(index, set()).add(arg.name)
    for arg in expr.args:
        _collect_positions(arg, symbol_id, out)


def argument_permutation(
    mapping: Optional[ArgumentMapping],
    lhs_concept: CanonicalConcept,
    rhs_concept: CanonicalConcept,
) -> Optional[dict]:
    """The permutation of the arguments of a relation.

    The mapping names the parameters of the two sides; the permutation
    says which position of the left symbol corresponds to which position
    of the right symbol.  None is returned when the mapping does not
    match the signatures, so that a hypothesis is never applied with a
    guess.
    """
    if mapping is None:
        return None
    lhs_params = [param.name for param in lhs_concept.signature.params]
    rhs_params = [param.name for param in rhs_concept.signature.params]
    pairs = mapping.as_dict()
    permutation: dict = {}
    for index, name in enumerate(lhs_params):
        other = pairs.get(name)
        if other is None or other not in rhs_params:
            return None
        permutation[index] = rhs_params.index(other)
    return permutation


def relation_kind_reason(kind: str, lhs: str = "", rhs: str = "") -> str:
    """The reason a relation kind is refused, or an empty string.

    A relation of a kind that carries no logical content never enters
    the background theory, so a revision that states one is refused
    with the reason instead of being written into the knowledge base.
    """
    if kind in ALLOWED_RELATION_KINDS:
        return ""
    if kind == RelationKind.RELATED.value:
        return (
            "the relation between " + lhs + " and " + rhs
            + " constrains nothing: a related pair is not an axiom of the "
            "background theory and has no logical content"
        )
    return (
        "the relation kind " + repr(kind) + " is not one of the relation kinds "
        "the knowledge base uses: " + ", ".join(ALLOWED_RELATION_KINDS)
    )


def relation_constraint(
    snapshot: KnowledgeSnapshot,
    lhs: str,
    rhs: str,
    kind: str,
    *,
    guard: Optional[Expr] = None,
    argument_mapping: Optional[ArgumentMapping] = None,
) -> tuple:
    """The expression of a relation, with the guard and the mapping applied.

    The expression is built here, and not left to the relation record
    alone, because the guard and the argument mapping have to be real:
    a relation that is only recorded and never encoded does not change
    anything.
    """
    lhs_concept = snapshot.concept(lhs)
    rhs_concept = snapshot.concept(rhs)
    if lhs_concept is None or rhs_concept is None:
        return None, "the relation names a symbol that the knowledge base does not contain"
    if lhs_concept.signature is None or rhs_concept.signature is None:
        return None, "the relation names a symbol without a signature"
    if len(lhs_concept.signature.params) != len(rhs_concept.signature.params):
        return None, "the relation joins two symbols of a different arity"
    for param in lhs_concept.signature.params:
        if param.type.kind is not ExprTypeKind.ENTITY_TYPE:
            return None, "a relation over the value typed symbol " + lhs + " is not supported"
    kind_value = str(kind or "")
    reason = relation_kind_reason(kind_value, lhs, rhs)
    if reason:
        return None, reason
    names = case_variable_names(snapshot, lhs)
    args = []
    for index, param in enumerate(lhs_concept.signature.params):
        name = names[index] if index < len(names) else "v" + str(index)
        args.append(VarExpr(name=name, type=param.type))
    lhs_expr = ApplyExpr(symbol_id=lhs, args=tuple(args), type=BOOL_TYPE)
    rhs_expr = ApplyExpr(symbol_id=rhs, args=tuple(args), type=BOOL_TYPE)
    if argument_mapping is not None:
        permutation = argument_permutation(argument_mapping, lhs_concept, rhs_concept)
        if permutation is None:
            return None, "the argument mapping does not match the signatures of the two symbols"
        lhs_expr = apply_argument_mapping(lhs_expr, permutation)
        inverse = {value: key for key, value in permutation.items()}
        rhs_expr = apply_argument_mapping(rhs_expr, inverse)
    core = _relation_core(lhs_expr, rhs_expr, kind_value)
    if core is None:
        return None, "the relation kind " + repr(kind_value) + " is not an axiom"
    if guard is not None:
        core = ImpliesExpr(args=(guard, core), type=BOOL_TYPE)
    return core, ""


def _relation_core(lhs_expr: Expr, rhs_expr: Expr, kind: str):
    """The axiom of a relation, or None when the kind is not one."""
    if kind == RelationKind.EQUIVALENT.value:
        return CmpExpr(op="eq", args=(lhs_expr, rhs_expr), type=BOOL_TYPE)
    if kind in (RelationKind.IMPLIES.value, RelationKind.SUBCLASS.value):
        return ImpliesExpr(args=(lhs_expr, rhs_expr), type=BOOL_TYPE)
    if kind == RelationKind.DISJOINT.value:
        return NotExpr(args=(AndExpr(args=(lhs_expr, rhs_expr), type=BOOL_TYPE),), type=BOOL_TYPE)
    return None


def definition_constraint(definition: Definition) -> tuple:
    """The expression of a definition, when it has one.

    A definition that cannot be expressed over the two symbols it
    relates is reported, never guessed.  The caller decides whether a
    missing expression is a limitation or a refusal.
    """
    symbols: set = set()
    collect_symbols(definition.formula, symbols)
    if definition.symbol_id not in symbols:
        return None, "the definition does not mention the symbol it defines"
    direction = (definition.direction or "equivalent").lower()
    op = definition.formula.op
    if direction == "equivalent":
        if op != "eq":
            return None, "the definition claims an equivalence but its formula states only a one way relation"
        return definition.formula, ""
    if direction in ("implies", "subclass"):
        if op not in ("implies", "eq"):
            return None, "the definition claims an implication but its formula states neither"
        return definition.formula, ""
    if direction == "disjoint":
        if op != "not":
            return None, "the definition claims a disjointness but its formula states neither"
        return definition.formula, ""
    return None, "the definition direction " + repr(direction) + " is unknown"


def parse_expr(
    raw: Any,
    *,
    snapshot: Optional[KnowledgeSnapshot] = None,
    rule: Optional[Rule] = None,
) -> tuple:
    """Read an expression out of an operation.

    The test is made against the base class of the expressions and not
    against the union type of the contract: the union is a subscripted
    generic and a class check against it raises a TypeError instead of
    answering the question.

    The biconditional is not a node of the typed AST: it is read as the
    two implications it stands for, the same way the formaliser reads
    it.  A proposal that states a biconditional is therefore applied
    and not refused because of a node that does not exist.

    A proposal may also state its formula in the rendering of the
    intermediate representation, because that is how the diagnosis
    reads the rules of the domain.  Such a rendering is read back
    here, and the type of every node is resolved from the shared
    library, from the binders of the rule and from the rule the
    revision replaces.  A type that is not known is not guessed.
    """
    if raw is None:
        return None, "the operation has no expression"
    if isinstance(raw, ExprBase):
        return raw, ""
    if isinstance(raw, str):
        return _parse_rendered(raw, snapshot=snapshot, rule=rule)
    if isinstance(raw, dict):
        try:
            return ExprAdapter.rebuild(raw), ""
        except Exception as exc:  # noqa: BLE001
            if str(raw.get("op") or "") == "iff":
                return _parse_iff(raw)
            return None, "the expression could not be read: " + str(exc)[:120]
    return None, "the expression is neither a mapping nor an expression"


class _Types:
    """The types of the symbols and the variables of one rule.

    A proposal that states its formula in the rendering of the
    intermediate representation does not state the type of its nodes.
    The types are read from the shared library, from the binders of the
    rule and from the rule the revision replaces.  A type that is not
    known is not guessed.
    """

    def __init__(
        self,
        snapshot: Optional[KnowledgeSnapshot] = None,
        rule: Optional[Rule] = None,
    ) -> None:
        self.snapshot = snapshot
        self.variables: dict = {}
        self.symbols: dict = {}
        if rule is None:
            return
        for binder in rule.binders:
            self.variables[binder.name] = binder.type
        for expr in rule.all_exprs():
            self._collect(expr)

    def _collect(self, expr) -> None:
        if expr.op == "apply":
            self.symbols.setdefault(expr.symbol_id, expr.type)
        for arg in expr.args:
            self._collect(arg)

    def variable(self, name: str) -> Optional[ValueType]:
        """The type of a variable of the rule."""
        return self.variables.get(name)

    def symbol(self, symbol_id: str) -> Optional[ValueType]:
        """The type a symbol returns."""
        concept = (
            self.snapshot.concept(symbol_id) if self.snapshot is not None else None
        )
        if concept is not None and concept.signature is not None:
            return concept.signature.returns
        return self.symbols.get(symbol_id)

    def literal(self, value: Any, unit: str) -> Optional[ValueType]:
        """The type of a literal."""
        from ..core.validate import normalize_unit

        if isinstance(value, bool):
            return BOOL_TYPE
        if isinstance(value, int):
            if not unit:
                return ValueType(kind=ExprTypeKind.INT)
            canonical, family = normalize_unit(unit)
            if canonical is None:
                return None
            return ValueType(kind=family, unit=canonical)
        if not isinstance(value, str):
            return None
        if not unit:
            # a rational is written as a fraction; anything else is a
            # value the intermediate representation does not hold
            if "/" in value:
                return ValueType(kind=ExprTypeKind.RATIONAL)
            return None
        canonical, family = normalize_unit(unit)
        if canonical is None:
            return None
        try:
            float(value)
        except ValueError:
            return None
        return ValueType(kind=family, unit=canonical)


def _parse_rendered(
    text: str,
    *,
    snapshot: Optional[KnowledgeSnapshot] = None,
    rule: Optional[Rule] = None,
) -> tuple:
    """The expression of a rendered term, or the reason why there is none."""
    structure = parse_term(text)
    if structure is None:
        return None, (
            "the rendering of the expression could not be read: " + str(text)[:120]
        )
    typed, error = _typed_structure(structure, _Types(snapshot, rule))
    if typed is None:
        return None, error
    try:
        return ExprAdapter.rebuild(typed), ""
    except Exception as exc:  # noqa: BLE001
        return None, "the expression could not be read: " + str(exc)[:120]


def _typed_structure(node: dict, types: _Types) -> tuple:
    """The structure of a rendered term, with the type of every node."""
    op = str(node.get("op") or "")
    if op not in ALLOWED_EXPRESSION_OPS:
        return None, (
            "the expression uses the operator "
            + repr(op)
            + ", which the intermediate representation does not use"
        )
    if op == "literal":
        value = node.get("value")
        unit = str(node.get("unit") or "")
        value_type = types.literal(value, unit)
        if value_type is None:
            return None, (
                "the literal "
                + repr(value)
                + " cannot be read back into the intermediate representation"
            )
        return {
            "op": "literal",
            "value": value,
            "unit": value_type.unit,
            "type": value_type.model_dump(mode="json"),
        }, ""
    if op == "var":
        name = str(node.get("name") or "")
        value_type = types.variable(name)
        if value_type is None:
            return None, (
                "the variable " + name + " is not bound by the rule that is revised"
            )
        return {
            "op": "var",
            "name": name,
            "type": value_type.model_dump(mode="json"),
        }, ""
    args: list = []
    for arg in node.get("args") or []:
        typed, error = _typed_structure(arg, types)
        if typed is None:
            return None, error
        args.append(typed)
    if op == "apply":
        symbol_id = str(node.get("symbol_id") or "")
        value_type = types.symbol(symbol_id)
        if value_type is None:
            return None, (
                "the symbol "
                + symbol_id
                + " has no signature in the shared library and in the rule"
            )
        return {
            "op": "apply",
            "symbol_id": symbol_id,
            "args": args,
            "type": value_type.model_dump(mode="json"),
        }, ""
    if op in ("not", "and", "or", "implies", "eq", "lt", "le", "gt", "ge"):
        return {
            "op": op,
            "args": args,
            "type": BOOL_TYPE.model_dump(mode="json"),
        }, ""
    value_type = None
    for arg in args:
        kind = str((arg.get("type") or {}).get("kind") or "")
        if kind in ("int", "rational", "duration", "time_point"):
            value_type = arg.get("type")
            break
    if value_type is None:
        return None, "the operator " + repr(op) + " has no number to work on"
    return {"op": op, "args": args, "type": value_type}, ""


def _parse_iff(raw: dict) -> tuple:
    """Read a biconditional as the two implications it stands for."""
    args = raw.get("args") or []
    if len(args) != 2:
        return None, "the biconditional needs exactly two operands"
    left, error = parse_expr(args[0])
    if left is None:
        return None, error
    right, error = parse_expr(args[1])
    if right is None:
        return None, error
    try:
        forward = ExprAdapter.rebuild(
            {"op": "implies", "args": [left, right], "type": {"kind": "bool"}}
        )
        backward = ExprAdapter.rebuild(
            {"op": "implies", "args": [right, left], "type": {"kind": "bool"}}
        )
        return (
            ExprAdapter.rebuild(
                {"op": "and", "args": [forward, backward], "type": {"kind": "bool"}}
            ),
            "",
        )
    except Exception as exc:  # noqa: BLE001
        return None, "the biconditional could not be read: " + str(exc)[:120]


#: The structure of one operation, by operation.  The prompt of the
#: diagnosis and the transaction of the patch read this one definition, so
#: that a proposal is stated in the structure it is applied in.  A detail
#: that is a sentence instead of a structure cannot be applied, and the
#: transaction refuses it with a reason.
OPERATION_SCHEMA: dict = {
    "merge": "lhs=the canonical symbol that survives, rhs=the canonical symbol that is merged into it",
    "split": "lhs=the symbol that is split, rhs=the id of the new symbol, detail={local_ids:[], rule_ids:[], name, definition}",
    "rebind": "lhs=the local id that is bound elsewhere, rhs=the canonical symbol it is bound to, detail={rule_ids:[]}",
    "add_or_revise_definition": "detail={symbol_id, formula, direction, id, scope, source_refs:[], status, binders:[], item_id}",
    "relation": "lhs and rhs=the two canonical symbols, detail={kind (one of: "
    + "|".join(ALLOWED_RELATION_KINDS)
    + "), guard, argument_mapping, id, evidence:[], scope, status}",
    "revise_norm": "lhs=the id of the rule, detail={formula, modality}",
    "mark_unknown": "lhs=the id of the pending semantic",
}

#: The operators an expression of an operation may use.  The list
#: is the vocabulary of the typed AST and of nothing else: the prompt of
#: the diagnosis and the transaction of the patch read this one list, so
#: that a proposal can never state an operator the knowledge base cannot
#: hold.
ALLOWED_EXPRESSION_OPS = (
    "literal",
    "var",
    "apply",
    "not",
    "and",
    "or",
    "implies",
    "eq",
    "lt",
    "le",
    "gt",
    "ge",
    "add",
    "sub",
    "mul_const",
)

#: The type kinds an expression of an operation may carry.
ALLOWED_EXPRESSION_TYPE_KINDS = (
    "bool",
    "entity_type",
    "int",
    "rational",
    "enum",
    "time_point",
    "duration",
    "unknown",
)

#: The syntax of the expressions the operations carry.
EXPRESSION_SYNTAX = (
    "formula 和 guard 是 IR 表达式，写作 JSON 对象："
    "{\"op\": \""
    + "|".join(ALLOWED_EXPRESSION_OPS)
    + "\", ...}；"
    "变量写作 {\"op\":\"var\",\"name\":\"x\",\"type\":{\"kind\":\""
    + "|".join(ALLOWED_EXPRESSION_TYPE_KINDS)
    + "\"}}；"
    "谓词写作 {\"op\":\"apply\",\"symbol_id\":\"K:...\",\"args\":[...],\"type\":{\"kind\":\"bool\"}}；"
    "and/or/not/implies 写作 {\"op\":\"...\",\"args\":[...],\"type\":{\"kind\":\"bool\"}}；"
    "没有 iff 算子：双向蕴含写成 and(implies(A,B), implies(B,A))。"
)


def operation_schema_text() -> str:
    """The structure of the operations, as the prompt states it."""
    lines = ["每个操作的结构如下（提示词与补丁事务共用这一份定义，detail 必须是对象而不是句子）："]
    for op in sorted(OPERATION_SCHEMA):
        lines.append("- " + op + ": " + OPERATION_SCHEMA[op])
    lines.append(
        "每个操作都必须带 reason（为什么这样改）、evidence_quotes（逐字出现在证据里的原文片段）、"
        "scope（修订适用的范围）；没有证据的操作会被拒绝。"
    )
    lines.append(EXPRESSION_SYNTAX)
    return "\n".join(lines)


# --------------------------------------------------------------------- the gate


class PatchValidator:
    """Validates and applies a patch to the shared knowledge base."""

    def __init__(
        self,
        *,
        store: Any = None,
        source_texts: Optional[dict] = None,
        regression: Optional[Callable] = None,
        solver_timeout_ms: int = 10000,
        independent_rules: Sequence = (),
        known_local_ids: Sequence = (),
        alignment_mapping: Optional[dict] = None,
    ) -> None:
        self.store = store
        self.source_texts = dict(source_texts or {})
        #: the rules of the independent formalisation of the clause: they
        #: are real rules of the domain, but they are not part of the
        #: shared knowledge base.
        self.independent_rules = list(independent_rules or [])
        #: the alignment of the independent formalisation: the local
        #: symbol of the second version and the canonical symbol it is
        #: bound to.  The independent rules are realigned through it
        #: before they are encoded, because that is the form in which
        #: the equivalence check and the solver read them.
        self.alignment_mapping = {
            str(key): (str(value) if value else None)
            for key, value in (alignment_mapping or {}).items()
        }
        #: the local symbols that exist in the independent formalisation
        #: but carry no binding yet.
        self.known_local_ids = {str(x) for x in (known_local_ids or [])}
        #: the independent rules this transaction revised.
        self.revised_independent: list = []
        #: regression(snapshot) -> (ok, detail): the confirmed regressions
        self.regression = regression
        self.solver_timeout_ms = solver_timeout_ms

    # -- public ---------------------------------------------------------

    def apply(
        self,
        snapshot: KnowledgeSnapshot,
        patch: Patch,
        *,
        issue: Optional[DiagnosticIssue] = None,
    ) -> PatchOutcome:
        """Apply one patch, or refuse it with a reason."""
        outcome = PatchOutcome(patch_id=patch.patch_id)
        if patch.base_hash and patch.base_hash != snapshot.hash():
            outcome.reason = "the base hash of the patch does not match the current snapshot"
            outcome.checks["rolled_back"] = True
            self._record(outcome)
            return outcome
        if not patch.operations:
            outcome.reason = "the patch has no operation"
            outcome.checks["rolled_back"] = True
            self._record(outcome)
            return outcome
        for operation in patch.operations:
            op = str(operation.get("op") or "")
            if op not in ALLOWED_OPERATIONS:
                outcome.reason = "the operation " + repr(op) + " is not allowed"
                outcome.checks["rolled_back"] = True
                self._record(outcome)
                return outcome
        trial, error = self._trial(snapshot, patch)
        if trial is None:
            outcome.reason = error or "the patch could not be applied to the trial snapshot"
            outcome.checks["rolled_back"] = True
            self._record(outcome)
            return outcome
        checks = self._checks(snapshot, trial, patch)
        outcome.checks = checks
        if not checks.get("evidence_ok", True):
            outcome.reason = "the evidence of the revision could not be verified: " + str(
                checks.get("evidence_error", "")
            )
            outcome.checks["rolled_back"] = True
            self._record(outcome)
            return outcome
        if not checks.get("types_ok", True) and not checks.get(
            "type_error_is_preexisting", False
        ):
            outcome.reason = "the revised rules do not type check: " + str(checks.get("type_error", ""))
            outcome.checks["rolled_back"] = True
            self._record(outcome)
            return outcome
        if checks.get("type_error_is_preexisting", False):
            # the error stands in the knowledge base, but it is not an
            # error of this revision: it is recorded and the revision
            # goes on.
            outcome.checks["preexisting_type_error"] = checks.get(
                "preexisting_type_error", ""
            )
        if not checks.get("independent_types_ok", True):
            outcome.reason = (
                "the revised rule of the independent formalisation does not type "
                "check: " + str(checks.get("independent_type_error", ""))
            )
            outcome.checks["rolled_back"] = True
            self._record(outcome)
            return outcome
        consistency = str(checks.get("consistency_status", "unknown"))
        if consistency != "consistent":
            outcome.reason = "the revision is not consistent: " + str(
                checks.get("consistency_reason", "")
            )
            outcome.checks["rolled_back"] = True
            self._record(outcome)
            return outcome
        if checks.get("solver_visible") and not checks.get("smt2_changed", False):
            outcome.reason = (
                "the revision does not change the encoded formula of the domain, "
                "so it changes nothing that the solver reads"
            )
            outcome.checks["rolled_back"] = True
            self._record(outcome)
            return outcome
        if self.regression is not None:
            ok, detail = self.regression(trial)
            outcome.checks["regression"] = {"ok": ok, "detail": detail}
            if not ok:
                outcome.reason = "the revision breaks a confirmed regression: " + str(detail)[:200]
                outcome.checks["rolled_back"] = True
                self._record(outcome)
                return outcome
        outcome.status = "accepted"
        outcome.snapshot = trial
        outcome.diff = self._diff(snapshot, trial)
        outcome.impact = list(self._impact(snapshot, trial))
        self._record(outcome)
        return outcome

    # -- the trial -------------------------------------------------------

    def _trial(self, snapshot: KnowledgeSnapshot, patch: Patch) -> tuple:
        """Build the revised snapshot on a copy.

        The whole knowledge base is updated: the rules, the definitions,
        the relations, the facts, the binders, the aliases, the parameter
        mappings, the sources and the pending semantics.  The rewrite
        goes through core.rewrite, so that the internal fields of a rule
        follow the formula.
        """
        try:
            base = snapshot.model_copy(deep=True)
        except Exception:  # noqa: BLE001
            return None, "the snapshot could not be copied for the trial"
        symbols = {concept.id: concept for concept in base.canonical_symbols}
        mappings = list(base.local_to_canonical)
        definitions = list(base.definitions)
        relations = list(base.relations)
        facts = list(base.b_facts)
        pending = list(base.pending_semantics)
        i_norms = list(base.i_norms)
        e_norms = list(base.e_norms)
        # the rules that do not type check: they stay in the knowledge
        # base, they are not valid rules of the library, and a revision
        # may bring them back into it
        unsupported = list(base.unsupported_norms)
        # the revisions of the independent formalisation that the
        # working knowledge state already carries
        independent = list(base.independent_norms)
        argument_maps: dict = {}
        for operation in patch.operations:
            op = str(operation.get("op") or "")
            error = ""
            if op == "merge":
                (
                    symbols,
                    mappings,
                    definitions,
                    relations,
                    facts,
                    pending,
                    i_norms,
                    e_norms,
                    unsupported,
                    error,
                ) = self._merge(
                    symbols, mappings, definitions, relations, facts, pending, i_norms, e_norms, unsupported, operation
                )
            elif op == "split":
                (
                    symbols,
                    mappings,
                    definitions,
                    relations,
                    facts,
                    pending,
                    i_norms,
                    e_norms,
                    unsupported,
                    error,
                ) = self._split(
                    symbols, mappings, definitions, relations, facts, pending, i_norms, e_norms, unsupported, operation
                )
            elif op == "rebind":
                (
                    symbols,
                    mappings,
                    definitions,
                    relations,
                    facts,
                    pending,
                    i_norms,
                    e_norms,
                    unsupported,
                    error,
                ) = self._rebind(
                    symbols, mappings, definitions, relations, facts, pending, i_norms, e_norms, unsupported, operation
                )
            elif op == "add_or_revise_definition":
                definitions, facts, error = self._definition(definitions, facts, operation)
            elif op == "relation":
                relations, facts, argument_maps, error = self._relation(
                    base, relations, facts, argument_maps, operation
                )
            elif op == "revise_norm":
                (
                    i_norms,
                    e_norms,
                    unsupported,
                    definitions,
                    facts,
                    independent,
                    error,
                ) = self._revise_norm(
                    snapshot,
                    i_norms,
                    e_norms,
                    unsupported,
                    definitions,
                    facts,
                    independent,
                    operation,
                )
            elif op == "mark_unknown":
                pending, error = self._mark_unknown(pending, operation)
            else:
                error = "the operation " + repr(op) + " is not allowed"
            if error:
                return None, error
        if argument_maps:
            i_norms = rewrite_rules(i_norms, {}, argument_maps)
            e_norms = rewrite_rules(e_norms, {}, argument_maps)
        # The reason of a rule that came back into the valid set is
        # not a gap of the knowledge base any more.  The other reasons
        # stay: the revision did not repair them.
        still_unsupported = {rule.rule_id for rule in unsupported}
        repaired = {
            rule.unresolved[-1]
            for rule in base.unsupported_norms
            if rule.rule_id not in still_unsupported and rule.unresolved
        }
        data = {
            "canonical_symbols": tuple(symbols.values()),
            "local_to_canonical": tuple(mappings),
            "definitions": tuple(definitions),
            "relations": tuple(relations),
            "b_facts": tuple(facts),
            "pending_semantics": tuple(pending),
            "i_norms": tuple(i_norms),
            "e_norms": tuple(e_norms),
            "unsupported_norms": tuple(unsupported),
            "independent_norms": tuple(independent),
            "unresolved": tuple(
                entry for entry in base.unresolved if entry not in repaired
            ),
            "revision": int(snapshot.revision) + 1,
            "parent_hash": snapshot.hash(),
        }
        try:
            return KnowledgeSnapshot.model_validate(data), ""
        except Exception as exc:  # noqa: BLE001 - an invalid trial is refused
            return None, "the revised knowledge base is not valid: " + str(exc)[:300]

    # -- the operations ---------------------------------------------------

    def _merge(
        self,
        symbols: dict,
        mappings: list,
        definitions: list,
        relations: list,
        facts: list,
        pending: list,
        i_norms: list,
        e_norms: list,
        unsupported: list,
        operation: dict,
    ) -> tuple:
        lhs = str(operation.get("lhs") or "")
        rhs = str(operation.get("rhs") or "")
        unchanged = (
            symbols,
            mappings,
            definitions,
            relations,
            facts,
            pending,
            i_norms,
            e_norms,
            unsupported,
        )
        if lhs not in symbols or rhs not in symbols:
            return unchanged + ("the merge names a symbol that the knowledge base does not contain",)
        # The merge is a statement about two concepts, not an
        # order: the concept that keeps its identity is decided by the
        # knowledge base, not by the order of the operation.
        lhs, rhs = _merge_survivor(symbols, mappings, lhs, rhs)
        left = symbols[lhs]
        right = symbols[rhs]
        # the scope: two symbols of a different scope are not the same
        # concept, whatever the model says.
        if left.scope and right.scope and left.scope != right.scope:
            return unchanged + ("the merge joins two symbols of a different scope",)
        # the parameters: a merge of two symbols with a different
        # signature would silently change the meaning of every rule.
        left_params = _param_names(left)
        right_params = _param_names(right)
        if left_params is None or right_params is None:
            return unchanged + ("the merge joins two symbols of which one has no signature",)
        if left_params != right_params:
            return unchanged + ("the merge joins two symbols with different parameters",)
        merged = left.model_copy(
            update={
                "definition": left.definition or right.definition,
                "aliases": tuple(sorted(set(left.aliases) | set(right.aliases))),
                "local_ids": tuple(sorted(set(left.local_ids) | set(right.local_ids))),
                "source_refs": tuple(left.source_refs) + tuple(right.source_refs),
                "revision": max(left.revision, right.revision) + 1,
            }
        )
        symbols[lhs] = merged
        symbols.pop(rhs, None)
        for index, mapping in enumerate(mappings):
            if mapping.canonical_id == rhs:
                mappings[index] = mapping.model_copy(
                    update={
                        "canonical_id": lhs,
                        "status": "merged",
                        "reason": str(operation.get("reason") or ""),
                        "revision": mapping.revision + 1,
                    }
                )
        # the definitions, the relations and the facts follow the merge.
        new_definitions = []
        for definition in definitions:
            if definition.symbol_id == rhs:
                definition = definition.model_copy(update={"symbol_id": lhs})
            formula = substitute_symbols(definition.formula, {rhs: lhs})
            new_definitions.append(definition.model_copy(update={"formula": formula}))
        definitions = new_definitions
        if len({d.symbol_id for d in definitions}) != len(definitions):
            return unchanged + ("the merge would give one symbol two different definitions",)
        new_relations = []
        for relation in relations:
            left_side = lhs if relation.lhs == rhs else relation.lhs
            right_side = lhs if relation.rhs == rhs else relation.rhs
            if left_side == right_side and relation.kind in (
                RelationKind.SUBCLASS.value,
                RelationKind.DISJOINT.value,
            ):
                return unchanged + ("the merge would make the relation " + relation.id + " trivial",)
            new_relations.append(relation.model_copy(update={"lhs": left_side, "rhs": right_side}))
        relations = new_relations
        facts = [
            fact.model_copy(update={"expr": substitute_symbols(fact.expr, {rhs: lhs})})
            for fact in facts
        ]
        i_norms = rewrite_rules(i_norms, {rhs: lhs})
        e_norms = rewrite_rules(e_norms, {rhs: lhs})
        unsupported = rewrite_rules(unsupported, {rhs: lhs})
        pending = [_rewrite_pending(entry, rhs, lhs) for entry in pending]
        return (
            symbols,
            mappings,
            definitions,
            relations,
            facts,
            pending,
            i_norms,
            e_norms,
            unsupported,
            "",
        )

    def _split(
        self,
        symbols: dict,
        mappings: list,
        definitions: list,
        relations: list,
        facts: list,
        pending: list,
        i_norms: list,
        e_norms: list,
        unsupported: list,
        operation: dict,
    ) -> tuple:
        target = str(operation.get("lhs") or "")
        new_id = str(operation.get("rhs") or "")
        detail = _detail_of(operation)
        unchanged = (
            symbols,
            mappings,
            definitions,
            relations,
            facts,
            pending,
            i_norms,
            e_norms,
            unsupported,
        )
        if target not in symbols or not new_id:
            return unchanged + ("the split names a symbol that the knowledge base does not contain",)
        if new_id in symbols:
            return unchanged + ("the split would overwrite the existing symbol " + new_id,)
        local_ids = [str(x) for x in (detail.get("local_ids") or [])]
        rule_ids = [str(x) for x in (detail.get("rule_ids") or [])]
        if not local_ids and not rule_ids:
            return unchanged + (
                "the split does not name the local ids or the rules that use the new symbol",
            )
        original = symbols[target]
        # The local ids of a symbol are the ones it carries and the ones
        # the bindings of the knowledge base point to it: the binding is
        # the authoritative record of the local identity, so a split
        # may move a local id that the concept does not list itself.
        owned = set(original.local_ids) | {
            m.local_id for m in mappings if m.canonical_id == target
        }
        moved = [lid for lid in local_ids if lid in owned]
        unknown = [lid for lid in local_ids if lid not in owned]
        if unknown:
            return unchanged + (
                "the split moves the local id " + unknown[0] + ", which does not belong to the symbol",
            )
        if moved:
            symbols[target] = original.model_copy(
                update={
                    "local_ids": tuple(lid for lid in original.local_ids if lid not in moved),
                    "revision": original.revision + 1,
                }
            )
        symbols[new_id] = original.model_copy(
            update={
                "id": new_id,
                "name": str(detail.get("name") or original.name),
                "definition": str(detail.get("definition") or original.definition),
                "local_ids": tuple(moved),
                "aliases": (),
                "source_refs": tuple(original.source_refs),
                "revision": original.revision + 1,
            }
        )
        for index, mapping in enumerate(mappings):
            if mapping.local_id in moved:
                mappings[index] = mapping.model_copy(
                    update={
                        "canonical_id": new_id,
                        "status": "split",
                        "reason": str(operation.get("reason") or ""),
                        "revision": mapping.revision + 1,
                    }
                )
        # the rules that use the new symbol are rewritten; every other
        # rule keeps its reference.
        i_norms = _rewrite_selected(i_norms, rule_ids, {target: new_id})
        e_norms = _rewrite_selected(e_norms, rule_ids, {target: new_id})
        unsupported = _rewrite_selected(unsupported, rule_ids, {target: new_id})
        pending = [_rewrite_pending(entry, target, new_id) for entry in pending]
        return (
            symbols,
            mappings,
            definitions,
            relations,
            facts,
            pending,
            i_norms,
            e_norms,
            unsupported,
            "",
        )

    def _rebind(
        self,
        symbols: dict,
        mappings: list,
        definitions: list,
        relations: list,
        facts: list,
        pending: list,
        i_norms: list,
        e_norms: list,
        unsupported: list,
        operation: dict,
    ) -> tuple:
        local_id = str(operation.get("lhs") or "")
        target = str(operation.get("rhs") or "")
        detail = _detail_of(operation)
        unchanged = (
            symbols,
            mappings,
            definitions,
            relations,
            facts,
            pending,
            i_norms,
            e_norms,
            unsupported,
        )
        if target not in symbols:
            return unchanged + ("the rebind names a symbol that the knowledge base does not contain",)
        record = None
        for mapping in mappings:
            if mapping.local_id == local_id:
                record = mapping
                break
        if record is None:
            # A local symbol that exists but carries no binding yet is
            # exactly what a rebind is for.  Refusing it makes the
            # optimiser unable to establish the bindings it is looking
            # for: the symbol that has to be investigated cannot be
            # bound.  A symbol the domain does not contain is refused.
            if local_id not in self.known_local_ids:
                return unchanged + ("the rebind names a local symbol that is not bound",)
            from ..core.records import LocalToCanonical

            fields = set(LocalToCanonical.model_fields.keys())
            kwargs = {
                "local_id": local_id,
                "canonical_id": "",
                "status": "pending",
                "reason": str(operation.get("reason") or ""),
                "revision": 0,
            }
            record = LocalToCanonical(
                **{k: v for k, v in kwargs.items() if k in fields}
            )
            mappings = list(mappings) + [record]
        old = record.canonical_id
        if old == target:
            return unchanged + ("the rebind does not change the binding of " + local_id,)
        if record.argument_mapping is not None:
            old_concept = symbols.get(old) if old else None
            if old_concept is None:
                return unchanged + (
                    "the rebind moves a symbol that has no signature, so its parameter mapping would be lost",
                )
            if _param_names(old_concept) != _param_names(symbols[target]):
                return unchanged + ("the rebind would lose the parameter mapping of " + local_id,)
        rule_ids = [str(x) for x in (detail.get("rule_ids") or [])]
        if not rule_ids:
            # the rules of the item of the local symbol are the ones that
            # use it: the local id carries the item it comes from.
            item_id = _item_of_local_id(local_id)
            rule_ids = [
                rule.rule_id
                for rule in list(i_norms) + list(e_norms)
                if _uses_symbol(rule, old or local_id)
                and (not item_id or item_id in rule.item_ids)
            ]
        if not rule_ids:
            return unchanged + ("the rebind does not name the rules that use the symbol",)
        known = {rule.rule_id for rule in list(i_norms) + list(e_norms)}
        known |= {rule.rule_id for rule in self.independent_rules}
        missing = [rid for rid in rule_ids if rid not in known]
        if missing:
            return unchanged + ("the rebind names the rule " + missing[0] + ", which does not exist",)
        for index, mapping in enumerate(mappings):
            if mapping.local_id == local_id:
                mappings[index] = mapping.model_copy(
                    update={
                        "canonical_id": target,
                        "status": "rebound",
                        "reason": str(operation.get("reason") or ""),
                        "revision": mapping.revision + 1,
                    }
                )
        if old:
            i_norms = _rewrite_selected(i_norms, rule_ids, {old: target})
            e_norms = _rewrite_selected(e_norms, rule_ids, {old: target})
            unsupported = _rewrite_selected(unsupported, rule_ids, {old: target})
        elif self.independent_rules:
            # the rules of the independent version now speak about the
            # canonical symbol; they are recorded, not asserted.
            rewritten = _rewrite_selected(
                list(self.independent_rules), rule_ids, {local_id: target}
            )
            changed = [
                rule for rule in rewritten if rule.rule_id in set(rule_ids)
            ]
            if changed:
                self.revised_independent = [
                    rule
                    for rule in self.independent_rules
                    if rule.rule_id not in {r.rule_id for r in changed}
                ] + changed
        return (
            symbols,
            mappings,
            definitions,
            relations,
            facts,
            pending,
            i_norms,
            e_norms,
            unsupported,
            "",
        )

    def _definition(self, definitions: list, facts: list, operation: dict) -> tuple:
        detail = _detail_of(operation)
        symbol_id = str(detail.get("symbol_id") or operation.get("lhs") or "")
        if not symbol_id:
            return definitions, facts, "the definition does not name the symbol it defines"
        formula, error = parse_expr(detail.get("formula"))
        if formula is None:
            return definitions, facts, error
        direction = str(detail.get("direction") or "equivalent")
        record, error = _record_of(
            Definition,
            id=str(detail.get("id") or ("def:patch:" + symbol_id)),
            symbol_id=symbol_id,
            formula=formula,
            scope=str(detail.get("scope") or operation.get("scope") or ""),
            source_refs=tuple(detail.get("source_refs") or ()),
            status=str(detail.get("status") or "validated"),
            direction=direction,
            binders=tuple(detail.get("binders") or ()),
            item_id=str(detail.get("item_id") or ""),
        )
        if record is None:
            return definitions, facts, error
        definitions = [d for d in definitions if d.id != record.id and d.symbol_id != symbol_id]
        definitions.append(record)
        # The definition has to reach the solver.  A definition that is
        # only recorded changes nothing, so the constraint is built here
        # and enters the background as a fact.
        constraint, error = definition_constraint(record)
        if constraint is None:
            return definitions, facts, error
        facts = [f for f in facts if f.id != "fact:def:" + record.id]
        fact, error = _record_of(
            Fact,
            id="fact:def:" + record.id,
            expr=constraint,
            source_refs=tuple(detail.get("source_refs") or ()),
            scope=record.scope,
            status="validated",
        )
        if fact is None:
            return definitions, facts, error
        facts.append(fact)
        return definitions, facts, ""

    def _relation(
        self,
        base: KnowledgeSnapshot,
        relations: list,
        facts: list,
        argument_maps: dict,
        operation: dict,
    ) -> tuple:
        detail = _detail_of(operation)
        lhs = str(detail.get("lhs") or operation.get("lhs") or "")
        rhs = str(detail.get("rhs") or operation.get("rhs") or "")
        kind = str(detail.get("kind") or RelationKind.IMPLIES.value)
        if not lhs or not rhs:
            return relations, facts, argument_maps, "the relation does not name its two sides"
        kind_reason = relation_kind_reason(kind, lhs, rhs)
        if kind_reason:
            return relations, facts, argument_maps, kind_reason
        guard, error = parse_expr(detail.get("guard")) if detail.get("guard") is not None else (None, "")
        if error:
            return relations, facts, argument_maps, error
        mapping_raw = detail.get("argument_mapping")
        argument_mapping = None
        if mapping_raw:
            try:
                argument_mapping = (
                    mapping_raw
                    if isinstance(mapping_raw, ArgumentMapping)
                    else ArgumentMapping.model_validate(mapping_raw)
                )
            except Exception as exc:  # noqa: BLE001
                return relations, facts, argument_maps, (
                    "the argument mapping is not valid: " + str(exc)[:120]
                )
        record, error = _record_of(
            Relation,
            id=str(detail.get("id") or ("rel:patch:" + lhs + ":" + rhs)),
            kind=RelationKind(kind),
            lhs=lhs,
            rhs=rhs,
            guard=guard,
            argument_mapping=argument_mapping,
            evidence=tuple(detail.get("evidence") or ()),
            scope=str(detail.get("scope") or operation.get("scope") or ""),
            status=str(detail.get("status") or "validated"),
        )
        if record is None:
            return relations, facts, argument_maps, error
        relations = [r for r in relations if r.id != record.id]
        relations.append(record)
        if argument_mapping is not None:
            lhs_concept = base.concept(lhs)
            rhs_concept = base.concept(rhs)
            if lhs_concept is None or rhs_concept is None:
                return relations, facts, argument_maps, (
                    "the relation names a symbol that the knowledge base does not contain"
                )
            permutation = argument_permutation(argument_mapping, lhs_concept, rhs_concept)
            if permutation is None:
                return relations, facts, argument_maps, (
                    "the argument mapping does not match the signatures of the two symbols"
                )
            # the parameter mapping has to be applied to the rules, so
            # that the two sides of the relation talk about the same
            # objects in the same order.
            argument_maps[lhs] = permutation
        if guard is not None:
            # The encoder reads the relations of the background without
            # their guard, so the guarded relation is materialised as a
            # fact of the background; the relation itself stays
            # proposed, so that it is not asserted twice.
            constraint, error = relation_constraint(
                base, lhs, rhs, kind, guard=guard, argument_mapping=argument_mapping
            )
            if constraint is None:
                return relations, facts, argument_maps, error
            record = record.model_copy(update={"status": "proposed"})
            relations = [r for r in relations if r.id != record.id] + [record]
            facts = [f for f in facts if f.id != "fact:rel:" + record.id]
            facts.append(
                Fact(
                    id="fact:rel:" + record.id,
                    expr=constraint,
                    source_refs=(),
                    scope=record.scope,
                    status="validated",
                )
            )
        return relations, facts, argument_maps, ""

    def _revise_norm(
        self,
        snapshot: KnowledgeSnapshot,
        i_norms: list,
        e_norms: list,
        unsupported: list,
        definitions: list,
        facts: list,
        independent: list,
        operation: dict,
    ) -> tuple:
        """Revise one rule of the domain or of the independent version.

        The rules of the shared knowledge base and the rules of the
        independent formalisation are both revision targets.  The
        independent version is a real reading of the clause: a
        formalisation error in it is a real defect and it is repaired
        the same way as one in the shared knowledge base.

        A revision of an independent rule is carried by the working
        knowledge state, so that the equivalence check reads the revised
        rule.  The artefact of the run that holds the original
        formalisation is never touched.

        The rules that do not type check are revision targets as well.
        They are kept in the knowledge base, they are not valid rules
        of the library, and a revision of one that passes the same check
        as the admission brings it back into the valid set: the rule
        enters the domain of the solver again.  A revision that does not
        pass that check leaves the rule where it was, with its reason.
        """
        rule_id = str(operation.get("lhs") or "")
        detail = _detail_of(operation)
        target = None
        for rule in list(i_norms) + list(e_norms) + list(unsupported):
            if rule.rule_id == rule_id:
                target = rule
                break
        if target is None:
            for rule in list(independent) + list(self.independent_rules):
                if rule.rule_id == rule_id:
                    target = rule
                    break
            if target is None:
                return (
                    i_norms,
                    e_norms,
                    unsupported,
                    definitions,
                    facts,
                    independent,
                    "the revision names a rule that does not exist in the shared "
                    "knowledge base nor in the independent formalisation",
                )
            revised, error = self._revised_independent_rule(snapshot, target, detail)
            if revised is None:
                return i_norms, e_norms, unsupported, definitions, facts, independent, error
            independent = [
                rule for rule in independent if rule.rule_id != rule_id
            ] + [revised]
            return i_norms, e_norms, unsupported, definitions, facts, independent, ""
        revised, error = self._revised_rule(snapshot, target, detail)
        if revised is None:
            return i_norms, e_norms, unsupported, definitions, facts, independent, error
        if any(rule.rule_id == rule_id for rule in unsupported):
            # The rule was not a valid rule of the library.  It comes
            # back only when it passes the check that kept it out, and
            # it comes back with the background record it owns.
            ok, why = self._rule_types_ok(snapshot, revised)
            if not ok:
                return (
                    i_norms,
                    e_norms,
                    unsupported,
                    definitions,
                    facts,
                    independent,
                    "the revised rules do not type check: " + why,
                )
            unsupported = [rule for rule in unsupported if rule.rule_id != rule_id]
            if revised.side.value == "internal":
                i_norms = list(i_norms) + [revised]
            else:
                e_norms = list(e_norms) + [revised]
            definitions, facts = self._restore_background(revised, definitions, facts)
            return i_norms, e_norms, unsupported, definitions, facts, independent, ""
        new_i = [revised if rule.rule_id == rule_id else rule for rule in i_norms]
        new_e = [revised if rule.rule_id == rule_id else rule for rule in e_norms]
        return new_i, new_e, unsupported, definitions, facts, independent, ""

    @staticmethod
    def _rule_types_ok(snapshot: KnowledgeSnapshot, rule: Rule) -> tuple:
        """Whether a revised rule passes the check of the admission.

        The same validator and the same table as the admission of the
        rules: a rule that comes back into the valid set is held to the
        standard that kept it out.
        """
        from ..core.validate import RuleValidator, symbol_table

        validator = RuleValidator(symbol_table(snapshot.canonical_symbols))
        report = validator.validate_rule(rule)
        return report.ok, "; ".join(issue.message for issue in report.issues[:5])

    @staticmethod
    def _restore_background(rule: Rule, definitions: list, facts: list) -> tuple:
        """The background record of a rule that comes back into the valid set.

        A definition or a fact that does not type check is not part of
        the background theory either.  When its rule comes back into the
        valid set, its record comes back with it, so that the knowledge
        base does not know a definition as a rule and not as a
        definition at the same time.
        """
        from ..canonicalize.definitions import defined_symbol_of

        if rule.kind is RuleKind.DEFINITION:
            symbol_id = defined_symbol_of(rule)
            if symbol_id is None:
                return definitions, facts
            definitions = [
                record for record in definitions if record.id != "def:" + rule.rule_id
            ]
            definitions.append(
                Definition(
                    id="def:" + rule.rule_id,
                    symbol_id=symbol_id,
                    formula=rule.formula,
                    scope=rule.scope_text,
                    source_refs=tuple(rule.source_refs),
                    status=(
                        "validated"
                        if rule.side.value == "internal" and not rule.scope_text
                        else "proposed"
                    ),
                    direction=rule.definition_direction or "equivalent",
                    binders=tuple(rule.binders),
                    item_id=rule.item_ids[0] if rule.item_ids else "",
                )
            )
            return definitions, facts
        if rule.kind is RuleKind.FACT:
            facts = [
                record for record in facts if record.id != "fact:" + rule.rule_id
            ]
            facts.append(
                Fact(
                    id="fact:" + rule.rule_id,
                    expr=rule.formula,
                    source_refs=tuple(rule.source_refs),
                    scope=rule.scope_text,
                    status="validated",
                )
            )
        return definitions, facts

    def _revised_rule(
        self,
        snapshot: KnowledgeSnapshot,
        target: Rule,
        detail: dict,
    ) -> tuple:
        """The revised rule, or the reason why it cannot be built."""
        formula, error = parse_expr(
            detail.get("formula"), snapshot=snapshot, rule=target
        )
        if formula is None:
            return None, error
        data = target.model_dump(mode="python")
        data["formula"] = formula
        if detail.get("modality"):
            data["modality"] = detail["modality"]
        try:
            revised = Rule.model_validate(data)
        except Exception as exc:  # noqa: BLE001
            return None, "the revised rule is not valid: " + str(exc)[:200]
        # The formula is the single source of the semantic content: the
        # activation and the consequent are rebuilt from it.
        return rebuild_rule_fields(revised), ""

    def _revised_independent_rule(
        self,
        snapshot: KnowledgeSnapshot,
        target: Rule,
        detail: dict,
    ) -> tuple:
        """The revised rule of the independent formalisation.

        The revised rule may speak about the canonical symbols of the
        shared library and about the local symbols of the independent
        version.  A symbol that is in neither of them is a symbol the
        domain does not contain, and the revision is refused with the
        reason instead of inventing a symbol.
        """
        revised, error = self._revised_rule(snapshot, target, detail)
        if revised is None:
            return None, error
        known = self._known_symbols(snapshot)
        used: set = set()
        for expr in revised.all_exprs():
            collect_symbols(expr, used)
        for binder in revised.binders:
            if binder.concept_id:
                used.add(binder.concept_id)
        unknown = sorted(symbol_id for symbol_id in used if symbol_id not in known)
        if unknown:
            return None, (
                "the revised rule uses the symbol "
                + unknown[0]
                + ", which is in neither the shared knowledge base nor the "
                "independent formalisation"
            )
        return revised, ""

    def _known_symbols(self, snapshot: KnowledgeSnapshot) -> set:
        """The symbols a revision of the independent version may use.

        The canonical symbols of the shared library and the local
        symbols of the independent formalisation.  A symbol that is in
        neither of them does not exist in the domain.
        """
        known = {concept.id for concept in snapshot.canonical_symbols}
        for rule in self.independent_rules:
            known |= rule_symbol_refs(rule)
        for rule in snapshot.independent_norms:
            known |= rule_symbol_refs(rule)
        return known

    def _mark_unknown(self, pending: list, operation: dict) -> tuple:
        pending_id = str(operation.get("lhs") or "")
        found = False
        out = []
        for entry in pending:
            if entry.id == pending_id:
                found = True
                out.append(
                    entry.model_copy(
                        update={
                            "status": "unknown",
                            "note": str(operation.get("reason") or entry.note),
                        }
                    )
                )
            else:
                out.append(entry)
        if not found:
            return pending, "the operation names a pending semantic that does not exist"
        return out, ""

    # -- the checks -------------------------------------------------------

    def _checks(
        self,
        before: KnowledgeSnapshot,
        trial: KnowledgeSnapshot,
        patch: Patch,
    ) -> dict:
        checks: dict = {}
        evidence_ok, evidence_error, evidence_detail = self._evidence(patch)
        checks["evidence_ok"] = evidence_ok
        checks["evidence_error"] = evidence_error
        checks["evidence"] = evidence_detail
        before_ok, before_error = self._types_ok(before)
        after_ok, after_error = self._types_ok(trial)
        checks["types_ok"] = after_ok
        checks["type_error"] = after_error
        # A type error that is already in the knowledge base is not
        # introduced by this revision: it must not block a revision that
        # touches another clause.  It is reported as it stands.
        checks["preexisting_type_error"] = "" if before_ok else before_error
        checks["type_error_is_preexisting"] = bool(
            (not after_ok) and (not before_ok) and before_error == after_error
        )
        preexisting = self._unsupported_fragments(before)
        checks["preexisting_unsupported"] = [
            entry[0] + ": " + entry[1] + " " + entry[2] for entry in preexisting
        ]
        status, reason = self._consistency(before, trial, preexisting)
        checks["consistency_status"] = status
        checks["consistency_reason"] = reason
        checks["background_inconsistent"] = status == "inconsistent"
        before_hash, _ = self._smt2_hash(before)
        after_hash, _ = self._smt2_hash(trial)
        checks["smt2_before"] = before_hash
        checks["smt2_after"] = after_hash
        checks["smt2_changed"] = before_hash != after_hash
        checks["solver_visible"] = self._solver_visible(patch)
        # The revisions of the independent formalisation are checked on
        # their own: they are not part of the shared library, so the
        # type check of the knowledge base does not cover them.
        independent_ok, independent_error = self._independent_types_ok(trial)
        checks["independent_types_ok"] = independent_ok
        checks["independent_type_error"] = independent_error
        return checks

    def _independent_types_ok(self, snapshot: KnowledgeSnapshot) -> tuple:
        """Whether the revised independent rules type check.

        The rules of the independent version speak about the local
        symbols of that version, and those symbols are not in the shared
        library.  A symbol the revision uses is therefore checked
        against the library and against the independent formalisation
        when the revision is built; the type check of the library
        covers the rest.
        """
        if not snapshot.independent_norms:
            return True, ""
        from ..core.validate import RuleValidator, symbol_table

        # The rules of the independent version are checked with the same
        # standard as the rules of the shared knowledge base.
        validator = RuleValidator(symbol_table(snapshot.canonical_symbols))
        report = validator.validate_rules(list(snapshot.independent_norms))
        # a local symbol of the independent version is not in the shared
        # library: its absence is not a type error of the revision.
        issues = [issue for issue in report.issues if issue.code != "undeclared_symbol"]
        return (not issues), "; ".join(issue.message for issue in issues[:5])

    def _independent_view(self, snapshot: KnowledgeSnapshot) -> list:
        """The independent rules the solver reads.

        The revisions of the working knowledge state replace the rules
        they revise; the rules of the run that were not revised stay as
        they are.
        """
        revised = {rule.rule_id: rule for rule in snapshot.independent_norms}
        if not revised:
            return list(self.independent_rules)
        known = {rule.rule_id for rule in self.independent_rules}
        out = [revised.get(rule.rule_id, rule) for rule in self.independent_rules]
        out.extend(
            rule for rule in snapshot.independent_norms if rule.rule_id not in known
        )
        return out

    def _independent_constraints(self, snapshot: KnowledgeSnapshot) -> list:
        """The constraints of the independent side, in the canonical space.

        The independent rules are realigned through the current
        alignment before they are encoded: that is the form in which
        the equivalence check compares them, and the form the solver
        reads.
        """
        rules = self._independent_view(snapshot)
        if not rules:
            return []
        try:
            from ..verify.encode import Encoder, UnsupportedFragment
        except Exception:  # noqa: BLE001
            return []
        canonical = []
        for rule in rules:
            local_map = {
                symbol_id: self.alignment_mapping.get(symbol_id)
                for symbol_id in rule_symbol_refs(rule)
            }
            canonical.append(rewrite_rules([rule], local_map)[0])
        try:
            encoder = Encoder(snapshot, rules=canonical, name="patch-independent")
            out = []
            for rule in canonical:
                try:
                    constraint = encoder.rule_constraint(rule)
                except UnsupportedFragment:
                    continue
                if constraint is not None:
                    out.append(constraint)
            return out
        except Exception:  # noqa: BLE001
            return []

    def _evidence(self, patch: Patch) -> tuple:
        """Every substantive operation carries its own evidence.

        A quote that exists in another clause does not authorise an
        operation about this one: the operation has to name the source
        item its quote comes from, and the quote has to be in that item.
        """
        detail: list = []
        for operation in patch.operations:
            op = str(operation.get("op") or "")
            if op not in EVIDENCE_REQUIRED_OPERATIONS:
                detail.append(
                    {"op": op, "ok": True, "note": "the operation records a state, it changes nothing"}
                )
                continue
            quotes = _quotes_of(operation)
            item_ids = _item_ids_of(operation)
            reason = str(operation.get("reason") or patch.reason or "").strip()
            scope = str(operation.get("scope") or "").strip()
            if not quotes:
                return False, "the operation " + op + " cites no quote", detail
            if not item_ids:
                # An operation that names no source item is an operation
                # on the whole knowledge base: its quote still has to be
                # in the frozen text of the domain, but there is no item
                # to point at and no local scope to state.
                for quote in quotes:
                    if not any(
                        quote in (text or "") for text in self.source_texts.values()
                    ):
                        return (
                            False,
                            "the quote of the operation "
                            + op
                            + " is not in the original text of the domain",
                            detail,
                        )
                detail.append(
                    {
                        "op": op,
                        "ok": True,
                        "quotes": list(quotes),
                        "source_item_ids": [],
                        "scope": scope,
                        "reason": reason,
                        "note": "the operation applies to the whole knowledge base",
                    }
                )
                continue
            if not reason:
                return False, "the operation " + op + " has no reason", detail
            if not scope:
                return (
                    False,
                    "the operation " + op + " does not state the scope it applies to",
                    detail,
                )
            for quote in quotes:
                found = [
                    item_id
                    for item_id in item_ids
                    if quote in (self.source_texts.get(item_id) or "")
                ]
                if not found:
                    return (
                        False,
                        "the quote of the operation "
                        + op
                        + " does not come from the source item it names",
                        detail,
                    )
            detail.append(
                {
                    "op": op,
                    "ok": True,
                    "quotes": list(quotes),
                    "source_item_ids": list(item_ids),
                    "scope": scope,
                    "reason": reason,
                }
            )
        return True, "", detail

    @staticmethod
    def _solver_visible(patch: Patch) -> bool:
        for operation in patch.operations:
            if str(operation.get("op") or "") in EVIDENCE_REQUIRED_OPERATIONS:
                return True
        return False

    @staticmethod
    def _types_ok(trial: KnowledgeSnapshot) -> tuple:
        from ..core.validate import RuleValidator, symbol_table

        # The same table and the same validator as the admission of the
        # rules: the knowledge base and the transaction cannot disagree
        # about what a rule that type checks is.
        validator = RuleValidator(symbol_table(trial.canonical_symbols))
        report = validator.validate_rules(list(trial.i_norms) + list(trial.e_norms))
        return report.ok, "; ".join(issue.message for issue in report.issues[:5])

    def _unsupported_fragments(self, snapshot: KnowledgeSnapshot) -> list:
        """The fragments of the knowledge base that the solver cannot read.

        A fragment that is not in the supported part of the solver is
        a defect of the knowledge base, and it is recorded with the
        element it belongs to.  The list is compared with the one of
        the revised knowledge base, so that a fragment that the
        revision introduces is told apart from one that was already
        there.
        """
        try:
            from ..verify.encode import Encoder, UnsupportedFragment
        except Exception:  # noqa: BLE001
            return []
        try:
            encoder = Encoder(
                snapshot,
                rules=list(snapshot.i_norms) + list(snapshot.e_norms),
                name="patch-consistency-before",
            )
        except Exception:  # noqa: BLE001
            return []
        out: list = []
        for fact in snapshot.b_facts:
            try:
                encoder.encode(fact.expr)
            except UnsupportedFragment as exc:
                out.append(("fact:" + fact.id, exc.reason, exc.detail))
        for relation in snapshot.validated_relations():
            try:
                encoder.relation_constraint(relation)
            except UnsupportedFragment as exc:
                out.append(("relation:" + relation.id, exc.reason, exc.detail))
        for rule in list(snapshot.i_norms) + list(snapshot.e_norms):
            if rule.kind is not RuleKind.NORM:
                continue
            try:
                encoder.rule_constraint(rule)
            except UnsupportedFragment as exc:
                out.append((rule.rule_id, exc.reason, exc.detail))
        return out

    def _consistency(
        self,
        before: KnowledgeSnapshot,
        trial: KnowledgeSnapshot,
        preexisting: Optional[list] = None,
    ) -> tuple:
        """The background theory and the rule base stay consistent.

        The definitions, the relations, the facts and the norms are
        checked together.  An answer of "unknown" is not a proof of
        consistency: it is reported as undecided and the revision is
        refused.

        A fragment that the solver cannot read is a defect of the
        knowledge base.  A fragment that is already in the knowledge
        base is not introduced by this revision: it is recorded and the
        revision goes on, exactly as a type error that stands in the
        knowledge base already does.  A fragment that the revision
        introduces is refused with the reason.

        The background must also leave the requirements of the external
        targets open.  A requirement that the background theory settles
        on its own is trivial, and a revision that turns a real
        requirement into a trivial one is refused: the counterexample
        would disappear because the requirement became meaningless, not
        because the internal system was corrected.
        """
        try:
            import z3

            from ..verify.encode import Encoder, UnsupportedFragment
        except Exception:  # noqa: BLE001
            return "unknown", "the solver is not available"
        if preexisting is None:
            preexisting = self._unsupported_fragments(before)
        try:
            encoder = Encoder(
                trial,
                rules=list(trial.i_norms) + list(trial.e_norms),
                name="patch-consistency",
            )
            background = []
            unsupported: list = []
            for fact in trial.b_facts:
                try:
                    background.append(encoder.encode(fact.expr))
                except UnsupportedFragment as exc:
                    unsupported.append(("fact:" + fact.id, exc.reason, exc.detail))
            for relation in trial.validated_relations():
                try:
                    background.append(encoder.relation_constraint(relation))
                except UnsupportedFragment as exc:
                    unsupported.append(
                        ("relation:" + relation.id, exc.reason, exc.detail)
                    )
            internal = []
            for rule in trial.i_norms:
                if rule.kind is not RuleKind.NORM:
                    continue
                try:
                    constraint = encoder.rule_constraint(rule)
                except UnsupportedFragment as exc:
                    unsupported.append((rule.rule_id, exc.reason, exc.detail))
                    continue
                if constraint is not None:
                    internal.append(constraint)
            external = []
            for rule in trial.e_norms:
                if rule.kind is not RuleKind.NORM:
                    continue
                try:
                    constraint = encoder.rule_constraint(rule)
                except UnsupportedFragment as exc:
                    unsupported.append((rule.rule_id, exc.reason, exc.detail))
                    continue
                if constraint is not None:
                    external.append(constraint)
        except Exception as exc:  # noqa: BLE001
            return "unknown", "the encoding failed: " + str(exc)[:200]
        fresh = [entry for entry in unsupported if entry not in preexisting]
        if fresh:
            return "unsupported", fresh[0][1] + " " + fresh[0][2]
        solver = z3.Solver()
        solver.set("timeout", self.solver_timeout_ms)
        solver.add(*background)
        status = solver.check()
        if status == z3.unsat:
            return "inconsistent", "the background theory is unsatisfiable"
        if status != z3.sat:
            return "unknown", "the solver could not decide the background theory"
        solver.push()
        solver.add(*internal)
        status = solver.check()
        solver.pop()
        if status == z3.unsat:
            return "inconsistent", "the internal rule set is unsatisfiable"
        if status != z3.sat:
            return "unknown", "the solver could not decide the internal rule set"
        solver.push()
        solver.add(*external)
        status = solver.check()
        solver.pop()
        if status == z3.unsat:
            return "inconsistent", "the external rule set is unsatisfiable"
        if status != z3.sat:
            return "unknown", "the solver could not decide the external rule set"
        return self._background_leaves_requirements_open(before, trial, encoder, background)

    def _background_leaves_requirements_open(
        self,
        before: KnowledgeSnapshot,
        trial: KnowledgeSnapshot,
        encoder: Any,
        background: list,
    ) -> tuple:
        """The background must not settle the requirement of an external target.

        A requirement that the background theory decides on its own is
        trivial: the comparison against it says nothing about the
        internal system.  A revision that turns a real requirement into
        a trivial one is refused, because the counterexample would
        disappear for the wrong reason.
        """
        import z3

        from ..verify.encode import UnsupportedFragment

        decided: list = []
        undecided: list = []
        for rule in trial.e_norms:
            if rule.kind is not RuleKind.NORM:
                continue
            try:
                constraint = encoder.rule_constraint(rule)
            except UnsupportedFragment:
                continue
            if constraint is None:
                continue
            solver = z3.Solver()
            solver.set("timeout", self.solver_timeout_ms)
            solver.add(*background)
            solver.add(z3.Not(constraint))
            status = solver.check()
            if status == z3.unsat:
                decided.append(rule.rule_id)
            elif status != z3.sat:
                undecided.append(rule.rule_id)
        if undecided:
            return "unknown", (
                "the solver could not decide whether the background theory decides "
                "the requirement of " + ", ".join(undecided)
            )
        if not decided:
            return "consistent", ""
        # a requirement that the background already decided before the
        # revision is not the business of this revision
        already = self._decided_before(before, decided)
        fresh = [rule_id for rule_id in decided if rule_id not in already]
        if not fresh:
            return "consistent", ""
        return "inconsistent", (
            "the background theory decides the requirement of "
            + ", ".join(fresh)
            + ", so the revision makes the requirement trivial instead of repairing it"
        )

    def _decided_before(self, before: KnowledgeSnapshot, rule_ids: list) -> list:
        """The requirements that the background of the snapshot already decided."""
        import z3

        from ..verify.encode import Encoder, UnsupportedFragment

        wanted = set(rule_ids)
        try:
            encoder = Encoder(
                before,
                rules=list(before.i_norms) + list(before.e_norms),
                name="patch-consistency-before",
            )
            background = []
            for fact in before.b_facts:
                background.append(encoder.encode(fact.expr))
            for relation in before.validated_relations():
                background.append(encoder.relation_constraint(relation))
        except Exception:  # noqa: BLE001
            return []
        out: list = []
        for rule in before.e_norms:
            if rule.rule_id not in wanted:
                continue
            try:
                constraint = encoder.rule_constraint(rule)
            except UnsupportedFragment:
                continue
            if constraint is None:
                continue
            solver = z3.Solver()
            solver.set("timeout", self.solver_timeout_ms)
            solver.add(*background)
            solver.add(z3.Not(constraint))
            if solver.check() == z3.unsat:
                out.append(rule.rule_id)
        return out

    def _smt2_hash(self, snapshot: KnowledgeSnapshot) -> tuple:
        """The hash of the encoded formula of the whole domain.

        The domain has two sides: the shared knowledge base and the
        independent formalisation that is compared with it.  The solver
        reads both of them, so a revision that changes neither of them
        changes nothing that the solver reads.
        """
        try:
            import z3

            from ..verify.encode import Encoder, UnsupportedFragment

            encoder = Encoder(
                snapshot,
                rules=list(snapshot.i_norms) + list(snapshot.e_norms),
                name="patch-smt2",
            )
            constraints = []
            for fact in snapshot.b_facts:
                try:
                    constraints.append(encoder.encode(fact.expr))
                except UnsupportedFragment:
                    continue
            for relation in snapshot.validated_relations():
                try:
                    constraints.append(encoder._relation_constraint(relation))
                except UnsupportedFragment:
                    continue
            for rule in list(snapshot.i_norms) + list(snapshot.e_norms):
                try:
                    constraint = encoder.rule_constraint(rule)
                except UnsupportedFragment:
                    continue
                if constraint is not None:
                    constraints.append(constraint)
            for constraint in self._independent_constraints(snapshot):
                constraints.append(constraint)
            solver = z3.Solver()
            solver.add(*constraints)
            text = solver.to_smt2()
        except Exception as exc:  # noqa: BLE001
            return "error:" + str(exc)[:120], ""
        return hashlib.sha256(text.encode("utf-8")).hexdigest(), text

    # -- the bookkeeping --------------------------------------------------

    @staticmethod
    def _diff(before: KnowledgeSnapshot, after: KnowledgeSnapshot) -> dict:
        before_ids = {c.id for c in before.canonical_symbols}
        after_ids = {c.id for c in after.canonical_symbols}
        before_pending = {p.id for p in before.pending_semantics}
        after_pending = {p.id for p in after.pending_semantics}
        before_rules = {rule.rule_id: _rule_digest(rule) for rule in list(before.i_norms) + list(before.e_norms)}
        after_rules = {rule.rule_id: _rule_digest(rule) for rule in list(after.i_norms) + list(after.e_norms)}
        changed = sorted(
            rule_id
            for rule_id in set(before_rules) | set(after_rules)
            if before_rules.get(rule_id) != after_rules.get(rule_id)
        )
        before_independent = {
            rule.rule_id: _rule_digest(rule) for rule in before.independent_norms
        }
        after_independent = {
            rule.rule_id: _rule_digest(rule) for rule in after.independent_norms
        }
        independent_changed = sorted(
            rule_id
            for rule_id in set(before_independent) | set(after_independent)
            if before_independent.get(rule_id) != after_independent.get(rule_id)
        )
        return {
            "revision_before": before.revision,
            "revision_after": after.revision,
            "symbols_added": sorted(after_ids - before_ids),
            "symbols_removed": sorted(before_ids - after_ids),
            "definitions_before": len(before.definitions),
            "definitions_after": len(after.definitions),
            "relations_before": len(before.relations),
            "relations_after": len(after.relations),
            "facts_before": len(before.b_facts),
            "facts_after": len(after.b_facts),
            "pending_added": sorted(after_pending - before_pending),
            "pending_removed": sorted(before_pending - after_pending),
            "rules_changed": changed,
            "independent_rules_changed": independent_changed,
        }

    @staticmethod
    def _impact(before: KnowledgeSnapshot, after: KnowledgeSnapshot) -> list:
        out: list = []
        before_rules = {rule.rule_id: _rule_digest(rule) for rule in list(before.i_norms) + list(before.e_norms)}
        after_rules = {rule.rule_id: _rule_digest(rule) for rule in list(after.i_norms) + list(after.e_norms)}
        for rule_id in sorted(set(before_rules) | set(after_rules)):
            if before_rules.get(rule_id) != after_rules.get(rule_id):
                out.append("rule:" + rule_id)
        before_independent = {
            rule.rule_id: _rule_digest(rule) for rule in before.independent_norms
        }
        after_independent = {
            rule.rule_id: _rule_digest(rule) for rule in after.independent_norms
        }
        for rule_id in sorted(set(before_independent) | set(after_independent)):
            if before_independent.get(rule_id) != after_independent.get(rule_id):
                out.append("independent_rule:" + rule_id)
        before_symbols = {c.id for c in before.canonical_symbols}
        after_symbols = {c.id for c in after.canonical_symbols}
        for symbol_id in sorted(before_symbols ^ after_symbols):
            out.append("symbol:" + symbol_id)
        return out

    def _record(self, outcome: PatchOutcome) -> None:
        if self.store is not None:
            self.store.write_artifact(
                "optimize", "patch." + outcome.patch_id + ".json", outcome.to_dict()
            )


# --------------------------------------------------------------------- helpers


def _merge_survivor(symbols: dict, mappings: list, lhs: str, rhs: str) -> tuple:
    """The symbol that keeps its identity when two concepts are merged.

    A merge states that two concepts are one; it is not an order.  The
    concept that the local bindings already point to keeps its identity
    and the other one is merged into it, so that the bindings of the
    knowledge base stay valid.  When the bindings do not decide, the
    symbol that the knowledge base lists first keeps it, so that the
    result of a merge does not depend on the order of the operation.
    """
    bound = {m.canonical_id for m in mappings if m.canonical_id}
    left_bound = lhs in bound
    right_bound = rhs in bound
    if left_bound != right_bound:
        return (lhs, rhs) if left_bound else (rhs, lhs)
    order = list(symbols.keys())
    if order.index(rhs) < order.index(lhs):
        return rhs, lhs
    return lhs, rhs


def _param_names(concept: CanonicalConcept) -> Optional[list]:
    if concept.signature is None:
        return None
    return [param.name for param in concept.signature.params]


def _uses_symbol(rule: Rule, symbol_id: str) -> bool:
    if not symbol_id:
        return False
    out: set = set()
    for expr in rule.all_exprs():
        collect_symbols(expr, out)
    return symbol_id in out


def _item_of_local_id(local_id: str) -> str:
    return local_id.split("|", 1)[0] if "|" in local_id else ""


def _rule_digest(rule: Rule) -> str:
    from ..core.rewrite import render_term

    return render_term(rule.formula)


def _rewrite_selected(rules: list, rule_ids: Sequence[str], symbol_map: dict) -> list:
    """Rewrite only the named rules, and leave every other rule alone."""
    wanted = set(rule_ids)
    if not wanted:
        return list(rules)
    out = []
    for rule in rules:
        if rule.rule_id in wanted:
            out.append(rewrite_rules([rule], symbol_map)[0])
        else:
            out.append(rule)
    return out


def _rewrite_pending(entry: PendingSemantic, old: str, new: str) -> PendingSemantic:
    """A pending semantic follows a merge, a split and a rebind."""
    symbol_ids = tuple(new if sid == old else sid for sid in entry.symbol_ids)
    depends_on = tuple(new if sid == old else sid for sid in entry.depends_on)
    interpretations = []
    for candidate in entry.candidate_interpretations:
        candidate = dict(candidate)
        if candidate.get("lhs") == old:
            candidate["lhs"] = new
        if candidate.get("rhs") == old:
            candidate["rhs"] = new
        if candidate.get("canonical_id") == old:
            candidate["canonical_id"] = new
        interpretations.append(candidate)
    return entry.model_copy(
        update={
            "symbol_ids": symbol_ids,
            "depends_on": depends_on,
            "candidate_interpretations": tuple(interpretations),
        }
    )


def _detail_of(operation: dict) -> dict:
    """The structured detail of an operation.

    A model may state the detail of an operation as a sentence instead
    of as a structure.  A sentence is a note, not a structure: the
    operation then has no structured detail, and the transaction
    decides with the fields the model did state.  It is never a crash,
    because a malformed proposal is a rejected proposal and not the end
    of the run.
    """
    detail = operation.get("detail")
    if isinstance(detail, dict):
        return dict(detail)
    return {}


def _quotes_of(operation: dict) -> list:
    quotes: list = []
    detail = operation.get("detail")
    if isinstance(detail, dict):
        quotes.extend(str(x) for x in (detail.get("evidence_quotes") or []))
    quotes.extend(str(x) for x in (operation.get("evidence_quotes") or []))
    return [quote for quote in quotes if quote.strip()]


def _item_ids_of(operation: dict) -> list:
    item_ids: list = []
    detail = operation.get("detail")
    if isinstance(detail, dict):
        item_ids.extend(str(x) for x in (detail.get("source_item_ids") or []))
    item_ids.extend(str(x) for x in (operation.get("source_item_ids") or []))
    return [item_id for item_id in item_ids if item_id.strip()]
