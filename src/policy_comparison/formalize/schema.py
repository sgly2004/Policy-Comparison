"""V2 M1: the JSON schema of the single joint output of one formalisation call.

Doc/V2-Architecture.md section 3.2: the only semantic objects of a
LocalBundle are concepts and rules.  Everything else is engineering
metadata.  There is deliberately no natural-language condition /
obligation / behaviour / exception summary: those live inside the formulas
of the rules.

The schema is written for the model: the concepts carry their own ids
(c0, c1, ...) so that a rule can refer to them unambiguously, and every
formula node is a small tagged object that the deterministic compiler can
type check.
"""
from __future__ import annotations

from typing import Any, Optional

from ..core.types import QUANTIFICATIONS

#: Version of the local bundle schema.  A change here invalidates the
#: stored formalisations and forces a new run.
#:
#: 2.2 adds the explicit declaration of a definition (defined_symbol and
#: direction), the concept an entity binder ranges over (concept) and the
#: biconditional operator (iff).  The formula is the only semantic source,
#: so activation, consequent and exceptions are projections of it.
#:
#: 2.3 adds how an entity binder denotes its objects (quantification) and
#: which particular object a definite binder names (referent).  The case
#: model of the run reads the denotation of an object from these two
#: fields and from nothing else: an object that the text does not pin
#: down is not a universal variable.
#:
#: 2.4 adds the business role of the object (role): the concept type and
#: the role are two layers, and the binding decides the object.
LOCAL_SCHEMA_VERSION = "pc-local-bundle/2.4"

#: The kinds of concept a clause may introduce.
CONCEPT_KINDS = (
    "entity_type",
    "entity",
    "predicate",
    "action",
    "attribute",
    "event",
    "enum",
)

#: The kinds of rule a clause may contain.
RULE_KINDS = ("norm", "definition", "relation", "fact")

#: The modalities a rule may carry.
MODALITIES = ("O", "F", "P", "C")

#: The value types a node may carry.
VALUE_TYPES = (
    "bool",
    "entity_type",
    "int",
    "rational",
    "enum",
    "time_point",
    "duration",
    "unknown",
)

#: The operators of the formula AST.
#:
#: "iff" is the biconditional.  It is not a node of the typed AST: the
#: compiler desugars it into and(implies(A, B), implies(B, A)), so the
#: solver never sees an operator it cannot encode.
OPERATORS = (
    "lit",
    "var",
    "apply",
    "not",
    "and",
    "or",
    "implies",
    "iff",
    "eq",
    "lt",
    "le",
    "gt",
    "ge",
    "add",
    "sub",
    "mul_const",
)

LOCAL_BUNDLE_SCHEMA: dict = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "LocalBundle",
    "type": "object",
    "required": ["status", "concepts", "rules"],
    "properties": {
        "status": {
            "type": "string",
            "enum": ["complete", "partial", "non_normative", "failed"],
            "description": (
                "complete: the clause was fully formalised; partial: some "
                "obligations could not be formalised and are listed in "
                "unresolved; non_normative: the clause carries no normative "
                "content (a definition, a title, an explanation); failed: "
                "the clause could not be processed at all."
            ),
        },
        "concepts": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["id", "kind", "name", "definition"],
                "properties": {
                    "id": {
                        "type": "string",
                        "pattern": "^c[0-9]+$",
                        "description": "Local concept id, c0, c1, ...",
                    },
                    "kind": {"type": "string", "enum": list(CONCEPT_KINDS)},
                    "name": {"type": "string"},
                    "definition": {
                        "type": "string",
                        "description": (
                            "One concise sentence, based on the original text. "
                            "Empty only when the clause does not define the "
                            "concept."
                        ),
                    },
                    "signature": {
                        "type": "object",
                        "properties": {
                            "params": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "required": ["name", "type"],
                                    "properties": {
                                        "name": {"type": "string"},
                                        "type": {"type": "string", "enum": list(VALUE_TYPES)},
                                    },
                                },
                            },
                            "returns": {"type": "string", "enum": list(VALUE_TYPES)},
                        },
                        "required": ["params", "returns"],
                    },
                    "scope": {
                        "type": "string",
                        "description": "The situation the concept is defined in.",
                    },
                    "aliases": {"type": "array", "items": {"type": "string"}},
                    "evidence": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["quote"],
                            "properties": {
                                "quote": {
                                    "type": "string",
                                    "description": (
                                        "An exact substring of the original text "
                                        "of the clause."
                                    ),
                                },
                                "note": {"type": "string"},
                            },
                        },
                    },
                    "unresolved": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
        "rules": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["id", "kind", "modality", "formula"],
                "properties": {
                    "id": {"type": "string", "pattern": "^r[0-9]+$"},
                    "kind": {"type": "string", "enum": list(RULE_KINDS)},
                    "modality": {
                        "type": "string",
                        "enum": list(MODALITIES),
                        "description": (
                            "O obligation, F prohibition, P permission, "
                            "C constitutive (a definition)."
                        ),
                    },
                    "name": {"type": "string"},
                    "binders": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["name", "type"],
                            "properties": {
                                "name": {"type": "string"},
                                "type": {"type": "string", "enum": list(VALUE_TYPES)},
                                "domain": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": (
                                        "Finite domain, only for enum typed "
                                        "binders.  Leave empty when the domain "
                                        "is not stated in the text."
                                    ),
                                },
                                "concept": {
                                    "type": "string",
                                    "description": (
                                        "The id of the concept this binder "
                                        "ranges over.  Required for entity "
                                        "typed binders: the solver groups the "
                                        "case variables by this concept and "
                                        "never by the name of the variable."
                                    ),
                                },
                                "quantification": {
                                    "type": "string",
                                    "enum": list(QUANTIFICATIONS),
                                    "description": (
                                        "How this binder denotes its objects. "
                                        "Required for entity typed binders: "
                                        "arbitrary means the clause speaks of "
                                        "an arbitrary participant of the type, "
                                        "definite means it speaks of one "
                                        "particular object, existential means "
                                        "the existence of such an object is at "
                                        "stake, multiple means the clause "
                                        "speaks of more than one object of the "
                                        "type, and undetermined means the "
                                        "referent or the condition of "
                                        "instantiation cannot be determined "
                                        "from the text."
                                    ),
                                },
                                "referent": {
                                    "type": "string",
                                    "description": (
                                        "The particular object a definite "
                                        "binder denotes.  Required when the "
                                        "quantification is definite and empty "
                                        "otherwise."
                                    ),
                                },
                                "role": {
                                    "type": "string",
                                    "description": (
                                        "The id of the concept that denotes "
                                        "the business role of the object, for "
                                        "example the winning supplier of the "
                                        "current procurement.  The concept "
                                        "type and the business role are two "
                                        "layers: two subjects of one type that "
                                        "play different roles are two actors "
                                        "of the case and must not share one "
                                        "object.  Leave empty when the clause "
                                        "speaks of an arbitrary participant of "
                                        "the type."
                                    ),
                                },
                            },
                        },
                    },
                    "formula": {
                        "$ref": "#/$defs/node",
                        "description": (
                            "The only semantic source of the rule.  The "
                            "activation, the consequent and the exceptions "
                            "are projections of this node."
                        ),
                    },
                    "defined_symbol": {
                        "type": "string",
                        "description": (
                            "The id of the concept this rule defines.  "
                            "Required for a definition rule: a definition "
                            "that does not say what it defines is not a "
                            "definition."
                        ),
                    },
                    "direction": {
                        "type": "string",
                        "enum": ["equivalent", "implies", "disjoint"],
                        "description": (
                            "The direction of a definition rule: equivalent "
                            "(the symbol holds exactly when the formula "
                            "holds), implies (the symbol implies the formula, "
                            "the converse is not asserted) or disjoint (the "
                            "symbol and the formula exclude each other)."
                        ),
                    },
                    "activation": {
                        "$ref": "#/$defs/node",
                        "description": (
                            "The guard of a norm rule: scope and condition. "
                            "Null for non norm rules.  It is derived from "
                            "the formula; when it is stated it has to agree "
                            "with the formula."
                        ),
                    },
                    "scope": {"$ref": "#/$defs/node"},
                    "condition": {"$ref": "#/$defs/node"},
                    "consequent": {"$ref": "#/$defs/node"},
                    "exceptions": {
                        "type": "array",
                        "items": {"$ref": "#/$defs/node"},
                        "description": (
                            "Each exception is a condition; when it holds the "
                            "obligation does not apply."
                        ),
                    },
                    "validity": {"type": "string"},
                    "unresolved": {"type": "array", "items": {"type": "string"}},
                    "evidence": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["quote"],
                            "properties": {
                                "quote": {"type": "string"},
                                "note": {"type": "string"},
                            },
                        },
                    },
                },
            },
        },
        "unresolved": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Everything that could not be formalised.  Never silently "
                "dropped."
            ),
        },
    },
    "$defs": {
        "node": {
            "type": "object",
            "required": ["op"],
            "properties": {
                "op": {"type": "string", "enum": list(OPERATORS)},
                "symbol": {
                    "type": "string",
                    "description": "The concept id of an apply node.",
                },
                "args": {"type": "array", "items": {"$ref": "#/$defs/node"}},
                "name": {"type": "string", "description": "The variable name of a var node."},
                "value": {
                    "description": "The value of a lit node.",
                    "anyOf": [{"type": "boolean"}, {"type": "number"}, {"type": "string"}],
                },
                "unit": {
                    "type": "string",
                    "description": "The unit of a lit node, in the unit of the text.",
                },
                "type": {"type": "string", "enum": list(VALUE_TYPES)},
            },
        }
    },
}


def schema_for_prompt() -> dict:
    """The compact schema description that goes into the prompt."""
    return LOCAL_BUNDLE_SCHEMA


def empty_bundle_status_errors(payload: dict) -> list:
    """Structural checks that the model output must pass before compiling."""
    errors: list = []
    if not isinstance(payload, dict):
        return ["the answer is not a JSON object"]
    status = payload.get("status")
    if status not in ("complete", "partial", "non_normative", "failed"):
        errors.append("status must be one of complete/partial/non_normative/failed")
    concepts = payload.get("concepts")
    if not isinstance(concepts, list):
        errors.append("concepts must be a list")
        return errors
    rules = payload.get("rules")
    if not isinstance(rules, list):
        errors.append("rules must be a list")
    seen: set = set()
    for index, concept in enumerate(concepts):
        if not isinstance(concept, dict):
            errors.append("concept " + str(index) + " is not an object")
            continue
        cid = concept.get("id")
        if not isinstance(cid, str) or not cid:
            errors.append("concept " + str(index) + " has no id")
            continue
        if cid in seen:
            errors.append("concept id " + cid + " is used twice")
        seen.add(cid)
        if concept.get("kind") not in CONCEPT_KINDS:
            errors.append(
                "concept " + cid + " has the unknown kind " + repr(concept.get("kind"))
            )
    for index, rule in enumerate(rules or []):
        if not isinstance(rule, dict):
            errors.append("rule " + str(index) + " is not an object")
            continue
        rid = rule.get("id")
        if not isinstance(rid, str) or not rid:
            errors.append("rule " + str(index) + " has no id")
        if rule.get("kind") not in RULE_KINDS:
            errors.append("rule " + str(rid) + " has the unknown kind " + repr(rule.get("kind")))
        if rule.get("modality") not in MODALITIES:
            errors.append(
                "rule " + str(rid) + " has the unknown modality " + repr(rule.get("modality"))
            )
    return errors
