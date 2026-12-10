"""Structured errors for the regulation compiler.

Every rejection must be machine-readable: the contract forbids silent repair
and silent weakening of unresolvable semantics.
"""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict


class ErrorCode(str, Enum):
    """Stable error codes for validation and compilation failures."""

    # structural / schema
    SCHEMA_INVALID = "SCHEMA_INVALID"
    UNKNOWN_SYMBOL = "UNKNOWN_SYMBOL"
    UNBOUND_VARIABLE = "UNBOUND_VARIABLE"
    ARITY_MISMATCH = "ARITY_MISMATCH"
    TYPE_MISMATCH = "TYPE_MISMATCH"
    UNIT_CONFLICT = "UNIT_CONFLICT"
    MISSING_SOURCE = "MISSING_SOURCE"
    UNRESOLVED_SEMANTICS = "UNRESOLVED_SEMANTICS"
    UNKNOWN_ITEM = "UNKNOWN_ITEM"
    DUPLICATE_ID = "DUPLICATE_ID"
    MISSING_ANCHOR = "MISSING_ANCHOR"
    MISSING_VERSION = "MISSING_VERSION"
    OR_MIS_SPLIT = "OR_MIS_SPLIT"
    AND_MIS_SPLIT = "AND_MIS_SPLIT"
    UNSUPPORTED_CONSTRUCT = "UNSUPPORTED_CONSTRUCT"
    EXCEPTION_MALFORMED = "EXCEPTION_MALFORMED"
    SIGNATURE_CONFLICT = "SIGNATURE_CONFLICT"
    NON_LINEAR = "NON_LINEAR"
    INVALID_ENUM_DOMAIN = "INVALID_ENUM_DOMAIN"
    QUANTIFIER_UNBOUNDED = "QUANTIFIER_UNBOUNDED"
    EXTERNAL_USED_AS_BACKGROUND = "EXTERNAL_USED_AS_BACKGROUND"
    IO_ERROR = "IO_ERROR"
    PROVIDER_ERROR = "PROVIDER_ERROR"


class ValidationIssue(BaseModel):
    """One structured problem found by the validator."""

    model_config = ConfigDict(frozen=True)

    code: ErrorCode
    message: str
    path: str = ""
    rule_id: Optional[str] = None
    item_id: Optional[str] = None
    detail: Optional[str] = None


class ValidationReport(BaseModel):
    """Aggregated validation result."""

    model_config = ConfigDict(frozen=True)

    issues: tuple[ValidationIssue, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.issues

    @property
    def codes(self) -> list[str]:
        return [i.code.value for i in self.issues]

    def merge(self, other: "ValidationReport") -> "ValidationReport":
        return ValidationReport(issues=self.issues + other.issues)

    def by_code(self, code: ErrorCode) -> list[ValidationIssue]:
        return [i for i in self.issues if i.code is code]
