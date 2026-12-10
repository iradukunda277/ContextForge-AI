"""Immutable, dependency-free working-memory contracts for M01-FOCUS.

This module deliberately contains no storage, clock, network, or source-reading
logic.  Callers provide already assessed evidence and logical steps.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional


POLICY_VERSION = "wm/v1.1"
MAX_INT = 2**63 - 1
MAX_ID_BYTES = 256
MAX_ITEM_TEXT_BYTES = 16 * 1024
MAX_CATALOG_ITEMS = 128
MAX_INCOMING_ITEMS = 128
MAX_PRIORITY_CHANGES = 128
MAX_REQUEST_KEYS = 128
MAX_CATALOG_BYTES = 256 * 1024
MAX_REQUEST_BYTES = 1024 * 1024
_LOCATOR_RE = re.compile(r"^L([0-9]+)(?:-L([0-9]+))?(?::.*)?$")


class _WireEnum(str, Enum):
    def __str__(self) -> str:
        return self.value


class LocatorKind(_WireEnum):
    LINE = "LINE"
    PAGE = "PAGE"


class OccurrenceKind(_WireEnum):
    SNAP_NODE = "SNAP_NODE"
    SNAP_LINK = "SNAP_LINK"
    EVENT = "EVENT"
    SOURCE_REF = "SOURCE_REF"
    SYNTHETIC = "SYNTHETIC"


class PriorityTier(Enum):
    REQUIRED = 0
    RELEVANT = 1
    BACKGROUND = 2

    @property
    def value_index(self) -> int:
        return self.value


class Integrity(_WireEnum):
    VERIFIED = "VERIFIED"
    UNKNOWN = "UNKNOWN"
    INVALID = "INVALID"


class Applicability(_WireEnum):
    MATCH = "MATCH"
    UNKNOWN = "UNKNOWN"
    MISMATCH = "MISMATCH"


class OperationKind(_WireEnum):
    FOCUS = "FOCUS"
    REFRESH = "REFRESH"
    RECOVER = "RECOVER"


class BudgetUnit(_WireEnum):
    UTF8_BYTE = "UTF8_BYTE"
    TOKEN = "TOKEN"


class ResolveStatus(_WireEnum):
    FOUND = "FOUND"
    MISSING = "MISSING"
    INVALID = "INVALID"
    UNAVAILABLE = "UNAVAILABLE"


ResolutionStatus = ResolveStatus


class Outcome(_WireEnum):
    APPLIED = "APPLIED"
    BLOCKED = "BLOCKED"


class ErrorCode(_WireEnum):
    INVALID_INPUT = "INVALID_INPUT"
    LIMIT_EXCEEDED = "LIMIT_EXCEEDED"
    SCOPE_MISMATCH = "SCOPE_MISMATCH"
    UNSUPPORTED_LOCATOR = "UNSUPPORTED_LOCATOR"
    CONFLICTING_REFERENCE = "CONFLICTING_REFERENCE"
    OPERATION_CONFLICT = "OPERATION_CONFLICT"
    STALE_STATE = "STALE_STATE"
    STALE_STEP = "STALE_STEP"
    REQUIRED_UNAVAILABLE = "REQUIRED_UNAVAILABLE"
    REQUIRED_OVER_BUDGET = "REQUIRED_OVER_BUDGET"
    OVER_BUDGET = "OVER_BUDGET"
    PACK_OVERHEAD = "PACK_OVERHEAD"
    COUNTER_ERROR = "COUNTER_ERROR"
    BLOCKED_STATE = "BLOCKED_STATE"
    UNKNOWN_REFERENCE = "UNKNOWN_REFERENCE"
    RESOLUTION_SET_MISMATCH = "RESOLUTION_SET_MISMATCH"
    MISSING_REFERENCE = "MISSING_REFERENCE"
    SOURCE_CHANGED = "SOURCE_CHANGED"
    SOURCE_INVALID = "SOURCE_INVALID"
    APPLICABILITY_MISMATCH = "APPLICABILITY_MISMATCH"
    RESOLUTION_UNAVAILABLE = "RESOLUTION_UNAVAILABLE"
    RECOVERY_REQUIRED = "RECOVERY_REQUIRED"
    STALE_PACK = "STALE_PACK"


class WorkingMemoryError(ValueError):
    """Typed, non-leaking failure from a working-memory contract."""

    def __init__(self, code: ErrorCode, message: str | None = None):
        self.code = _require_enum(code, ErrorCode)
        super().__init__(message or self.code.value)


def _fail(code: ErrorCode, message: str | None = None) -> None:
    raise WorkingMemoryError(code, message)


def _require_enum(value: Any, enum_type: type[Enum]) -> Any:
    if not isinstance(value, enum_type):
        _fail(ErrorCode.INVALID_INPUT)
    return value


def _strict_string(value: Any, *, limit: int = MAX_ID_BYTES, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        _fail(ErrorCode.INVALID_INPUT)
    try:
        encoded = value.encode("utf-8", "strict")
    except UnicodeEncodeError:
        _fail(ErrorCode.INVALID_INPUT)
    if not allow_empty and (not value or value.strip() != value):
        _fail(ErrorCode.INVALID_INPUT)
    if len(encoded) > limit:
        _fail(ErrorCode.LIMIT_EXCEEDED)
    return value


def _text(value: Any) -> str:
    if not isinstance(value, str):
        _fail(ErrorCode.INVALID_INPUT)
    try:
        size = len(value.encode("utf-8", "strict"))
    except UnicodeEncodeError:
        _fail(ErrorCode.INVALID_INPUT)
    if size > MAX_ITEM_TEXT_BYTES:
        _fail(ErrorCode.LIMIT_EXCEEDED)
    return value


def _counter(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _fail(ErrorCode.INVALID_INPUT)
    if value < 0 or value > MAX_INT:
        _fail(ErrorCode.INVALID_INPUT)
    return value


def _digest(value: Any) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        _fail(ErrorCode.INVALID_INPUT)
    return value


def _locator_bounds(literal: str) -> tuple[int, int]:
    match = _LOCATOR_RE.fullmatch(literal)
    if match is None:
        _fail(ErrorCode.INVALID_INPUT)
    start_text = match.group(1)
    end_text = match.group(2) or start_text
    try:
        start = int(start_text, 10)
        end = int(end_text, 10)
    except (TypeError, ValueError, OverflowError):
        _fail(ErrorCode.INVALID_INPUT)
    if start < 1 or end < start:
        _fail(ErrorCode.INVALID_INPUT)
    return start, end


def _require_tuple(value: Any) -> tuple:
    if not isinstance(value, tuple):
        _fail(ErrorCode.INVALID_INPUT)
    return value


def _wire(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if hasattr(value, "to_wire"):
        return _wire(value.to_wire())
    if isinstance(value, tuple):
        return [_wire(item) for item in value]
    if isinstance(value, list):
        return [_wire(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _wire(item) for key, item in value.items()}
    return value


def canonical_json(value: Any) -> str:
    try:
        return json.dumps(_wire(value), ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError, UnicodeError):
        _fail(ErrorCode.INVALID_INPUT)


def canonical_digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class Scope:
    project_id: str
    actor_id: str

    def __post_init__(self) -> None:
        _strict_string(self.project_id)
        _strict_string(self.actor_id)

    def to_wire(self) -> dict[str, Any]:
        return {"actor_id": self.actor_id, "project_id": self.project_id}


@dataclass(frozen=True, slots=True)
class TaskKey:
    scope: Scope
    task_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.scope, Scope):
            _fail(ErrorCode.INVALID_INPUT)
        _strict_string(self.task_id)

    def to_wire(self) -> dict[str, Any]:
        return {"scope": self.scope.to_wire(), "task_id": self.task_id}


@dataclass(frozen=True, slots=True)
class ContextKey:
    task: TaskKey
    goal_revision: str
    as_of_snapshot: str
    assessment_epoch: str

    def __post_init__(self) -> None:
        if not isinstance(self.task, TaskKey):
            _fail(ErrorCode.INVALID_INPUT)
        _strict_string(self.goal_revision)
        _strict_string(self.as_of_snapshot)
        _strict_string(self.assessment_epoch)

    def to_wire(self) -> dict[str, Any]:
        return {
            "assessment_epoch": self.assessment_epoch,
            "as_of_snapshot": self.as_of_snapshot,
            "goal_revision": self.goal_revision,
            "task": self.task.to_wire(),
        }


@dataclass(frozen=True, slots=True)
class EvidenceKey:
    project_id: str
    revision_id: str
    locator_kind: LocatorKind
    locator_literal: str
    start: int
    end: int
    source_sha256: str

    def __post_init__(self) -> None:
        _strict_string(self.project_id)
        _strict_string(self.revision_id)
        kind = _require_enum(self.locator_kind, LocatorKind)
        if kind is LocatorKind.PAGE:
            _fail(ErrorCode.UNSUPPORTED_LOCATOR)
        literal = _strict_string(self.locator_literal)
        start = _counter(self.start)
        end = _counter(self.end)
        if start < 1 or end < 1 or start > end:
            _fail(ErrorCode.INVALID_INPUT)
        parsed_start, parsed_end = _locator_bounds(literal)
        if (start, end) != (parsed_start, parsed_end):
            _fail(ErrorCode.INVALID_INPUT)
        _digest(self.source_sha256)

    def to_wire(self) -> dict[str, Any]:
        return {
            "end": self.end,
            "locator_kind": self.locator_kind.value,
            "locator_literal": self.locator_literal,
            "project_id": self.project_id,
            "revision_id": self.revision_id,
            "source_sha256": self.source_sha256,
            "start": self.start,
        }


@dataclass(frozen=True, slots=True)
class OccurrenceRef:
    project_id: str
    kind: OccurrenceKind
    occurrence_id: str

    def __post_init__(self) -> None:
        _strict_string(self.project_id)
        _require_enum(self.kind, OccurrenceKind)
        _strict_string(self.occurrence_id)

    def to_wire(self) -> dict[str, Any]:
        return {"kind": self.kind.value, "occurrence_id": self.occurrence_id, "project_id": self.project_id}


@dataclass(frozen=True, slots=True)
class CandidateKey:
    occurrence: OccurrenceRef
    evidence: EvidenceKey

    def __post_init__(self) -> None:
        if not isinstance(self.occurrence, OccurrenceRef) or not isinstance(self.evidence, EvidenceKey):
            _fail(ErrorCode.INVALID_INPUT)
        if self.occurrence.project_id != self.evidence.project_id:
            _fail(ErrorCode.SCOPE_MISMATCH)
        if self.occurrence.kind is OccurrenceKind.SOURCE_REF and self.occurrence.occurrence_id != self.evidence.revision_id:
            _fail(ErrorCode.INVALID_INPUT)

    def as_tuple(self) -> tuple[Any, ...]:
        return (
            self.occurrence.project_id,
            self.occurrence.kind.value,
            self.occurrence.occurrence_id,
            self.evidence.project_id,
            self.evidence.revision_id,
            self.evidence.locator_kind.value,
            self.evidence.locator_literal,
            self.evidence.start,
            self.evidence.end,
            self.evidence.source_sha256,
        )

    def to_wire(self) -> dict[str, Any]:
        return {"evidence": self.evidence.to_wire(), "occurrence": self.occurrence.to_wire()}


def _validate_key_context(key: CandidateKey, context: ContextKey) -> None:
    project_id = context.task.scope.project_id
    if key.occurrence.project_id != project_id or key.evidence.project_id != project_id:
        _fail(ErrorCode.SCOPE_MISMATCH)


@dataclass(frozen=True, slots=True)
class FocusItem:
    context: ContextKey
    key: CandidateKey
    text: str
    excerpt_sha256: str
    tier: PriorityTier
    integrity: Integrity
    applicability: Applicability
    observed_step: int
    last_focused_step: int

    def __post_init__(self) -> None:
        if not isinstance(self.context, ContextKey) or not isinstance(self.key, CandidateKey):
            _fail(ErrorCode.INVALID_INPUT)
        _validate_key_context(self.key, self.context)
        text = _text(self.text)
        if hashlib.sha256(text.encode("utf-8")).hexdigest() != self.excerpt_sha256:
            _fail(ErrorCode.INVALID_INPUT)
        _digest(self.excerpt_sha256)
        _require_enum(self.tier, PriorityTier)
        _require_enum(self.integrity, Integrity)
        _require_enum(self.applicability, Applicability)
        observed = _counter(self.observed_step)
        focused = _counter(self.last_focused_step)
        if observed > focused:
            _fail(ErrorCode.INVALID_INPUT)

    def to_wire(self) -> dict[str, Any]:
        return {
            "applicability": self.applicability.value,
            "context": self.context.to_wire(),
            "excerpt_sha256": self.excerpt_sha256,
            "integrity": self.integrity.value,
            "key": self.key.to_wire(),
            "last_focused_step": self.last_focused_step,
            "observed_step": self.observed_step,
            "text": self.text,
            "tier": self.tier.value,
        }


@dataclass(frozen=True, slots=True)
class BudgetSpec:
    unit: BudgetUnit
    budget: int
    reserve: int
    fixed_overhead: int
    counter_id: str

    def __post_init__(self) -> None:
        _require_enum(self.unit, BudgetUnit)
        budget = _counter(self.budget)
        reserve = _counter(self.reserve)
        overhead = _counter(self.fixed_overhead)
        _strict_string(self.counter_id)
        if reserve + overhead > budget:
            _fail(ErrorCode.INVALID_INPUT)

    def to_wire(self) -> dict[str, Any]:
        return {
            "budget": self.budget,
            "counter_id": self.counter_id,
            "fixed_overhead": self.fixed_overhead,
            "reserve": self.reserve,
            "unit": self.unit.value,
        }


@dataclass(frozen=True, slots=True)
class ResolveResult:
    context: ContextKey
    key: CandidateKey
    status: ResolveStatus
    text: str | None
    excerpt_sha256: str | None
    integrity: Integrity | None
    applicability: Applicability | None

    def __post_init__(self) -> None:
        if not isinstance(self.context, ContextKey) or not isinstance(self.key, CandidateKey):
            _fail(ErrorCode.INVALID_INPUT)
        _validate_key_context(self.key, self.context)
        status = _require_enum(self.status, ResolveStatus)
        if status is ResolveStatus.FOUND:
            if self.text is None or self.excerpt_sha256 is None:
                _fail(ErrorCode.INVALID_INPUT)
            text = _text(self.text)
            _digest(self.excerpt_sha256)
            if hashlib.sha256(text.encode("utf-8")).hexdigest() != self.excerpt_sha256:
                _fail(ErrorCode.INVALID_INPUT)
            _require_enum(self.integrity, Integrity)
            _require_enum(self.applicability, Applicability)
        elif any(value is not None for value in (self.text, self.excerpt_sha256, self.integrity, self.applicability)):
            _fail(ErrorCode.INVALID_INPUT)

    def to_wire(self) -> dict[str, Any]:
        return {
            "applicability": self.applicability,
            "context": self.context,
            "excerpt_sha256": self.excerpt_sha256,
            "integrity": self.integrity,
            "key": self.key,
            "status": self.status.value,
            "text": self.text,
        }


@dataclass(frozen=True, slots=True)
class Pack:
    context: ContextKey
    state_revision: int
    state_digest: str
    policy_version: str
    spec: BudgetSpec
    available: int
    used: int
    rendered: str
    selected_keys: tuple[CandidateKey, ...]
    omitted: tuple[tuple[CandidateKey, ErrorCode], ...]
    pack_digest: str

    def __post_init__(self) -> None:
        if not isinstance(self.context, ContextKey) or not isinstance(self.spec, BudgetSpec):
            _fail(ErrorCode.INVALID_INPUT)
        _counter(self.state_revision)
        _digest(self.state_digest)
        if self.policy_version != POLICY_VERSION:
            _fail(ErrorCode.INVALID_INPUT)
        available = _counter(self.available)
        used = _counter(self.used)
        if used > available:
            _fail(ErrorCode.INVALID_INPUT)
        if not isinstance(self.rendered, str):
            _fail(ErrorCode.INVALID_INPUT)
        try:
            if len(self.rendered.encode("utf-8", "strict")) > MAX_REQUEST_BYTES:
                _fail(ErrorCode.LIMIT_EXCEEDED)
        except UnicodeEncodeError:
            _fail(ErrorCode.INVALID_INPUT)
        selected = _require_tuple(self.selected_keys)
        for key in selected:
            if not isinstance(key, CandidateKey):
                _fail(ErrorCode.INVALID_INPUT)
            _validate_key_context(key, self.context)
        omitted = _require_tuple(self.omitted)
        omitted_keys = []
        for entry in omitted:
            if not isinstance(entry, tuple) or len(entry) != 2 or not isinstance(entry[0], CandidateKey):
                _fail(ErrorCode.INVALID_INPUT)
            _validate_key_context(entry[0], self.context)
            _require_enum(entry[1], ErrorCode)
            omitted_keys.append(entry[0].as_tuple())
        if len(set(omitted_keys)) != len(omitted_keys) or omitted_keys != sorted(omitted_keys):
            _fail(ErrorCode.INVALID_INPUT)
        _digest(self.pack_digest)

    def to_wire(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "context": self.context,
            "omitted": self.omitted,
            "pack_digest": self.pack_digest,
            "policy_version": self.policy_version,
            "rendered": self.rendered,
            "selected_keys": self.selected_keys,
            "spec": self.spec,
            "state_digest": self.state_digest,
            "state_revision": self.state_revision,
            "used": self.used,
        }

    @property
    def omitted_keys(self) -> tuple[CandidateKey, ...]:
        return tuple(key for key, _ in self.omitted)

    @property
    def omitted_reasons(self) -> tuple[ErrorCode, ...]:
        return tuple(reason for _, reason in self.omitted)


def _normalize_incoming(items: tuple[FocusItem, ...]) -> tuple[FocusItem, ...]:
    by_key: dict[CandidateKey, FocusItem] = {}
    for item in items:
        old = by_key.get(item.key)
        if old is not None and old != item:
            _fail(ErrorCode.CONFLICTING_REFERENCE)
        by_key[item.key] = item
    return tuple(sorted(by_key.values(), key=lambda item: item.key.as_tuple()))


def _normalize_changes(changes: tuple[tuple[CandidateKey, PriorityTier], ...]) -> tuple[tuple[CandidateKey, PriorityTier], ...]:
    by_key: dict[CandidateKey, PriorityTier] = {}
    for pair in changes:
        if not isinstance(pair, tuple) or len(pair) != 2:
            _fail(ErrorCode.INVALID_INPUT)
        key, tier = pair
        if not isinstance(key, CandidateKey):
            _fail(ErrorCode.INVALID_INPUT)
        _require_enum(tier, PriorityTier)
        old = by_key.get(key)
        if old is not None and old is not tier:
            _fail(ErrorCode.CONFLICTING_REFERENCE)
        by_key[key] = tier
    return tuple(sorted(by_key.items(), key=lambda pair: pair[0].as_tuple()))


@dataclass(frozen=True, slots=True)
class FocusRequest:
    context: ContextKey
    base_revision: int
    step: int
    incoming: tuple[FocusItem, ...]
    priority_changes: tuple[tuple[CandidateKey, PriorityTier], ...]
    kind: OperationKind = OperationKind.FOCUS

    def __post_init__(self) -> None:
        if not isinstance(self.context, ContextKey):
            _fail(ErrorCode.INVALID_INPUT)
        _counter(self.base_revision)
        _counter(self.step)
        incoming = _require_tuple(self.incoming)
        changes = _require_tuple(self.priority_changes)
        if len(incoming) > MAX_INCOMING_ITEMS or len(changes) > MAX_PRIORITY_CHANGES:
            _fail(ErrorCode.LIMIT_EXCEEDED)
        for item in incoming:
            if not isinstance(item, FocusItem):
                _fail(ErrorCode.INVALID_INPUT)
        for change in changes:
            if not isinstance(change, tuple) or len(change) != 2:
                _fail(ErrorCode.INVALID_INPUT)
            if not isinstance(change[0], CandidateKey) or not isinstance(change[1], PriorityTier):
                _fail(ErrorCode.INVALID_INPUT)
        _require_enum(self.kind, OperationKind)
        if self.kind is not OperationKind.FOCUS:
            _fail(ErrorCode.INVALID_INPUT)
        _validate_raw_request_limits(self)

    def to_wire(self) -> dict[str, Any]:
        return {
            "base_revision": self.base_revision,
            "context": self.context.to_wire(),
            "incoming": self.incoming,
            "kind": self.kind.value,
            "priority_changes": self.priority_changes,
            "step": self.step,
        }

    @property
    def policy_version(self) -> str:
        return POLICY_VERSION


@dataclass(frozen=True, slots=True)
class RefreshRequest:
    context: ContextKey
    base_revision: int
    step: int
    kind: OperationKind
    keys: tuple[CandidateKey, ...]
    resolutions: tuple[ResolveResult, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.context, ContextKey):
            _fail(ErrorCode.INVALID_INPUT)
        _counter(self.base_revision)
        _counter(self.step)
        _require_enum(self.kind, OperationKind)
        if self.kind not in (OperationKind.REFRESH, OperationKind.RECOVER):
            _fail(ErrorCode.INVALID_INPUT)
        keys = _require_tuple(self.keys)
        resolutions = _require_tuple(self.resolutions)
        if len(keys) > MAX_REQUEST_KEYS or len(resolutions) > MAX_REQUEST_KEYS:
            _fail(ErrorCode.LIMIT_EXCEEDED)
        for key in keys:
            if not isinstance(key, CandidateKey):
                _fail(ErrorCode.INVALID_INPUT)
            _validate_key_context(key, self.context)
        for resolution in resolutions:
            if not isinstance(resolution, ResolveResult) or resolution.context != self.context:
                _fail(ErrorCode.SCOPE_MISMATCH)
        _validate_raw_request_limits(self)

    def to_wire(self) -> dict[str, Any]:
        return {
            "base_revision": self.base_revision,
            "context": self.context,
            "keys": self.keys,
            "kind": self.kind.value,
            "resolutions": self.resolutions,
            "step": self.step,
        }


@dataclass(frozen=True, slots=True)
class TransitionReceipt:
    base_revision: int
    new_revision: int
    request_digest: str
    operation_kind: OperationKind
    outcome: Outcome
    rejected: tuple[tuple[CandidateKey, ErrorCode], ...]

    def __post_init__(self) -> None:
        base = _counter(self.base_revision)
        new = _counter(self.new_revision)
        if new != base + 1:
            _fail(ErrorCode.INVALID_INPUT)
        _digest(self.request_digest)
        _require_enum(self.operation_kind, OperationKind)
        _require_enum(self.outcome, Outcome)
        rejected = _require_tuple(self.rejected)
        rejected_keys = []
        for entry in rejected:
            if not isinstance(entry, tuple) or len(entry) != 2 or not isinstance(entry[0], CandidateKey):
                _fail(ErrorCode.INVALID_INPUT)
            _require_enum(entry[1], ErrorCode)
            rejected_keys.append(entry[0].as_tuple())
        if len(set(rejected_keys)) != len(rejected_keys) or rejected_keys != sorted(rejected_keys):
            _fail(ErrorCode.INVALID_INPUT)

    def to_wire(self) -> dict[str, Any]:
        return {
            "base_revision": self.base_revision,
            "new_revision": self.new_revision,
            "operation_kind": self.operation_kind.value,
            "outcome": self.outcome.value,
            "rejected": self.rejected,
            "request_digest": self.request_digest,
        }

    @property
    def rejected_keys(self) -> tuple[CandidateKey, ...]:
        return tuple(key for key, _ in self.rejected)

    @property
    def rejected_reasons(self) -> tuple[ErrorCode, ...]:
        return tuple(reason for _, reason in self.rejected)


@dataclass(frozen=True, slots=True)
class FocusState:
    context: ContextKey
    revision: int
    step: int
    items: tuple[FocusItem, ...]
    blocked: bool
    blocked_reasons: tuple[tuple[CandidateKey, ErrorCode], ...]
    last_receipt: Optional[TransitionReceipt]

    def __post_init__(self) -> None:
        if not isinstance(self.context, ContextKey):
            _fail(ErrorCode.INVALID_INPUT)
        _counter(self.revision)
        _counter(self.step)
        if not isinstance(self.blocked, bool):
            _fail(ErrorCode.INVALID_INPUT)
        items = _require_tuple(self.items)
        if len(items) > MAX_CATALOG_ITEMS:
            _fail(ErrorCode.LIMIT_EXCEEDED)
        keys = []
        total_bytes = 0
        for item in items:
            if not isinstance(item, FocusItem) or item.context != self.context:
                _fail(ErrorCode.SCOPE_MISMATCH)
            _validate_key_context(item.key, self.context)
            if item.observed_step > item.last_focused_step or item.last_focused_step > self.step:
                _fail(ErrorCode.INVALID_INPUT)
            if item.tier is PriorityTier.REQUIRED and not (
                item.integrity is Integrity.VERIFIED and item.applicability is Applicability.MATCH
            ):
                _fail(ErrorCode.REQUIRED_UNAVAILABLE)
            keys.append(item.key.as_tuple())
            total_bytes += len(item.text.encode("utf-8"))
        if len(set(keys)) != len(keys) or keys != sorted(keys):
            _fail(ErrorCode.INVALID_INPUT)
        if total_bytes > MAX_CATALOG_BYTES:
            _fail(ErrorCode.LIMIT_EXCEEDED)
        reasons = _require_tuple(self.blocked_reasons)
        reason_keys = []
        for entry in reasons:
            if not isinstance(entry, tuple) or len(entry) != 2 or not isinstance(entry[0], CandidateKey):
                _fail(ErrorCode.INVALID_INPUT)
            _validate_key_context(entry[0], self.context)
            _require_enum(entry[1], ErrorCode)
            if entry[0] not in {item.key for item in items}:
                _fail(ErrorCode.UNKNOWN_REFERENCE)
            reason_keys.append(entry[0].as_tuple())
        if len(set(reason_keys)) != len(reason_keys) or reason_keys != sorted(reason_keys):
            _fail(ErrorCode.INVALID_INPUT)
        if not self.blocked and reasons:
            _fail(ErrorCode.INVALID_INPUT)
        if self.revision == 0:
            if self.step != 0 or items or self.blocked or reasons or self.last_receipt is not None:
                _fail(ErrorCode.INVALID_INPUT)
        elif self.last_receipt is None:
            _fail(ErrorCode.INVALID_INPUT)
        if self.last_receipt is not None:
            if not isinstance(self.last_receipt, TransitionReceipt) or self.last_receipt.new_revision != self.revision:
                _fail(ErrorCode.INVALID_INPUT)
            if self.last_receipt.base_revision + 1 != self.revision:
                _fail(ErrorCode.INVALID_INPUT)
            rejected_keys = {key for key, _ in self.last_receipt.rejected}
            if not rejected_keys.issubset({item.key for item in items}):
                _fail(ErrorCode.UNKNOWN_REFERENCE)
            for key, reason in self.last_receipt.rejected:
                _validate_key_context(key, self.context)
                if self.last_receipt.outcome is Outcome.APPLIED and reason is ErrorCode.SOURCE_INVALID:
                    item = next(item for item in items if item.key == key)
                    if item.integrity is not Integrity.INVALID:
                        _fail(ErrorCode.INVALID_INPUT)
                if self.last_receipt.outcome is Outcome.APPLIED and reason is ErrorCode.APPLICABILITY_MISMATCH:
                    item = next(item for item in items if item.key == key)
                    if item.applicability is not Applicability.MISMATCH:
                        _fail(ErrorCode.INVALID_INPUT)
            if self.blocked:
                if (
                    self.last_receipt.outcome is not Outcome.BLOCKED
                    or not reasons
                    or self.last_receipt.rejected != reasons
                ):
                    _fail(ErrorCode.INVALID_INPUT)
            elif self.last_receipt.outcome is not Outcome.APPLIED:
                _fail(ErrorCode.INVALID_INPUT)

    @classmethod
    def initial(cls, context: ContextKey) -> "FocusState":
        if not isinstance(context, ContextKey):
            _fail(ErrorCode.INVALID_INPUT)
        return cls(context, 0, 0, (), False, (), None)

    def to_wire(self) -> dict[str, Any]:
        return {
            "blocked": self.blocked,
            "blocked_reasons": self.blocked_reasons,
            "context": self.context.to_wire(),
            "items": self.items,
            "last_receipt": self.last_receipt,
            "policy_version": POLICY_VERSION,
            "revision": self.revision,
            "step": self.step,
        }

    @property
    def policy_version(self) -> str:
        return POLICY_VERSION


@dataclass(frozen=True, slots=True)
class TransitionResult:
    state: FocusState
    receipt: TransitionReceipt

    def __post_init__(self) -> None:
        if not isinstance(self.state, FocusState) or not isinstance(self.receipt, TransitionReceipt):
            _fail(ErrorCode.INVALID_INPUT)

    @property
    def ordered_keys(self) -> tuple[CandidateKey, ...]:
        return tuple(item.key for item in self.state.items)

    @property
    def policy_version(self) -> str:
        return POLICY_VERSION


def _raw_request_payload(request: FocusRequest | RefreshRequest) -> list[Any]:
    return ["wm-operation/v1.1", request.context, request.kind, request.base_revision, request.step, request.to_wire()]


def _validate_raw_request_limits(request: FocusRequest | RefreshRequest) -> None:
    if isinstance(request, FocusRequest):
        if len(request.incoming) > MAX_INCOMING_ITEMS or len(request.priority_changes) > MAX_PRIORITY_CHANGES:
            _fail(ErrorCode.LIMIT_EXCEEDED)
        unique: dict[CandidateKey, FocusItem] = {}
        for item in request.incoming:
            old = unique.get(item.key)
            if old is not None and old != item:
                _fail(ErrorCode.CONFLICTING_REFERENCE)
            unique[item.key] = item
        aggregate = sum(len(item.text.encode("utf-8")) for item in unique.values())
    elif isinstance(request, RefreshRequest):
        if len(request.keys) > MAX_REQUEST_KEYS or len(request.resolutions) > MAX_REQUEST_KEYS:
            _fail(ErrorCode.LIMIT_EXCEEDED)
        unique_resolutions: dict[CandidateKey, ResolveResult] = {}
        for resolution in request.resolutions:
            old = unique_resolutions.get(resolution.key)
            if old is not None and old != resolution:
                _fail(ErrorCode.CONFLICTING_REFERENCE)
            unique_resolutions[resolution.key] = resolution
        aggregate = sum(
            len(resolution.text.encode("utf-8"))
            for resolution in unique_resolutions.values()
            if resolution.text is not None
        )
    else:
        _fail(ErrorCode.INVALID_INPUT)
    if aggregate > MAX_CATALOG_BYTES:
        _fail(ErrorCode.LIMIT_EXCEEDED)
    try:
        size = len(canonical_json(_raw_request_payload(request)).encode("utf-8"))
    except WorkingMemoryError:
        raise
    if size > MAX_REQUEST_BYTES:
        _fail(ErrorCode.LIMIT_EXCEEDED)


def normalize_request_body(request: FocusRequest | RefreshRequest) -> dict[str, Any]:
    if not isinstance(request, (FocusRequest, RefreshRequest)):
        _fail(ErrorCode.INVALID_INPUT)
    _validate_raw_request_limits(request)
    if isinstance(request, FocusRequest):
        incoming = _normalize_incoming(request.incoming)
        changes = _normalize_changes(request.priority_changes)
        return {"incoming": incoming, "priority_changes": changes}
    key_map = {key: key for key in request.keys}
    normalized_keys = tuple(sorted(key_map, key=lambda key: key.as_tuple()))
    if any(resolution.key not in key_map for resolution in request.resolutions):
        _fail(ErrorCode.RESOLUTION_SET_MISMATCH)
    resolution_map: dict[CandidateKey, ResolveResult] = {}
    for resolution in request.resolutions:
        old = resolution_map.get(resolution.key)
        if old is not None and old != resolution:
            _fail(ErrorCode.CONFLICTING_REFERENCE)
        resolution_map[resolution.key] = resolution
    normalized_resolutions = tuple(
        resolution_map.get(key) or ResolveResult(request.context, key, ResolveStatus.MISSING, None, None, None, None)
        for key in normalized_keys
    )
    return {"keys": normalized_keys, "resolutions": normalized_resolutions}


def request_digest(request: FocusRequest | RefreshRequest) -> str:
    body = normalize_request_body(request)
    payload = ["wm-operation/v1.1", request.context, request.kind, request.base_revision, request.step, body]
    if len(canonical_json(payload).encode("utf-8")) > MAX_REQUEST_BYTES:
        _fail(ErrorCode.LIMIT_EXCEEDED)
    return canonical_digest(payload)


def state_digest(state: FocusState) -> str:
    if not isinstance(state, FocusState):
        _fail(ErrorCode.INVALID_INPUT)
    return canonical_digest(["wm-state/v1.1", state])


__all__ = [
    "Applicability",
    "BudgetSpec",
    "BudgetUnit",
    "CandidateKey",
    "ContextKey",
    "ErrorCode",
    "EvidenceKey",
    "FocusItem",
    "FocusRequest",
    "FocusState",
    "Integrity",
    "LocatorKind",
    "MAX_CATALOG_BYTES",
    "MAX_CATALOG_ITEMS",
    "MAX_INCOMING_ITEMS",
    "MAX_ITEM_TEXT_BYTES",
    "MAX_INT",
    "MAX_PRIORITY_CHANGES",
    "MAX_REQUEST_BYTES",
    "OperationKind",
    "OccurrenceKind",
    "OccurrenceRef",
    "Outcome",
    "POLICY_VERSION",
    "PriorityTier",
    "Pack",
    "RefreshRequest",
    "ResolveResult",
    "ResolveStatus",
    "ResolutionStatus",
    "Scope",
    "TaskKey",
    "TransitionReceipt",
    "TransitionResult",
    "WorkingMemoryError",
    "canonical_digest",
    "canonical_json",
    "normalize_request_body",
    "request_digest",
    "state_digest",
]
