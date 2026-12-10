"""Pure CF-M01-FOCUS transitions and deterministic attentional ordering."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable

from .working_contracts import (
    Applicability,
    CandidateKey,
    ContextKey,
    ErrorCode,
    FocusItem,
    FocusRequest,
    FocusState,
    Integrity,
    MAX_CATALOG_BYTES,
    MAX_CATALOG_ITEMS,
    MAX_INT,
    OperationKind,
    Outcome,
    PriorityTier,
    TransitionReceipt,
    TransitionResult,
    RefreshRequest,
    WorkingMemoryError,
    _counter,
    _fail,
    _require_enum,
    normalize_request_body,
    request_digest,
    state_digest,
)


def _same_context(left: ContextKey, right: ContextKey) -> None:
    if left != right:
        _fail(ErrorCode.SCOPE_MISMATCH)


def _key_in_context(key: CandidateKey, context: ContextKey) -> None:
    project_id = context.task.scope.project_id
    if key.occurrence.project_id != project_id or key.evidence.project_id != project_id:
        _fail(ErrorCode.SCOPE_MISMATCH)


def _validate_request_against_context(state: FocusState, request: FocusRequest | RefreshRequest) -> dict[str, Any]:
    if not isinstance(state, FocusState) or not isinstance(request, (FocusRequest, RefreshRequest)):
        _fail(ErrorCode.INVALID_INPUT)
    _same_context(state.context, request.context)
    body = normalize_request_body(request)
    if isinstance(request, FocusRequest):
        for item in request.incoming:
            _same_context(item.context, request.context)
            _key_in_context(item.key, request.context)
            if item.last_focused_step > request.step:
                _fail(ErrorCode.STALE_STEP)
        for key, tier in request.priority_changes:
            _key_in_context(key, request.context)
            _require_enum(tier, PriorityTier)
    else:
        for key in request.keys:
            _key_in_context(key, request.context)
        for resolution in request.resolutions:
            _same_context(resolution.context, request.context)
            _key_in_context(resolution.key, request.context)
    return body


def _supported(item: FocusItem) -> bool:
    return item.integrity is Integrity.VERIFIED and item.applicability is Applicability.MATCH


def _eligible(item: FocusItem) -> bool:
    return item.integrity is not Integrity.INVALID and item.applicability is not Applicability.MISMATCH


def rank(item: FocusItem) -> tuple[Any, ...]:
    if not isinstance(item, FocusItem):
        _fail(ErrorCode.INVALID_INPUT)
    return (
        item.tier.value_index,
        0 if _supported(item) else 1,
        -item.last_focused_step,
        -item.observed_step,
        item.key.as_tuple(),
    )


def _catalog_limits(items: tuple[FocusItem, ...]) -> None:
    if len(items) > MAX_CATALOG_ITEMS:
        _fail(ErrorCode.LIMIT_EXCEEDED)
    total = sum(len(item.text.encode("utf-8")) for item in items)
    if total > MAX_CATALOG_BYTES:
        _fail(ErrorCode.LIMIT_EXCEEDED)


def _reasons(items: tuple[FocusItem, ...]) -> tuple[tuple[CandidateKey, ErrorCode], ...]:
    reasons = []
    for item in items:
        if item.integrity is Integrity.INVALID:
            reasons.append((item.key, ErrorCode.SOURCE_INVALID))
        elif item.applicability is Applicability.MISMATCH:
            reasons.append((item.key, ErrorCode.APPLICABILITY_MISMATCH))
    return tuple(sorted(reasons, key=lambda pair: pair[0].as_tuple()))


def _apply_focus(state: FocusState, body: dict[str, Any], request: FocusRequest) -> tuple[tuple[FocusItem, ...], bool, tuple, Outcome]:
    if state.blocked:
        _fail(ErrorCode.BLOCKED_STATE)
    catalog = {item.key: item for item in state.items}
    for item in body["incoming"]:
        _same_context(item.context, state.context)
        _key_in_context(item.key, state.context)
        if item.observed_step > request.step or item.last_focused_step > request.step:
            _fail(ErrorCode.STALE_STEP)
        existing = catalog.get(item.key)
        if existing is not None and existing != item:
            _fail(ErrorCode.CONFLICTING_REFERENCE)
        catalog[item.key] = item

    for key, tier in body["priority_changes"]:
        _key_in_context(key, state.context)
        old = catalog.get(key)
        if old is None:
            _fail(ErrorCode.UNKNOWN_REFERENCE)
        if old.tier is PriorityTier.REQUIRED and tier is not PriorityTier.REQUIRED:
            _fail(ErrorCode.INVALID_INPUT)
        catalog[key] = replace(old, tier=tier)

    items = tuple(sorted(catalog.values(), key=lambda item: item.key.as_tuple()))
    _catalog_limits(items)
    for item in items:
        if item.tier is PriorityTier.REQUIRED and not _supported(item):
            _fail(ErrorCode.REQUIRED_UNAVAILABLE)
    return items, False, _reasons(items), Outcome.APPLIED


def transition(
    state: FocusState,
    request: FocusRequest | RefreshRequest,
    apply: Callable[[FocusState, dict[str, Any], FocusRequest | RefreshRequest], tuple[tuple[FocusItem, ...], bool, tuple, Outcome]] | None = None,
) -> TransitionResult:
    """Apply one revision-scoped request, with immediate exact replay semantics."""

    body = _validate_request_against_context(state, request)
    digest = request_digest(request)
    last = state.last_receipt
    if last is not None and request.base_revision == last.base_revision:
        if digest != last.request_digest:
            _fail(ErrorCode.OPERATION_CONFLICT)
        return TransitionResult(state, last)
    if request.base_revision != state.revision:
        _fail(ErrorCode.STALE_STATE)
    if request.step < state.step:
        _fail(ErrorCode.STALE_STEP)
    if state.revision == MAX_INT:
        _fail(ErrorCode.LIMIT_EXCEEDED)

    if apply is None and not isinstance(request, FocusRequest):
        _fail(ErrorCode.INVALID_INPUT)
    apply_fn = apply or _apply_focus
    items, blocked, reasons, outcome = apply_fn(state, body, request)
    _catalog_limits(items)
    items = tuple(sorted(items, key=lambda item: item.key.as_tuple()))
    rejected = tuple(reasons)
    receipt = TransitionReceipt(
        state.revision,
        state.revision + 1,
        digest,
        request.kind,
        outcome,
        rejected,
    )
    new_state = FocusState(
        state.context,
        state.revision + 1,
        request.step,
        items,
        blocked,
        rejected if blocked else (),
        receipt,
    )
    return TransitionResult(new_state, receipt)


def update_focus(
    state: FocusState,
    request_or_incoming: FocusRequest | tuple[FocusItem, ...],
    priority_changes: tuple[tuple[CandidateKey, PriorityTier], ...] = (),
    step: int | None = None,
) -> TransitionResult:
    """Update focus using either a complete request or convenient raw fields."""

    if isinstance(request_or_incoming, FocusRequest):
        if priority_changes or step is not None:
            _fail(ErrorCode.INVALID_INPUT)
        request = request_or_incoming
    else:
        if step is None:
            _fail(ErrorCode.INVALID_INPUT)
        request = FocusRequest(state.context, state.revision, step, request_or_incoming, priority_changes)
    return transition(state, request)


def ordered_view(state: FocusState) -> tuple[FocusItem, ...]:
    if not isinstance(state, FocusState):
        _fail(ErrorCode.INVALID_INPUT)
    if state.blocked:
        _fail(ErrorCode.BLOCKED_STATE)
    return tuple(sorted((item for item in state.items if _eligible(item)), key=rank))


class FocusBuffer:
    """Small stateless facade for callers that prefer a component name."""

    @staticmethod
    def initial(context: ContextKey) -> FocusState:
        return FocusState.initial(context)

    @staticmethod
    def update(state: FocusState, request: FocusRequest) -> TransitionResult:
        return transition(state, request)

    @staticmethod
    def ordered(state: FocusState) -> tuple[FocusItem, ...]:
        return ordered_view(state)


__all__ = [
    "FocusBuffer",
    "ordered_view",
    "rank",
    "request_digest",
    "state_digest",
    "transition",
    "update_focus",
]
