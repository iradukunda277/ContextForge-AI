"""Pure reactivation and complete recovery of known working-memory references."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from typing import Any

from .focus import transition
from .working_contracts import (
    Applicability, CandidateKey, ErrorCode, FocusItem, FocusState, Integrity,
    OperationKind, Outcome, RefreshRequest, ResolveResult, ResolveStatus,
    TransitionResult, _fail,
)


def _eligible(item: FocusItem) -> bool:
    return item.integrity is not Integrity.INVALID and item.applicability is not Applicability.MISMATCH


def _compare_resolution(old: FocusItem, result: ResolveResult) -> ErrorCode | None:
    if result.status is ResolveStatus.MISSING:
        return ErrorCode.MISSING_REFERENCE
    if result.status is ResolveStatus.INVALID:
        return ErrorCode.SOURCE_INVALID
    if result.status is ResolveStatus.UNAVAILABLE:
        return ErrorCode.RESOLUTION_UNAVAILABLE
    # ResolveResult normally checks this at construction. Check again at this
    # boundary so a malformed supplied FOUND payload never becomes evidence.
    if result.status is not ResolveStatus.FOUND or not isinstance(result.text, str):
        return ErrorCode.SOURCE_INVALID
    try:
        digest = hashlib.sha256(result.text.encode("utf-8", "strict")).hexdigest()
    except UnicodeEncodeError:
        return ErrorCode.SOURCE_INVALID
    if digest != result.excerpt_sha256:
        return ErrorCode.SOURCE_INVALID
    if (
        result.context != old.context
        or result.key != old.key
        or result.text != old.text
        or result.excerpt_sha256 != old.excerpt_sha256
        or result.integrity is not old.integrity
        or result.applicability is not old.applicability
    ):
        return ErrorCode.SOURCE_CHANGED
    return None


def _apply_refresh(
    state: FocusState, body: dict[str, Any], request: RefreshRequest,
) -> tuple[tuple[FocusItem, ...], bool, tuple[tuple[CandidateKey, ErrorCode], ...], Outcome]:
    keys: tuple[CandidateKey, ...] = body["keys"]
    catalog = {item.key: item for item in state.items}
    if request.kind is OperationKind.RECOVER:
        if not state.blocked or set(keys) != {item.key for item in state.items if _eligible(item)}:
            _fail(ErrorCode.RECOVERY_REQUIRED)
    elif state.blocked:
        _fail(ErrorCode.BLOCKED_STATE)

    for key in keys:
        item = catalog.get(key)
        if item is None:
            _fail(ErrorCode.UNKNOWN_REFERENCE)
        if not _eligible(item):
            _fail(ErrorCode.SOURCE_INVALID)

    resolutions = {result.key: result for result in body["resolutions"]}
    reasons = tuple(
        (key, reason)
        for key in keys
        if (reason := _compare_resolution(catalog[key], resolutions[key])) is not None
    )
    if reasons:
        return state.items, True, reasons, Outcome.BLOCKED

    for key in keys:
        catalog[key] = replace(catalog[key], last_focused_step=request.step)
    return tuple(catalog.values()), False, (), Outcome.APPLIED


def refresh(state: FocusState, request: RefreshRequest) -> TransitionResult:
    """Apply a REFRESH or RECOVER request through the shared revision slot."""
    if not isinstance(request, RefreshRequest):
        _fail(ErrorCode.INVALID_INPUT)
    return transition(state, request, _apply_refresh)


class RefreshPolicy:
    refresh = staticmethod(refresh)


__all__ = ["RefreshPolicy", "refresh"]
