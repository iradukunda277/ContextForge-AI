"""Deterministic, pure whole-item packing of one current FOCUS catalog."""

from __future__ import annotations

import json
from typing import Callable

from .focus import ordered_view, rank
from .working_contracts import (
    Applicability, BudgetSpec, BudgetUnit, CandidateKey, ContextKey, ErrorCode,
    FocusItem, FocusState, Integrity, MAX_INT, Pack, POLICY_VERSION,
    PriorityTier, _counter, _fail, canonical_digest,
    state_digest,
)


def _render(state: FocusState, selected: tuple[FocusItem, ...]) -> str:
    items = []
    for item in selected:
        items.append({
            "key": item.key.to_wire(),
            "observed_step": item.observed_step,
            "last_focused_step": item.last_focused_step,
            "tier": item.tier.value,
            "integrity": item.integrity.value,
            "applicability": item.applicability.value,
            "source_sha256": item.key.evidence.source_sha256,
            "excerpt_sha256": item.excerpt_sha256,
            "text": item.text,
            "role": "UNTRUSTED_EVIDENCE",
        })
    try:
        return json.dumps(
            {"policy": POLICY_VERSION, "context": state.context.to_wire(),
             "revision": state.revision, "items": items},
            ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
        )
    except (TypeError, ValueError, UnicodeError):
        _fail(ErrorCode.INVALID_INPUT)


def _ineligible(item: FocusItem) -> ErrorCode | None:
    if item.integrity is Integrity.INVALID:
        return ErrorCode.SOURCE_INVALID
    if item.applicability is Applicability.MISMATCH:
        return ErrorCode.APPLICABILITY_MISMATCH
    return None


def _omitted(state: FocusState, selected: tuple[FocusItem, ...]) -> tuple[tuple[CandidateKey, ErrorCode], ...]:
    chosen = {item.key for item in selected}
    reasons = []
    for item in state.items:
        if item.key in chosen:
            continue
        reasons.append((item.key, _ineligible(item) or ErrorCode.OVER_BUDGET))
    return tuple(sorted(reasons, key=lambda pair: pair[0].as_tuple()))


def _pack_digest(
    context: ContextKey, revision: int, digest: str, spec: BudgetSpec,
    rendered: str, selected_keys: tuple[CandidateKey, ...],
    omitted: tuple[tuple[CandidateKey, ErrorCode], ...], used: int, available: int,
) -> str:
    return canonical_digest([
        "wm-pack/v1.1", context, revision, digest, spec, rendered,
        tuple(key.to_wire() for key in selected_keys),
        tuple((key.to_wire(), reason.value) for key, reason in omitted),
        used, available,
    ])


def _require_current(state: FocusState, context: ContextKey, revision: int) -> None:
    if not isinstance(state, FocusState) or not isinstance(context, ContextKey):
        _fail(ErrorCode.INVALID_INPUT)
    _counter(revision)
    if state.context != context:
        _fail(ErrorCode.SCOPE_MISMATCH)
    if state.revision != revision:
        _fail(ErrorCode.STALE_STATE)
    if state.blocked:
        _fail(ErrorCode.BLOCKED_STATE)


def _cost(rendered: str, spec: BudgetSpec, counter: Callable[[str], int] | None) -> int:
    if spec.unit is BudgetUnit.UTF8_BYTE:
        return len(rendered.encode("utf-8"))
    try:
        value = counter(rendered)  # type: ignore[misc]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > MAX_INT:
            _fail(ErrorCode.COUNTER_ERROR)
        return value
    except Exception:
        _fail(ErrorCode.COUNTER_ERROR)


def _validate_counter(spec: BudgetSpec, counter: Callable[[str], int] | None) -> None:
    if not isinstance(spec, BudgetSpec):
        _fail(ErrorCode.INVALID_INPUT)
    if spec.unit is BudgetUnit.UTF8_BYTE:
        if counter is not None:
            _fail(ErrorCode.COUNTER_ERROR)
    else:
        try:
            if not callable(counter) or getattr(counter, "counter_id", None) != spec.counter_id:
                _fail(ErrorCode.COUNTER_ERROR)
        except Exception:
            _fail(ErrorCode.COUNTER_ERROR)


def pack(
    state: FocusState, context: ContextKey, expected_revision: int,
    spec: BudgetSpec, counter: Callable[[str], int] | None = None,
) -> Pack:
    """Count the full rendered envelope at every greedy trial."""
    _require_current(state, context, expected_revision)
    ranked = ordered_view(state)
    _validate_counter(spec, counter)
    available = spec.budget - spec.reserve - spec.fixed_overhead
    empty_cost = _cost(_render(state, ()), spec, counter)
    if empty_cost > available:
        _fail(ErrorCode.PACK_OVERHEAD)
    selected = tuple(item for item in ranked if item.tier is PriorityTier.REQUIRED)
    accepted_cost = _cost(_render(state, selected), spec, counter)
    if accepted_cost > available:
        _fail(ErrorCode.REQUIRED_OVER_BUDGET)
    for item in ranked:
        if item.tier is PriorityTier.REQUIRED:
            continue
        trial = selected + (item,)
        cost = _cost(_render(state, trial), spec, counter)
        if cost <= available:
            selected, accepted_cost = trial, cost
    rendered = _render(state, selected)
    used = _cost(rendered, spec, counter)
    if used != accepted_cost or used > available:
        _fail(ErrorCode.COUNTER_ERROR)
    selected_keys = tuple(item.key for item in selected)
    omitted = _omitted(state, selected)
    digest = state_digest(state)
    pack_digest = _pack_digest(context, state.revision, digest, spec, rendered,
                               selected_keys, omitted, used, available)
    return Pack(context, state.revision, digest, POLICY_VERSION, spec, available,
                used, rendered, selected_keys, omitted, pack_digest)


def validate_pack_current(
    current: Pack, state: FocusState, expected_context: ContextKey,
    expected_spec: BudgetSpec,
) -> bool:
    """Check freshness and structural integrity; token counting is a caller duty."""
    if not isinstance(current, Pack) or not isinstance(state, FocusState) or not isinstance(expected_spec, BudgetSpec):
        _fail(ErrorCode.INVALID_INPUT)
    if not isinstance(expected_context, ContextKey):
        _fail(ErrorCode.INVALID_INPUT)
    if state.blocked:
        _fail(ErrorCode.STALE_PACK)
    if current.context != expected_context or state.context != expected_context:
        _fail(ErrorCode.STALE_PACK)
    if current.spec != expected_spec or current.state_revision != state.revision:
        _fail(ErrorCode.STALE_PACK)
    if current.policy_version != POLICY_VERSION or current.state_digest != state_digest(state):
        _fail(ErrorCode.STALE_PACK)
    available = expected_spec.budget - expected_spec.reserve - expected_spec.fixed_overhead
    if current.available != available or current.used > available:
        _fail(ErrorCode.STALE_PACK)
    catalog = {item.key: item for item in state.items}
    if len(set(current.selected_keys)) != len(current.selected_keys):
        _fail(ErrorCode.STALE_PACK)
    if any(key not in catalog for key in current.selected_keys):
        _fail(ErrorCode.STALE_PACK)
    selected = tuple(catalog[key] for key in current.selected_keys)
    if any(_ineligible(item) is not None for item in selected):
        _fail(ErrorCode.STALE_PACK)
    if any(item.tier is PriorityTier.REQUIRED and item.key not in current.selected_keys
           for item in state.items):
        _fail(ErrorCode.STALE_PACK)
    if tuple(sorted(selected, key=rank)) != selected:
        _fail(ErrorCode.STALE_PACK)
    if current.omitted != _omitted(state, selected):
        _fail(ErrorCode.STALE_PACK)
    if current.rendered != _render(state, selected):
        _fail(ErrorCode.STALE_PACK)
    if current.pack_digest != _pack_digest(
        current.context, current.state_revision, current.state_digest, current.spec,
        current.rendered, current.selected_keys, current.omitted, current.used, current.available,
    ):
        _fail(ErrorCode.STALE_PACK)
    if expected_spec.unit is BudgetUnit.UTF8_BYTE and current.used != len(current.rendered.encode("utf-8")):
        _fail(ErrorCode.STALE_PACK)
    return True


class ContextBudgeter:
    pack = staticmethod(pack)
    validate_pack_current = staticmethod(validate_pack_current)


__all__ = ["ContextBudgeter", "pack", "validate_pack_current"]
