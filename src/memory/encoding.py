"""Pure, deterministic preparation of immutable episodic observations.

This module intentionally performs no I/O. It converts a fully supplied
episode into a canonical, typed record; it does not assert that the record or
any referenced evidence has been committed or verified.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum

from .working_contracts import CandidateKey, EvidenceKey, LocatorKind, OccurrenceKind, OccurrenceRef, Scope


MAX_ID_BYTES = 256
MAX_PAYLOAD_BYTES = 16_384
MAX_COMPONENT_VERSIONS = 128
MAX_SOURCE_REFS = 128
MAX_REQUEST_BYTES = 1_048_576
MAX_FEATURES = 128
_TIMESTAMP_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{6}Z")
_FEATURE_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)


class EventErrorCode(str, Enum):
    INVALID_INPUT = "INVALID_INPUT"
    LIMIT_EXCEEDED = "LIMIT_EXCEEDED"
    SCOPE_MISMATCH = "SCOPE_MISMATCH"
    EVENT_CONFLICT = "EVENT_CONFLICT"
    EXISTING_INTEGRITY = "EXISTING_INTEGRITY"


class EventError(ValueError):
    """Typed failure from pure episodic validation or retry comparison."""

    def __init__(self, code: EventErrorCode):
        if not isinstance(code, EventErrorCode):
            raise TypeError("code must be EventErrorCode")
        self.code = code
        super().__init__(code.value)


class EventKind(str, Enum):
    USER_MESSAGE = "USER_MESSAGE"
    AGENT_MESSAGE = "AGENT_MESSAGE"
    TOOL_RESULT = "TOOL_RESULT"
    TEST_RESULT = "TEST_RESULT"
    SOURCE_OBSERVATION = "SOURCE_OBSERVATION"
    DECISION = "DECISION"


class OriginKind(str, Enum):
    USER_REPORTED = "USER_REPORTED"
    MODEL_GENERATED = "MODEL_GENERATED"
    TOOL_REPORTED = "TOOL_REPORTED"
    SOURCE_OBSERVED = "SOURCE_OBSERVED"


class SourceStatus(str, Enum):
    UNASSESSED = "UNASSESSED"


class EncodeDisposition(str, Enum):
    NEW = "NEW"
    REUSED = "REUSED"


def _invalid() -> None:
    raise EventError(EventErrorCode.INVALID_INPUT)


def _text(value: object, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        _invalid()
    try:
        encoded = value.encode("utf-8", "strict")
    except UnicodeEncodeError:
        _invalid()
    if not allow_empty and (not value or value.strip() != value):
        _invalid()
    if "\x00" in value or "\x1f" in value:
        _invalid()
    if len(encoded) > MAX_ID_BYTES:
        raise EventError(EventErrorCode.LIMIT_EXCEEDED)
    return value


def _optional_id(value: object) -> str | None:
    if value is None:
        return None
    return _text(value)


def _timestamp(value: object, *, optional: bool = False) -> str | None:
    if optional and value is None:
        return None
    if not isinstance(value, str) or _TIMESTAMP_RE.fullmatch(value) is None:
        _invalid()
    try:
        parts = (int(value[0:4]), int(value[5:7]), int(value[8:10]), int(value[11:13]), int(value[14:16]), int(value[17:19]), int(value[20:26]))
        datetime(*parts[:6], parts[6], tzinfo=timezone.utc)
    except (TypeError, ValueError, OverflowError):
        _invalid()
    return value


def _scope(value: object) -> Scope:
    if not isinstance(value, Scope):
        _invalid()
    # Scope is an accepted contract, but revalidate its public fields in case
    # an instance was altered through low-level means after construction.
    _text(value.project_id)
    _text(value.actor_id)
    return value


def _canonical(value: object) -> str:
    try:
        return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError, UnicodeError):
        _invalid()


def _hash(value: object) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _scope_wire(scope: Scope) -> dict[str, str]:
    return {"actor_id": scope.actor_id, "project_id": scope.project_id}


def _evidence_wire(evidence: EvidenceKey) -> dict[str, object]:
    # Explicit public fields only; avoid relying on generic conversion or
    # private helpers from the shared M01 contract.
    return {
        "end": evidence.end,
        "locator_kind": evidence.locator_kind.value,
        "locator_literal": evidence.locator_literal,
        "project_id": evidence.project_id,
        "revision_id": evidence.revision_id,
        "source_sha256": evidence.source_sha256,
        "start": evidence.start,
    }


def _candidate_wire(candidate: CandidateKey) -> dict[str, object]:
    return {
        "evidence": _evidence_wire(candidate.evidence),
        "occurrence": {
            "kind": candidate.occurrence.kind.value,
            "occurrence_id": candidate.occurrence.occurrence_id,
            "project_id": candidate.occurrence.project_id,
        },
    }


@dataclass(frozen=True, slots=True)
class EventContext:
    task_id: str | None
    environment_id: str | None
    model_id: str | None
    component_versions: tuple[tuple[str, str], ...]
    prior_snapshot_id: str | None

    def __post_init__(self) -> None:
        _optional_id(self.task_id)
        _optional_id(self.environment_id)
        _optional_id(self.model_id)
        _optional_id(self.prior_snapshot_id)
        if not isinstance(self.component_versions, tuple):
            _invalid()
        if len(self.component_versions) > MAX_COMPONENT_VERSIONS:
            raise EventError(EventErrorCode.LIMIT_EXCEEDED)
        for pair in self.component_versions:
            if not isinstance(pair, tuple) or len(pair) != 2:
                _invalid()
            _text(pair[0])
            _text(pair[1])


@dataclass(frozen=True, slots=True)
class EventSource:
    snapshot_id: str
    candidate: CandidateKey

    def __post_init__(self) -> None:
        _text(self.snapshot_id)
        if not isinstance(self.candidate, CandidateKey):
            _invalid()
        _validate_candidate(self.candidate)


@dataclass(frozen=True, slots=True)
class EpisodeInput:
    scope: Scope
    producer_id: str
    event_id: str
    kind: EventKind
    origin: OriginKind
    occurred_at: str | None
    observed_at: str
    context: EventContext
    payload: str
    source_refs: tuple[EventSource, ...]

    def __post_init__(self) -> None:
        _validate_request_fields(self)

    def to_wire(self) -> dict[str, object]:
        return _input_wire(self)


@dataclass(frozen=True, slots=True)
class PreparedEpisode:
    input: EpisodeInput
    event_key: str
    content_hash: str
    context_key: str
    record_digest: str
    features: tuple[str, ...]
    features_truncated: bool
    source_status: SourceStatus

    def __post_init__(self) -> None:
        if not isinstance(self.input, EpisodeInput):
            _invalid()
        for digest in (self.event_key, self.content_hash, self.context_key, self.record_digest):
            if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                _invalid()
        if not isinstance(self.features, tuple) or len(self.features) > MAX_FEATURES:
            _invalid()
        for feature in self.features:
            if not isinstance(feature, str) or not feature:
                _invalid()
            try:
                feature.encode("utf-8", "strict")
            except UnicodeEncodeError:
                _invalid()
        if self.features != tuple(sorted(set(self.features))):
            _invalid()
        if not isinstance(self.features_truncated, bool) or not isinstance(self.source_status, SourceStatus):
            _invalid()


@dataclass(frozen=True, slots=True)
class EncodeResult:
    episode: PreparedEpisode
    disposition: EncodeDisposition

    def __post_init__(self) -> None:
        if not isinstance(self.episode, PreparedEpisode) or not isinstance(self.disposition, EncodeDisposition):
            _invalid()


def _validate_candidate(candidate: object) -> CandidateKey:
    if not isinstance(candidate, CandidateKey):
        _invalid()
    occurrence = candidate.occurrence
    evidence = candidate.evidence
    if not isinstance(occurrence, OccurrenceRef) or not isinstance(evidence, EvidenceKey):
        _invalid()
    _text(occurrence.project_id)
    _text(occurrence.occurrence_id)
    _text(evidence.project_id)
    _text(evidence.revision_id)
    if not isinstance(occurrence.kind, OccurrenceKind):
        _invalid()
    if occurrence.kind not in (OccurrenceKind.SNAP_NODE, OccurrenceKind.SNAP_LINK, OccurrenceKind.SOURCE_REF):
        _invalid()
    if not isinstance(evidence, EvidenceKey) or not isinstance(evidence.locator_kind, LocatorKind):
        _invalid()
    if evidence.locator_kind is LocatorKind.PAGE:
        _invalid()
    # Reconstruct accepted identity objects to rerun their validators rather
    # than accessing any private M01 routines.
    try:
        EvidenceKey(
            evidence.project_id, evidence.revision_id, evidence.locator_kind,
            evidence.locator_literal, evidence.start, evidence.end, evidence.source_sha256,
        )
        rebuilt_occurrence = OccurrenceRef(occurrence.project_id, occurrence.kind, occurrence.occurrence_id)
        rebuilt = CandidateKey(rebuilt_occurrence, EvidenceKey(
            evidence.project_id, evidence.revision_id, evidence.locator_kind,
            evidence.locator_literal, evidence.start, evidence.end, evidence.source_sha256,
        ))
    except (TypeError, ValueError, AttributeError):
        _invalid()
    if rebuilt != candidate:
        _invalid()
    return candidate


def _normalize_context(context: EventContext) -> EventContext:
    if not isinstance(context, EventContext):
        _invalid()
    pairs: dict[str, str] = {}
    for pair in context.component_versions:
        if not isinstance(pair, tuple) or len(pair) != 2:
            _invalid()
        component, version = _text(pair[0]), _text(pair[1])
        old = pairs.get(component)
        if old is not None and old != version:
            _invalid()
        pairs[component] = version
    return EventContext(
        _optional_id(context.task_id), _optional_id(context.environment_id),
        _optional_id(context.model_id), tuple(sorted(pairs.items())),
        _optional_id(context.prior_snapshot_id),
    )


def _source_wire(source: EventSource) -> dict[str, object]:
    return {"candidate": _candidate_wire(source.candidate), "snapshot_id": source.snapshot_id}


def _normalize_sources(scope: Scope, sources: tuple[EventSource, ...]) -> tuple[EventSource, ...]:
    if not isinstance(sources, tuple):
        _invalid()
    if len(sources) > MAX_SOURCE_REFS:
        raise EventError(EventErrorCode.LIMIT_EXCEEDED)
    by_wire: dict[str, EventSource] = {}
    for source in sources:
        if not isinstance(source, EventSource):
            _invalid()
        snapshot_id = _text(source.snapshot_id)
        candidate = _validate_candidate(source.candidate)
        if candidate.occurrence.project_id != scope.project_id or candidate.evidence.project_id != scope.project_id:
            raise EventError(EventErrorCode.SCOPE_MISMATCH)
        normalized = EventSource(snapshot_id, candidate)
        by_wire[_canonical(_source_wire(normalized))] = normalized
    return tuple(by_wire[key] for key in sorted(by_wire))


def _validate_request_fields(request: object) -> None:
    if not isinstance(request, EpisodeInput):
        _invalid()
    scope = _scope(request.scope)
    _text(request.producer_id)
    _text(request.event_id)
    if not isinstance(request.kind, EventKind) or not isinstance(request.origin, OriginKind):
        _invalid()
    occurred = _timestamp(request.occurred_at, optional=True)
    observed = _timestamp(request.observed_at)
    if occurred is not None and occurred > observed:
        _invalid()
    if not isinstance(request.context, EventContext):
        _invalid()
    _normalize_context(request.context)
    if not isinstance(request.payload, str):
        _invalid()
    try:
        payload_bytes = request.payload.encode("utf-8", "strict")
    except UnicodeEncodeError:
        _invalid()
    if len(payload_bytes) > MAX_PAYLOAD_BYTES:
        raise EventError(EventErrorCode.LIMIT_EXCEEDED)
    _normalize_sources(scope, request.source_refs)


def _context_wire(context: EventContext) -> dict[str, object]:
    return {
        "task_id": context.task_id,
        "environment_id": context.environment_id,
        "model_id": context.model_id,
        "component_versions": [[component, version] for component, version in context.component_versions],
        "prior_snapshot_id": context.prior_snapshot_id,
    }


def _input_wire(request: EpisodeInput) -> dict[str, object]:
    return {
        "schema": 1,
        "scope": _scope_wire(request.scope),
        "producer_id": request.producer_id,
        "event_id": request.event_id,
        "kind": request.kind.value,
        "origin": request.origin.value,
        "occurred_at": request.occurred_at,
        "observed_at": request.observed_at,
        "context": _context_wire(request.context),
        "payload": request.payload,
        "source_refs": [_source_wire(item) for item in request.source_refs],
    }


def _normalized_input(request: EpisodeInput) -> EpisodeInput:
    _validate_request_fields(request)
    scope = _scope(request.scope)
    return EpisodeInput(
        scope, _text(request.producer_id), _text(request.event_id), request.kind, request.origin,
        _timestamp(request.occurred_at, optional=True), _timestamp(request.observed_at),
        _normalize_context(request.context), request.payload, _normalize_sources(scope, request.source_refs),
    )


def _prepare_event(request: EpisodeInput) -> PreparedEpisode:
    normalized = _normalized_input(request)
    wire = _input_wire(normalized)
    if len(_canonical(wire).encode("utf-8")) > MAX_REQUEST_BYTES:
        raise EventError(EventErrorCode.LIMIT_EXCEEDED)
    scope = _scope(normalized.scope)
    words = sorted(set(_FEATURE_RE.findall(normalized.payload.casefold())))
    features = tuple(words[:MAX_FEATURES])
    return PreparedEpisode(
        normalized,
        _hash(["cf-event/v1", _scope_wire(scope), normalized.producer_id, normalized.event_id]),
        hashlib.sha256(normalized.payload.encode("utf-8", "strict")).hexdigest(),
        _hash(["cf-event-context/v1", _scope_wire(scope), _context_wire(normalized.context)]),
        _hash(["cf-event-record/v1", wire]),
        features,
        len(words) > MAX_FEATURES,
        SourceStatus.UNASSESSED,
    )


def prepare_event(request: EpisodeInput) -> PreparedEpisode:
    try:
        return _prepare_event(request)
    except EventError:
        raise
    except (AttributeError, TypeError, UnicodeError, OverflowError) as exc:
        raise EventError(EventErrorCode.INVALID_INPUT) from exc


def _prepared_integrity(existing: PreparedEpisode) -> PreparedEpisode:
    if not isinstance(existing, PreparedEpisode):
        raise EventError(EventErrorCode.EXISTING_INTEGRITY)
    try:
        PreparedEpisode.__post_init__(existing)
        recomputed = prepare_event(existing.input)
    except (EventError, AttributeError, TypeError, UnicodeError, OverflowError) as exc:
        raise EventError(EventErrorCode.EXISTING_INTEGRITY) from exc
    if recomputed != existing:
        raise EventError(EventErrorCode.EXISTING_INTEGRITY)
    return recomputed


def encode(request: EpisodeInput, existing: PreparedEpisode | None = None) -> EncodeResult:
    # Validate the incoming request fully before reading retry contents.
    prepared = prepare_event(request)
    if existing is None:
        return EncodeResult(prepared, EncodeDisposition.NEW)
    if not isinstance(existing, PreparedEpisode):
        raise EventError(EventErrorCode.EXISTING_INTEGRITY)
    if isinstance(existing.input, EpisodeInput) and isinstance(existing.input.scope, Scope):
        if existing.input.scope != prepared.input.scope:
            raise EventError(EventErrorCode.SCOPE_MISMATCH)
    stored = _prepared_integrity(existing)
    if stored.event_key != prepared.event_key:
        raise EventError(EventErrorCode.EXISTING_INTEGRITY)
    if stored.record_digest == prepared.record_digest and _canonical(_input_wire(stored.input)) == _canonical(_input_wire(prepared.input)):
        return EncodeResult(existing, EncodeDisposition.REUSED)
    raise EventError(EventErrorCode.EVENT_CONFLICT)


__all__ = [
    "EncodeDisposition", "EncodeResult", "EpisodeInput", "EventContext", "EventError",
    "EventErrorCode", "EventKind", "EventSource", "OriginKind", "PreparedEpisode",
    "SourceStatus", "encode", "prepare_event",
]
