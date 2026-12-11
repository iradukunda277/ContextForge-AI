"""Pure, deterministic lexical recognition of earlier episodic records."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction

from .encoding import EventContext, EventError, PreparedEpisode, prepare_event
from .working_contracts import Scope


MAX_INT = 2**63 - 1
POLICY_VERSION = "rtar/v1"
_WORDS = re.compile(r"[^\W_]+", flags=re.UNICODE)


class RTARErrorCode(str, Enum):
    INVALID_INPUT = "INVALID_INPUT"
    INVALID_VIEW = "INVALID_VIEW"
    LIMIT_EXCEEDED = "LIMIT_EXCEEDED"
    SCOPE_MISMATCH = "SCOPE_MISMATCH"
    EVENT_CONFLICT = "EVENT_CONFLICT"


class RTARError(ValueError):
    def __init__(self, code: RTARErrorCode):
        self.code = code
        super().__init__(code.value)


def _fail(code: RTARErrorCode) -> None:
    raise RTARError(code)


def _id(value: object) -> str:
    if not isinstance(value, str):
        _fail(RTARErrorCode.INVALID_INPUT)
    try:
        size = len(value.encode("utf-8", "strict"))
    except UnicodeEncodeError:
        _fail(RTARErrorCode.INVALID_INPUT)
    if not value or value.strip() != value or "\x00" in value or "\x1f" in value:
        _fail(RTARErrorCode.INVALID_INPUT)
    if size > 256:
        _fail(RTARErrorCode.LIMIT_EXCEEDED)
    return value


def _number(value: object, *, cap: int = MAX_INT, positive: bool = False) -> int:
    if type(value) is not int or value < (1 if positive else 0):
        _fail(RTARErrorCode.INVALID_INPUT)
    if value > cap:
        _fail(RTARErrorCode.LIMIT_EXCEEDED)
    return value


def _text(value: object) -> str:
    if not isinstance(value, str):
        _fail(RTARErrorCode.INVALID_INPUT)
    try:
        size = len(value.encode("utf-8", "strict"))
    except UnicodeEncodeError:
        _fail(RTARErrorCode.INVALID_INPUT)
    if size > 16_384:
        _fail(RTARErrorCode.LIMIT_EXCEEDED)
    return value


def features(text: str) -> tuple[str, ...]:
    """Use EVENT's lexical rule, including its 128-feature bound."""
    _text(text)
    return tuple(sorted(set(_WORDS.findall(text.casefold())))[:128])


def _context(value: EventContext) -> EventContext:
    if not isinstance(value, EventContext):
        _fail(RTARErrorCode.INVALID_INPUT)
    try:
        rebuilt = EventContext(value.task_id, value.environment_id, value.model_id,
                               value.component_versions, value.prior_snapshot_id)
    except (EventError, TypeError, AttributeError) as exc:
        raise RTARError(RTARErrorCode.INVALID_INPUT) from exc
    by_name: dict[str, str] = {}
    for name, version in rebuilt.component_versions:
        old = by_name.get(name)
        if old is not None and old != version:
            _fail(RTARErrorCode.INVALID_INPUT)
        by_name[name] = version
    return EventContext(rebuilt.task_id, rebuilt.environment_id, rebuilt.model_id,
                        tuple(sorted(by_name.items())), rebuilt.prior_snapshot_id)


def _scope(value: Scope) -> Scope:
    if not isinstance(value, Scope):
        _fail(RTARErrorCode.INVALID_INPUT)
    _id(value.project_id)
    _id(value.actor_id)
    return value


def _valid_prepared(value: PreparedEpisode, code: RTARErrorCode) -> PreparedEpisode:
    if not isinstance(value, PreparedEpisode):
        _fail(code)
    try:
        PreparedEpisode.__post_init__(value)
        rebuilt = prepare_event(value.input)
    except (EventError, TypeError, ValueError, AttributeError, UnicodeError) as exc:
        raise RTARError(code) from exc
    if rebuilt != value:
        _fail(code)
    return value


@dataclass(frozen=True, slots=True)
class RecallView:
    scope: Scope
    snapshot_id: str
    snapshot_sequence: int
    max_episode_sequence: int

    def __post_init__(self) -> None:
        _scope(self.scope)
        _id(self.snapshot_id)
        _number(self.snapshot_sequence)
        _number(self.max_episode_sequence)


@dataclass(frozen=True, slots=True)
class RecallEpisode:
    episode: PreparedEpisode
    sequence: int
    admitted_snapshot_id: str
    admitted_snapshot_sequence: int

    def __post_init__(self) -> None:
        if not isinstance(self.episode, PreparedEpisode):
            _fail(RTARErrorCode.INVALID_VIEW)
        _number(self.sequence)
        _id(self.admitted_snapshot_id)
        _number(self.admitted_snapshot_sequence)


@dataclass(frozen=True, slots=True)
class RecallLimits:
    seeds: int = 3
    depth: int = 2
    rounds: int = 2
    visited: int = 50
    evidence: int = 8
    max_edges_scanned: int = 256

    def __post_init__(self) -> None:
        for value, cap in ((self.seeds, 3), (self.depth, 2), (self.rounds, 2),
                           (self.visited, 50), (self.evidence, 8),
                           (self.max_edges_scanned, 256)):
            _number(value, cap=cap, positive=True)


@dataclass(frozen=True, slots=True)
class RecallRequest:
    view: RecallView
    cue: str
    goal: str
    query_context: EventContext
    new_event: PreparedEpisode | None
    limits: RecallLimits

    def __post_init__(self) -> None:
        object.__setattr__(self, "query_context", _validated_request_context(self))


def _validated_request_context(request: RecallRequest) -> EventContext:
    if not isinstance(request.view, RecallView) or not isinstance(request.limits, RecallLimits):
        _fail(RTARErrorCode.INVALID_INPUT)
    RecallView.__post_init__(request.view)
    RecallLimits.__post_init__(request.limits)
    _text(request.cue)
    _text(request.goal)
    normalized = _context(request.query_context)
    if request.new_event is not None:
        _valid_prepared(request.new_event, RTARErrorCode.INVALID_INPUT)
        if request.new_event.input.scope != request.view.scope:
            _fail(RTARErrorCode.SCOPE_MISMATCH)
        if request.new_event.input.context != normalized:
            _fail(RTARErrorCode.INVALID_INPUT)
    return normalized


def _validate_request(request: RecallRequest) -> None:
    if not isinstance(request, RecallRequest):
        _fail(RTARErrorCode.INVALID_INPUT)
    if request.query_context != _validated_request_context(request):
        _fail(RTARErrorCode.INVALID_INPUT)


class ContextRelation(str, Enum):
    MATCH = "MATCH"
    UNKNOWN = "UNKNOWN"
    MISMATCH = "MISMATCH"


class RecognitionMarker(str, Enum):
    EXACT_RETRY = "EXACT_RETRY"
    SAME_CONTENT_NEW_EVENT = "SAME_CONTENT_NEW_EVENT"
    RELATED_CANDIDATE = "RELATED_CANDIDATE"
    UNRELATED = "UNRELATED"


class CandidateReason(str, Enum):
    EXACT_CONTENT = "EXACT_CONTENT"
    LEXICAL = "LEXICAL"


def compare_context(query: EventContext, old: EventContext) -> ContextRelation:
    query, old = _context(query), _context(old)
    if (query.environment_id is not None and old.environment_id is not None
            and query.environment_id != old.environment_id):
        return ContextRelation.MISMATCH
    left, right = dict(query.component_versions), dict(old.component_versions)
    if any(left[name] != right[name] for name in left.keys() & right.keys()):
        return ContextRelation.MISMATCH
    if (query.environment_id is not None and old.environment_id is not None
            and query.environment_id == old.environment_id and left and left == right):
        return ContextRelation.MATCH
    return ContextRelation.UNKNOWN


def _context_deltas(query: EventContext, old: EventContext) -> tuple[tuple[str, object, object], ...]:
    return tuple((name, getattr(old, name), getattr(query, name))
                 for name in ("task_id", "environment_id", "model_id",
                              "component_versions", "prior_snapshot_id")
                 if getattr(old, name) != getattr(query, name))


@dataclass(frozen=True, slots=True)
class RecognitionCandidate:
    episode: RecallEpisode
    exact: bool
    lexical_numerator: int
    lexical_denominator: int
    goal_numerator: int
    goal_denominator: int
    reason: CandidateReason
    context_relation: ContextRelation
    context_deltas: tuple[tuple[str, object, object], ...]

    @property
    def relevance(self) -> tuple[object, ...]:
        return (int(self.exact), Fraction(self.lexical_numerator, self.lexical_denominator),
                Fraction(self.goal_numerator, self.goal_denominator),
                {ContextRelation.MATCH: 2, ContextRelation.UNKNOWN: 1,
                 ContextRelation.MISMATCH: 0}[self.context_relation])


@dataclass(frozen=True, slots=True)
class RecognitionResult:
    candidates: tuple[RecognitionCandidate, ...]
    seeds: tuple[RecognitionCandidate, ...]
    marker: RecognitionMarker
    ambiguous: bool
    top_ambiguous: bool
    budget_ambiguous: bool


def eligible_records(request: RecallRequest, episodes: tuple[RecallEpisode, ...]) -> tuple[RecallEpisode, ...]:
    if not isinstance(episodes, tuple):
        _fail(RTARErrorCode.INVALID_INPUT)
    _validate_request(request)
    if len(episodes) > 256:
        _fail(RTARErrorCode.LIMIT_EXCEEDED)
    included: list[RecallEpisode] = []
    keys: set[str] = set()
    sequences: set[int] = set()
    for record in episodes:
        if not isinstance(record, RecallEpisode):
            _fail(RTARErrorCode.INVALID_VIEW)
        try:
            RecallEpisode.__post_init__(record)
        except RTARError as exc:
            raise RTARError(RTARErrorCode.INVALID_VIEW) from exc
        # Scope and time filters precede payload/integrity inspection.
        try:
            scope = record.episode.input.scope
        except (AttributeError, TypeError) as exc:
            raise RTARError(RTARErrorCode.INVALID_VIEW) from exc
        if scope != request.view.scope:
            continue
        if (record.sequence > request.view.max_episode_sequence
                or record.admitted_snapshot_sequence > request.view.snapshot_sequence):
            continue
        _valid_prepared(record.episode, RTARErrorCode.INVALID_VIEW)
        key = record.episode.event_key
        if key in keys or record.sequence in sequences:
            _fail(RTARErrorCode.INVALID_VIEW)
        keys.add(key)
        sequences.add(record.sequence)
        included.append(record)
    return tuple(sorted(included, key=lambda record: record.episode.event_key))


def _score(left: tuple[str, ...], right: tuple[str, ...]) -> tuple[int, int]:
    common = len(set(left) & set(right))
    union = len(set(left) | set(right))
    return common, union or 1


def _rank(candidate: RecognitionCandidate) -> tuple[object, ...]:
    exact, lexical, goal, context = candidate.relevance
    return (-exact, -lexical, -goal, -context,
            -candidate.episode.sequence, candidate.episode.episode.event_key)


def _recognize(request: RecallRequest, records: tuple[RecallEpisode, ...]) -> RecognitionResult:
    old_by_key = {record.episode.event_key: record for record in records}
    marker = RecognitionMarker.UNRELATED
    new = request.new_event
    if new is not None:
        old = old_by_key.get(new.event_key)
        if old is not None:
            if old.episode.record_digest != new.record_digest or old.episode.input.to_wire() != new.input.to_wire():
                _fail(RTARErrorCode.EVENT_CONFLICT)
            marker = RecognitionMarker.EXACT_RETRY
        elif any(record.episode.content_hash == new.content_hash for record in records):
            marker = RecognitionMarker.SAME_CONTENT_NEW_EVENT
    cue = request.cue or (new.input.payload if new is not None else "")
    if not cue and new is None:
        return RecognitionResult((), (), marker, False, False, False)
    cue_features = features(cue)
    goal_features = features(request.goal)
    cue_digest = hashlib.sha256(cue.encode("utf-8")).hexdigest()
    candidates: list[RecognitionCandidate] = []
    for record in records:
        old = record.episode
        if new is not None and old.event_key == new.event_key:
            continue
        exact = cue_digest == old.content_hash or (new is not None and new.content_hash == old.content_hash)
        lexical_num, lexical_den = _score(cue_features, old.features)
        if not exact and not (lexical_num >= 1 and lexical_num * 5 >= lexical_den):
            continue
        goal_num, goal_den = _score(goal_features, old.features)
        candidates.append(RecognitionCandidate(
            record, exact, lexical_num, lexical_den, goal_num, goal_den,
            CandidateReason.EXACT_CONTENT if exact else CandidateReason.LEXICAL,
            compare_context(request.query_context, old.input.context),
            _context_deltas(request.query_context, old.input.context),
        ))
    candidates.sort(key=_rank)
    seeds = tuple(candidates[:request.limits.seeds])
    top_tie = len(candidates) > 1 and candidates[0].relevance == candidates[1].relevance
    budget_tie = (len(candidates) > request.limits.seeds and bool(seeds)
                  and seeds[-1].relevance == candidates[request.limits.seeds].relevance)
    ambiguous = any(left.relevance == right.relevance for left, right in zip(candidates, candidates[1:]))
    if marker is RecognitionMarker.UNRELATED and candidates:
        marker = RecognitionMarker.RELATED_CANDIDATE
    return RecognitionResult(tuple(candidates), seeds, marker, ambiguous, top_tie, budget_tie)


def recognize(request: RecallRequest, episodes: tuple[RecallEpisode, ...]) -> RecognitionResult:
    return _recognize(request, eligible_records(request, episodes))


__all__ = [
    "CandidateReason", "ContextRelation", "RecallEpisode", "RecallLimits", "RecallRequest",
    "RecallView", "RecognitionCandidate", "RecognitionMarker", "RecognitionResult",
    "RTARError", "RTARErrorCode", "compare_context", "eligible_records", "features", "recognize",
]
