"""Bounded, deterministic M07 replay proposals. All results are NOT_AUTHORITY.

The codec proves internal consistency only. Corpus verification independently
recomputes the plan, but neither operation admits evidence or establishes truth.
Pure calls perform no database, filesystem, clock, model, or network operations.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, fields
from enum import Enum
from functools import wraps

from .claim_contracts import EvidenceRef
from .encoding import EventSource
from .episode_store import EpisodeView
from .verification import VerificationTarget
from .working_contracts import (
    CandidateKey, EvidenceKey, LocatorKind, OccurrenceKind, OccurrenceRef, Scope,
    canonical_digest, canonical_json,
)

MAX_CANDIDATES = 128
MAX_FEATURES = 128
MAX_TOKEN_BYTES = 262_144
MAX_REFS = 128
MAX_TOTAL_REFS = 512
MAX_REQUEST_BYTES = 1_048_576
MAX_CANDIDATE_BYTES = 2_097_152
MAX_PLAN_BYTES = 8_388_608
MAX_SEQUENCE = 2**63 - 1
_DIGEST = re.compile(r'[0-9a-f]{64}\Z')
_TOKEN = re.compile(r'[^\W_]+\Z', re.UNICODE)


class ReplayErrorCode(str, Enum):
    INVALID_INPUT = 'INVALID_INPUT'
    LIMIT_EXCEEDED = 'LIMIT_EXCEEDED'
    SCOPE_MISMATCH = 'SCOPE_MISMATCH'
    CANDIDATE_CONFLICT = 'CANDIDATE_CONFLICT'
    PLAN_INTEGRITY = 'PLAN_INTEGRITY'


class ReplayError(ValueError):
    def __init__(self, code: ReplayErrorCode):
        self.code = code
        super().__init__(code.value)


def _fail(code=ReplayErrorCode.INVALID_INPUT):
    raise ReplayError(code)


def _public(function):
    @wraps(function)
    def checked(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except ReplayError:
            raise
        except (TypeError, ValueError, AttributeError, KeyError, UnicodeError, RecursionError):
            _fail()
    return checked


class ReplayMode(str, Enum):
    SINGLE_PRIORITY = 'SINGLE_PRIORITY'
    ALTERNATE = 'ALTERNATE'


class ReplayQueue(str, Enum):
    RECENT = 'RECENT'
    HISTORICAL = 'HISTORICAL'


class SelectionReason(str, Enum):
    UNRESOLVED = 'UNRESOLVED'
    CUE_MATCH = 'CUE_MATCH'
    RECENT = 'RECENT'
    HISTORICAL = 'HISTORICAL'


class PairReason(str, Enum):
    UNRELATED = 'UNRELATED'
    CONTEXT_DIFFERENT = 'CONTEXT_DIFFERENT'
    ASSOCIATION_CANDIDATE = 'ASSOCIATION_CANDIDATE'


def _number(value, low=0, high=MAX_SEQUENCE):
    if type(value) is not int or value < low:
        _fail()
    if value > high:
        _fail(ReplayErrorCode.LIMIT_EXCEEDED)


def _digest(value):
    if type(value) is not str or _DIGEST.fullmatch(value) is None:
        _fail()


def _id(value):
    if type(value) is not str or not value or value.strip() != value or '\0' in value or '\x1f' in value:
        _fail()
    try:
        size = len(value.encode('utf-8', 'strict'))
    except UnicodeError:
        _fail()
    if size > 256:
        _fail(ReplayErrorCode.LIMIT_EXCEEDED)


def _scope(value):
    if type(value) is not Scope:
        _fail()
    _id(value.project_id)
    _id(value.actor_id)


def _tuple(value, limit):
    if type(value) is not tuple:
        _fail()
    if len(value) > limit:
        _fail(ReplayErrorCode.LIMIT_EXCEEDED)


def _features(value, *, canonical=False):
    _tuple(value, MAX_FEATURES)
    for token in value:
        if type(token) is not str or not token:
            _fail()
        try:
            size = len(token.encode('utf-8', 'strict'))
        except UnicodeError:
            _fail()
        if size > MAX_TOKEN_BYTES:
            _fail(ReplayErrorCode.LIMIT_EXCEEDED)
        if token != token.casefold() or _TOKEN.fullmatch(token) is None:
            _fail()
    if canonical and value != tuple(sorted(set(value))):
        _fail()


def _wire(value):
    if isinstance(value, Enum):
        return value.value
    if type(value) is Scope or type(value) is EvidenceRef:
        return value.to_wire()
    if type(value) in (EpisodeView, VerificationTarget, ReplayCandidate,
                       ReplayRequest, ReplaySelection, ReplayPair, ReplayPlan):
        return {f.name: _wire(getattr(value, f.name)) for f in fields(value)
                if not f.name.startswith('_')}
    if type(value) in (list, tuple):
        return [_wire(x) for x in value]
    return value


def _bounded(value, limit):
    """Count serialized bytes incrementally; never materialize an oversized string."""
    size = 0
    try:
        for chunk in json.JSONEncoder(ensure_ascii=True, sort_keys=True,
                                      separators=(',', ':'), allow_nan=False).iterencode(value):
            size += len(chunk.encode('utf-8', 'strict'))
            if size > limit:
                _fail(ReplayErrorCode.LIMIT_EXCEEDED)
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        if isinstance(exc, ReplayError):
            raise
        _fail()
    return size


def _reference(ref):
    if type(ref) is not EvidenceRef or type(ref.source) is not EventSource:
        _fail()
    _scope(ref.scope)
    _digest(ref.event_key)
    _digest(ref.record_digest)
    source = ref.source
    _id(source.snapshot_id)
    key = source.candidate
    if (type(key) is not CandidateKey or type(key.occurrence) is not OccurrenceRef or
            type(key.evidence) is not EvidenceKey):
        _fail()
    occ, ev = key.occurrence, key.evidence
    for value in (occ.project_id, occ.occurrence_id, ev.project_id, ev.revision_id):
        _id(value)
    if type(occ.kind) is not OccurrenceKind or type(ev.locator_kind) is not LocatorKind:
        _fail()
    _number(ev.start, 1)
    _number(ev.end, 1)
    _digest(ev.source_sha256)
    try:
        EvidenceKey(ev.project_id, ev.revision_id, ev.locator_kind,
                    ev.locator_literal, ev.start, ev.end, ev.source_sha256)
        EventSource(source.snapshot_id, CandidateKey(
            OccurrenceRef(occ.project_id, occ.kind, occ.occurrence_id), ev))
    except (TypeError, ValueError, AttributeError):
        _fail()
    if occ.project_id != ref.scope.project_id or ev.project_id != ref.scope.project_id:
        _fail(ReplayErrorCode.SCOPE_MISMATCH)


def _refs(value, scope, event_key, record_digest, *, canonical=False):
    _tuple(value, MAX_REFS)
    for ref in value:
        _reference(ref)
        if ref.scope != scope:
            _fail(ReplayErrorCode.SCOPE_MISMATCH)
        if ref.event_key != event_key or ref.record_digest != record_digest:
            _fail(ReplayErrorCode.CANDIDATE_CONFLICT)
    if canonical:
        keys = tuple(canonical_json(ref.to_wire()) for ref in value)
        if keys != tuple(sorted(set(keys))):
            _fail()


def _normalized_refs(value):
    unique = {canonical_json(ref.to_wire()): ref for ref in value}
    return tuple(unique[key] for key in sorted(unique))


@dataclass(frozen=True, slots=True)
class ReplayCandidate:
    scope: Scope
    event_key: str
    record_digest: str
    sequence: int
    context_key: str
    features: tuple[str, ...]
    features_truncated: bool
    unresolved: bool
    sources: tuple[EvidenceRef, ...]
    _raw_ref_count: int = field(init=False, repr=False, compare=False)

    @_public
    def __post_init__(self):
        _candidate_fields(self)
        # Bound before feature/reference sorting or duplicate collapse.
        _bounded(_wire(self), MAX_CANDIDATE_BYTES)
        object.__setattr__(self, '_raw_ref_count', len(self.sources))
        object.__setattr__(self, 'features', tuple(sorted(set(self.features))))
        object.__setattr__(self, 'sources', _normalized_refs(self.sources))

    def to_wire(self):
        return _wire(self)


def _candidate_fields(value, *, canonical=False):
    if type(value) is not ReplayCandidate:
        _fail()
    _scope(value.scope)
    for digest in (value.event_key, value.record_digest, value.context_key):
        _digest(digest)
    _number(value.sequence, 1)
    _features(value.features, canonical=canonical)
    if type(value.features_truncated) is not bool or type(value.unresolved) is not bool:
        _fail()
    _refs(value.sources, value.scope, value.event_key, value.record_digest,
          canonical=canonical)


@dataclass(frozen=True, slots=True)
class ReplayRequest:
    view: EpisodeView
    claim_version: str
    target: VerificationTarget
    cue_features: tuple[str, ...]
    recent_from_sequence: int
    max_episodes: int
    max_pairs: int
    mode: ReplayMode

    @_public
    def __post_init__(self):
        _request(self, canonical=False)
        object.__setattr__(self, 'cue_features', tuple(sorted(set(self.cue_features))))

    def to_wire(self):
        return _wire(self)


def _request(value, *, canonical=True):
    if type(value) is not ReplayRequest or type(value.view) is not EpisodeView:
        _fail()
    view = value.view
    _scope(view.scope)
    _id(view.snapshot_id)
    _number(view.max_sequence)
    _digest(value.claim_version)
    target = value.target
    if type(target) is not VerificationTarget:
        _fail()
    _scope(target.scope)
    for ident in (target.solution_id, target.test_id):
        _id(ident)
    if target.environment_id is not None:
        _id(target.environment_id)
    _tuple(target.component_versions, 128)
    for pair in target.component_versions:
        _tuple(pair, 2)
        if len(pair) != 2:
            _fail()
        _id(pair[0])
        _id(pair[1])
    if target.scope != view.scope:
        _fail(ReplayErrorCode.SCOPE_MISMATCH)
    _features(value.cue_features)
    _number(value.recent_from_sequence, 0, view.max_sequence + 1)
    _number(value.max_episodes, 0, 10)
    _number(value.max_pairs, 0, 20)
    if type(value.mode) is not ReplayMode:
        _fail()
    _bounded(_wire(value), MAX_REQUEST_BYTES)
    if (target.component_versions != tuple(sorted(set(target.component_versions))) or
            len({p[0] for p in target.component_versions}) != len(target.component_versions)):
        _fail()
    if canonical and value.cue_features != tuple(sorted(set(value.cue_features))):
        _fail()


@dataclass(frozen=True, slots=True)
class ReplaySelection:
    event_key: str
    record_digest: str
    sequence: int
    context_key: str
    features_truncated: bool
    sources: tuple[EvidenceRef, ...]
    queue: ReplayQueue
    reason_codes: tuple[SelectionReason, ...]
    rank: int

    @_public
    def __post_init__(self):
        _selection(self)

    def to_wire(self):
        return _wire(self)


def _selection(value):
    if type(value) is not ReplaySelection:
        _fail()
    for digest in (value.event_key, value.record_digest, value.context_key):
        _digest(digest)
    _number(value.sequence, 1)
    _number(value.rank, 1, 10)
    if type(value.features_truncated) is not bool or type(value.queue) is not ReplayQueue:
        _fail()
    _tuple(value.reason_codes, 3)
    if any(type(x) is not SelectionReason for x in value.reason_codes):
        _fail()
    expected = tuple(x for x in (SelectionReason.UNRESOLVED, SelectionReason.CUE_MATCH)
                     if x in value.reason_codes) + (SelectionReason(value.queue.value),)
    if value.reason_codes != expected:
        _fail()
    _tuple(value.sources, MAX_REFS)
    for ref in value.sources:
        _reference(ref)
        if ref.event_key != value.event_key or ref.record_digest != value.record_digest:
            _fail(ReplayErrorCode.CANDIDATE_CONFLICT)
    if value.sources:
        _refs(value.sources, value.sources[0].scope, value.event_key,
              value.record_digest, canonical=True)


@dataclass(frozen=True, slots=True)
class ReplayPair:
    left_event_key: str
    right_event_key: str
    left_record_digest: str
    right_record_digest: str
    left_context_key: str
    right_context_key: str
    shared_features: tuple[str, ...]
    context_match: bool
    features_incomplete: bool
    reason: PairReason

    @_public
    def __post_init__(self):
        _pair(self)

    def to_wire(self):
        return _wire(self)


def _pair(value):
    if type(value) is not ReplayPair:
        _fail()
    for digest in (value.left_event_key, value.right_event_key,
                   value.left_record_digest, value.right_record_digest,
                   value.left_context_key, value.right_context_key):
        _digest(digest)
    _features(value.shared_features, canonical=True)
    if (value.left_event_key >= value.right_event_key or
            type(value.context_match) is not bool or
            type(value.features_incomplete) is not bool or type(value.reason) is not PairReason):
        _fail()
    if value.context_match != (value.left_context_key == value.right_context_key):
        _fail()
    expected = (PairReason.UNRELATED if not value.shared_features else
                PairReason.ASSOCIATION_CANDIDATE if value.context_match else PairReason.CONTEXT_DIFFERENT)
    if value.reason is not expected:
        _fail()


@dataclass(frozen=True, slots=True)
class ReplayPlan:
    request: ReplayRequest
    candidate_input_digest: str
    selected: tuple[ReplaySelection, ...]
    examined_pairs: tuple[ReplayPair, ...]
    unrelated_count: int
    plan_digest: str
    authority: str = 'NOT_AUTHORITY'

    @_public
    def __post_init__(self):
        _plan(self)

    def to_wire(self):
        return _wire(self)


def _pair_indices(count, budget):
    examined = 0
    for i in range(count):
        for j in range(i + 1, count):
            if examined == budget:
                return
            yield i, j
            examined += 1


def _plan_identity(request, candidate_digest, selected, pairs, unrelated):
    return canonical_digest(['replay-plan/v1', _wire(request), candidate_digest,
                             _wire(selected), _wire(pairs), unrelated])


def _plan(value):
    try:
        if type(value) is not ReplayPlan:
            _fail()
        _bounded(_wire(value), MAX_PLAN_BYTES)
        _request(value.request)
        _digest(value.candidate_input_digest)
        _digest(value.plan_digest)
        _tuple(value.selected, value.request.max_episodes)
        _tuple(value.examined_pairs, value.request.max_pairs)
        _number(value.unrelated_count, 0, 20)
        if type(value.authority) is not str or value.authority != 'NOT_AUTHORITY':
            _fail()
        total_refs = 0
        for selection in value.selected:
            if type(selection) is not ReplaySelection:
                _fail()
            _tuple(selection.sources, MAX_REFS)
            total_refs += len(selection.sources)
            if total_refs > MAX_TOTAL_REFS:
                _fail(ReplayErrorCode.LIMIT_EXCEEDED)
        keys, sequences = set(), set()
        for rank, selection in enumerate(value.selected, 1):
            _selection(selection)
            if selection.rank != rank or selection.event_key in keys or selection.sequence in sequences:
                _fail()
            keys.add(selection.event_key)
            sequences.add(selection.sequence)
            if selection.sequence > value.request.view.max_sequence:
                _fail()
            queue = (ReplayQueue.RECENT
                     if selection.sequence >= value.request.recent_from_sequence
                     else ReplayQueue.HISTORICAL)
            if (selection.queue is not queue or
                    (not value.request.cue_features and
                     SelectionReason.CUE_MATCH in selection.reason_codes)):
                _fail()
            _refs(selection.sources, value.request.view.scope, selection.event_key,
                  selection.record_digest, canonical=True)
        indices = tuple(_pair_indices(len(value.selected), value.request.max_pairs))
        if len(indices) != len(value.examined_pairs):
            _fail()
        for (i, j), pair in zip(indices, value.examined_pairs):
            _pair(pair)
            left, right = sorted((value.selected[i], value.selected[j]), key=lambda s: s.event_key)
            for side, endpoint in (('left', left), ('right', right)):
                for name in ('event_key', 'record_digest', 'context_key'):
                    if getattr(pair, side + '_' + name) != getattr(endpoint, name):
                        _fail()
            if pair.features_incomplete != (left.features_truncated or right.features_truncated):
                _fail()
        if value.unrelated_count != sum(p.reason is PairReason.UNRELATED for p in value.examined_pairs):
            _fail()
        if value.plan_digest != _plan_identity(value.request, value.candidate_input_digest,
                                             value.selected, value.examined_pairs,
                                             value.unrelated_count):
            _fail()
    except ReplayError as exc:
        if exc.code is ReplayErrorCode.LIMIT_EXCEEDED:
            raise
        raise ReplayError(ReplayErrorCode.PLAN_INTEGRITY) from exc
    except (TypeError, ValueError, AttributeError, RecursionError):
        _fail(ReplayErrorCode.PLAN_INTEGRITY)


def _corpus(request, candidates):
    _request(request)
    _tuple(candidates, MAX_CANDIDATES)
    total_refs = 0
    for c in candidates:
        _candidate_fields(c)
        if type(c._raw_ref_count) is not int or not len(c.sources) <= c._raw_ref_count <= MAX_REFS:
            _fail()
        total_refs += c._raw_ref_count
        if total_refs > MAX_TOTAL_REFS:
            _fail(ReplayErrorCode.LIMIT_EXCEEDED)
        if c.scope != request.view.scope:
            _fail(ReplayErrorCode.SCOPE_MISMATCH)
        if c.sequence > request.view.max_sequence:
            _fail()
    # Count the complete normalized document before corpus sorting, incrementally.
    unique, sequences = {}, {}
    size = len('["replay-candidates/v1",[]]')  # Fixed ASCII envelope, including empty array.
    for c in candidates:
        previous = unique.get(c.event_key)
        if previous is not None:
            if c != previous:
                _fail(ReplayErrorCode.CANDIDATE_CONFLICT)
            continue
        if c.sequence in sequences:
            _fail(ReplayErrorCode.CANDIDATE_CONFLICT)
        size += _bounded(_wire(c), MAX_CANDIDATE_BYTES) + bool(unique)
        if size > MAX_CANDIDATE_BYTES:
            _fail(ReplayErrorCode.LIMIT_EXCEEDED)
        unique[c.event_key] = c
        sequences[c.sequence] = c.event_key
    for c in unique.values():
        _candidate_fields(c, canonical=True)
    normalized = tuple(unique[key] for key in sorted(unique))
    return normalized


@_public
def plan_replay(request: ReplayRequest, candidates: tuple[ReplayCandidate, ...]) -> ReplayPlan:
    """Plan from provisional caller inputs; no admission or truth promotion."""
    candidates = _corpus(request, candidates)
    candidate_digest = canonical_digest(['replay-candidates/v1', _wire(candidates)])
    cues = set(request.cue_features)

    def priority(c):
        return (-int(c.unresolved), -len(cues.intersection(c.features)), -c.sequence, c.event_key)

    ordered = sorted(candidates, key=priority)
    if request.mode is ReplayMode.ALTERNATE:
        recent = [c for c in ordered if c.sequence >= request.recent_from_sequence]
        history = [c for c in ordered if c.sequence < request.recent_from_sequence]
        ordered = []
        for i in range(max(len(recent), len(history))):
            if i < len(recent):
                ordered.append(recent[i])
            if i < len(history):
                ordered.append(history[i])
    chosen = ordered[:request.max_episodes]
    selected = []
    for rank, c in enumerate(chosen, 1):
        queue = ReplayQueue.RECENT if c.sequence >= request.recent_from_sequence else ReplayQueue.HISTORICAL
        reasons = ((SelectionReason.UNRESOLVED,) if c.unresolved else ())
        if cues.intersection(c.features):
            reasons += (SelectionReason.CUE_MATCH,)
        reasons += (SelectionReason(queue.value),)
        selected.append(ReplaySelection(c.event_key, c.record_digest, c.sequence,
                                       c.context_key, c.features_truncated, c.sources,
                                       queue, reasons, rank))
    pairs = []
    for i, j in _pair_indices(len(chosen), request.max_pairs):
        left, right = sorted((chosen[i], chosen[j]), key=lambda c: c.event_key)
        shared = tuple(sorted(set(left.features).intersection(right.features)))
        match = left.context_key == right.context_key
        reason = (PairReason.UNRELATED if not shared else
                  PairReason.ASSOCIATION_CANDIDATE if match else PairReason.CONTEXT_DIFFERENT)
        pairs.append(ReplayPair(left.event_key, right.event_key, left.record_digest,
                                right.record_digest, left.context_key, right.context_key,
                                shared, match, left.features_truncated or right.features_truncated,
                                reason))
    selected, pairs = tuple(selected), tuple(pairs)
    unrelated = sum(p.reason is PairReason.UNRELATED for p in pairs)
    _bounded({'request': _wire(request), 'candidate_input_digest': candidate_digest,
              'selected': _wire(selected), 'examined_pairs': _wire(pairs),
              'unrelated_count': unrelated, 'plan_digest': '0' * 64,
              'authority': 'NOT_AUTHORITY'}, MAX_PLAN_BYTES)
    digest = _plan_identity(request, candidate_digest, selected, pairs, unrelated)
    return ReplayPlan(request, candidate_digest, selected, pairs, unrelated, digest)


def encode_plan(plan: ReplayPlan) -> str:
    """Canonical structural codec; does not establish corpus correspondence."""
    _plan(plan)
    return canonical_json(_wire(plan))


def verify_plan_against_candidates(plan: ReplayPlan, candidates: tuple[ReplayCandidate, ...]) -> bool:
    """Recompute every corpus-dependent field; provenance remains provisional."""
    _plan(plan)
    expected = plan_replay(plan.request, candidates)
    if encode_plan(expected) != encode_plan(plan):
        _fail(ReplayErrorCode.PLAN_INTEGRITY)
    return True


def _object(value, names):
    if type(value) is not dict or set(value) != set(names):
        _fail(ReplayErrorCode.PLAN_INTEGRITY)
    return value


def _array(value, limit=None):
    if type(value) is not list:
        _fail(ReplayErrorCode.PLAN_INTEGRITY)
    if limit is not None and len(value) > limit:
        _fail(ReplayErrorCode.LIMIT_EXCEEDED)
    return value


def _decode_scope(value):
    obj = _object(value, ('project_id', 'actor_id'))
    return Scope(**obj)


def _decode_ref(value):
    obj = _object(value, ('scope', 'event_key', 'record_digest', 'source'))
    source = _object(obj['source'], ('snapshot_id', 'candidate'))
    candidate = _object(source['candidate'], ('occurrence', 'evidence'))
    occurrence = dict(_object(candidate['occurrence'], ('project_id', 'kind', 'occurrence_id')))
    occurrence['kind'] = OccurrenceKind(occurrence['kind'])
    evidence = dict(_object(candidate['evidence'], ('project_id', 'revision_id', 'locator_kind',
                                                  'locator_literal', 'start', 'end', 'source_sha256')))
    evidence['locator_kind'] = LocatorKind(evidence['locator_kind'])
    return EvidenceRef(_decode_scope(obj['scope']), obj['event_key'], obj['record_digest'],
                       EventSource(source['snapshot_id'], CandidateKey(
                           OccurrenceRef(**occurrence), EvidenceKey(**evidence))))


def _decode_request(value):
    obj = dict(_object(value, (f.name for f in fields(ReplayRequest))))
    view = dict(_object(obj['view'], ('scope', 'snapshot_id', 'max_sequence')))
    view['scope'] = _decode_scope(view['scope'])
    obj['view'] = EpisodeView(**view)
    target = dict(_object(obj['target'], ('scope', 'solution_id', 'test_id',
                                         'environment_id', 'component_versions')))
    target['scope'] = _decode_scope(target['scope'])
    target['component_versions'] = tuple(tuple(_array(p)) for p in _array(target['component_versions'], 128))
    obj['target'] = VerificationTarget(**target)
    obj['cue_features'] = tuple(_array(obj['cue_features'], MAX_FEATURES))
    obj['mode'] = ReplayMode(obj['mode'])
    return ReplayRequest(**obj)


def decode_plan(encoded: str) -> ReplayPlan:
    """Strict canonical decoder; independently verify against a corpus before use."""
    if type(encoded) is not str:
        _fail(ReplayErrorCode.PLAN_INTEGRITY)
    try:
        if len(encoded.encode('utf-8', 'strict')) > MAX_PLAN_BYTES:
            _fail(ReplayErrorCode.LIMIT_EXCEEDED)

        def object_pairs(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    _fail(ReplayErrorCode.PLAN_INTEGRITY)
                result[key] = value
            return result

        obj = json.loads(encoded, object_pairs_hook=object_pairs,
                         parse_constant=lambda _: _fail(ReplayErrorCode.PLAN_INTEGRITY))
        obj = dict(_object(obj, (f.name for f in fields(ReplayPlan))))
        obj['request'] = _decode_request(obj['request'])
        selection_wires = _array(obj['selected'], obj['request'].max_episodes)
        total_refs = 0
        for item in selection_wires:
            _object(item, (f.name for f in fields(ReplaySelection)))
            total_refs += len(_array(item['sources'], MAX_REFS))
            if total_refs > MAX_TOTAL_REFS:
                _fail(ReplayErrorCode.LIMIT_EXCEEDED)
        selections = []
        for item in selection_wires:
            item = dict(item)
            item['queue'] = ReplayQueue(item['queue'])
            item['reason_codes'] = tuple(SelectionReason(r) for r in _array(item['reason_codes'], 3))
            item['sources'] = tuple(_decode_ref(r) for r in _array(item['sources'], MAX_REFS))
            selections.append(ReplaySelection(**item))
        obj['selected'] = tuple(selections)
        pairs = []
        for item in _array(obj['examined_pairs'], obj['request'].max_pairs):
            item = dict(_object(item, (f.name for f in fields(ReplayPair))))
            item['reason'] = PairReason(item['reason'])
            item['shared_features'] = tuple(_array(item['shared_features'], MAX_FEATURES))
            pairs.append(ReplayPair(**item))
        obj['examined_pairs'] = tuple(pairs)
        plan = ReplayPlan(**obj)
        if encode_plan(plan) != encoded:
            _fail(ReplayErrorCode.PLAN_INTEGRITY)
        return plan
    except ReplayError as exc:
        if exc.code is ReplayErrorCode.LIMIT_EXCEEDED:
            raise
        raise ReplayError(ReplayErrorCode.PLAN_INTEGRITY) from exc
    except (TypeError, ValueError, KeyError, AttributeError, UnicodeError, RecursionError):
        _fail(ReplayErrorCode.PLAN_INTEGRITY)
