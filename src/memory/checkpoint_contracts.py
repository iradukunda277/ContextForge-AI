"""Pure C0 checkpoint types and strict canonical codecs.

Structural validation only: no evidence admission, persistence, replay, pack
authorization or execution. Accepted M01/EVENT/M05 identities are preserved.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import Enum
from functools import wraps

from .working_contracts import (
    Scope, TaskKey, ContextKey, CandidateKey, OccurrenceRef, OccurrenceKind,
    EvidenceKey, LocatorKind, PriorityTier, WorkingMemoryError, canonical_json,
    FocusState, FocusItem, FocusRequest, RefreshRequest, ResolveResult, ResolveStatus,
    TransitionReceipt, OperationKind, Outcome, ErrorCode, Integrity, Applicability,
    POLICY_VERSION as WORKING_POLICY_VERSION, normalize_request_body,
)
from .encoding import EventSource, EventError
from .episode_store import EpisodeView, EpisodeStoreError
from .verification import VerificationTarget, VerificationError


MAX_DOCUMENT_BYTES = 2 * 1024 * 1024
MAX_ENTRIES = 128
MAX_INT = 2**63 - 1


class CheckpointErrorCode(str, Enum):
    INVALID_INPUT = "INVALID_INPUT"
    LIMIT_EXCEEDED = "LIMIT_EXCEEDED"
    SCOPE_MISMATCH = "SCOPE_MISMATCH"
    NOT_FOUND = "NOT_FOUND"
    STALE_VERSION = "STALE_VERSION"
    OPERATION_CONFLICT = "OPERATION_CONFLICT"
    STALE_CONTEXT = "STALE_CONTEXT"
    REVALIDATION_REQUIRED = "REVALIDATION_REQUIRED"
    BLOCKED_STATE = "BLOCKED_STATE"
    STALE_PACK = "STALE_PACK"
    SOURCE_BINDING_INVALID = "SOURCE_BINDING_INVALID"
    STORE_INTEGRITY = "STORE_INTEGRITY"
    FOUNDATION_NOT_READY = "FOUNDATION_NOT_READY"
    STORE_UNAVAILABLE = "STORE_UNAVAILABLE"
    COMMIT_UNCERTAIN = "COMMIT_UNCERTAIN"


class CheckpointError(ValueError):
    def __init__(self, code: CheckpointErrorCode):
        self.code = CheckpointErrorCode(code)
        super().__init__(self.code.value)


_CHECKPOINT_CODES = frozenset(code.value for code in CheckpointErrorCode)


def _fail(code="INVALID_INPUT"):
    raise CheckpointError(CheckpointErrorCode(code))


def _guard(function):
    @wraps(function)
    def checked(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except CheckpointError:
            raise
        except WorkingMemoryError as exc:
            if exc.code.value in _CHECKPOINT_CODES:
                raise CheckpointError(CheckpointErrorCode(exc.code.value)) from None
            # Preserve accepted pure failure codes without custom messages.
            raise WorkingMemoryError(exc.code) from None
        except (EventError, EpisodeStoreError, VerificationError) as exc:
            code = exc.code.value if exc.code.value in ("LIMIT_EXCEEDED", "SCOPE_MISMATCH") else "INVALID_INPUT"
            raise CheckpointError(CheckpointErrorCode(code)) from None
        except (ValueError, TypeError, AttributeError, UnicodeError, OverflowError, RecursionError):
            raise CheckpointError(CheckpointErrorCode.INVALID_INPUT) from None
    return checked


def _string(value, limit, *, empty=True):
    if type(value) is not str or (not empty and not value):
        _fail()
    if len(value.encode("utf-8", "strict")) > limit:
        _fail("LIMIT_EXCEEDED")
    return value


def _id(value):
    _string(value, 256, empty=False)
    if value != value.strip() or "\x00" in value or "\x1f" in value:
        _fail()
    return value


def _counter(value):
    if type(value) is not int or not 0 <= value <= MAX_INT:
        _fail()
    return value


def _digest(value):
    if type(value) is not str or re.fullmatch("[0-9a-f]{64}", value) is None:
        _fail()
    return value


def _tuple(value, limit=MAX_ENTRIES):
    if type(value) is not tuple:
        _fail()
    if len(value) > limit:
        _fail("LIMIT_EXCEEDED")
    return value


def _unique(values, key, conflict="INVALID_INPUT"):
    found = {}
    for value in values:
        ident = key(value)
        if ident in found and found[ident] != value:
            _fail(conflict)
        found[ident] = value
    return tuple(found[k] for k in sorted(found))


@dataclass(frozen=True, slots=True)
class Agenda:
    context: ContextKey
    view: EpisodeView
    target: VerificationTarget
    cue: str
    goal: str
    last_completed_step: int
    next_step: str
    boundary_id: str

    @_guard
    def __post_init__(self):
        context, view, target = _clone(self.context, ContextKey), _clone(self.view, EpisodeView), _clone(self.target, VerificationTarget)
        if not context.task.scope == view.scope == target.scope:
            _fail("SCOPE_MISMATCH")
        if context.as_of_snapshot != view.snapshot_id:
            _fail("STALE_CONTEXT")
        _string(self.cue, 16384)
        _string(self.goal, 16384, empty=False)
        _string(self.next_step, 16384)
        _counter(self.last_completed_step)
        _id(self.boundary_id)
        object.__setattr__(self, "context", context)
        object.__setattr__(self, "view", view)
        object.__setattr__(self, "target", target)

    def to_wire(self):
        return dict(context=self.context, view=dict(scope=self.view.scope, snapshot_id=self.view.snapshot_id,
            max_sequence=self.view.max_sequence), target=dict(scope=self.target.scope, solution_id=self.target.solution_id,
            test_id=self.target.test_id, environment_id=self.target.environment_id, component_versions=self.target.component_versions),
            cue=self.cue, goal=self.goal, last_completed_step=self.last_completed_step, next_step=self.next_step, boundary_id=self.boundary_id)


@dataclass(frozen=True, slots=True)
class FocusBinding:
    event_key: str
    record_digest: str
    source: EventSource

    @_guard
    def __post_init__(self):
        _digest(self.event_key)
        _digest(self.record_digest)
        object.__setattr__(self, "source", _clone(self.source, EventSource))

    @property
    def key(self):
        return self.source.candidate

    def to_wire(self):
        return dict(event_key=self.event_key, record_digest=self.record_digest,
                    source=dict(snapshot_id=self.source.snapshot_id, candidate=self.source.candidate))


@dataclass(frozen=True, slots=True)
class FocusAdmission:
    binding: FocusBinding
    tier: PriorityTier

    @_guard
    def __post_init__(self):
        object.__setattr__(self, "binding", _clone(self.binding, FocusBinding))
        if type(self.tier) is not PriorityTier:
            _fail()

    def to_wire(self):
        return dict(binding=self.binding, tier=self.tier.value)


class CheckpointOp(str, Enum):
    START = "START"
    FOCUS = "FOCUS"
    REFRESH = "REFRESH"
    RECOVER = "RECOVER"
    ADVANCE = "ADVANCE"
    RECONTEXT = "RECONTEXT"


@dataclass(frozen=True, slots=True)
class CheckpointRequest:
    task: TaskKey
    expected_version: int
    op: CheckpointOp
    agenda: Agenda | None = None
    incoming: tuple[FocusAdmission, ...] = ()
    priority_changes: tuple[tuple[CandidateKey, PriorityTier], ...] = ()
    refresh_keys: tuple[CandidateKey, ...] = ()
    next_step: str | None = None
    boundary_id: str | None = None

    @_guard
    def __post_init__(self):
        task = _clone(self.task, TaskKey)
        _counter(self.expected_version)
        if type(self.op) is not CheckpointOp or (self.expected_version == 0) != (self.op is CheckpointOp.START):
            _fail()
        agenda = None if self.agenda is None else _clone(self.agenda, Agenda)
        incoming = tuple(_clone(a, FocusAdmission) for a in _tuple(self.incoming))
        changes = _convert(self.priority_changes, MANY(PAIR(CandidateKey, PriorityTier)), False)
        keys = tuple(_clone(k, CandidateKey) for k in _tuple(self.refresh_keys))
        if self.op in (CheckpointOp.START, CheckpointOp.RECONTEXT):
            if agenda is None or changes or keys or self.next_step is not None or self.boundary_id is not None:
                _fail()
            if agenda.context.task != task:
                _fail("SCOPE_MISMATCH")
            if self.op is CheckpointOp.START and agenda.last_completed_step != 0:
                _fail()
        elif self.op is CheckpointOp.FOCUS:
            if agenda is not None or keys or self.next_step is not None or self.boundary_id is not None:
                _fail()
        elif self.op in (CheckpointOp.REFRESH, CheckpointOp.RECOVER):
            if agenda is not None or incoming or changes or self.next_step is not None or self.boundary_id is not None:
                _fail()
        else:
            if agenda is not None or incoming or changes or keys or self.next_step is None or self.boundary_id is None:
                _fail()
            _string(self.next_step, 16384)
            _id(self.boundary_id)
        for key in (*[a.binding.key for a in incoming], *[p[0] for p in changes], *keys):
            if key.occurrence.project_id != task.scope.project_id:
                _fail("SCOPE_MISMATCH")
        # Binding ambiguity has a distinct code from contradictory priorities.
        _unique(tuple(a.binding for a in incoming), lambda b:b.key.as_tuple(), "SOURCE_BINDING_INVALID")
        incoming = _unique(incoming, lambda a:a.binding.key.as_tuple())
        changes = _unique(changes, lambda p:p[0].as_tuple())
        keys = _unique(keys, lambda k:k.as_tuple())
        for name, value in (("task",task),("agenda",agenda),("incoming",incoming),("priority_changes",changes),("refresh_keys",keys)):
            object.__setattr__(self, name, value)

    def to_wire(self):
        return dict(task=self.task, expected_version=self.expected_version, op=self.op.value, agenda=self.agenda,
                    incoming=self.incoming, priority_changes=self.priority_changes, refresh_keys=self.refresh_keys,
                    next_step=self.next_step, boundary_id=self.boundary_id)


# Explicit schemas: no caller-directed class lookup or arbitrary to_wire call.
def OPT(shape):
    return ("optional", shape)


def MANY(shape):
    return ("many", shape)


def PAIR(left, right):
    return ("pair", left, right)


_SHAPES = {
    Scope: dict(project_id="id", actor_id="id"),
    TaskKey: dict(scope=Scope, task_id="id"),
    ContextKey: dict(task=TaskKey, goal_revision="id", as_of_snapshot="id", assessment_epoch="id"),
    EpisodeView: dict(scope=Scope, snapshot_id="id", max_sequence="counter"),
    VerificationTarget: dict(scope=Scope, solution_id="id", test_id="id", environment_id=OPT("id"), component_versions=MANY(PAIR("id","id"))),
    OccurrenceRef: dict(project_id="id", kind=OccurrenceKind, occurrence_id="id"),
    EvidenceKey: dict(project_id="id", revision_id="id", locator_kind=LocatorKind, locator_literal="locator", start="counter", end="counter", source_sha256="digest"),
    CandidateKey: dict(occurrence=OccurrenceRef, evidence=EvidenceKey),
    EventSource: dict(snapshot_id="id", candidate=CandidateKey),
    Agenda: dict(context=ContextKey,view=EpisodeView,target=VerificationTarget,cue="text",goal="goal",last_completed_step="counter",next_step="text",boundary_id="id"),
    FocusBinding: dict(event_key="digest", record_digest="digest", source=EventSource),
    FocusAdmission: dict(binding=FocusBinding, tier=PriorityTier),
    CheckpointRequest: dict(task=TaskKey, expected_version="counter",op=CheckpointOp,agenda=OPT(Agenda),incoming=MANY(FocusAdmission),
        priority_changes=MANY(PAIR(CandidateKey,PriorityTier)),refresh_keys=MANY(CandidateKey),next_step=OPT("text"),boundary_id=OPT("id")),
    FocusItem: dict(context=ContextKey,key=CandidateKey,text="text",excerpt_sha256="digest",tier=PriorityTier,
        integrity=Integrity,applicability=Applicability,observed_step="counter",last_focused_step="counter"),
    ResolveResult: dict(context=ContextKey,key=CandidateKey,status=ResolveStatus,text=OPT("text"),
        excerpt_sha256=OPT("digest"),integrity=OPT(Integrity),applicability=OPT(Applicability)),
    TransitionReceipt: dict(base_revision="counter",new_revision="counter",request_digest="digest",operation_kind=OperationKind,
        outcome=Outcome,rejected=MANY(PAIR(CandidateKey,ErrorCode))),
    FocusState: dict(context=ContextKey,revision="counter",step="counter",items=MANY(FocusItem),blocked="bool",
        blocked_reasons=MANY(PAIR(CandidateKey,ErrorCode)),last_receipt=OPT(TransitionReceipt),policy_version="working_policy"),
    FocusRequest: dict(context=ContextKey,base_revision="counter",step="counter",incoming=MANY(FocusItem),
        priority_changes=MANY(PAIR(CandidateKey,PriorityTier)),kind=OperationKind),
    RefreshRequest: dict(context=ContextKey,base_revision="counter",step="counter",kind=OperationKind,
        keys=MANY(CandidateKey),resolutions=MANY(ResolveResult)),
}


def _convert(value, shape, from_wire):
    if isinstance(shape, tuple):
        tag, child = shape[:2]
        if tag == "optional":
            return None if value is None else _convert(value, child, from_wire)
        expected = list if from_wire else tuple
        if type(value) is not expected:
            _fail()
        if tag == "many":
            if len(value) > MAX_ENTRIES:
                _fail("LIMIT_EXCEEDED")
            return tuple(_convert(v, child, from_wire) for v in value)
        if len(value) != 2:
            _fail()
        return (_convert(value[0], child, from_wire), _convert(value[1], shape[2], from_wire))
    if shape == "id":
        return _id(value)
    if shape == "counter":
        return _counter(value)
    if shape == "digest":
        return _digest(value)
    if shape == "bool":
        if type(value) is not bool:
            _fail()
        return value
    if shape == "working_policy":
        if type(value) is not str or value != WORKING_POLICY_VERSION:
            _fail()
        return value
    if shape in ("text", "goal", "locator"):
        return _string(value, 256 if shape == "locator" else 16384, empty=shape == "text")
    if isinstance(shape, type) and issubclass(shape, Enum):
        if from_wire:
            if type(value) is not type(next(iter(shape)).value):
                _fail()
            return shape(value)
        if type(value) is not shape:
            _fail()
        return value
    return _record(value, shape, from_wire)


def _record(value, cls, from_wire):
    schema = _SHAPES[cls]
    if from_wire:
        if type(value) is not dict or set(value) != set(schema):
            _fail()
        fields = value
    else:
        if type(value) is not cls:
            _fail()
        fields = {name:getattr(value,name) for name in schema}
    rebuilt = {name:_convert(fields[name],shape,from_wire) for name,shape in schema.items()}
    if cls is FocusState:
        rebuilt.pop("policy_version")
    result = cls(**rebuilt)
    if cls in (FocusRequest, RefreshRequest):
        _align_transition(result)
    return result


def _align_transition(request):
    # Validate canonical operation intent using the accepted normalizer, but
    # retain the exact accepted raw request wire (and hence replay identity).
    normalize_request_body(request)
    if type(request) is FocusRequest:
        for item in request.incoming:
            if item.context != request.context:
                _fail("SCOPE_MISMATCH")
        keys = tuple(item.key for item in request.incoming) + tuple(p[0] for p in request.priority_changes)
    else:
        keys = request.keys + tuple(r.key for r in request.resolutions)
    for key in keys:
        if key.occurrence.project_id != request.context.task.scope.project_id:
            _fail("SCOPE_MISMATCH")


def _clone(value, cls):
    return _record(value, cls, False)


def _bindings(value):
    bindings = tuple(_clone(b, FocusBinding) for b in _tuple(value))
    return _unique(bindings, lambda b:b.key.as_tuple(), "SOURCE_BINDING_INVALID")


def _dump(value):
    raw = canonical_json(value)
    if len(raw.encode("utf-8", "strict")) > MAX_DOCUMENT_BYTES:
        _fail("LIMIT_EXCEEDED")
    return raw


def _load(raw):
    _string(raw, MAX_DOCUMENT_BYTES)
    def pairs(items):
        result = {}
        for key,value in items:
            if key in result:
                _fail()
            result[key] = value
        return result
    def nonfinite(value):
        _fail()
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=nonfinite)


def _decode(raw, shape, normalize=lambda v:v):
    value = normalize(_convert(_load(raw), shape, True))
    if _dump(value) != raw:
        _fail()
    return value


@_guard
def encode_agenda(value: Agenda) -> str:
    return _dump(_clone(value, Agenda))


@_guard
def decode_agenda(raw: str) -> Agenda:
    return _decode(raw, Agenda)


@_guard
def encode_bindings(value: tuple[FocusBinding, ...]) -> str:
    return _dump(_bindings(value))


@_guard
def decode_bindings(raw: str) -> tuple[FocusBinding, ...]:
    return _decode(raw, MANY(FocusBinding), _bindings)


@_guard
def encode_request(value: CheckpointRequest) -> str:
    return _dump(_clone(value, CheckpointRequest))


@_guard
def decode_request(raw: str) -> CheckpointRequest:
    return _decode(raw, CheckpointRequest)


@_guard
def encode_focus(value: FocusState) -> str:
    return _dump(_clone(value, FocusState))


@_guard
def decode_focus(raw: str) -> FocusState:
    return _decode(raw, FocusState)


@_guard
def encode_transition(value: FocusRequest | RefreshRequest | None) -> str:
    if value is None:
        return _dump(None)
    if type(value) not in (FocusRequest, RefreshRequest):
        _fail()
    return _dump(_clone(value, type(value)))


@_guard
def decode_transition(raw: str) -> FocusRequest | RefreshRequest | None:
    parsed = _load(raw)
    if parsed is None:
        value = None
    else:
        if type(parsed) is not dict or type(parsed.get("kind")) is not str:
            _fail()
        cls = FocusRequest if parsed["kind"] == OperationKind.FOCUS.value else RefreshRequest
        value = _convert(parsed, cls, True)
    if _dump(value) != raw:
        _fail()
    return value


__all__ = [
    "Agenda", "FocusBinding", "FocusAdmission", "CheckpointOp", "CheckpointRequest",
    "CheckpointError", "CheckpointErrorCode", "encode_agenda", "decode_agenda",
    "encode_focus", "decode_focus", "encode_bindings", "decode_bindings",
    "encode_request", "decode_request", "encode_transition", "decode_transition",
]
