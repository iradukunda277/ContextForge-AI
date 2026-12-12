"""Pure, provisional M06 concept and claim contracts; never an authority gate."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum

from .encoding import EventSource
from .verification import RecordedTest, TestResult, VerificationTarget
from .working_contracts import (
    CandidateKey, EvidenceKey, LocatorKind, OccurrenceKind, OccurrenceRef, Scope,
    canonical_digest, canonical_json,
)


MAX_INT = 2**63 - 1
MAX_ENTRIES = 128
MAX_REPLACEMENTS = 128
MAX_REFS = 128
MAX_TOTAL_REFS = 512
MAX_ENTRY_BYTES = 2 * 1024 * 1024
MAX_TOTAL_BYTES = 8 * 1024 * 1024
POLICY_VERSION = "claim-preview/v1"
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_TIME = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{6}Z\Z")


class ClaimErrorCode(str, Enum):
    INVALID_INPUT = "INVALID_INPUT"
    LIMIT_EXCEEDED = "LIMIT_EXCEEDED"
    SCOPE_MISMATCH = "SCOPE_MISMATCH"
    CONFLICTING_REFERENCE = "CONFLICTING_REFERENCE"
    INVALID_REPLACEMENT = "INVALID_REPLACEMENT"


class ClaimError(ValueError):
    def __init__(self, code: ClaimErrorCode):
        self.code = code
        super().__init__(code.value)


def _fail(code: ClaimErrorCode = ClaimErrorCode.INVALID_INPUT) -> None:
    raise ClaimError(code)


def _id(value: object) -> str:
    if not isinstance(value, str) or not value or value.strip() != value or "\0" in value or "\x1f" in value:
        _fail()
    try:
        size = len(value.encode("utf-8", "strict"))
    except UnicodeError as exc:
        raise ClaimError(ClaimErrorCode.INVALID_INPUT) from exc
    if size > 256:
        _fail(ClaimErrorCode.LIMIT_EXCEEDED)
    return value


def _digest(value: object) -> str:
    if not isinstance(value, str) or _DIGEST.fullmatch(value) is None:
        _fail()
    return value


def _time(value: object, *, optional: bool = False) -> str | None:
    if optional and value is None:
        return None
    if not isinstance(value, str) or _TIME.fullmatch(value) is None:
        _fail()
    try:
        datetime.fromisoformat(value[:-1] + "+00:00").astimezone(timezone.utc)
    except ValueError as exc:
        raise ClaimError(ClaimErrorCode.INVALID_INPUT) from exc
    return value


def _number(value: object, *, zero: bool = False) -> int:
    if type(value) is not int or not (0 if zero else 1) <= value <= MAX_INT:
        _fail()
    return value


def _scope(value: object) -> Scope:
    if not isinstance(value, Scope):
        _fail()
    _id(value.project_id)
    _id(value.actor_id)
    return value


def _concept(value: object) -> ConceptKey:
    if not isinstance(value, ConceptKey):
        _fail()
    ConceptKey.__post_init__(value)
    return value


def _target(value: object) -> VerificationTarget:
    if not isinstance(value, VerificationTarget):
        _fail()
    try:
        normalized = VerificationTarget(value.scope, value.solution_id, value.test_id,
                                        value.environment_id, value.component_versions)
    except (TypeError, ValueError, AttributeError) as exc:
        raise ClaimError(ClaimErrorCode.INVALID_INPUT) from exc
    if value != normalized:
        _fail()
    _scope(value.scope)
    return value


def _target_wire(value: VerificationTarget) -> dict[str, object]:
    return {"scope": value.scope.to_wire(), "solution_id": value.solution_id,
            "test_id": value.test_id, "environment_id": value.environment_id,
            "component_versions": [list(pair) for pair in value.component_versions]}


class ConceptKind(str, Enum):
    SOLUTION = "SOLUTION"
    TEST = "TEST"
    COMPONENT = "COMPONENT"
    CATEGORY = "CATEGORY"
    OTHER = "OTHER"


class Predicate(str, Enum):
    TEST_OUTCOME = "TEST_OUTCOME"
    IS_A = "IS_A"
    RELATED_TO = "RELATED_TO"


@dataclass(frozen=True, slots=True)
class ConceptKey:
    scope: Scope
    kind: ConceptKind
    namespace: str
    external_id: str

    def __post_init__(self) -> None:
        _scope(self.scope)
        if not isinstance(self.kind, ConceptKind):
            _fail()
        _id(self.namespace)
        _id(self.external_id)

    def to_wire(self) -> dict[str, object]:
        return {"scope": self.scope.to_wire(), "kind": self.kind.value,
                "namespace": self.namespace, "external_id": self.external_id}


def concept_id(key: ConceptKey) -> str:
    _concept(key)
    return canonical_digest(["concept/v1", key.scope.to_wire(), key.kind.value,
                             key.namespace, key.external_id])


@dataclass(frozen=True, slots=True)
class ClaimKey:
    subject: ConceptKey
    predicate: Predicate
    object_value: TestResult | ConceptKey
    target: VerificationTarget | None

    def __post_init__(self) -> None:
        _concept(self.subject)
        if not isinstance(self.predicate, Predicate):
            _fail()
        if self.predicate is Predicate.TEST_OUTCOME:
            if not isinstance(self.object_value, TestResult):
                _fail()
            target = _target(self.target)
            if target.scope != self.subject.scope:
                _fail(ClaimErrorCode.SCOPE_MISMATCH)
            if self.subject != ConceptKey(target.scope, ConceptKind.SOLUTION,
                                          "engineering", target.solution_id):
                _fail()
        else:
            if self.target is not None or not isinstance(self.object_value, ConceptKey):
                _fail()
            other = _concept(self.object_value)
            if other.scope != self.subject.scope:
                _fail(ClaimErrorCode.SCOPE_MISMATCH)
            if other == self.subject:
                _fail()
            if (self.predicate is Predicate.RELATED_TO and
                    concept_id(other) < concept_id(self.subject)):
                old_subject = self.subject
                object.__setattr__(self, "subject", other)
                object.__setattr__(self, "object_value", old_subject)

    def to_wire(self) -> dict[str, object]:
        return {"subject": self.subject.to_wire(), "predicate": self.predicate.value,
                "object_value": (self.object_value.value if self.predicate is Predicate.TEST_OUTCOME
                                 else self.object_value.to_wire()),
                "target": None if self.target is None else _target_wire(self.target)}


def slot_id(claim: ClaimKey) -> str:
    _claim(claim)
    return canonical_digest(["claim-slot/v1", claim.subject.to_wire(),
                             claim.predicate.value,
                             None if claim.target is None else _target_wire(claim.target),
                             claim.object_value.to_wire() if claim.target is None else None])


def claim_id(claim: ClaimKey) -> str:
    slot = slot_id(claim)
    return canonical_digest(["claim/v1", slot,
                             claim.object_value.value if claim.target is not None
                             else claim.object_value.to_wire()])


def _claim(value: object) -> ClaimKey:
    if not isinstance(value, ClaimKey):
        _fail()
    normalized = ClaimKey(value.subject, value.predicate, value.object_value, value.target)
    if value != normalized:
        _fail()
    return value


def _source(value: object) -> EventSource:
    if not isinstance(value, EventSource):
        _fail()
    try:
        EventSource(value.snapshot_id, value.candidate)
    except (TypeError, ValueError, AttributeError) as exc:
        raise ClaimError(ClaimErrorCode.INVALID_INPUT) from exc
    _id(value.snapshot_id)
    _id(value.candidate.occurrence.project_id)
    _id(value.candidate.occurrence.occurrence_id)
    _id(value.candidate.evidence.project_id)
    _id(value.candidate.evidence.revision_id)
    return value


def _source_wire(source: EventSource) -> dict[str, object]:
    return {"snapshot_id": source.snapshot_id, "candidate": source.candidate.to_wire()}


def _record(value: object) -> RecordedTest:
    if not isinstance(value, RecordedTest):
        _fail()
    try:
        RecordedTest(value.scope, value.event_key, value.solution_id, value.test_id,
                     value.attempt_id, value.environment_id, value.component_versions,
                     value.result)
    except (TypeError, ValueError, AttributeError) as exc:
        raise ClaimError(ClaimErrorCode.INVALID_INPUT) from exc
    return value


class ClaimOrigin(str, Enum):
    PROPOSAL = "PROPOSAL"
    REPORTED_TEST = "REPORTED_TEST"


class ValidityKind(str, Enum):
    UNKNOWN = "UNKNOWN"
    INTERVAL = "INTERVAL"


@dataclass(frozen=True, slots=True)
class ValidityWindow:
    kind: ValidityKind
    start: str | None
    end: str | None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, ValidityKind):
            _fail()
        if self.kind is ValidityKind.UNKNOWN:
            if self.start is not None or self.end is not None:
                _fail()
        else:
            _time(self.start)
            _time(self.end, optional=True)
            if self.end is not None and self.end <= self.start:
                _fail()

    def to_wire(self) -> dict[str, object]:
        return {"kind": self.kind.value, "start": self.start, "end": self.end}


@dataclass(frozen=True, slots=True)
class EvidenceRef:
    scope: Scope
    event_key: str
    record_digest: str
    source: EventSource

    def __post_init__(self) -> None:
        _scope(self.scope)
        _digest(self.event_key)
        _digest(self.record_digest)
        _source(self.source)
        candidate = self.source.candidate
        if (candidate.occurrence.project_id != self.scope.project_id or
                candidate.evidence.project_id != self.scope.project_id):
            _fail(ClaimErrorCode.SCOPE_MISMATCH)

    def to_wire(self) -> dict[str, object]:
        return {"scope": self.scope.to_wire(), "event_key": self.event_key,
                "record_digest": self.record_digest, "source": _source_wire(self.source)}


def _evidence(value: object) -> EvidenceRef:
    if not isinstance(value, EvidenceRef):
        _fail()
    EvidenceRef.__post_init__(value)
    return value


@dataclass(frozen=True, slots=True)
class ClaimEntry:
    claim: ClaimKey
    origin: ClaimOrigin
    event_key: str
    record_digest: str
    known_sequence: int
    occurred_at: str | None
    observed_at: str
    refs: tuple[EvidenceRef, ...]
    recorded_test: RecordedTest | None
    validity: ValidityWindow
    _raw_ref_count: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _claim(self.claim)
        if not isinstance(self.origin, ClaimOrigin):
            _fail()
        _digest(self.event_key)
        _digest(self.record_digest)
        _number(self.known_sequence)
        _time(self.occurred_at, optional=True)
        _time(self.observed_at)
        if not isinstance(self.refs, tuple):
            _fail()
        if len(self.refs) > MAX_REFS:
            _fail(ClaimErrorCode.LIMIT_EXCEEDED)
        object.__setattr__(self, "_raw_ref_count", len(self.refs))
        unique: dict[str, EvidenceRef] = {}
        for ref in self.refs:
            _evidence(ref)
            if ref.scope != self.claim.subject.scope:
                _fail(ClaimErrorCode.SCOPE_MISMATCH)
            if (ref.event_key, ref.record_digest) != (self.event_key, self.record_digest):
                _fail(ClaimErrorCode.CONFLICTING_REFERENCE)
            unique[canonical_json(ref.to_wire())] = ref
        object.__setattr__(self, "refs", tuple(unique[key] for key in sorted(unique)))
        if not isinstance(self.validity, ValidityWindow):
            _fail()
        ValidityWindow.__post_init__(self.validity)
        if self.origin is ClaimOrigin.REPORTED_TEST:
            if (self.claim.predicate is not Predicate.TEST_OUTCOME or
                    not self.refs or self.validity.kind is not ValidityKind.UNKNOWN):
                _fail()
            record = _record(self.recorded_test)
            target = self.claim.target
            if (record.scope != self.claim.subject.scope or
                    record.event_key != self.event_key or
                    record.solution_id != target.solution_id or
                    record.test_id != target.test_id or
                    record.environment_id != target.environment_id or
                    record.component_versions != target.component_versions or
                    record.result is not self.claim.object_value):
                _fail()
        elif self.recorded_test is not None:
            _fail()
        if len(canonical_json(self.to_wire()).encode("utf-8")) > MAX_ENTRY_BYTES:
            _fail(ClaimErrorCode.LIMIT_EXCEEDED)

    def to_wire(self) -> dict[str, object]:
        return {"claim": self.claim.to_wire(), "origin": self.origin.value,
                "event_key": self.event_key, "record_digest": self.record_digest,
                "known_sequence": self.known_sequence, "occurred_at": self.occurred_at,
                "observed_at": self.observed_at,
                "refs": [ref.to_wire() for ref in self.refs],
                "recorded_test": None if self.recorded_test is None
                else self.recorded_test.to_wire(), "validity": self.validity.to_wire()}


def _entry(value: object) -> ClaimEntry:
    if not isinstance(value, ClaimEntry):
        _fail()
    if (type(value._raw_ref_count) is not int or
            not len(value.refs) <= value._raw_ref_count <= MAX_REFS):
        _fail()
    normalized = ClaimEntry(value.claim, value.origin, value.event_key,
                            value.record_digest, value.known_sequence,
                            value.occurred_at, value.observed_at, value.refs,
                            value.recorded_test, value.validity)
    if value != normalized:
        _fail()
    return value


def entry_id(entry: ClaimEntry) -> str:
    _entry(entry)
    return canonical_digest(["claim-entry/v1", claim_id(entry.claim),
                             entry.origin.value, entry.event_key, entry.record_digest,
                             entry.known_sequence, entry.occurred_at, entry.observed_at,
                             [ref.to_wire() for ref in entry.refs],
                             None if entry.recorded_test is None else entry.recorded_test.to_wire(),
                             entry.validity.to_wire()])


class ClaimGroupStatus(str, Enum):
    PROPOSAL_ONLY = "PROPOSAL_ONLY"
    REPORTED_PASS = "REPORTED_PASS"
    REPORTED_FAIL = "REPORTED_FAIL"
    REPORTED_CONFLICT = "REPORTED_CONFLICT"
    UNKNOWN_CONTEXT = "UNKNOWN_CONTEXT"


@dataclass(frozen=True, slots=True)
class ClaimGroup:
    slot_id: str
    claims: tuple[ClaimKey, ...]
    entries: tuple[ClaimEntry, ...]
    status: ClaimGroupStatus
    unknown_time_entries: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ReplacementProposal:
    old_claim_id: str
    new_claim_id: str
    evidence: EvidenceRef
    known_sequence: int
    effective_at: str
    observed_at: str

    def __post_init__(self) -> None:
        _digest(self.old_claim_id)
        _digest(self.new_claim_id)
        _evidence(self.evidence)
        _number(self.known_sequence)
        _time(self.effective_at)
        _time(self.observed_at)

    def to_wire(self) -> dict[str, object]:
        return {"old_claim_id": self.old_claim_id, "new_claim_id": self.new_claim_id,
                "evidence": self.evidence.to_wire(), "known_sequence": self.known_sequence,
                "effective_at": self.effective_at, "observed_at": self.observed_at}


def _replacement(value: object) -> ReplacementProposal:
    if not isinstance(value, ReplacementProposal):
        _fail()
    ReplacementProposal.__post_init__(value)
    return value


def replacement_id(proposal: ReplacementProposal) -> str:
    _replacement(proposal)
    return canonical_digest(["claim-replacement/v1", proposal.old_claim_id,
                             proposal.new_claim_id, proposal.evidence.to_wire(),
                             proposal.known_sequence, proposal.effective_at,
                             proposal.observed_at])


@dataclass(frozen=True, slots=True)
class ClaimPreview:
    scope: Scope
    known_through: int
    effective_at: str
    target: VerificationTarget | None
    concepts: tuple[ConceptKey, ...]
    groups: tuple[ClaimGroup, ...]
    pending_replacements: tuple[ReplacementProposal, ...]
    policy_version: str = POLICY_VERSION
    authority: str = "NOT_AUTHORITY"


def project_claims(scope: Scope, entries: tuple[ClaimEntry, ...], *, known_through: int,
                   effective_at: str, target: VerificationTarget | None = None,
                   replacements: tuple[ReplacementProposal, ...] = ()) -> ClaimPreview:
    _scope(scope)
    _number(known_through, zero=True)
    _time(effective_at)
    if target is not None:
        _target(target)
        if target.scope != scope:
            _fail(ClaimErrorCode.SCOPE_MISMATCH)
    if not isinstance(entries, tuple) or not isinstance(replacements, tuple):
        _fail()
    if len(entries) > MAX_ENTRIES or len(replacements) > MAX_REPLACEMENTS:
        _fail(ClaimErrorCode.LIMIT_EXCEEDED)
    if any(not isinstance(entry, ClaimEntry) or
           type(entry._raw_ref_count) is not int or
           not 0 <= entry._raw_ref_count <= MAX_REFS for entry in entries):
        _fail()
    if sum(entry._raw_ref_count for entry in entries) > MAX_TOTAL_REFS:
        _fail(ClaimErrorCode.LIMIT_EXCEEDED)
    unique: dict[str, ClaimEntry] = {}
    event_versions: dict[str, tuple[str, int]] = {}
    total_bytes = 0
    for entry in entries:
        _entry(entry)
        if entry.claim.subject.scope != scope:
            _fail(ClaimErrorCode.SCOPE_MISMATCH)
        total_bytes += len(canonical_json(entry.to_wire()).encode("utf-8"))
        if total_bytes > MAX_TOTAL_BYTES:
            _fail(ClaimErrorCode.LIMIT_EXCEEDED)
        previous = event_versions.get(entry.event_key)
        if previous is not None and previous != (entry.record_digest, entry.known_sequence):
            _fail(ClaimErrorCode.CONFLICTING_REFERENCE)
        event_versions[entry.event_key] = (entry.record_digest, entry.known_sequence)
        unique[entry_id(entry)] = entry
    claims_by_id: dict[str, ClaimKey] = {}
    first_appearance: dict[str, int] = {}
    for entry in unique.values():
        key = claim_id(entry.claim)
        claims_by_id[key] = entry.claim
        first_appearance[key] = min(first_appearance.get(key, entry.known_sequence),
                                    entry.known_sequence)
    pending: dict[str, ReplacementProposal] = {}
    edges: dict[str, set[str]] = {}
    for proposal in replacements:
        _replacement(proposal)
        total_bytes += len(canonical_json(proposal.to_wire()).encode("utf-8"))
        if total_bytes > MAX_TOTAL_BYTES:
            _fail(ClaimErrorCode.LIMIT_EXCEEDED)
        if proposal.evidence.scope != scope:
            _fail(ClaimErrorCode.SCOPE_MISMATCH)
        replacement_version = (proposal.evidence.record_digest, proposal.known_sequence)
        previous = event_versions.get(proposal.evidence.event_key)
        if previous is not None and previous != replacement_version:
            _fail(ClaimErrorCode.CONFLICTING_REFERENCE)
        event_versions[proposal.evidence.event_key] = replacement_version
        old, new = claims_by_id.get(proposal.old_claim_id), claims_by_id.get(proposal.new_claim_id)
        if (old is None or new is None or proposal.old_claim_id == proposal.new_claim_id or
                slot_id(old) != slot_id(new) or
                proposal.known_sequence <= first_appearance[proposal.old_claim_id] or
                proposal.known_sequence <= first_appearance[proposal.new_claim_id]):
            _fail(ClaimErrorCode.INVALID_REPLACEMENT)
        edges.setdefault(proposal.old_claim_id, set()).add(proposal.new_claim_id)
        pending[replacement_id(proposal)] = proposal
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(key: str) -> None:
        if key in visiting:
            _fail(ClaimErrorCode.INVALID_REPLACEMENT)
        if key in visited:
            return
        visiting.add(key)
        for successor in edges.get(key, ()):
            visit(successor)
        visiting.remove(key)
        visited.add(key)

    for key in edges:
        visit(key)
    groups: dict[str, list[ClaimEntry]] = {}
    for entry in unique.values():
        if entry.known_sequence > known_through:
            continue
        if target is not None and (entry.claim.predicate is not Predicate.TEST_OUTCOME or
                                   entry.claim.target != target):
            continue
        if entry.origin is ClaimOrigin.REPORTED_TEST:
            if entry.occurred_at is not None and entry.occurred_at > effective_at:
                continue
        elif entry.validity.kind is ValidityKind.INTERVAL:
            if (effective_at < entry.validity.start or
                    (entry.validity.end is not None and effective_at >= entry.validity.end)):
                continue
        groups.setdefault(slot_id(entry.claim), []).append(entry)
    result: list[ClaimGroup] = []
    concepts: dict[str, ConceptKey] = {}
    for slot, members in sorted(groups.items()):
        members.sort(key=lambda entry: (entry.known_sequence, entry_id(entry)))
        claims = tuple(sorted({claim_id(entry.claim): entry.claim for entry in members}.values(),
                              key=claim_id))
        known_reports = tuple(entry for entry in members if
                              entry.origin is ClaimOrigin.REPORTED_TEST and
                              entry.occurred_at is not None)
        unknown_context = any(claim.predicate is Predicate.TEST_OUTCOME and
                              (claim.target.environment_id is None or
                               not claim.target.component_versions) for claim in claims)
        values = {entry.claim.object_value for entry in known_reports}
        status = (ClaimGroupStatus.UNKNOWN_CONTEXT if unknown_context else
                  ClaimGroupStatus.REPORTED_CONFLICT if values == {TestResult.PASS, TestResult.FAIL} else
                  ClaimGroupStatus.REPORTED_PASS if TestResult.PASS in values else
                  ClaimGroupStatus.REPORTED_FAIL if TestResult.FAIL in values else
                  ClaimGroupStatus.PROPOSAL_ONLY)
        unknown_ids = tuple(sorted(entry_id(entry) for entry in members if
                                   (entry.origin is ClaimOrigin.REPORTED_TEST and
                                    entry.occurred_at is None) or
                                   (entry.origin is ClaimOrigin.PROPOSAL and
                                    entry.validity.kind is ValidityKind.UNKNOWN)))
        result.append(ClaimGroup(slot, claims, tuple(members), status, unknown_ids))
        for claim in claims:
            concepts[concept_id(claim.subject)] = claim.subject
            if claim.predicate is not Predicate.TEST_OUTCOME:
                concepts[concept_id(claim.object_value)] = claim.object_value
    visible_replacements = tuple(proposal for _, proposal in sorted(pending.items()) if
                                 proposal.known_sequence <= known_through and
                                 proposal.effective_at <= effective_at and
                                 first_appearance[proposal.old_claim_id] <= known_through and
                                 first_appearance[proposal.new_claim_id] <= known_through and
                                 (target is None or
                                  (claims_by_id[proposal.old_claim_id].predicate is Predicate.TEST_OUTCOME and
                                   claims_by_id[proposal.old_claim_id].target == target)))
    return ClaimPreview(scope, known_through, effective_at, target,
                        tuple(value for _, value in sorted(concepts.items())),
                        tuple(result), visible_replacements)


def encode_entry(entry: ClaimEntry) -> str:
    _entry(entry)
    return canonical_json(entry.to_wire())


def _fields(value: object, names: tuple[str, ...]) -> dict[str, object]:
    if type(value) is not dict or set(value) != set(names):
        _fail()
    return value


def _enum(kind, value):
    if type(value) is not str:
        _fail()
    try:
        return kind(value)
    except ValueError as exc:
        raise ClaimError(ClaimErrorCode.INVALID_INPUT) from exc


def _decode_scope(value) -> Scope:
    fields = _fields(value, ("project_id", "actor_id"))
    return Scope(fields["project_id"], fields["actor_id"])


def _decode_concept(value) -> ConceptKey:
    fields = _fields(value, ("scope", "kind", "namespace", "external_id"))
    return ConceptKey(_decode_scope(fields["scope"]), _enum(ConceptKind, fields["kind"]),
                      fields["namespace"], fields["external_id"])


def _decode_target(value) -> VerificationTarget:
    fields = _fields(value, ("scope", "solution_id", "test_id", "environment_id",
                             "component_versions"))
    versions = fields["component_versions"]
    if type(versions) is not list or any(type(pair) is not list or len(pair) != 2
                                         for pair in versions):
        _fail()
    return VerificationTarget(_decode_scope(fields["scope"]), fields["solution_id"],
                              fields["test_id"], fields["environment_id"],
                              tuple(tuple(pair) for pair in versions))


def _decode_claim(value) -> ClaimKey:
    fields = _fields(value, ("subject", "predicate", "object_value", "target"))
    predicate = _enum(Predicate, fields["predicate"])
    obj = (_enum(TestResult, fields["object_value"]) if predicate is Predicate.TEST_OUTCOME
           else _decode_concept(fields["object_value"]))
    target = None if fields["target"] is None else _decode_target(fields["target"])
    return ClaimKey(_decode_concept(fields["subject"]), predicate, obj, target)


def _decode_source(value) -> EventSource:
    fields = _fields(value, ("snapshot_id", "candidate"))
    candidate = _fields(fields["candidate"], ("occurrence", "evidence"))
    occurrence = _fields(candidate["occurrence"], ("project_id", "kind", "occurrence_id"))
    evidence = _fields(candidate["evidence"], ("project_id", "revision_id",
                                              "locator_kind", "locator_literal", "start",
                                              "end", "source_sha256"))
    return EventSource(fields["snapshot_id"], CandidateKey(
        OccurrenceRef(occurrence["project_id"], _enum(OccurrenceKind, occurrence["kind"]),
                      occurrence["occurrence_id"]),
        EvidenceKey(evidence["project_id"], evidence["revision_id"],
                    _enum(LocatorKind, evidence["locator_kind"]),
                    evidence["locator_literal"], evidence["start"], evidence["end"],
                    evidence["source_sha256"])))


def _decode_ref(value) -> EvidenceRef:
    fields = _fields(value, ("scope", "event_key", "record_digest", "source"))
    return EvidenceRef(_decode_scope(fields["scope"]), fields["event_key"],
                       fields["record_digest"], _decode_source(fields["source"]))


def _decode_record(value) -> RecordedTest:
    fields = _fields(value, ("schema", "scope", "event_key", "solution_id", "test_id",
                             "attempt_id", "environment_id", "component_versions", "result"))
    if fields["schema"] != "cf-test-outcome/v1":
        _fail()
    versions = fields["component_versions"]
    if type(versions) is not list or any(type(pair) is not list or len(pair) != 2
                                         for pair in versions):
        _fail()
    return RecordedTest(_decode_scope(fields["scope"]), fields["event_key"],
                        fields["solution_id"], fields["test_id"], fields["attempt_id"],
                        fields["environment_id"], tuple(tuple(pair) for pair in versions),
                        _enum(TestResult, fields["result"]))


def decode_entry(raw: str) -> ClaimEntry:
    if type(raw) is not str:
        _fail()
    try:
        size = len(raw.encode("utf-8", "strict"))
    except UnicodeError as exc:
        raise ClaimError(ClaimErrorCode.INVALID_INPUT) from exc
    if size > MAX_ENTRY_BYTES:
        _fail(ClaimErrorCode.LIMIT_EXCEEDED)

    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                _fail()
            result[key] = value
        return result

    def invalid_constant(_value):
        _fail()

    try:
        wire = json.loads(raw, object_pairs_hook=unique_pairs,
                          parse_constant=invalid_constant)
        if raw != canonical_json(wire):
            _fail()
        fields = _fields(wire, ("claim", "origin", "event_key", "record_digest",
                                "known_sequence", "occurred_at", "observed_at", "refs",
                                "recorded_test", "validity"))
        if type(fields["refs"]) is not list:
            _fail()
        if len(fields["refs"]) > MAX_REFS:
            _fail(ClaimErrorCode.LIMIT_EXCEEDED)
        validity = _fields(fields["validity"], ("kind", "start", "end"))
        entry = ClaimEntry(
            _decode_claim(fields["claim"]), _enum(ClaimOrigin, fields["origin"]),
            fields["event_key"], fields["record_digest"], fields["known_sequence"],
            fields["occurred_at"], fields["observed_at"],
            tuple(_decode_ref(ref) for ref in fields["refs"]),
            None if fields["recorded_test"] is None else _decode_record(fields["recorded_test"]),
            ValidityWindow(_enum(ValidityKind, validity["kind"]), validity["start"],
                           validity["end"]),
        )
        if encode_entry(entry) != raw:
            _fail()
        return entry
    except ClaimError:
        raise
    except (TypeError, ValueError, AttributeError, UnicodeError, RecursionError) as exc:
        raise ClaimError(ClaimErrorCode.INVALID_INPUT) from exc