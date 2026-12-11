"""Pure source-byte monitoring and conditional recorded-test applicability."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from enum import Enum

from .encoding import (
    EventError, EventKind, EventSource, OriginKind, PreparedEpisode, encode,
)
from .working_contracts import Applicability as ContextApplicability, Scope


POLICY_VERSION = "verify/v1"
MAX_ID_BYTES = 256
MAX_PAIRS = 128
MAX_EPISODES = 50
MAX_REFERENCES = 128
MAX_SOURCE_BYTES = 1024 * 1024
MAX_AGGREGATE_BYTES = 8 * 1024 * 1024
_DIGEST = re.compile(r"[0-9a-f]{64}")
_LOG_KEYS = frozenset((
    "schema", "scope", "event_key", "solution_id", "test_id", "attempt_id",
    "environment_id", "component_versions", "result",
))


class VerificationErrorCode(str, Enum):
    INVALID_INPUT = "INVALID_INPUT"
    LIMIT_EXCEEDED = "LIMIT_EXCEEDED"
    SCOPE_MISMATCH = "SCOPE_MISMATCH"
    CONFLICTING_REFERENCE = "CONFLICTING_REFERENCE"
    EXISTING_INTEGRITY = "EXISTING_INTEGRITY"


class VerificationError(ValueError):
    def __init__(self, code: VerificationErrorCode):
        self.code = code
        super().__init__(code.value)


def _fail(code: VerificationErrorCode) -> None:
    raise VerificationError(code)


def _id(value: object) -> str:
    if not isinstance(value, str):
        _fail(VerificationErrorCode.INVALID_INPUT)
    try:
        size = len(value.encode("utf-8", "strict"))
    except UnicodeEncodeError:
        _fail(VerificationErrorCode.INVALID_INPUT)
    if not value or value.strip() != value or "\x00" in value or "\x1f" in value:
        _fail(VerificationErrorCode.INVALID_INPUT)
    if size > MAX_ID_BYTES:
        _fail(VerificationErrorCode.LIMIT_EXCEEDED)
    return value


def _optional_id(value: object) -> str | None:
    return None if value is None else _id(value)


def _digest(value: object) -> str:
    if not isinstance(value, str) or _DIGEST.fullmatch(value) is None:
        _fail(VerificationErrorCode.INVALID_INPUT)
    return value


def _scope(value: object) -> Scope:
    if not isinstance(value, Scope):
        _fail(VerificationErrorCode.INVALID_INPUT)
    _id(value.project_id)
    _id(value.actor_id)
    return value


def _versions(value: object, *, unique: bool = False) -> tuple[tuple[str, str], ...]:
    if not isinstance(value, tuple):
        _fail(VerificationErrorCode.INVALID_INPUT)
    if len(value) > MAX_PAIRS:
        _fail(VerificationErrorCode.LIMIT_EXCEEDED)
    names: dict[str, str] = {}
    for pair in value:
        if not isinstance(pair, tuple) or len(pair) != 2:
            _fail(VerificationErrorCode.INVALID_INPUT)
        name, version = _id(pair[0]), _id(pair[1])
        if name in names and (unique or names[name] != version):
            _fail(VerificationErrorCode.INVALID_INPUT)
        names[name] = version
    return tuple(sorted(names.items()))


def _canonical(value: object) -> str:
    try:
        return json.dumps(value, ensure_ascii=True, sort_keys=True,
                          separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError, UnicodeError) as exc:
        raise VerificationError(VerificationErrorCode.INVALID_INPUT) from exc


def _hash(value: object) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _source_wire(source: EventSource) -> dict[str, object]:
    return {"candidate": source.candidate.to_wire(), "snapshot_id": source.snapshot_id}


def _source_key(source: EventSource) -> str:
    return _canonical(_source_wire(source))


def _valid_source(source: object) -> EventSource:
    if not isinstance(source, EventSource):
        _fail(VerificationErrorCode.INVALID_INPUT)
    try:
        EventSource.__post_init__(source)
    except (EventError, TypeError, ValueError, AttributeError) as exc:
        raise VerificationError(VerificationErrorCode.INVALID_INPUT) from exc
    return source


def _valid_episode(value: object) -> PreparedEpisode:
    if not isinstance(value, PreparedEpisode):
        _fail(VerificationErrorCode.EXISTING_INTEGRITY)
    try:
        prepared = encode(value.input, value).episode
    except (EventError, TypeError, ValueError, AttributeError, UnicodeError) as exc:
        raise VerificationError(VerificationErrorCode.EXISTING_INTEGRITY) from exc
    if prepared != value:
        _fail(VerificationErrorCode.EXISTING_INTEGRITY)
    return value


class MaterialAvailability(str, Enum):
    PRESENT = "PRESENT"
    MISSING = "MISSING"
    UNAVAILABLE = "UNAVAILABLE"


class SourceIntegrity(str, Enum):
    VERIFIED_BYTES = "VERIFIED_BYTES"
    MISSING = "MISSING"
    UNAVAILABLE = "UNAVAILABLE"
    HASH_MISMATCH = "HASH_MISMATCH"
    INVALID_LOCATOR = "INVALID_LOCATOR"
    INVALID_ENCODING = "INVALID_ENCODING"


class Attribution(str, Enum):
    MATCH = "MATCH"
    MISMATCH = "MISMATCH"
    UNASSESSED = "UNASSESSED"


class TestResult(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"


class ClaimStatus(str, Enum):
    SUPPORTED_RECORDED_PASS = "SUPPORTED_RECORDED_PASS"
    SUPPORTED_RECORDED_FAIL = "SUPPORTED_RECORDED_FAIL"
    CONFLICTING = "CONFLICTING"
    UNASSESSED = "UNASSESSED"


class VerificationVerdict(str, Enum):
    REUSE = "REUSE"
    RETEST = "RETEST"
    REJECT = "REJECT"
    NO_EVIDENCE = "NO_EVIDENCE"


class Reason(str, Enum):
    NO_CANDIDATE = "NO_CANDIDATE"
    NO_RECORDED_OUTCOME = "NO_RECORDED_OUTCOME"
    SOURCE_MISSING = "SOURCE_MISSING"
    SOURCE_UNAVAILABLE = "SOURCE_UNAVAILABLE"
    SOURCE_INVALID = "SOURCE_INVALID"
    ATTRIBUTION_MISMATCH = "ATTRIBUTION_MISMATCH"
    NON_TEST_ORIGIN = "NON_TEST_ORIGIN"
    UNRECOGNIZED_LOG = "UNRECOGNIZED_LOG"
    TARGET_MISMATCH = "TARGET_MISMATCH"
    CONFIG_UNKNOWN = "CONFIG_UNKNOWN"
    CONFIG_MISMATCH = "CONFIG_MISMATCH"
    EXACT_PASS = "EXACT_PASS"
    EXACT_FAIL = "EXACT_FAIL"
    EXACT_CONFLICT = "EXACT_CONFLICT"
    INCOMPLETE_EVIDENCE = "INCOMPLETE_EVIDENCE"


@dataclass(frozen=True, slots=True)
class VerificationTarget:
    scope: Scope
    solution_id: str
    test_id: str
    environment_id: str | None
    component_versions: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        _scope(self.scope)
        _id(self.solution_id)
        _id(self.test_id)
        _optional_id(self.environment_id)
        object.__setattr__(self, "component_versions", _versions(self.component_versions))


def _valid_target(target: object) -> VerificationTarget:
    if not isinstance(target, VerificationTarget):
        _fail(VerificationErrorCode.INVALID_INPUT)
    _scope(target.scope)
    _id(target.solution_id)
    _id(target.test_id)
    _optional_id(target.environment_id)
    if target.component_versions != _versions(target.component_versions):
        _fail(VerificationErrorCode.INVALID_INPUT)
    return target


@dataclass(frozen=True, slots=True)
class SourceMaterial:
    scope: Scope
    event_key: str
    source: EventSource
    availability: MaterialAvailability
    raw: bytes | None

    def __post_init__(self) -> None:
        _valid_material(self)


def _valid_material(material: object) -> SourceMaterial:
    if not isinstance(material, SourceMaterial):
        _fail(VerificationErrorCode.INVALID_INPUT)
    scope = _scope(material.scope)
    _digest(material.event_key)
    source = _valid_source(material.source)
    if (source.candidate.occurrence.project_id != scope.project_id or
            source.candidate.evidence.project_id != scope.project_id):
        _fail(VerificationErrorCode.SCOPE_MISMATCH)
    if not isinstance(material.availability, MaterialAvailability):
        _fail(VerificationErrorCode.INVALID_INPUT)
    if material.availability is MaterialAvailability.PRESENT:
        if type(material.raw) is not bytes:
            _fail(VerificationErrorCode.INVALID_INPUT)
        if len(material.raw) > MAX_SOURCE_BYTES:
            _fail(VerificationErrorCode.LIMIT_EXCEEDED)
    elif material.raw is not None:
        _fail(VerificationErrorCode.INVALID_INPUT)
    return material


@dataclass(frozen=True, slots=True)
class RecordedTest:
    scope: Scope
    event_key: str
    solution_id: str
    test_id: str
    attempt_id: str
    environment_id: str | None
    component_versions: tuple[tuple[str, str], ...]
    result: TestResult

    def __post_init__(self) -> None:
        _scope(self.scope)
        _digest(self.event_key)
        for value in (self.solution_id, self.test_id, self.attempt_id):
            _id(value)
        _optional_id(self.environment_id)
        if not isinstance(self.result, TestResult):
            _fail(VerificationErrorCode.INVALID_INPUT)
        if self.component_versions != _versions(self.component_versions, unique=True):
            _fail(VerificationErrorCode.INVALID_INPUT)

    def to_wire(self) -> dict[str, object]:
        return {
            "schema": "cf-test-outcome/v1", "scope": self.scope.to_wire(),
            "event_key": self.event_key, "solution_id": self.solution_id,
            "test_id": self.test_id, "attempt_id": self.attempt_id,
            "environment_id": self.environment_id,
            "component_versions": [list(pair) for pair in self.component_versions],
            "result": self.result.value,
        }


@dataclass(frozen=True, slots=True)
class SourceCheck:
    event_key: str
    source: EventSource
    integrity: SourceIntegrity
    attribution: Attribution
    reasons: tuple[Reason, ...]
    excerpt_sha256: str | None
    parsed_outcome: RecordedTest | None


@dataclass(frozen=True, slots=True)
class OutcomeAssessment:
    recorded: RecordedTest
    applicability: ContextApplicability
    lineage_key: str
    sources: tuple[EventSource, ...]


@dataclass(frozen=True, slots=True)
class VerificationDecision:
    target: VerificationTarget
    verdict: VerificationVerdict
    claim_status: ClaimStatus
    checks: tuple[SourceCheck, ...]
    outcomes: tuple[OutcomeAssessment, ...]
    reasons: tuple[Reason, ...]
    independent_lineages: int
    policy_version: str = POLICY_VERSION


def _physical_lines(raw: bytes) -> tuple[bytes, ...]:
    pieces = raw.split(b"\n")
    return tuple(piece + b"\n" for piece in pieces[:-1]) + (
        (pieces[-1],) if pieces[-1] else ())


def _strict_pairs(value: object) -> tuple[tuple[str, str], ...]:
    if not isinstance(value, list) or len(value) > MAX_PAIRS:
        _fail(VerificationErrorCode.INVALID_INPUT)
    pairs: list[tuple[str, str]] = []
    for pair in value:
        if not isinstance(pair, list) or len(pair) != 2:
            _fail(VerificationErrorCode.INVALID_INPUT)
        pairs.append((_id(pair[0]), _id(pair[1])))
    normalized = _versions(tuple(pairs), unique=True)
    if normalized != tuple(pairs):
        _fail(VerificationErrorCode.INVALID_INPUT)
    return normalized


def _parse_log(line: bytes) -> RecordedTest | None:
    if line.endswith(b"\n"):
        line = line[:-1]
        if line.endswith(b"\r"):
            line = line[:-1]
    try:
        text = line.decode("utf-8", "strict")

        def pairs(items: list[tuple[str, object]]) -> dict[str, object]:
            result: dict[str, object] = {}
            for key, value in items:
                if key in result:
                    raise ValueError("duplicate key")
                result[key] = value
            return result

        def nonfinite(_: str) -> None:
            raise ValueError("nonfinite constant")

        value = json.loads(text, object_pairs_hook=pairs, parse_constant=nonfinite)
        if _canonical(value) != text or not isinstance(value, dict) or set(value) != _LOG_KEYS:
            return None
        if value["schema"] != "cf-test-outcome/v1":
            return None
        scope_wire = value["scope"]
        if not isinstance(scope_wire, dict) or set(scope_wire) != {"actor_id", "project_id"}:
            return None
        scope = Scope(_id(scope_wire["project_id"]), _id(scope_wire["actor_id"]))
        return RecordedTest(
            scope, _digest(value["event_key"]), _id(value["solution_id"]),
            _id(value["test_id"]), _id(value["attempt_id"]),
            _optional_id(value["environment_id"]),
            _strict_pairs(value["component_versions"]), TestResult(value["result"]),
        )
    except (UnicodeError, ValueError, TypeError, AttributeError,
            RecursionError, VerificationError):
        return None


def _source_check(episode: PreparedEpisode, material: SourceMaterial) -> SourceCheck:
    source = material.source
    if material.availability is MaterialAvailability.MISSING:
        return SourceCheck(episode.event_key, source, SourceIntegrity.MISSING,
                           Attribution.UNASSESSED, (Reason.SOURCE_MISSING,), None, None)
    if material.availability is MaterialAvailability.UNAVAILABLE:
        return SourceCheck(episode.event_key, source, SourceIntegrity.UNAVAILABLE,
                           Attribution.UNASSESSED, (Reason.SOURCE_UNAVAILABLE,), None, None)
    raw = material.raw
    assert raw is not None  # enforced by input validation
    evidence = source.candidate.evidence
    if hashlib.sha256(raw).hexdigest() != evidence.source_sha256:
        return SourceCheck(episode.event_key, source, SourceIntegrity.HASH_MISMATCH,
                           Attribution.UNASSESSED, (Reason.SOURCE_INVALID,), None, None)
    try:
        raw.decode("utf-8", "strict")
    except UnicodeError:
        return SourceCheck(episode.event_key, source, SourceIntegrity.INVALID_ENCODING,
                           Attribution.UNASSESSED, (Reason.SOURCE_INVALID,), None, None)
    if re.search(rb"\r(?!\n)", raw) is not None:
        return SourceCheck(episode.event_key, source, SourceIntegrity.INVALID_ENCODING,
                           Attribution.UNASSESSED, (Reason.SOURCE_INVALID,), None, None)
    lines = _physical_lines(raw)
    if evidence.end > len(lines):
        return SourceCheck(episode.event_key, source, SourceIntegrity.INVALID_LOCATOR,
                           Attribution.UNASSESSED, (Reason.SOURCE_INVALID,), None, None)
    excerpt = b"".join(lines[evidence.start - 1:evidence.end])
    excerpt_sha = hashlib.sha256(excerpt).hexdigest()
    if (episode.input.kind is not EventKind.TEST_RESULT or
            episode.input.origin is not OriginKind.TOOL_REPORTED):
        return SourceCheck(episode.event_key, source, SourceIntegrity.VERIFIED_BYTES,
                           Attribution.UNASSESSED, (Reason.NON_TEST_ORIGIN,), excerpt_sha, None)
    if evidence.start != evidence.end:
        return SourceCheck(episode.event_key, source, SourceIntegrity.VERIFIED_BYTES,
                           Attribution.UNASSESSED, (Reason.UNRECOGNIZED_LOG,), excerpt_sha, None)
    recorded = _parse_log(lines[evidence.start - 1])
    if recorded is None:
        return SourceCheck(episode.event_key, source, SourceIntegrity.VERIFIED_BYTES,
                           Attribution.UNASSESSED, (Reason.UNRECOGNIZED_LOG,), excerpt_sha, None)
    context = episode.input.context
    if (recorded.scope != episode.input.scope or recorded.event_key != episode.event_key or
            recorded.environment_id != context.environment_id or
            recorded.component_versions != context.component_versions):
        return SourceCheck(episode.event_key, source, SourceIntegrity.VERIFIED_BYTES,
                           Attribution.MISMATCH, (Reason.ATTRIBUTION_MISMATCH,), excerpt_sha, None)
    return SourceCheck(episode.event_key, source, SourceIntegrity.VERIFIED_BYTES,
                       Attribution.MATCH, (), excerpt_sha, recorded)


def verify_source(episode: PreparedEpisode, material: SourceMaterial) -> SourceCheck:
    _valid_episode(episode)
    _valid_material(material)
    if material.scope != episode.input.scope:
        _fail(VerificationErrorCode.SCOPE_MISMATCH)
    if material.event_key != episode.event_key or material.source not in episode.input.source_refs:
        _fail(VerificationErrorCode.CONFLICTING_REFERENCE)
    return _source_check(episode, material)


def _applicability(target: VerificationTarget, record: RecordedTest) -> ContextApplicability:
    if (target.environment_id is not None and record.environment_id is not None and
            target.environment_id != record.environment_id):
        return ContextApplicability.MISMATCH
    left, right = dict(target.component_versions), dict(record.component_versions)
    if any(left[name] != right[name] for name in left.keys() & right.keys()):
        return ContextApplicability.MISMATCH
    if (target.environment_id is not None and record.environment_id is not None and
            target.environment_id == record.environment_id and left and left == right):
        return ContextApplicability.MATCH
    return ContextApplicability.UNKNOWN


def _lineage(scope: Scope, source: EventSource) -> str:
    evidence = source.candidate.evidence
    return _hash(["verify-lineage/v1", scope.to_wire(), evidence.source_sha256,
                  evidence.start, evidence.end])


def _lineage_count(outcomes: tuple[OutcomeAssessment, ...], target: VerificationTarget) -> int:
    qualifying = [item for item in outcomes if
                  (item.recorded.solution_id, item.recorded.test_id) ==
                  (target.solution_id, target.test_id)]
    parent = list(range(len(qualifying)))

    def root(index: int) -> int:
        while parent[index] != index:
            index = parent[index]
        return index

    for i, left in enumerate(qualifying):
        for j in range(i):
            right = qualifying[j]
            if (left.lineage_key == right.lineage_key or
                    left.recorded.attempt_id == right.recorded.attempt_id):
                parent[root(i)] = root(j)
    return len({root(index) for index in range(len(qualifying))})


def assess(target: VerificationTarget, episodes: tuple[PreparedEpisode, ...],
           materials: tuple[SourceMaterial, ...]) -> VerificationDecision:
    _valid_target(target)
    if not isinstance(episodes, tuple) or not isinstance(materials, tuple):
        _fail(VerificationErrorCode.INVALID_INPUT)
    if len(episodes) > MAX_EPISODES or len(materials) > MAX_REFERENCES:
        _fail(VerificationErrorCode.LIMIT_EXCEEDED)
    by_event: dict[str, PreparedEpisode] = {}
    expected: dict[tuple[str, EventSource], PreparedEpisode] = {}
    episode_bytes = 0
    for episode in episodes:
        _valid_episode(episode)
        if episode.input.scope != target.scope:
            _fail(VerificationErrorCode.SCOPE_MISMATCH)
        episode_bytes += len(_canonical(episode.input.to_wire()).encode("utf-8"))
        if episode_bytes > MAX_AGGREGATE_BYTES:
            _fail(VerificationErrorCode.LIMIT_EXCEEDED)
        prior = by_event.get(episode.event_key)
        if prior is not None:
            if prior != episode:
                _fail(VerificationErrorCode.CONFLICTING_REFERENCE)
            continue
        by_event[episode.event_key] = episode
        for source in episode.input.source_refs:
            expected[(episode.event_key, source)] = episode
    supplied: dict[tuple[str, EventSource], SourceMaterial] = {}
    raw_total = 0
    for material in materials:
        _valid_material(material)
        if material.scope != target.scope:
            _fail(VerificationErrorCode.SCOPE_MISMATCH)
        raw_total += len(material.raw) if material.raw is not None else 0
        if raw_total > MAX_AGGREGATE_BYTES:
            _fail(VerificationErrorCode.LIMIT_EXCEEDED)
        key = (material.event_key, material.source)
        previous = supplied.get(key)
        if previous is not None and previous != material:
            _fail(VerificationErrorCode.CONFLICTING_REFERENCE)
        supplied[key] = material
    if len(set(expected) | set(supplied)) > MAX_REFERENCES:
        _fail(VerificationErrorCode.LIMIT_EXCEEDED)
    if any(key not in expected for key in supplied):
        _fail(VerificationErrorCode.CONFLICTING_REFERENCE)

    checks: list[SourceCheck] = []
    unresolved = any(not episode.input.source_refs for episode in by_event.values())
    for key, episode in sorted(expected.items(), key=lambda entry: (entry[0][0],
                                                                      _source_key(entry[0][1]))):
        material = supplied.get(key) or SourceMaterial(
            target.scope, key[0], key[1], MaterialAvailability.MISSING, None)
        check = _source_check(episode, material)
        checks.append(check)
        if (check.integrity is not SourceIntegrity.VERIFIED_BYTES or
                check.attribution is not Attribution.MATCH or check.parsed_outcome is None):
            unresolved = True

    reasons: set[Reason] = {reason for check in checks for reason in check.reasons}
    grouped: dict[tuple[str, str], tuple[RecordedTest, set[EventSource]]] = {}
    for check in checks:
        record = check.parsed_outcome
        if record is None:
            continue
        key = (_canonical(record.to_wire()), _lineage(target.scope, check.source))
        if key not in grouped:
            grouped[key] = (record, set())
        grouped[key][1].add(check.source)
    outcomes = tuple(sorted((
        OutcomeAssessment(record, _applicability(target, record), lineage,
                          tuple(sorted(sources, key=_source_key)))
        for (_, lineage), (record, sources) in grouped.items()
    ), key=lambda item: (_canonical(item.recorded.to_wire()), item.lineage_key)))

    relevant = tuple(item for item in outcomes if
                     (item.recorded.solution_id, item.recorded.test_id) ==
                     (target.solution_id, target.test_id))
    for item in outcomes:
        if item not in relevant:
            reasons.add(Reason.TARGET_MISMATCH)
        elif item.applicability is ContextApplicability.UNKNOWN:
            reasons.add(Reason.CONFIG_UNKNOWN)
        elif item.applicability is ContextApplicability.MISMATCH:
            reasons.add(Reason.CONFIG_MISMATCH)
    exact = tuple(item for item in relevant if item.applicability is ContextApplicability.MATCH)
    passes = tuple(item for item in exact if item.recorded.result is TestResult.PASS)
    failures = tuple(item for item in exact if item.recorded.result is TestResult.FAIL)
    if passes:
        reasons.add(Reason.EXACT_PASS)
    if failures:
        reasons.add(Reason.EXACT_FAIL)

    attempts: dict[str, set[tuple[object, ...]]] = {}
    for item in relevant:
        record = item.recorded
        attempts.setdefault(record.attempt_id, set()).add(
            (record.environment_id, record.component_versions, record.result))
    conflicting_attempt = any(len(records) > 1 for records in attempts.values())
    if passes and failures or conflicting_attempt:
        verdict, status = VerificationVerdict.REJECT, ClaimStatus.CONFLICTING
        reasons.add(Reason.EXACT_CONFLICT)
    elif failures:
        verdict, status = VerificationVerdict.REJECT, ClaimStatus.SUPPORTED_RECORDED_FAIL
    elif passes and not unresolved:
        verdict, status = VerificationVerdict.REUSE, ClaimStatus.SUPPORTED_RECORDED_PASS
    elif relevant:
        verdict, status = VerificationVerdict.RETEST, ClaimStatus.UNASSESSED
    else:
        verdict, status = VerificationVerdict.NO_EVIDENCE, ClaimStatus.UNASSESSED
        if not by_event:
            reasons.add(Reason.NO_CANDIDATE)
        elif any(check.integrity is SourceIntegrity.VERIFIED_BYTES for check in checks):
            reasons.add(Reason.NO_RECORDED_OUTCOME)
    if unresolved and relevant:
        reasons.add(Reason.INCOMPLETE_EVIDENCE)
    return VerificationDecision(
        target, verdict, status, tuple(checks), outcomes,
        tuple(sorted(reasons, key=lambda reason: reason.value)),
        _lineage_count(outcomes, target),
    )


__all__ = [
    "Attribution", "ClaimStatus", "ContextApplicability", "MaterialAvailability",
    "OutcomeAssessment", "Reason", "RecordedTest", "SourceCheck", "SourceIntegrity",
    "SourceMaterial", "TestResult", "VerificationDecision", "VerificationError",
    "VerificationErrorCode", "VerificationTarget", "VerificationVerdict", "assess",
    "verify_source",
]
