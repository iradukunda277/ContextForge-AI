"""Read-only M05 verification over admitted EVENT, RTAR and archived bytes.

Capture bindings come from a trusted caller outside this adapter. They are
explicit evidence approvals, not signatures or proof that a test actually ran.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from enum import Enum

from src.evidence_archive import ArchiveError, read_archived_source
from src.snapshot_membership import ImportValidationError, get_snapshot
from .encoding import EventContext, EventError, EventKind, EventSource, OriginKind, PreparedEpisode, encode
from .episode_store import EpisodeStoreError, EpisodeStoreErrorCode, EpisodeView, StoredEpisode, read_episodes
from .recognition import RecallEpisode, RecallLimits, RecallRequest, RecallView, RTARError, RTARErrorCode
from .recall import RecallResult, RecallStatus, recall
from .rtar_store import RTARStoreError, RTARStoreErrorCode, StoredRecall, recall_from_store
from .verification import (
    Attribution, ClaimStatus, ContextApplicability, MaterialAvailability,
    OutcomeAssessment, Reason, SourceCheck, SourceIntegrity, SourceMaterial,
    TestResult, VerificationDecision,
    VerificationError, VerificationErrorCode, VerificationTarget, VerificationVerdict,
    assess, verify_source,
)
from .working_contracts import Scope


POLICY_VERSION = "verify-store/v1"
MAX_CANDIDATES = 50
MAX_REFS = 128
MAX_SOURCE_BYTES = 1024 * 1024
MAX_AGGREGATE_BYTES = 8 * 1024 * 1024
_SHA = re.compile(r"[0-9a-f]{64}")
_SOURCE_META = """MATCH (s:CFSourceRevision {project_id:$project,revision_id:$revision,key:$key})
RETURN properties(s) AS p,labels(s) AS labels"""


class VerificationStoreErrorCode(str, Enum):
    INVALID_INPUT = "INVALID_INPUT"
    LIMIT_EXCEEDED = "LIMIT_EXCEEDED"
    STORE_NOT_READY = "STORE_NOT_READY"
    STORE_UNAVAILABLE = "STORE_UNAVAILABLE"
    PROJECTION_INTEGRITY = "PROJECTION_INTEGRITY"
    CAPTURE_BINDING_INVALID = "CAPTURE_BINDING_INVALID"
    RECALL_INCOMPLETE = "RECALL_INCOMPLETE"


class VerificationStoreError(ValueError):
    def __init__(self, code: VerificationStoreErrorCode):
        self.code = code
        super().__init__(code.value)


def _fail(code: VerificationStoreErrorCode) -> None:
    raise VerificationStoreError(code)


def _C(value: object) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def _H(value: object) -> str:
    return hashlib.sha256(_C(value).encode("utf-8")).hexdigest()


def _source_wire(source: EventSource) -> dict[str, object]:
    return {"candidate": source.candidate.to_wire(), "snapshot_id": source.snapshot_id}


def _source_key(source: EventSource) -> str:
    return _C(_source_wire(source))


def _sha(value: object) -> str:
    if not isinstance(value, str) or _SHA.fullmatch(value) is None:
        _fail(VerificationStoreErrorCode.INVALID_INPUT)
    return value


def _scope(value: object) -> Scope:
    if not isinstance(value, Scope):
        _fail(VerificationStoreErrorCode.INVALID_INPUT)
    try:
        Scope(value.project_id, value.actor_id)
    except (TypeError, ValueError, AttributeError) as exc:
        raise VerificationStoreError(VerificationStoreErrorCode.INVALID_INPUT) from exc
    return value


def _binding(binding: object) -> CaptureBinding:
    if not isinstance(binding, CaptureBinding):
        _fail(VerificationStoreErrorCode.INVALID_INPUT)
    _scope(binding.scope)
    _sha(binding.event_key)
    _sha(binding.record_digest)
    try:
        SourceMaterial(binding.scope, binding.event_key, binding.source,
                       MaterialAvailability.MISSING, None)
    except VerificationError as exc:
        code = (VerificationStoreErrorCode.CAPTURE_BINDING_INVALID
                if exc.code is VerificationErrorCode.SCOPE_MISMATCH else
                VerificationStoreErrorCode.INVALID_INPUT)
        raise VerificationStoreError(code) from exc
    return binding


@dataclass(frozen=True, slots=True)
class CaptureBinding:
    scope: Scope
    event_key: str
    record_digest: str
    source: EventSource

    def __post_init__(self) -> None:
        _binding(self)


def _normalized_bindings(policy: CapturePolicy) -> tuple[CaptureBinding, ...]:
    _scope(policy.scope)
    if not isinstance(policy.bindings, tuple):
        _fail(VerificationStoreErrorCode.INVALID_INPUT)
    if len(policy.bindings) > MAX_REFS:
        _fail(VerificationStoreErrorCode.LIMIT_EXCEEDED)
    unique: dict[tuple[str, EventSource], CaptureBinding] = {}
    for binding in policy.bindings:
        _binding(binding)
        if binding.scope != policy.scope:
            _fail(VerificationStoreErrorCode.CAPTURE_BINDING_INVALID)
        key = (binding.event_key, binding.source)
        previous = unique.get(key)
        if previous is not None and previous.record_digest != binding.record_digest:
            _fail(VerificationStoreErrorCode.CAPTURE_BINDING_INVALID)
        unique[key] = binding
    return tuple(sorted(unique.values(), key=lambda item:
                        (item.event_key, _source_key(item.source))))


@dataclass(frozen=True, slots=True)
class CapturePolicy:
    scope: Scope
    bindings: tuple[CaptureBinding, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "bindings", _normalized_bindings(self))


@dataclass(frozen=True, slots=True)
class CaptureGap:
    event_key: str
    source: EventSource


@dataclass(frozen=True, slots=True)
class StoredVerification:
    view: EpisodeView
    recall: StoredRecall
    decision: VerificationDecision
    capture_gaps: tuple[CaptureGap, ...]
    assessed_event_keys: tuple[str, ...]
    coverage_digest: str
    policy_version: str = POLICY_VERSION


def _input(view: EpisodeView, target: VerificationTarget, cue: str, goal: str,
           capture_policy: CapturePolicy, limits: RecallLimits) -> EventContext:
    if not isinstance(view, EpisodeView):
        _fail(VerificationStoreErrorCode.INVALID_INPUT)
    EpisodeView.__post_init__(view)
    if not isinstance(target, VerificationTarget):
        _fail(VerificationStoreErrorCode.INVALID_INPUT)
    if VerificationTarget(target.scope, target.solution_id, target.test_id,
                          target.environment_id, target.component_versions) != target:
        _fail(VerificationStoreErrorCode.INVALID_INPUT)
    if not isinstance(capture_policy, CapturePolicy):
        _fail(VerificationStoreErrorCode.INVALID_INPUT)
    if _normalized_bindings(capture_policy) != capture_policy.bindings:
        _fail(VerificationStoreErrorCode.INVALID_INPUT)
    if view.scope != target.scope or capture_policy.scope != target.scope:
        _fail(VerificationStoreErrorCode.INVALID_INPUT)
    if not isinstance(limits, RecallLimits):
        _fail(VerificationStoreErrorCode.INVALID_INPUT)
    RecallLimits.__post_init__(limits)
    context = EventContext(None, target.environment_id, None,
                           target.component_versions, None)
    RecallRequest(RecallView(view.scope, view.snapshot_id, 0, view.max_sequence),
                  cue, goal, context, None, limits)
    return context


def _ledger_wire(ledger: tuple[StoredEpisode, ...], view: EpisodeView,
                 snapshot_sequence: int) -> tuple[dict[str, object], ...]:
    if not isinstance(ledger, tuple) or len(ledger) > 256:
        _fail(VerificationStoreErrorCode.PROJECTION_INTEGRITY)
    if any(not isinstance(item, StoredEpisode) or
           type(item.sequence) is not int or
           not isinstance(item.episode, PreparedEpisode) for item in ledger):
        _fail(VerificationStoreErrorCode.PROJECTION_INTEGRITY)
    wires: list[dict[str, object]] = []
    keys: set[str] = set()
    sequences: set[int] = set()
    for item in sorted(ledger, key=lambda value: value.sequence):
        episode = item.episode
        try:
            encode(episode.input, episode)
        except EventError as exc:
            raise VerificationStoreError(VerificationStoreErrorCode.PROJECTION_INTEGRITY) from exc
        if (episode.input.scope != view.scope or type(item.sequence) is not int or
                not 1 <= item.sequence <= view.max_sequence or
                not isinstance(item.admitted_snapshot_id, str) or
                type(item.admitted_snapshot_sequence) is not int or
                not 1 <= item.admitted_snapshot_sequence <= snapshot_sequence or
                item.sequence in sequences or episode.event_key in keys):
            _fail(VerificationStoreErrorCode.PROJECTION_INTEGRITY)
        keys.add(episode.event_key)
        sequences.add(item.sequence)
        wires.append(dict(event_key=episode.event_key, record_digest=episode.record_digest,
                          sequence=item.sequence,
                          admitted_snapshot_id=item.admitted_snapshot_id,
                          admitted_snapshot_sequence=item.admitted_snapshot_sequence,
                          context_key=episode.context_key,
                          source_refs=sorted((_source_wire(ref) for ref in episode.input.source_refs),
                                             key=_C)))
    return tuple(wires)


def _validate_recall(stored: object, view: EpisodeView, ledger: tuple[StoredEpisode, ...],
                     snapshot_sequence: int, cue: str, goal: str,
                     context: EventContext, limits: RecallLimits) -> None:
    if (not isinstance(stored, StoredRecall) or stored.view != view or
            not isinstance(stored.result, RecallResult)):
        _fail(VerificationStoreErrorCode.PROJECTION_INTEGRITY)
    wires = _ledger_wire(ledger, view, snapshot_sequence)
    wire = dict(scope=view.scope.to_wire(), snapshot_id=view.snapshot_id,
                max_sequence=view.max_sequence, snapshot_sequence=snapshot_sequence,
                episodes=list(wires))
    if stored.projection_digest != _H(["rtar-projection/v1", wire]):
        _fail(VerificationStoreErrorCode.PROJECTION_INTEGRITY)
    request = RecallRequest(
        RecallView(view.scope, view.snapshot_id, snapshot_sequence, view.max_sequence),
        cue, goal, context, None, limits)
    records = tuple(RecallEpisode(item.episode, item.sequence,
                                  item.admitted_snapshot_id,
                                  item.admitted_snapshot_sequence) for item in ledger)
    if stored.result != recall(request, records):
        _fail(VerificationStoreErrorCode.PROJECTION_INTEGRITY)


def _selected(ledger: tuple[StoredEpisode, ...], stored: StoredRecall) -> tuple[StoredEpisode, ...]:
    by_key = {item.episode.event_key: item for item in ledger}
    keys = {item.episode.event_key for item in ledger if
            item.episode.input.kind is EventKind.TEST_RESULT and
            item.episode.input.origin is OriginKind.TOOL_REPORTED}
    keys.update(item.episode.episode.event_key for item in stored.result.recalled)
    selected = tuple(sorted((by_key[key] for key in keys), key=lambda item:item.sequence))
    if len(selected) > MAX_CANDIDATES:
        _fail(VerificationStoreErrorCode.LIMIT_EXCEEDED)
    if sum(len(item.episode.input.source_refs) for item in selected) > MAX_REFS:
        _fail(VerificationStoreErrorCode.LIMIT_EXCEEDED)
    size = 0
    for item in selected:
        size += len(_C(item.episode.input.to_wire()).encode("utf-8"))
        if size > MAX_AGGREGATE_BYTES:
            _fail(VerificationStoreErrorCode.LIMIT_EXCEEDED)
    return selected


def _capture(policy: CapturePolicy, selected: tuple[StoredEpisode, ...]) -> set[tuple[str, EventSource]]:
    by_key = {item.episode.event_key: item for item in selected if
              item.episode.input.kind is EventKind.TEST_RESULT and
              item.episode.input.origin is OriginKind.TOOL_REPORTED}
    approved: set[tuple[str, EventSource]] = set()
    for binding in policy.bindings:
        item = by_key.get(binding.event_key)
        if (item is None or item.episode.input.scope != binding.scope or
                item.episode.record_digest != binding.record_digest or
                binding.source not in item.episode.input.source_refs):
            _fail(VerificationStoreErrorCode.CAPTURE_BINDING_INVALID)
        approved.add((binding.event_key, binding.source))
    return approved


def _source_metadata(db, scope: Scope, source: EventSource) -> int:
    evidence = source.candidate.evidence
    revision = evidence.revision_id
    key = hashlib.sha256("\x1f".join(("source", scope.project_id, revision)).encode()).hexdigest()
    rows = db.execute(_SOURCE_META, {"project":scope.project_id,
                                     "revision":revision, "key":key}).fetchall()
    if len(rows) != 1:
        _fail(VerificationStoreErrorCode.PROJECTION_INTEGRITY)
    row = dict(rows[0])
    props, labels = row.get("p"), row.get("labels")
    if (not isinstance(props, dict) or not isinstance(labels, (list, tuple)) or
            "CFSourceRevision" not in labels or
            props.get("project_id") != scope.project_id or
            props.get("revision_id") != revision or props.get("key") != key or
            props.get("sha256") != evidence.source_sha256 or
            type(props.get("archive_size")) is not int or props["archive_size"] < 0):
        _fail(VerificationStoreErrorCode.PROJECTION_INTEGRITY)
    if props["archive_size"] > MAX_SOURCE_BYTES:
        _fail(VerificationStoreErrorCode.LIMIT_EXCEEDED)
    return props["archive_size"]


def _materials(db, archive, target: VerificationTarget,
               selected: tuple[StoredEpisode, ...], approved: set[tuple[str, EventSource]]
               ) -> tuple[tuple[SourceMaterial, ...], tuple[CaptureGap, ...]]:
    materials: list[SourceMaterial] = []
    gaps: list[CaptureGap] = []
    cache: dict[str, bytes] = {}
    total = 0
    for item in selected:
        episode = item.episode
        for source in sorted(episode.input.source_refs, key=_source_key):
            key = (episode.event_key, source)
            test_source = (episode.input.kind is EventKind.TEST_RESULT and
                           episode.input.origin is OriginKind.TOOL_REPORTED)
            if test_source and key not in approved:
                materials.append(SourceMaterial(target.scope, episode.event_key, source,
                                                MaterialAvailability.UNAVAILABLE, None))
                gaps.append(CaptureGap(episode.event_key, source))
                continue
            size = _source_metadata(db, target.scope, source)
            total += size
            if total > MAX_AGGREGATE_BYTES:
                _fail(VerificationStoreErrorCode.LIMIT_EXCEEDED)
            revision = source.candidate.evidence.revision_id
            if revision not in cache:
                cache[revision] = read_archived_source(
                    db, archive, project_id=target.scope.project_id, revision_id=revision)
            raw = cache[revision]
            if (type(raw) is not bytes or len(raw) != size or
                    hashlib.sha256(raw).hexdigest() != source.candidate.evidence.source_sha256):
                _fail(VerificationStoreErrorCode.PROJECTION_INTEGRITY)
            materials.append(SourceMaterial(target.scope, episode.event_key, source,
                                            MaterialAvailability.PRESENT, raw))
            # Pure verification independently checks exact locator and log.
            verify_source(episode, materials[-1])
    return tuple(materials), tuple(gaps)


def _applicability(target: VerificationTarget, record) -> ContextApplicability:
    if (target.environment_id is not None and record.environment_id is not None and
            target.environment_id != record.environment_id):
        return ContextApplicability.MISMATCH
    expected, observed = dict(target.component_versions), dict(record.component_versions)
    if any(expected[name] != observed[name] for name in expected.keys() & observed.keys()):
        return ContextApplicability.MISMATCH
    if (target.environment_id is not None and record.environment_id is not None and
            target.environment_id == record.environment_id and expected and
            expected == observed):
        return ContextApplicability.MATCH
    return ContextApplicability.UNKNOWN


def _verified_outcomes(checks: tuple[SourceCheck, ...], target: VerificationTarget
                       ) -> tuple[OutcomeAssessment, ...]:
    grouped: dict[tuple[str, str], tuple[object, set[EventSource]]] = {}
    for check in checks:
        record = check.parsed_outcome
        if record is None:
            continue
        evidence = check.source.candidate.evidence
        lineage = _H(["verify-lineage/v1", target.scope.to_wire(),
                      evidence.source_sha256, evidence.start, evidence.end])
        key = (_C(record.to_wire()), lineage)
        if key not in grouped:
            grouped[key] = (record, set())
        grouped[key][1].add(check.source)
    return tuple(sorted((
        OutcomeAssessment(record, _applicability(target, record), lineage,
                          tuple(sorted(sources, key=_source_key)))
        for (_, lineage), (record, sources) in grouped.items()
    ), key=lambda outcome: (_C(outcome.recorded.to_wire()), outcome.lineage_key)))


def _lineage_count(outcomes: tuple[OutcomeAssessment, ...], target: VerificationTarget) -> int:
    relevant = tuple(outcome for outcome in outcomes if
                     (outcome.recorded.solution_id, outcome.recorded.test_id) ==
                     (target.solution_id, target.test_id))
    parent = list(range(len(relevant)))

    def root(index: int) -> int:
        while parent[index] != index:
            index = parent[index]
        return index

    for index, left in enumerate(relevant):
        for earlier in range(index):
            right = relevant[earlier]
            if (left.lineage_key == right.lineage_key or
                    left.recorded.attempt_id == right.recorded.attempt_id):
                parent[root(index)] = root(earlier)
    return len({root(index) for index in range(len(relevant))})


def _expected_decision(target: VerificationTarget, selected: tuple[StoredEpisode, ...],
                       checks: tuple[SourceCheck, ...],
                       outcomes: tuple[OutcomeAssessment, ...]
                       ) -> tuple[VerificationVerdict, ClaimStatus, tuple[Reason, ...], int]:
    unresolved = (any(not item.episode.input.source_refs for item in selected) or
                  any(check.integrity is not SourceIntegrity.VERIFIED_BYTES or
                      check.attribution is not Attribution.MATCH or
                      check.parsed_outcome is None for check in checks))
    reasons = {reason for check in checks for reason in check.reasons}
    relevant = tuple(outcome for outcome in outcomes if
                     (outcome.recorded.solution_id, outcome.recorded.test_id) ==
                     (target.solution_id, target.test_id))
    for outcome in outcomes:
        if outcome not in relevant:
            reasons.add(Reason.TARGET_MISMATCH)
        elif outcome.applicability is ContextApplicability.UNKNOWN:
            reasons.add(Reason.CONFIG_UNKNOWN)
        elif outcome.applicability is ContextApplicability.MISMATCH:
            reasons.add(Reason.CONFIG_MISMATCH)
    exact = tuple(outcome for outcome in relevant if
                  outcome.applicability is ContextApplicability.MATCH)
    passes = tuple(outcome for outcome in exact if
                   outcome.recorded.result is TestResult.PASS)
    failures = tuple(outcome for outcome in exact if
                     outcome.recorded.result is TestResult.FAIL)
    if passes:
        reasons.add(Reason.EXACT_PASS)
    if failures:
        reasons.add(Reason.EXACT_FAIL)
    attempts: dict[str, set[tuple[object, ...]]] = {}
    for outcome in relevant:
        record = outcome.recorded
        attempts.setdefault(record.attempt_id, set()).add(
            (record.environment_id, record.component_versions, record.result))
    if (passes and failures) or any(len(values) > 1 for values in attempts.values()):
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
        if not selected:
            reasons.add(Reason.NO_CANDIDATE)
        elif any(check.integrity is SourceIntegrity.VERIFIED_BYTES for check in checks):
            reasons.add(Reason.NO_RECORDED_OUTCOME)
    if unresolved and relevant:
        reasons.add(Reason.INCOMPLETE_EVIDENCE)
    return (verdict, status, tuple(sorted(reasons, key=lambda reason: reason.value)),
            _lineage_count(outcomes, target))


def _validate_decision(decision: VerificationDecision, target: VerificationTarget,
                       selected: tuple[StoredEpisode, ...],
                       materials: tuple[SourceMaterial, ...],
                       approved: set[tuple[str, EventSource]]) -> None:
    if (not isinstance(decision, VerificationDecision) or decision.target != target or
            decision.policy_version != "verify/v1" or
            not isinstance(decision.verdict, VerificationVerdict) or
            not isinstance(decision.claim_status, ClaimStatus)):
        _fail(VerificationStoreErrorCode.PROJECTION_INTEGRITY)
    if (not isinstance(decision.checks, tuple) or
            not isinstance(decision.outcomes, tuple) or
            not isinstance(decision.reasons, tuple) or
            type(decision.independent_lineages) is not int):
        _fail(VerificationStoreErrorCode.PROJECTION_INTEGRITY)
    expected = {(m.event_key, m.source): m for m in materials}
    actual: dict[tuple[str, EventSource], SourceCheck] = {}
    by_key = {item.episode.event_key: item.episode for item in selected}
    for check in decision.checks:
        if not isinstance(check, SourceCheck):
            _fail(VerificationStoreErrorCode.PROJECTION_INTEGRITY)
        key = (check.event_key, check.source)
        if key in actual or key not in expected or check != verify_source(by_key[key[0]], expected[key]):
            _fail(VerificationStoreErrorCode.PROJECTION_INTEGRITY)
        actual[key] = check
    if set(actual) != set(expected):
        _fail(VerificationStoreErrorCode.PROJECTION_INTEGRITY)
    if (decision.checks != tuple(actual[key] for key in sorted(actual, key=lambda key:
                            (key[0], _source_key(key[1])))) or
            decision.outcomes != _verified_outcomes(decision.checks, target) or
            (decision.verdict, decision.claim_status, decision.reasons,
             decision.independent_lineages) !=
            _expected_decision(target, selected, decision.checks, decision.outcomes)):
        _fail(VerificationStoreErrorCode.PROJECTION_INTEGRITY)
    if decision.verdict is VerificationVerdict.REUSE:
        if (decision.claim_status is not ClaimStatus.SUPPORTED_RECORDED_PASS or
                any(material.availability is not MaterialAvailability.PRESENT
                    for material in materials) or
                any(check.integrity is not SourceIntegrity.VERIFIED_BYTES or
                    check.attribution is not Attribution.MATCH for check in decision.checks) or
                any((check.event_key, check.source) not in approved
                    for check in decision.checks if check.parsed_outcome is not None) or
                not any(outcome.recorded.result is TestResult.PASS and
                        outcome.applicability is ContextApplicability.MATCH and
                        (outcome.recorded.solution_id, outcome.recorded.test_id) ==
                        (target.solution_id, target.test_id) for outcome in decision.outcomes) or
                any(outcome.recorded.result is TestResult.FAIL and
                    outcome.applicability is ContextApplicability.MATCH and
                    (outcome.recorded.solution_id, outcome.recorded.test_id) ==
                    (target.solution_id, target.test_id) for outcome in decision.outcomes)):
            _fail(VerificationStoreErrorCode.PROJECTION_INTEGRITY)


def _coverage(view: EpisodeView, target: VerificationTarget, stored: StoredRecall,
              selected: tuple[StoredEpisode, ...], approved: set[tuple[str, EventSource]],
              decision: VerificationDecision) -> str:
    assessed = []
    for item in selected:
        episode = item.episode
        refs = sorted(episode.input.source_refs, key=_source_key)
        assessed.append(dict(event_key=episode.event_key, record_digest=episode.record_digest,
                             sequence=item.sequence,
                             admitted_snapshot_id=item.admitted_snapshot_id,
                             admitted_snapshot_sequence=item.admitted_snapshot_sequence,
                             source_refs=[_source_wire(ref) for ref in refs],
                             approved_refs=[_source_wire(ref) for ref in refs
                                            if (episode.event_key, ref) in approved]))
    wire = dict(scope=view.scope.to_wire(), snapshot_id=view.snapshot_id,
                max_sequence=view.max_sequence,
                projection_digest=stored.projection_digest,
                target=dict(scope=target.scope.to_wire(), solution_id=target.solution_id,
                            test_id=target.test_id, environment_id=target.environment_id,
                            component_versions=[list(pair) for pair in target.component_versions]),
                assessed_events=assessed, recall_status=stored.result.status.value,
                verdict=decision.verdict.value, policy_version=POLICY_VERSION)
    return _H(["verify-store-coverage/v1", wire])


def _map_error(exc: Exception) -> VerificationStoreError:
    if isinstance(exc, VerificationError):
        code = (VerificationStoreErrorCode.LIMIT_EXCEEDED if exc.code is VerificationErrorCode.LIMIT_EXCEEDED else
                VerificationStoreErrorCode.PROJECTION_INTEGRITY if exc.code in (
                    VerificationErrorCode.EXISTING_INTEGRITY, VerificationErrorCode.CONFLICTING_REFERENCE) else
                VerificationStoreErrorCode.INVALID_INPUT)
    elif isinstance(exc, EpisodeStoreError):
        code = (VerificationStoreErrorCode.INVALID_INPUT if exc.code is EpisodeStoreErrorCode.INVALID_INPUT else
                VerificationStoreErrorCode.LIMIT_EXCEEDED if exc.code is EpisodeStoreErrorCode.LIMIT_EXCEEDED else
                VerificationStoreErrorCode.STORE_UNAVAILABLE if exc.code is EpisodeStoreErrorCode.STORE_UNAVAILABLE else
                VerificationStoreErrorCode.STORE_NOT_READY)
    elif isinstance(exc, RTARStoreError):
        code = (VerificationStoreErrorCode.INVALID_INPUT if exc.code is RTARStoreErrorCode.INVALID_INPUT else
                VerificationStoreErrorCode.STORE_NOT_READY if exc.code is RTARStoreErrorCode.STORE_NOT_READY else
                VerificationStoreErrorCode.STORE_UNAVAILABLE if exc.code is RTARStoreErrorCode.STORE_UNAVAILABLE else
                VerificationStoreErrorCode.PROJECTION_INTEGRITY)
    elif isinstance(exc, RTARError):
        code = (VerificationStoreErrorCode.LIMIT_EXCEEDED if exc.code is RTARErrorCode.LIMIT_EXCEEDED else
                VerificationStoreErrorCode.INVALID_INPUT)
    elif isinstance(exc, ArchiveError):
        code = (VerificationStoreErrorCode.STORE_NOT_READY if exc.code in {
            "MISSING", "UNARCHIVED", "NOT_FOUND", "HASH_MISMATCH", "INVALID_REFERENCE", "UNREADABLE"
        } else VerificationStoreErrorCode.STORE_UNAVAILABLE)
    elif isinstance(exc, ImportValidationError):
        code = VerificationStoreErrorCode.PROJECTION_INTEGRITY
    elif isinstance(exc, EventError):
        code = VerificationStoreErrorCode.PROJECTION_INTEGRITY
    else:
        code = VerificationStoreErrorCode.STORE_UNAVAILABLE
    return VerificationStoreError(code)


def verify_from_store(db, archive, *, view: EpisodeView,
                      target: VerificationTarget, cue: str, goal: str,
                      capture_policy: CapturePolicy,
                      limits: RecallLimits = RecallLimits()) -> StoredVerification:
    """Assess a fixed historical view without modifying its graph or archive."""
    try:
        context = _input(view, target, cue, goal, capture_policy, limits)
        stored = recall_from_store(db, archive, view=view, cue=cue, goal=goal,
                                   query_context=context, new_event=None, limits=limits)
        ledger = read_episodes(db, archive, view=view)
        snapshot = get_snapshot(db, view.scope.project_id, view.snapshot_id)
        _validate_recall(stored, view, ledger, snapshot.sequence, cue, goal, context, limits)
        selected = _selected(ledger, stored)
        approved = _capture(capture_policy, selected)
        materials, gaps = _materials(db, archive, target, selected, approved)
        decision = assess(target, tuple(item.episode for item in selected), materials)
        _validate_decision(decision, target, selected, materials, approved)
        if (stored.result.status in (RecallStatus.AMBIGUOUS, RecallStatus.BUDGET_EXHAUSTED)
                and decision.verdict is VerificationVerdict.REUSE):
            _fail(VerificationStoreErrorCode.RECALL_INCOMPLETE)
        return StoredVerification(view, stored, decision, gaps,
                                  tuple(item.episode.event_key for item in selected),
                                  _coverage(view, target, stored, selected, approved, decision))
    except VerificationStoreError:
        raise
    except Exception as exc:
        raise _map_error(exc) from None


__all__ = ["CaptureBinding", "CaptureGap", "CapturePolicy", "StoredVerification",
           "VerificationStoreError", "VerificationStoreErrorCode", "verify_from_store"]
