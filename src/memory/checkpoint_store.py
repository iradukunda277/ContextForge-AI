"""Persistent CF-M01 checkpoint ledger over the accepted Relate stores.

The implementation uses immutable append-only nodes and public M01/M05 APIs.
It adds no graph migration, action execution or reusable authorization.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from enum import Enum

from src.evidence_archive import ArchiveError, EvidenceArchive, read_archived_source
from src.snapshot_membership import (
    ImportValidationError, SnapshotIntegrityError, get_snapshot,
)

from .checkpoint_contracts import (
    Agenda, CheckpointError, CheckpointErrorCode, CheckpointOp,
    CheckpointRequest, FocusAdmission, FocusBinding, decode_request,
    decode_transition, encode_request, encode_transition,
)
from .episode_store import (
    EpisodeStoreError, capture_view, read_episodes,
)
from .verification_store import (
    CaptureBinding, CapturePolicy, StoredVerification, VerificationStoreError,
    verify_from_store,
)
from .working_contracts import (
    BudgetSpec, ContextKey, FocusItem, FocusState, FocusRequest,
    Pack, RefreshRequest, Integrity, Applicability, OperationKind, state_digest,
    PriorityTier, ResolveResult, ResolveStatus, TaskKey,
    WorkingMemoryError,
)
from .focus import update_focus, transition as focus_transition
from .refresh import refresh
from .context_budget import pack, validate_pack_current


MAX_CHECKPOINTS = 128
MAX_DOCUMENT_BYTES = 2 * 1024 * 1024
MAX_HISTORY_BYTES = 32 * 1024 * 1024


class CheckpointDisposition(str, Enum):
    NEW = "NEW"
    REUSED = "REUSED"


@dataclass(frozen=True, slots=True)
class TaskCheckpoint:
    task: TaskKey
    version: int
    agenda: Agenda
    focus: FocusState
    bindings: tuple[FocusBinding, ...]
    previous_digest: str | None
    request_digest: str
    checkpoint_digest: str

    def __post_init__(self):
        if (not isinstance(self.task, TaskKey)
                or type(self.version) is not int
                or not 1 <= self.version <= 2**63 - 1
                or not isinstance(self.agenda, Agenda)
                or not isinstance(self.focus, FocusState)
                or type(self.bindings) is not tuple
                or any(not isinstance(binding, FocusBinding) for binding in self.bindings)
                or self.agenda.context.task != self.task
                or self.focus.context != self.agenda.context):
            _fail("INVALID_INPUT")
        keys = tuple(binding.key for binding in self.bindings)
        if (keys != tuple(sorted(keys, key=lambda key: key.as_tuple()))
                or len(set(keys)) != len(keys)
                or set(keys) != {item.key for item in self.focus.items}):
            _fail("INVALID_INPUT")
        if ((self.version == 1 and self.previous_digest is not None)
                or (self.version > 1 and (
                    not isinstance(self.previous_digest, str)
                    or re.fullmatch(r"[0-9a-f]{64}", self.previous_digest) is None
                ))
                or not isinstance(self.request_digest, str)
                or re.fullmatch(r"[0-9a-f]{64}", self.request_digest) is None
                or not isinstance(self.checkpoint_digest, str)
                or re.fullmatch(r"[0-9a-f]{64}", self.checkpoint_digest) is None):
            _fail("INVALID_INPUT")


@dataclass(frozen=True, slots=True)
class CheckpointReceipt:
    task: TaskKey
    version: int
    checkpoint_digest: str
    disposition: CheckpointDisposition
    blocked: bool

    def __post_init__(self):
        if (not isinstance(self.task, TaskKey)
                or type(self.version) is not int
                or not 1 <= self.version <= 2**63 - 1
                or not isinstance(self.checkpoint_digest, str)
                or re.fullmatch(r"[0-9a-f]{64}", self.checkpoint_digest) is None
                or type(self.disposition) is not CheckpointDisposition
                or type(self.blocked) is not bool):
            _fail("INVALID_INPUT")


@dataclass(frozen=True, slots=True)
class ResumeResult:
    checkpoint: TaskCheckpoint
    pack: Pack
    verification: StoredVerification

    def __post_init__(self):
        if (not isinstance(self.checkpoint, TaskCheckpoint)
                or not isinstance(self.pack, Pack)
                or not isinstance(self.verification, StoredVerification)
                or self.pack.context != self.checkpoint.agenda.context
                or self.pack.state_revision != self.checkpoint.focus.revision
                or self.pack.state_digest != state_digest(self.checkpoint.focus)
                or self.verification.view != self.checkpoint.agenda.view):
            _fail("INVALID_INPUT")


def _fail(code):
    raise CheckpointError(CheckpointErrorCode(code))


def _map_store_error(exc):
    code = getattr(getattr(exc, "code", None), "value", None)
    if code in {"FOUNDATION_NOT_READY", "STORE_UNAVAILABLE", "STORE_INTEGRITY",
                "SOURCE_BINDING_INVALID", "LIMIT_EXCEEDED", "NOT_FOUND",
                "INVALID_INPUT"}:
        _fail(code)
    if code == "STORE_NOT_READY":
        _fail("FOUNDATION_NOT_READY")
    if code in {"PROJECTION_INTEGRITY"}:
        _fail("STORE_INTEGRITY")
    if code in {"CAPTURE_BINDING_INVALID"}:
        _fail("SOURCE_BINDING_INVALID")
    if code in {"RECALL_INCOMPLETE", "SOURCE_UNAVAILABLE"}:
        _fail("REVALIDATION_REQUIRED")
    if code == "STALE_VIEW":
        _fail("STALE_CONTEXT")
    _fail("STORE_UNAVAILABLE")


def _c(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def _h(value):
    return hashlib.sha256(_c(value).encode("utf-8")).hexdigest()


def _digest(value):
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        _fail("STORE_INTEGRITY")
    return value


def _clean(db):
    if not getattr(db, "autocommit", False) or db._transaction_open():
        _fail("STORE_UNAVAILABLE")


def _canonical_request(request):
    return encode_request(request)


def _capture_bindings_wire(policy):
    return sorted([
        {
            "scope": binding.scope.to_wire(),
            "event_key": binding.event_key,
            "record_digest": binding.record_digest,
            "source": {
                "snapshot_id": binding.source.snapshot_id,
                "candidate": binding.source.candidate.to_wire(),
            },
        }
        for binding in policy.bindings
    ], key=_c)


def _intent_wire(request, capture_policy):
    intent = json.loads(_canonical_request(request))
    intent["capture_bindings"] = _capture_bindings_wire(capture_policy)
    return intent


def _request_digest(request, capture_policy):
    intent = _intent_wire(request, capture_policy)
    return _h(["checkpoint-request/v1", intent])


def _checkpoint_key(task, version):
    return _h(["task-checkpoint/v1", task.to_wire(), version])


def _checkpoint_digest(task, version, previous_digest, request_digest,
                       agenda, focus, bindings, intent, transition):
    return _h(["checkpoint-record/v1", {
        "schema": 1,
        "task": task.to_wire(),
        "version": version,
        "previous_digest": previous_digest,
        "request_digest": request_digest,
        "agenda": agenda,
        "focus": focus,
        "bindings": bindings,
        "intent": intent,
        "transition": transition,
    }])


_LIST = """MATCH (n:CFTaskCheckpoint {project_id:$project,actor_id:$actor,task_id:$task})
RETURN properties(n) AS p,id(n) AS node_id LIMIT 129"""
_HEAD = """MATCH (s:CFExtractionSnapshot {project_id:$project,current:true})
RETURN s.snapshot_id AS snapshot_id"""
_PREFLIGHT = """MATCH (n:CFTaskCheckpoint {project_id:$project,actor_id:$actor,task_id:$task})
RETURN count(n) AS records,
sum(size(n.context_key_json)+size(n.agenda_json)+size(n.focus_json)+
size(n.bindings_json)+size(n.intent_json)+size(n.transition_json)) AS document_bytes"""
_CREATE = """CREATE (n:CFTaskCheckpoint) SET n += $props"""
_PREVIOUS = """MATCH (new:CFTaskCheckpoint {key:$new_key}),
(old:CFTaskCheckpoint {key:$old_key})
CREATE (new)-[r:CF_CHECKPOINT_PREVIOUS]->(old) SET r += $props"""
_SNAPSHOT = """MATCH (new:CFTaskCheckpoint {key:$new_key}),
(s:CFExtractionSnapshot {project_id:$project,snapshot_id:$snapshot,key:$snapshot_key})
CREATE (new)-[r:CF_CHECKPOINT_SNAPSHOT]->(s) SET r += $props"""
_OUT = """MATCH (n:CFTaskCheckpoint {project_id:$project,actor_id:$actor,task_id:$task})
-[r]->(x) RETURN type(r) AS type,properties(r) AS edge,id(x) AS endpoint_id,
id(n) AS source_id,labels(x) AS endpoint_labels,x.key AS endpoint_key,x.project_id AS project_id,
x.actor_id AS actor_id,x.snapshot_id AS snapshot_id,x.sequence AS sequence"""
_IN = """MATCH (x)-[r]->(n:CFTaskCheckpoint {project_id:$project,actor_id:$actor,task_id:$task})
RETURN type(r) AS type,properties(r) AS edge,id(x) AS endpoint_id,id(n) AS target_id,
labels(x) AS endpoint_labels,x.key AS endpoint_key"""
_SNAPSHOT_NODE = """MATCH (s:CFExtractionSnapshot {project_id:$project,snapshot_id:$snapshot,key:$key})
RETURN id(s) AS node_id,properties(s) AS props,labels(s) AS labels"""
_KEY_NODE = """MATCH (n:CFTaskCheckpoint {key:$key})
RETURN id(n) AS node_id,properties(n) AS props,labels(n) AS labels"""


def _legacy_snapshot_key(project, snapshot):
    return hashlib.sha256("\x1f".join(("snapshot", project, snapshot)).encode()).hexdigest()


def _validate_history(db, archive, task, rows, decoded):
    checkpoint_by_version = {entry[0].version: entry[0] for entry in decoded}
    ids_by_version = {row["p"]["version"]: row["node_id"] for row in rows}
    goals_by_revision = {}
    seen_epochs = set()
    for checkpoint, request, _transition_value in decoded:
        agenda = checkpoint.agenda
        prior_goal = goals_by_revision.setdefault(
            agenda.context.goal_revision, agenda.goal,
        )
        if prior_goal != agenda.goal:
            _fail("STORE_INTEGRITY")
        if agenda.context.assessment_epoch in seen_epochs:
            if request.op is CheckpointOp.RECONTEXT:
                _fail("STORE_INTEGRITY")
        elif request.op is not CheckpointOp.RECONTEXT and checkpoint.version > 1:
            _fail("STORE_INTEGRITY")
        seen_epochs.add(agenda.context.assessment_epoch)
    params = {"project": task.scope.project_id, "actor": task.scope.actor_id,
              "task": task.task_id}
    outgoing = [dict(r) for r in db.execute(_OUT, params).fetchall()]
    incoming = [dict(r) for r in db.execute(_IN, params).fetchall()]

    def edge_props(kind, key, **extra):
        return {"key": key, "project_id": task.scope.project_id,
                "actor_id": task.scope.actor_id, "task_id": task.task_id, **extra}

    for row, (checkpoint, request, transition_value) in zip(rows, decoded):
        version = checkpoint.version
        props = row["p"]
        key_rows = [dict(r) for r in db.execute(_KEY_NODE, {"key": props["key"]}).fetchall()]
        if (len(key_rows) != 1 or key_rows[0]["node_id"] != row["node_id"]
                or "CFTaskCheckpoint" not in key_rows[0]["labels"]):
            _fail("STORE_INTEGRITY")
        snapshot_key = _legacy_snapshot_key(task.scope.project_id, checkpoint.agenda.view.snapshot_id)
        snapshot_rows = [dict(r) for r in db.execute(
            _SNAPSHOT_NODE,
            {"project": task.scope.project_id, "snapshot": checkpoint.agenda.view.snapshot_id,
             "key": snapshot_key},
        ).fetchall()]
        snapshot = get_snapshot(db, task.scope.project_id, checkpoint.agenda.view.snapshot_id)
        if (len(snapshot_rows) != 1
                or "CFExtractionSnapshot" not in snapshot_rows[0]["labels"]
                or snapshot_rows[0]["props"].get("snapshot_id") != checkpoint.agenda.view.snapshot_id
                or snapshot.sequence < 1):
            _fail("STORE_INTEGRITY")

        source_id = row["node_id"]
        actual_out = [edge for edge in outgoing if edge["source_id"] == source_id
                      and edge["type"].startswith("CF_CHECKPOINT_")]
        actual_in = [edge for edge in incoming if edge["target_id"] == source_id
                     and edge["type"].startswith("CF_CHECKPOINT_")]
        expected_out = [(
            "CF_CHECKPOINT_SNAPSHOT",
            edge_props("snapshot", _h(["checkpoint-snapshot/v1", props["key"],
                                       checkpoint.agenda.view.snapshot_id])),
            snapshot_rows[0]["node_id"],
        )]
        if version > 1:
            previous = checkpoint_by_version[version - 1]
            expected_out.append((
                "CF_CHECKPOINT_PREVIOUS",
                edge_props("previous", _h(["checkpoint-previous/v1", props["key"],
                                           _checkpoint_key(task, version - 1)])),
                ids_by_version[version - 1],
            ))
        if len(actual_out) != len(expected_out):
            _fail("STORE_INTEGRITY")
        for expected_type, expected_props, expected_endpoint in expected_out:
            matches = [edge for edge in actual_out
                       if edge["type"] == expected_type
                       and edge["edge"] == expected_props
                       and edge["endpoint_id"] == expected_endpoint]
            if len(matches) != 1:
                _fail("STORE_INTEGRITY")
        expected_in = []
        if version < len(decoded):
            next_key = _checkpoint_key(task, version + 1)
            expected_in.append((
                "CF_CHECKPOINT_PREVIOUS",
                edge_props("previous", _h(["checkpoint-previous/v1", next_key, props["key"]])),
                ids_by_version[version + 1],
            ))
        if len(actual_in) != len(expected_in):
            _fail("STORE_INTEGRITY")
        for expected_type, expected_key, expected_endpoint in expected_in:
            matches = [edge for edge in actual_in
                       if edge["type"] == expected_type
                       and edge["edge"] == expected_key
                       and edge["endpoint_id"] == expected_endpoint]
            if len(matches) != 1:
                _fail("STORE_INTEGRITY")

        view = checkpoint.agenda.view
        ledger = read_episodes(db, archive, view=view)
        if view.max_sequence > len(ledger):
            _fail("STORE_INTEGRITY")
        episodes = {stored.episode.event_key: stored for stored in ledger}
        for binding in checkpoint.bindings:
            stored = episodes.get(binding.event_key)
            if (stored is None or stored.episode.record_digest != binding.record_digest
                    or binding.source not in stored.episode.input.source_refs):
                _fail("STORE_INTEGRITY")

    for index, (checkpoint, request, transition_value) in enumerate(decoded):
        previous = None if index == 0 else decoded[index - 1][0]
        op = request.op
        if op is CheckpointOp.START:
            if index != 0 or checkpoint.version != 1:
                _fail("STORE_INTEGRITY")
            base = FocusState.initial(checkpoint.agenda.context)
        elif op is CheckpointOp.RECONTEXT:
            if previous is None:
                _fail("STORE_INTEGRITY")
            old_agenda = previous.agenda
            new_agenda = checkpoint.agenda
            if (new_agenda.context.assessment_epoch == old_agenda.context.assessment_epoch
                    or new_agenda.last_completed_step != old_agenda.last_completed_step):
                _fail("STORE_INTEGRITY")
            if (new_agenda.context.goal_revision == old_agenda.context.goal_revision
                    and new_agenda.goal != old_agenda.goal):
                _fail("STORE_INTEGRITY")
            if new_agenda.context.goal_revision == old_agenda.context.goal_revision:
                required = {
                    item.key: binding
                    for item in previous.focus.items if item.tier is PriorityTier.REQUIRED
                    for binding in previous.bindings if binding.key == item.key
                }
                incoming_required = {
                    admission.binding.key: admission.binding
                    for admission in request.incoming
                    if admission.tier is PriorityTier.REQUIRED
                }
                if required != incoming_required:
                    _fail("STORE_INTEGRITY")
            base = FocusState.initial(new_agenda.context)
        else:
            if previous is None or checkpoint.agenda.context != previous.agenda.context:
                _fail("STORE_INTEGRITY")
            if op is not CheckpointOp.ADVANCE and checkpoint.agenda != previous.agenda:
                _fail("STORE_INTEGRITY")
            base = previous.focus

        if op is CheckpointOp.ADVANCE:
            if (checkpoint.focus != base
                    or checkpoint.agenda.last_completed_step != previous.agenda.last_completed_step + 1
                    or checkpoint.agenda.goal != previous.agenda.goal
                    or checkpoint.agenda.target != previous.agenda.target
                    or checkpoint.agenda.view != previous.agenda.view
                    or checkpoint.agenda.boundary_id == previous.agenda.boundary_id):
                _fail("STORE_INTEGRITY")
            continue
        if transition_value is None:
            if op in (CheckpointOp.START, CheckpointOp.RECONTEXT) and request.incoming:
                _fail("STORE_INTEGRITY")
            if checkpoint.focus != base:
                _fail("STORE_INTEGRITY")
            continue
        try:
            if isinstance(transition_value, RefreshRequest):
                replayed = refresh(base, transition_value).state
            else:
                replayed = focus_transition(base, transition_value).state
        except WorkingMemoryError:
            _fail("STORE_INTEGRITY")
        if replayed != checkpoint.focus:
            _fail("STORE_INTEGRITY")
        if op in (CheckpointOp.START, CheckpointOp.RECONTEXT):
            if not isinstance(transition_value, FocusRequest):
                _fail("STORE_INTEGRITY")
            if tuple((item.key, item.tier) for item in transition_value.incoming) != tuple(
                (admission.binding.key, admission.tier) for admission in request.incoming
            ):
                _fail("STORE_INTEGRITY")
        elif op is CheckpointOp.FOCUS:
            if not isinstance(transition_value, FocusRequest):
                _fail("STORE_INTEGRITY")
            old_bindings = {binding.key: binding for binding in previous.bindings}
            new_admissions = []
            for admission in request.incoming:
                old_binding = old_bindings.get(admission.binding.key)
                if old_binding is not None:
                    if old_binding != admission.binding:
                        _fail("STORE_INTEGRITY")
                else:
                    new_admissions.append(admission)
            if (transition_value.priority_changes != request.priority_changes
                    or tuple(item.key for item in transition_value.incoming)
                    != tuple(admission.binding.key for admission in new_admissions)
                    or tuple((item.key, item.tier) for item in transition_value.incoming)
                    != tuple((admission.binding.key, admission.tier) for admission in new_admissions)):
                _fail("STORE_INTEGRITY")
        elif op in (CheckpointOp.REFRESH, CheckpointOp.RECOVER):
            if not isinstance(transition_value, RefreshRequest):
                _fail("STORE_INTEGRITY")
            if transition_value.kind.value != op.value:
                _fail("STORE_INTEGRITY")
            if op is CheckpointOp.REFRESH and transition_value.keys != request.refresh_keys:
                _fail("STORE_INTEGRITY")
            if op is CheckpointOp.RECOVER:
                eligible = tuple(sorted(
                    (item.key for item in base.items
                     if item.integrity is not Integrity.INVALID
                     and item.applicability is not Applicability.MISMATCH),
                    key=lambda key: key.as_tuple(),
                ))
                if (transition_value.keys != eligible
                        or request.refresh_keys != eligible or not base.blocked):
                    _fail("STORE_INTEGRITY")


def _validate_staged_graph(db, task, row, checkpoint, previous_row):
    p = row["p"]
    snapshot_key = _legacy_snapshot_key(task.scope.project_id, checkpoint.agenda.view.snapshot_id)
    snapshots = [dict(result) for result in db.execute(
        _SNAPSHOT_NODE,
        {"project": task.scope.project_id, "snapshot": checkpoint.agenda.view.snapshot_id,
         "key": snapshot_key},
    ).fetchall()]
    if len(snapshots) != 1 or "CFExtractionSnapshot" not in snapshots[0]["labels"]:
        _fail("STORE_INTEGRITY")
    all_keys = [dict(result) for result in db.execute(
        _KEY_NODE, {"key": p["key"]},
    ).fetchall()]
    if len(all_keys) != 1 or all_keys[0]["node_id"] != row["node_id"]:
        _fail("STORE_INTEGRITY")
    params = {"project": task.scope.project_id, "actor": task.scope.actor_id,
              "task": task.task_id}
    out = [dict(result) for result in db.execute(_OUT, params).fetchall()
           if result["source_id"] == row["node_id"]
           and result["type"].startswith("CF_CHECKPOINT_")]
    incoming = [dict(result) for result in db.execute(_IN, params).fetchall()
                if result["target_id"] == row["node_id"]
                and result["type"].startswith("CF_CHECKPOINT_")]
    def props(tag, key):
        return {"key": key, "project_id": task.scope.project_id,
                "actor_id": task.scope.actor_id, "task_id": task.task_id}
    expected = [(
        "CF_CHECKPOINT_SNAPSHOT",
        props("snapshot", _h(["checkpoint-snapshot/v1", p["key"],
                               checkpoint.agenda.view.snapshot_id])),
        snapshots[0]["node_id"],
    )]
    if checkpoint.version > 1:
        expected.append((
            "CF_CHECKPOINT_PREVIOUS",
            props("previous", _h(["checkpoint-previous/v1", p["key"],
                                   _checkpoint_key(task, checkpoint.version - 1)])),
            previous_row["node_id"],
        ))
    if len(out) != len(expected) or incoming:
        _fail("STORE_INTEGRITY")
    for relation, expected_props, endpoint in expected:
        if sum(
            edge["type"] == relation and edge["edge"] == expected_props
            and edge["endpoint_id"] == endpoint for edge in out
        ) != 1:
            _fail("STORE_INTEGRITY")


def _rows(db, task):
    params = {"project": task.scope.project_id, "actor": task.scope.actor_id,
              "task": task.task_id}
    return [dict(r) for r in db.execute(_LIST, params).fetchall()]


def _strict_checkpoint_props(p):
    names = {"schema", "key", "project_id", "actor_id", "task_id", "version",
             "previous_digest", "request_digest", "checkpoint_digest",
             "context_key_json", "snapshot_id", "max_sequence", "agenda_json",
             "focus_json", "bindings_json", "intent_json", "transition_json"}
    if type(p) is not dict or set(p) not in (names, names - {"previous_digest"}):
        _fail("STORE_INTEGRITY")
    if type(p["schema"]) is not int or p["schema"] != 1:
        _fail("STORE_INTEGRITY")


def _decode_checkpoint(row, task):
    p = row.get("p") if "p" in row else row
    _strict_checkpoint_props(p)
    if p["project_id"] != task.scope.project_id or p["actor_id"] != task.scope.actor_id or p["task_id"] != task.task_id:
        _fail("STORE_INTEGRITY")
    if type(p["version"]) is not int or not 1 <= p["version"] <= 2**63 - 1:
        _fail("STORE_INTEGRITY")
    if (p["version"] == 1 and p.get("previous_digest") is not None
            or p["version"] > 1 and "previous_digest" not in p):
        _fail("STORE_INTEGRITY")
    for name in ("request_digest", "checkpoint_digest"):
        _digest(p[name])
    if p.get("previous_digest") is not None:
        _digest(p["previous_digest"])
    if type(p["max_sequence"]) is not int or p["max_sequence"] < 0:
        _fail("STORE_INTEGRITY")
    document_names = (
        "context_key_json", "agenda_json", "focus_json",
        "bindings_json", "intent_json", "transition_json",
    )
    if any(type(p[name]) is not str for name in document_names):
        _fail("STORE_INTEGRITY")
    combined_bytes = sum(len(p[name].encode("utf-8", "strict")) for name in document_names)
    if combined_bytes > MAX_DOCUMENT_BYTES:
        _fail("LIMIT_EXCEEDED")
    # Codec and accepted constructors reject unknown/malformed nested values.
    agenda = _decode_agenda(p["agenda_json"])
    focus = _decode_focus(p["focus_json"])
    bindings = _decode_bindings(p["bindings_json"])
    intent = _load_canonical(p["intent_json"])
    transition_value = decode_transition(p["transition_json"])
    if type(intent) is not dict:
        _fail("STORE_INTEGRITY")
    if "capture_bindings" not in intent:
        _fail("STORE_INTEGRITY")
    request_wire = {key: value for key, value in intent.items() if key != "capture_bindings"}
    intent_request = decode_request(_c(request_wire))
    capture_bindings = intent["capture_bindings"]
    if type(capture_bindings) is not list or len(capture_bindings) > 128:
        _fail("STORE_INTEGRITY")
    parsed_capture_bindings = []
    for binding in capture_bindings:
        if (type(binding) is not dict
                or set(binding) != {"scope", "event_key", "record_digest", "source"}
                or binding["scope"] != task.scope.to_wire()):
            _fail("STORE_INTEGRITY")
        _digest(binding["event_key"])
        _digest(binding["record_digest"])
        focus_binding_wire = {
            "event_key": binding["event_key"],
            "record_digest": binding["record_digest"],
            "source": binding["source"],
        }
        try:
            decoded_binding = _decode_bindings(_c([focus_binding_wire]))[0]
            parsed_capture_bindings.append(CaptureBinding(
                task.scope, decoded_binding.event_key,
                decoded_binding.record_digest, decoded_binding.source,
            ))
        except CheckpointError:
            _fail("STORE_INTEGRITY")
    if _capture_bindings_wire(CapturePolicy(task.scope, tuple(parsed_capture_bindings))) != capture_bindings:
        _fail("STORE_INTEGRITY")
    if intent_request.task != task:
        _fail("STORE_INTEGRITY")
    if _h(["checkpoint-request/v1", intent]) != p["request_digest"]:
        _fail("STORE_INTEGRITY")
    expected_context_wire = _c(agenda.context.to_wire())
    if p["context_key_json"] != expected_context_wire:
        _fail("STORE_INTEGRITY")
    if agenda.context.task != task:
        _fail("STORE_INTEGRITY")
    if focus.context != agenda.context:
        _fail("STORE_INTEGRITY")
    if p["snapshot_id"] != agenda.view.snapshot_id or p["max_sequence"] != agenda.view.max_sequence:
        _fail("STORE_INTEGRITY")
    if p["key"] != _checkpoint_key(task, p["version"]):
        _fail("STORE_INTEGRITY")
    if intent_request.expected_version != p["version"] - 1:
        _fail("STORE_INTEGRITY")
    if intent_request.op in (CheckpointOp.START, CheckpointOp.RECONTEXT):
        if intent_request.agenda != agenda:
            _fail("STORE_INTEGRITY")
    elif intent_request.op is CheckpointOp.ADVANCE:
        if (intent_request.agenda is not None or intent_request.boundary_id != agenda.boundary_id
                or intent_request.next_step != agenda.next_step):
            _fail("STORE_INTEGRITY")
    elif intent_request.agenda is not None:
        _fail("STORE_INTEGRITY")
    expected_binding_keys = tuple(binding.key for binding in bindings)
    if expected_binding_keys != tuple(sorted(expected_binding_keys, key=lambda key: key.as_tuple())):
        _fail("STORE_INTEGRITY")
    if len(set(expected_binding_keys)) != len(expected_binding_keys):
        _fail("STORE_INTEGRITY")
    if set(expected_binding_keys) != {item.key for item in focus.items}:
        _fail("STORE_INTEGRITY")
    if p["focus_json"] != _c(json.loads(p["focus_json"])) or p["bindings_json"] != _c(json.loads(p["bindings_json"])):
        _fail("STORE_INTEGRITY")
    expected_checkpoint_digest = _checkpoint_digest(
        task, p["version"], p.get("previous_digest"), p["request_digest"],
        json.loads(p["agenda_json"]), json.loads(p["focus_json"]),
        json.loads(p["bindings_json"]), intent,
        None if transition_value is None else json.loads(encode_transition(transition_value)),
    )
    if expected_checkpoint_digest != p["checkpoint_digest"]:
        _fail("STORE_INTEGRITY")
    checkpoint = TaskCheckpoint(
        task, p["version"], agenda, focus, bindings,
        p.get("previous_digest"), p["request_digest"], p["checkpoint_digest"],
    )
    return checkpoint, intent_request, transition_value


def _load_canonical(raw):
    if type(raw) is not str or len(raw.encode("utf-8", "strict")) > MAX_DOCUMENT_BYTES:
        _fail("STORE_INTEGRITY")
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                _fail("STORE_INTEGRITY")
            result[key] = value
        return result
    def nonfinite(_value):
        _fail("STORE_INTEGRITY")
    try:
        value = json.loads(raw, object_pairs_hook=pairs, parse_constant=nonfinite)
    except (ValueError, TypeError, UnicodeError, RecursionError):
        _fail("STORE_INTEGRITY")
    if _c(value) != raw:
        _fail("STORE_INTEGRITY")
    return value


def _decode_agenda(raw):
    from .checkpoint_contracts import decode_agenda
    return decode_agenda(raw)


def _decode_focus(raw):
    from .checkpoint_contracts import decode_focus
    return decode_focus(raw)


def _decode_bindings(raw):
    from .checkpoint_contracts import decode_bindings
    return decode_bindings(raw)


def _current_view(db, archive, scope):
    heads = [dict(row) for row in db.execute(
        _HEAD, {"project": scope.project_id},
    ).fetchall()]
    if len(heads) != 1 or type(heads[0].get("snapshot_id")) is not str:
        _fail("FOUNDATION_NOT_READY")
    return capture_view(
        db, archive, scope=scope, expected_head=heads[0]["snapshot_id"],
    )


def _latest(db, archive, task):
    params = {"project": task.scope.project_id, "actor": task.scope.actor_id,
              "task": task.task_id}
    preflight = db.execute(_PREFLIGHT, params).fetchone()
    if preflight is not None:
        counts = dict(preflight)
        count = counts.get("records")
        document_bytes = counts.get("document_bytes") or 0
        if type(count) is not int or type(document_bytes) is not int:
            _fail("STORE_INTEGRITY")
        if count > MAX_CHECKPOINTS:
            _fail("LIMIT_EXCEEDED")
        if document_bytes > MAX_HISTORY_BYTES + MAX_CHECKPOINTS * 4096:
            _fail("LIMIT_EXCEEDED")
    rows = _rows(db, task)
    if not rows:
        return None
    if len(rows) > MAX_CHECKPOINTS:
        _fail("LIMIT_EXCEEDED")
    total = sum(len(_c(row["p"]).encode("utf-8", "strict")) for row in rows)
    if total > MAX_HISTORY_BYTES:
        _fail("LIMIT_EXCEEDED")
    decoded = [_decode_checkpoint(row, task) for row in rows]
    decoded.sort(key=lambda entry: entry[0].version)
    rows_by_version = {row["p"].get("version"): row for row in rows}
    checkpoints = [entry[0] for entry in decoded]
    versions = [c.version for c in checkpoints]
    if len(set(versions)) != len(versions):
        _fail("STORE_INTEGRITY")
    checkpoints.sort(key=lambda c: c.version)
    if [c.version for c in checkpoints] != list(range(1, len(checkpoints) + 1)):
        _fail("STORE_INTEGRITY")
    for index, checkpoint in enumerate(checkpoints):
        expected_previous = None if index == 0 else checkpoints[index - 1].checkpoint_digest
        if checkpoint.previous_digest != expected_previous:
            _fail("STORE_INTEGRITY")
    rows = [rows_by_version[checkpoint.version] for checkpoint in checkpoints]
    _validate_history(db, archive, task, rows, decoded)
    return checkpoints[-1], tuple(checkpoints)


def _frozen_receipt(checkpoint, disposition):
    return CheckpointReceipt(
        checkpoint.task, checkpoint.version, checkpoint.checkpoint_digest,
        CheckpointDisposition(disposition),
        checkpoint.focus.blocked,
    )


def _verify_request(request, capture_policy):
    if request.task.scope != capture_policy.scope:
        _fail("SCOPE_MISMATCH")


def _validate_resume_inputs(task, expected_version, capture_policy, spec):
    if not isinstance(task, TaskKey):
        _fail("INVALID_INPUT")
    if (type(expected_version) is not int or expected_version < 1
            or expected_version > 2**63 - 1):
        _fail("INVALID_INPUT")
    if not isinstance(capture_policy, CapturePolicy):
        _fail("INVALID_INPUT")
    if capture_policy.scope != task.scope:
        _fail("SCOPE_MISMATCH")
    if not isinstance(spec, BudgetSpec):
        _fail("INVALID_INPUT")


def _line_excerpt(raw, locator):
    match = re.fullmatch(r"L([0-9]+)(?:-L([0-9]+))?(?::.*)?", locator)
    if match is None:
        return None
    start = int(match.group(1))
    end = int(match.group(2)) if match.group(2) is not None else start
    lines = raw.splitlines(keepends=True)
    if not 1 <= start <= end <= len(lines):
        return None
    excerpt = b"".join(lines[start - 1:end])
    if re.search(b"\r(?!\n)", raw):
        return None
    try:
        raw.decode("utf-8", "strict")
        text = excerpt.decode("utf-8", "strict")
    except UnicodeDecodeError:
        return None
    return text


def _validate_admission_bindings(db, archive, view, admissions):
    ledger = read_episodes(db, archive, view=view)
    records = {stored.episode.event_key: stored for stored in ledger}
    for admission in admissions:
        binding = admission.binding
        stored = records.get(binding.event_key)
        if (stored is None or stored.episode.record_digest != binding.record_digest
                or binding.source not in stored.episode.input.source_refs):
            _fail("SOURCE_BINDING_INVALID")


def _applicability_for(verification, event_key, source):
    for outcome in verification.decision.outcomes:
        if (outcome.recorded.event_key == event_key
                and source in outcome.sources):
            target = verification.decision.target
            # M05 applicability compares configuration; M01 also requires the
            # recorded solution and test to match this agenda's target.
            if (outcome.recorded.solution_id, outcome.recorded.test_id) != (
                    target.solution_id, target.test_id):
                return Applicability.MISMATCH
            value = outcome.applicability.value
            if value == "MATCH":
                return Applicability.MATCH
            if value == "MISMATCH":
                return Applicability.MISMATCH
    return Applicability.UNKNOWN


def _make_items(request, verification, db, archive, *, agenda=None, incoming=None):
    agenda = request.agenda if agenda is None else agenda
    admissions = request.incoming if incoming is None else incoming
    items = []
    checks = {(check.event_key, check.source): check
              for check in verification.decision.checks}
    for admission in admissions:
        binding = admission.binding
        check = checks.get((binding.event_key, binding.source))
        if check is None or getattr(check, "source", None) != binding.source:
            _fail("SOURCE_BINDING_INVALID")
        integrity = Integrity.VERIFIED if str(check.integrity.value) == "VERIFIED_BYTES" else (
            Integrity.INVALID if str(check.integrity.value) in ("HASH_MISMATCH", "INVALID_LOCATOR", "INVALID_ENCODING", "MISSING")
            else Integrity.UNKNOWN
        )
        applicability = _applicability_for(
            verification, binding.event_key, binding.source,
        )
        text = ""
        excerpt_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if check.integrity.value == "VERIFIED_BYTES":
            try:
                raw = read_archived_source(
                    db, archive,
                    project_id=binding.key.evidence.project_id,
                    revision_id=binding.key.evidence.revision_id,
                )
                extracted = _line_excerpt(raw, binding.key.evidence.locator_literal)
                if extracted is not None:
                    text = extracted
            except (ArchiveError, ImportValidationError):
                _fail("SOURCE_BINDING_INVALID")
            excerpt_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if text == "" or hashlib.sha256(text.encode("utf-8")).hexdigest() != check.excerpt_sha256:
                _fail("REVALIDATION_REQUIRED")
        step = agenda.last_completed_step if agenda is not None else 0
        item = FocusItem(
            agenda.context if agenda is not None else ContextKey(request.task, "", "", ""),
            binding.key, text, excerpt_sha, admission.tier,
            integrity, applicability, step, step,
        )
        items.append(item)
    return tuple(items)


def _assert_bindings_current(state, bindings, verification, db, archive):
    binding_by_key = {binding.key: binding for binding in bindings}
    checks = {
        (check.event_key, check.source): check
        for check in verification.decision.checks
    }
    for item in state.items:
        if item.integrity is Integrity.INVALID or item.applicability is Applicability.MISMATCH:
            continue
        binding = binding_by_key.get(item.key)
        if binding is None:
            _fail("STORE_INTEGRITY")
        check = checks.get((binding.event_key, binding.source))
        if check is None:
            _fail("REVALIDATION_REQUIRED")
        integrity = Integrity.VERIFIED if check.integrity.value == "VERIFIED_BYTES" else (
            Integrity.INVALID if check.integrity.value in (
                "HASH_MISMATCH", "INVALID_LOCATOR", "INVALID_ENCODING", "MISSING",
            ) else Integrity.UNKNOWN
        )
        applicability = _applicability_for(
            verification, binding.event_key, binding.source,
        )
        if (integrity, applicability) != (item.integrity, item.applicability):
            _fail("REVALIDATION_REQUIRED")
        if integrity is Integrity.VERIFIED:
            raw = read_archived_source(
                db, archive,
                project_id=item.key.evidence.project_id,
                revision_id=item.key.evidence.revision_id,
            )
            text = _line_excerpt(raw, item.key.evidence.locator_literal)
            if (text is None or text != item.text
                    or check.excerpt_sha256 != item.excerpt_sha256
                    or hashlib.sha256(text.encode("utf-8")).hexdigest() != item.excerpt_sha256):
                _fail("REVALIDATION_REQUIRED")


def _make_resolutions(checkpoint, verification, keys, db, archive):
    checks = {(check.event_key, check.source): check
              for check in verification.decision.checks}
    bindings = {binding.key: binding for binding in checkpoint.bindings}
    resolutions = []
    for key in keys:
        binding = bindings.get(key)
        if binding is None:
            continue
        check = checks.get((binding.event_key, binding.source))
        if check is None:
            resolutions.append(ResolveResult(
                checkpoint.agenda.context, key, ResolveStatus.UNAVAILABLE,
                None, None, None, None,
            ))
            continue
        if getattr(check, "source", None) != binding.source:
            resolutions.append(ResolveResult(
                checkpoint.agenda.context, key, ResolveStatus.UNAVAILABLE,
                None, None, None, None,
            ))
            continue
        integrity = str(check.integrity.value)
        applicability = _applicability_for(
            verification, binding.event_key, binding.source,
        )
        if integrity in ("MISSING", "UNAVAILABLE"):
            status = ResolveStatus.UNAVAILABLE
        elif integrity in ("HASH_MISMATCH", "INVALID_LOCATOR", "INVALID_ENCODING"):
            status = ResolveStatus.INVALID
        elif integrity == "VERIFIED_BYTES":
            status = ResolveStatus.FOUND
        else:
            status = ResolveStatus.MISSING
        text = None
        digest = check.excerpt_sha256
        if status is ResolveStatus.FOUND:
            try:
                raw = read_archived_source(
                    db, archive,
                    project_id=binding.key.evidence.project_id,
                    revision_id=binding.key.evidence.revision_id,
                )
                text = _line_excerpt(raw, binding.key.evidence.locator_literal)
            except (ArchiveError, ImportValidationError):
                text = None
            if text is None or digest != hashlib.sha256(text.encode("utf-8")).hexdigest():
                status = ResolveStatus.INVALID
                text = None
                integrity = "INVALID_LOCATOR"
        if status is ResolveStatus.FOUND:
            resolutions.append(ResolveResult(
                checkpoint.agenda.context, key, status, text, digest,
                Integrity.VERIFIED, applicability,
            ))
        else:
            resolutions.append(ResolveResult(
                checkpoint.agenda.context, key, status, None, None, None, None,
            ))
    return tuple(resolutions)


def commit_checkpoint(db, archive, *, request: CheckpointRequest,
                      capture_policy: CapturePolicy, fail_after=None) -> CheckpointReceipt:
    try:
        if fail_after is not None and (type(fail_after) is not int or fail_after < 1):
            _fail("INVALID_INPUT")
        _clean(db)
        if not isinstance(request, CheckpointRequest):
            _fail("INVALID_INPUT")
        if not isinstance(capture_policy, CapturePolicy):
            _fail("INVALID_INPUT")
        _verify_request(request, capture_policy)
        latest = _latest(db, archive, request.task)
        if latest is not None:
            checkpoint, history = latest
            request_digest = _request_digest(request, capture_policy)
            if request.expected_version == checkpoint.version - 1:
                if checkpoint.request_digest == request_digest:
                    return _frozen_receipt(checkpoint, "REUSED")
                _fail("OPERATION_CONFLICT")
            if request.expected_version != checkpoint.version:
                _fail("STALE_VERSION")
        head = None
        if request.op is CheckpointOp.START:
            if latest is not None:
                _fail("OPERATION_CONFLICT")
            view = request.agenda.view
            head = _current_view(db, archive, request.task.scope)
            if head != view:
                _fail("STALE_CONTEXT")
            state = FocusState.initial(request.agenda.context)
            transition = None
            if request.incoming:
                _validate_admission_bindings(
                    db, archive, view, request.incoming,
                )
                verification = verify_from_store(
                    db, archive, view=view, target=request.agenda.target,
                    cue=request.agenda.cue, goal=request.agenda.goal,
                    capture_policy=capture_policy,
                )
                items = _make_items(request, verification, db, archive)
                transition = FocusRequest(
                    request.agenda.context, 0, 0, items, (),
                )
                state = update_focus(state, transition).state
            bindings = tuple(a.binding for a in request.incoming)
            bindings = tuple(sorted(bindings, key=lambda b: b.key.as_tuple()))
            previous = None
            version = 1
            agenda = request.agenda
        else:
            if latest is None:
                _fail("NOT_FOUND")
            checkpoint, history = latest
            if request.expected_version == 0 or request.expected_version != checkpoint.version:
                _fail("STALE_VERSION")
            agenda = checkpoint.agenda
            state = checkpoint.focus
            bindings = checkpoint.bindings
            previous = checkpoint.checkpoint_digest
            version = checkpoint.version + 1
            transition = None
            if request.op is CheckpointOp.RECONTEXT:
                new_agenda = request.agenda
                known_epochs = {entry.agenda.context.assessment_epoch for entry in history}
                if new_agenda.context.assessment_epoch in known_epochs:
                    _fail("STALE_CONTEXT")
                if new_agenda.last_completed_step != agenda.last_completed_step:
                    _fail("INVALID_INPUT")
                used_goals = {
                    entry.agenda.context.goal_revision: entry.agenda.goal
                    for entry in history
                }
                previous_goal = used_goals.get(new_agenda.context.goal_revision)
                if previous_goal is not None and previous_goal != new_agenda.goal:
                    _fail("INVALID_INPUT")
                current = _current_view(db, archive, request.task.scope)
                if current != new_agenda.view:
                    _fail("STALE_CONTEXT")
                if new_agenda.context.goal_revision == agenda.context.goal_revision:
                    required = {
                        binding.key: binding
                        for item in state.items if item.tier is PriorityTier.REQUIRED
                        for binding in bindings if binding.key == item.key
                    }
                    offered = {
                        admission.binding.key: admission
                        for admission in request.incoming
                        if admission.tier is PriorityTier.REQUIRED
                    }
                    if set(required) != set(offered) or any(
                        required[key] != offered[key].binding for key in required
                    ):
                        _fail("REVALIDATION_REQUIRED")
                agenda = new_agenda
                state = FocusState.initial(agenda.context)
                verification = None
                if request.incoming:
                    _validate_admission_bindings(
                        db, archive, agenda.view, request.incoming,
                    )
                    verification = verify_from_store(
                        db, archive, view=agenda.view, target=agenda.target,
                        cue=agenda.cue, goal=agenda.goal,
                        capture_policy=capture_policy,
                    )
                    items = _make_items(request, verification, db, archive)
                    transition = FocusRequest(
                        agenda.context, 0, agenda.last_completed_step, items,
                        (),
                    )
                    state = update_focus(state, transition).state
                bindings = tuple(sorted(
                    (admission.binding for admission in request.incoming),
                    key=lambda binding: binding.key.as_tuple(),
                ))
            else:
                view = _current_view(db, archive, request.task.scope)
                if view != agenda.view:
                    _fail("STALE_CONTEXT")
            if state.blocked and request.op not in (CheckpointOp.RECOVER,):
                _fail("BLOCKED_STATE")
            if request.op is CheckpointOp.ADVANCE:
                if state.blocked:
                    _fail("BLOCKED_STATE")
                if request.boundary_id == agenda.boundary_id:
                    _fail("INVALID_INPUT")
                if agenda.last_completed_step >= 2**63 - 1:
                    _fail("LIMIT_EXCEEDED")
                verification = verify_from_store(
                    db, archive, view=agenda.view, target=agenda.target,
                    cue=agenda.cue, goal=agenda.goal,
                    capture_policy=capture_policy,
                )
                _assert_bindings_current(state, bindings, verification, db, archive)
                agenda = Agenda(
                    agenda.context, agenda.view, agenda.target, agenda.cue,
                    agenda.goal, agenda.last_completed_step + 1,
                    request.next_step, request.boundary_id,
                )
            elif request.op is CheckpointOp.FOCUS:
                verification = verify_from_store(
                    db, archive, view=agenda.view, target=agenda.target,
                    cue=agenda.cue, goal=agenda.goal,
                    capture_policy=capture_policy,
                )
                _assert_bindings_current(state, bindings, verification, db, archive)
                existing_bindings = {binding.key: binding for binding in bindings}
                new_admissions = []
                for admission in request.incoming:
                    old_binding = existing_bindings.get(admission.binding.key)
                    if old_binding is not None:
                        if old_binding != admission.binding:
                            _fail("SOURCE_BINDING_INVALID")
                    else:
                        new_admissions.append(admission)
                items = ()
                if new_admissions:
                    _validate_admission_bindings(
                        db, archive, agenda.view, new_admissions,
                    )
                    normalized = tuple(new_admissions)
                    items = _make_items(
                        request,
                        verification,
                        db,
                        archive,
                        agenda=agenda,
                        incoming=normalized,
                    )
                priority = tuple(request.priority_changes)
                transition = FocusRequest(
                    agenda.context, state.revision, agenda.last_completed_step,
                    items, priority,
                )
                state = update_focus(
                    state, transition,
                ).state
                bindings = tuple(sorted(set(bindings + tuple(a.binding for a in new_admissions)),
                                        key=lambda b: b.key.as_tuple()))
            elif request.op in (CheckpointOp.REFRESH, CheckpointOp.RECOVER):
                verification = verify_from_store(
                    db, archive, view=agenda.view, target=agenda.target,
                    cue=agenda.cue, goal=agenda.goal,
                    capture_policy=capture_policy,
                )
                candidate_keys = request.refresh_keys
                if request.op is CheckpointOp.RECOVER:
                    eligible_keys = tuple(sorted(
                        (item.key for item in state.items
                         if item.integrity is not Integrity.INVALID
                         and item.applicability is not Applicability.MISMATCH),
                        key=lambda key: key.as_tuple(),
                    ))
                    if request.refresh_keys != eligible_keys:
                        _fail("INVALID_INPUT")
                # Pass every requested key to pure refresh so its catalog
                # membership/eligibility checks yield accepted typed errors.
                resolutions = _make_resolutions(checkpoint, verification, candidate_keys, db, archive)
                kind = OperationKind.RECOVER if request.op is CheckpointOp.RECOVER else OperationKind.REFRESH
                transition = RefreshRequest(
                    agenda.context, state.revision, agenda.last_completed_step,
                    kind, candidate_keys, resolutions,
                )
                state = refresh(state, transition).state
            elif request.op is CheckpointOp.RECONTEXT:
                pass
            else:
                _fail("INVALID_INPUT")

        if len(history if request.op is not CheckpointOp.START else ()) >= MAX_CHECKPOINTS:
            _fail("LIMIT_EXCEEDED")
        intent = _intent_wire(request, capture_policy)
        transition_wire = None
        if transition is not None:
            from .checkpoint_contracts import encode_transition
            transition_wire = json.loads(encode_transition(transition))
        from .checkpoint_contracts import encode_agenda, encode_bindings, encode_focus
        request_digest = _request_digest(request, capture_policy)
        agenda_wire = json.loads(encode_agenda(agenda))
        focus_wire = json.loads(encode_focus(state))
        bindings_wire = json.loads(encode_bindings(bindings))
        checkpoint_digest = _checkpoint_digest(
            request.task, version, previous, request_digest,
            agenda_wire, focus_wire, bindings_wire, intent, transition_wire,
        )
        props = {
            "schema": 1,
            "key": _checkpoint_key(request.task, version),
            "project_id": request.task.scope.project_id,
            "actor_id": request.task.scope.actor_id,
            "task_id": request.task.task_id,
            "version": version,
            "previous_digest": previous,
            "request_digest": request_digest,
            "checkpoint_digest": checkpoint_digest,
            "context_key_json": _c(agenda.context.to_wire()),
            "snapshot_id": agenda.view.snapshot_id,
            "max_sequence": agenda.view.max_sequence,
            "agenda_json": _c(agenda_wire),
            "focus_json": _c(focus_wire),
            "bindings_json": _c(bindings_wire),
            "intent_json": _c(intent),
            "transition_json": _c(transition_wire),
        }
        previous_key = _checkpoint_key(request.task, version - 1) if previous is not None else None

        previous_autocommit = db.autocommit
        db.autocommit = False
        writes = 0
        try:
            staged_before = _rows(db, request.task)
            staged_versions = []
            for record in staged_before:
                row_props = record.get("p")
                if type(row_props) is not dict or type(row_props.get("version")) is not int:
                    _fail("STORE_INTEGRITY")
                staged_versions.append(row_props["version"])
            if request.op is CheckpointOp.START:
                if staged_versions:
                    _fail("OPERATION_CONFLICT")
            elif (not staged_versions
                  or max(staged_versions) != request.expected_version
                  or len(staged_versions) != request.expected_version):
                _fail("STALE_VERSION")

            def write(query, params):
                nonlocal writes
                db.execute(query, params)
                writes += 1
                if fail_after is not None and writes == fail_after:
                    _fail("STORE_UNAVAILABLE")
            write(_CREATE, {"props": props})
            if previous_key is not None:
                write(_PREVIOUS, {
                    "new_key": props["key"], "old_key": previous_key,
                    "props": {
                        "key": _h(["checkpoint-previous/v1", props["key"], previous_key]),
                        "project_id": props["project_id"], "actor_id": props["actor_id"],
                        "task_id": props["task_id"],
                    },
                })
            snapshot_key = _legacy_snapshot_key(props["project_id"], props["snapshot_id"])
            write(_SNAPSHOT, {
                "new_key": props["key"], "project": props["project_id"],
                "snapshot": props["snapshot_id"], "snapshot_key": snapshot_key,
                "props": {
                    "key": _h(["checkpoint-snapshot/v1", props["key"], props["snapshot_id"]]),
                    "project_id": props["project_id"], "actor_id": props["actor_id"],
                    "task_id": props["task_id"],
                },
            })
            staged = _rows(db, request.task)
            staged_decoded = [(_decode_checkpoint(record, request.task)[0], record)
                              for record in staged]
            new_records = [
                (record, stored_row) for record, stored_row in staged_decoded
                if record.version == version and record.checkpoint_digest == checkpoint_digest
            ]
            if len(new_records) != 1:
                _fail("STORE_INTEGRITY")
            previous_row = None
            if version > 1:
                previous_records = [
                    stored_row for record, stored_row in staged_decoded
                    if record.version == version - 1
                ]
                if len(previous_records) != 1:
                    _fail("STORE_INTEGRITY")
                previous_row = previous_records[0]
            _validate_staged_graph(
                db, request.task, new_records[0][1], new_records[0][0],
                previous_row,
            )
        except BaseException as exc:
            try:
                db.rollback()
                if db._transaction_open():
                    _fail("COMMIT_UNCERTAIN")
                db.autocommit = previous_autocommit
            except BaseException:
                raise CheckpointError(CheckpointErrorCode.COMMIT_UNCERTAIN) from None
            if isinstance(exc, CheckpointError):
                raise exc from None
            _fail("STORE_UNAVAILABLE")
        try:
            db.commit()
        except BaseException:
            try:
                db.rollback()
            except BaseException:
                pass
            _fail("COMMIT_UNCERTAIN")
        try:
            if db._transaction_open():
                _fail("COMMIT_UNCERTAIN")
            db.autocommit = previous_autocommit
        except BaseException:
            _fail("COMMIT_UNCERTAIN")

        checkpoint = TaskCheckpoint(
            request.task, version, agenda, state, bindings,
            previous, request_digest, checkpoint_digest,
        )
        return _frozen_receipt(checkpoint, "NEW")
    except CheckpointError:
        raise
    except WorkingMemoryError as exc:
        try:
            checkpoint_code = CheckpointErrorCode(exc.code.value)
        except ValueError:
            raise WorkingMemoryError(exc.code) from None
        raise CheckpointError(checkpoint_code) from None
    except (EpisodeStoreError, VerificationStoreError) as exc:
        _map_store_error(exc)
    except SnapshotIntegrityError:
        _fail("FOUNDATION_NOT_READY")
    except (ArchiveError, ImportValidationError):
        _fail("SOURCE_BINDING_INVALID")
    except (TypeError, ValueError, AttributeError, OverflowError, RecursionError):
        _fail("INVALID_INPUT")


def get_checkpoint(db, archive, *, task: TaskKey, version: int | None = None) -> TaskCheckpoint:
    try:
        _clean(db)
        if not isinstance(task, TaskKey):
            _fail("INVALID_INPUT")
        if version is not None and (type(version) is not int or version < 1 or version > 2**63 - 1):
            _fail("INVALID_INPUT")
        latest = _latest(db, archive, task)
        if latest is None:
            _fail("NOT_FOUND")
        _, history = latest
        if version is None:
            return history[-1]
        for checkpoint in history:
            if checkpoint.version == version:
                return checkpoint
        _fail("NOT_FOUND")
    except CheckpointError:
        raise
    except (EpisodeStoreError, VerificationStoreError) as exc:
        _map_store_error(exc)
    except SnapshotIntegrityError:
        _fail("FOUNDATION_NOT_READY")
    except ImportValidationError:
        _fail("STORE_INTEGRITY")
    except ArchiveError:
        _fail("STORE_UNAVAILABLE")


def resume(db, archive, *, task: TaskKey, expected_version: int,
           capture_policy: CapturePolicy, spec: BudgetSpec,
           counter=None) -> ResumeResult:
    try:
        _validate_resume_inputs(task, expected_version, capture_policy, spec)
        _clean(db)
        latest = _latest(db, archive, task)
        if latest is None:
            _fail("NOT_FOUND")
        if latest[0].version != expected_version:
            _fail("STALE_VERSION")
        checkpoint = get_checkpoint(db, archive, task=task, version=expected_version)
        if checkpoint.focus.blocked:
            _fail("BLOCKED_STATE")
        view = _current_view(db, archive, task.scope)
        if view != checkpoint.agenda.view:
            _fail("STALE_CONTEXT")
        verification = verify_from_store(
            db, archive, view=view, target=checkpoint.agenda.target,
            cue=checkpoint.agenda.cue, goal=checkpoint.agenda.goal,
            capture_policy=capture_policy,
        )
        _assert_bindings_current(checkpoint.focus, checkpoint.bindings,
                                 verification, db, archive)
        packed = pack(checkpoint.focus, checkpoint.agenda.context,
                      checkpoint.focus.revision, spec, counter)
        if not validate_pack_current(packed, checkpoint.focus,
                                     checkpoint.agenda.context, spec):
            _fail("STALE_PACK")
        return ResumeResult(checkpoint, packed, verification)
    except CheckpointError:
        raise
    except WorkingMemoryError as exc:
        raise exc
    except (EpisodeStoreError, VerificationStoreError) as exc:
        _map_store_error(exc)
    except SnapshotIntegrityError:
        _fail("FOUNDATION_NOT_READY")
    except (ArchiveError, ImportValidationError):
        _fail("REVALIDATION_REQUIRED")


def validate_current_pack(db, archive, *, task: TaskKey,
                          expected_version: int, checkpoint_digest: str,
                          current: Pack, capture_policy: CapturePolicy,
                          spec: BudgetSpec, counter=None) -> bool:
    _validate_resume_inputs(task, expected_version, capture_policy, spec)
    if (not isinstance(checkpoint_digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", checkpoint_digest) is None
            or not isinstance(current, Pack)):
        _fail("INVALID_INPUT")
    checkpoint = get_checkpoint(db, archive, task=task, version=expected_version)
    if checkpoint.checkpoint_digest != checkpoint_digest:
        _fail("STALE_PACK")
    try:
        result = resume(db, archive, task=task, expected_version=expected_version,
                        capture_policy=capture_policy, spec=spec, counter=counter)
    except CheckpointError as exc:
        if exc.code is CheckpointErrorCode.STALE_VERSION:
            _fail("STALE_PACK")
        raise
    if result.pack != current:
        _fail("STALE_PACK")
    return True


__all__ = [
    "TaskCheckpoint", "CheckpointReceipt", "CheckpointDisposition",
    "ResumeResult", "commit_checkpoint", "get_checkpoint", "resume",
    "validate_current_pack",
]
