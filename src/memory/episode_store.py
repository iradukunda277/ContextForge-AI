"""Append-only scoped episodic ledger, CF-M02-EVENT persistent contract v1.

One controlled writer, trusted local filesystem, caller-authenticated Scope,
and a fresh/known-clean Relate connection are required. Views are cutoffs, not
authorization. No migration, source mutation, autonomous recall or execution.
An uncertain transaction requires discarding the connection and fresh reads.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import dataclass
from enum import Enum
from functools import wraps

from src.evidence_archive import ArchiveError, EvidenceArchive, read_archived_source
from src.snapshot_membership import (
    ImportValidationError, SnapshotNotFoundError, get_snapshot, snapshot_nodes, snapshot_relationships,
)
from .encoding import (
    EpisodeInput, PreparedEpisode, EventContext, EventSource, EventKind, OriginKind,
    EventError, EventErrorCode, EncodeDisposition, MAX_REQUEST_BYTES, prepare_event, encode,
)
from .foundation_gate import GateInputError, audit_foundation
from .working_contracts import Scope, CandidateKey, OccurrenceRef, OccurrenceKind, EvidenceKey, LocatorKind, WorkingMemoryError


MAX_EPISODES = 256
MAX_SEQUENCE = 2**63 - 1


class EpisodeStoreErrorCode(str, Enum):
    INVALID_INPUT = "INVALID_INPUT"
    FOUNDATION_NOT_READY = "FOUNDATION_NOT_READY"
    SOURCE_NOT_IN_VIEW = "SOURCE_NOT_IN_VIEW"
    SOURCE_BINDING_INVALID = "SOURCE_BINDING_INVALID"
    SOURCE_UNAVAILABLE = "SOURCE_UNAVAILABLE"
    EVENT_CONFLICT = "EVENT_CONFLICT"
    STORE_INTEGRITY = "STORE_INTEGRITY"
    STALE_VIEW = "STALE_VIEW"
    STORE_UNAVAILABLE = "STORE_UNAVAILABLE"
    COMMIT_UNCERTAIN = "COMMIT_UNCERTAIN"
    LIMIT_EXCEEDED = "LIMIT_EXCEEDED"
    NOT_FOUND = "NOT_FOUND"


class EpisodeStoreError(ValueError):
    def __init__(self, code: EpisodeStoreErrorCode):
        self.code = EpisodeStoreErrorCode(code)
        super().__init__(self.code.value)


def _fail(code):
    raise EpisodeStoreError(EpisodeStoreErrorCode(code))


def _id(value):
    if not isinstance(value, str) or not value or value.strip() != value or "\x00" in value or "\x1f" in value:
        _fail("INVALID_INPUT")
    try:
        size = len(value.encode("utf-8", "strict"))
    except UnicodeError:
        _fail("INVALID_INPUT")
    if size > 256:
        _fail("LIMIT_EXCEEDED")


def _scope(scope):
    if not isinstance(scope, Scope):
        _fail("INVALID_INPUT")
    _id(scope.project_id)
    _id(scope.actor_id)


def _counter(value):
    if type(value) is not int or not 0 <= value <= MAX_SEQUENCE:
        _fail("INVALID_INPUT")


@dataclass(frozen=True, slots=True)
class EpisodeView:
    scope: Scope
    snapshot_id: str
    max_sequence: int

    def __post_init__(self):
        _scope(self.scope)
        _id(self.snapshot_id)
        _counter(self.max_sequence)


@dataclass(frozen=True, slots=True)
class StoredEpisode:
    episode: PreparedEpisode
    sequence: int
    admitted_snapshot_id: str
    admitted_snapshot_sequence: int


@dataclass(frozen=True, slots=True)
class EpisodeReceipt:
    event_key: str
    record_digest: str
    sequence: int
    admitted_snapshot_id: str
    disposition: EncodeDisposition


_PURE_CODES = {
    EventErrorCode.INVALID_INPUT: "INVALID_INPUT",
    EventErrorCode.LIMIT_EXCEEDED: "LIMIT_EXCEEDED",
    EventErrorCode.SCOPE_MISMATCH: "INVALID_INPUT",
    EventErrorCode.EVENT_CONFLICT: "EVENT_CONFLICT",
    EventErrorCode.EXISTING_INTEGRITY: "STORE_INTEGRITY",
}


def _public(function):
    @wraps(function)
    def call(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except EpisodeStoreError:
            raise
        except EventError as exc:
            raise EpisodeStoreError(_PURE_CODES[exc.code]) from None
        except WorkingMemoryError:
            raise EpisodeStoreError(EpisodeStoreErrorCode.INVALID_INPUT) from None
        except ArchiveError:
            raise EpisodeStoreError(EpisodeStoreErrorCode.SOURCE_UNAVAILABLE) from None
        except ImportValidationError:
            raise EpisodeStoreError(EpisodeStoreErrorCode.STORE_INTEGRITY) from None
        except Exception:
            raise EpisodeStoreError(EpisodeStoreErrorCode.STORE_UNAVAILABLE) from None
    return call


def _C(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _H(value):
    return hashlib.sha256(_C(value).encode()).hexdigest()


def _legacy_key(*parts):
    # Accepted SNAP keys are lookup identities only, never new episode IDs.
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()


def _fields(value, names):
    if not isinstance(value, dict) or set(value) != set(names.split()):
        _fail("STORE_INTEGRITY")
    return value


def _json_input(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                _fail("STORE_INTEGRITY")
            result[key] = value
        return result
    def nonfinite(value):
        _fail("STORE_INTEGRITY")
    try:
        if not isinstance(text, str) or len(text.encode("utf-8", "strict")) > MAX_REQUEST_BYTES:
            _fail("STORE_INTEGRITY")
        w = _fields(json.loads(text, object_pairs_hook=pairs, parse_constant=nonfinite),
                    "schema scope producer_id event_id kind origin occurred_at observed_at context payload source_refs")
        if type(w["schema"]) is not int or w["schema"] != 1:
            _fail("STORE_INTEGRITY")
        scope = _fields(w["scope"], "project_id actor_id")
        context = _fields(w["context"], "task_id environment_id model_id component_versions prior_snapshot_id")
        versions = context["component_versions"]
        if not isinstance(versions, list) or any(not isinstance(p, list) or len(p) != 2 for p in versions):
            _fail("STORE_INTEGRITY")
        if not isinstance(w["source_refs"], list):
            _fail("STORE_INTEGRITY")
        sources = []
        for source in w["source_refs"]:
            _fields(source, "snapshot_id candidate")
            candidate = _fields(source["candidate"], "evidence occurrence")
            e = _fields(candidate["evidence"], "project_id revision_id locator_kind locator_literal start end source_sha256")
            o = _fields(candidate["occurrence"], "project_id kind occurrence_id")
            sources.append(EventSource(source["snapshot_id"], CandidateKey(
                OccurrenceRef(o["project_id"], OccurrenceKind(o["kind"]), o["occurrence_id"]),
                EvidenceKey(e["project_id"], e["revision_id"], LocatorKind(e["locator_kind"]),
                            e["locator_literal"], e["start"], e["end"], e["source_sha256"]))))
        request = EpisodeInput(Scope(scope["project_id"], scope["actor_id"]), w["producer_id"], w["event_id"],
            EventKind(w["kind"]), OriginKind(w["origin"]), w["occurred_at"], w["observed_at"],
            EventContext(context["task_id"], context["environment_id"], context["model_id"],
                         tuple(tuple(p) for p in versions), context["prior_snapshot_id"]), w["payload"], tuple(sources))
        prepared = prepare_event(request)
        if _C(prepared.input.to_wire()) != text:
            _fail("STORE_INTEGRITY")
        return prepared
    except (ValueError, TypeError, KeyError, UnicodeError, RecursionError):
        raise EpisodeStoreError(EpisodeStoreErrorCode.STORE_INTEGRITY) from None


_HEAD = "MATCH (s:CFExtractionSnapshot {project_id:$project,current:true}) RETURN s.snapshot_id AS snapshot_id"
_LEDGER = """MATCH (e:CFEpisode {project_id:$project,actor_id:$actor})
RETURN properties(e) AS p,id(e) AS node_id LIMIT 257"""
_EVENT = """MATCH (e:CFEpisode {project_id:$project,actor_id:$actor,key:$key})
RETURN properties(e) AS p,id(e) AS node_id"""
_EVENT_KEY = "MATCH (e:CFEpisode {key:$key}) RETURN id(e) AS node_id"
_CONTEXT = """MATCH (c:CFEventContext {project_id:$project,actor_id:$actor,key:$context})
RETURN properties(c) AS p,id(c) AS node_id"""
_CONTEXT_KEY = "MATCH (c:CFEventContext {key:$context}) RETURN id(c) AS node_id"
_SNAPSHOT = """MATCH (s:CFExtractionSnapshot {project_id:$project,snapshot_id:$snapshot,key:$key})
RETURN properties(s) AS p,id(s) AS node_id"""
_SOURCE = """MATCH (s:CFSourceRevision {project_id:$project,revision_id:$revision,key:$key})
RETURN properties(s) AS p,id(s) AS node_id"""
_OUT = """MATCH (e:CFEpisode {project_id:$project,actor_id:$actor,key:$key})-[r]->(n)
RETURN type(r) AS type,properties(r) AS p,id(n) AS node_id,labels(n) AS labels"""
_IN = """MATCH (n)-[r]->(e:CFEpisode {project_id:$project,actor_id:$actor,key:$key}) RETURN type(r) AS type"""


class _State:
    """Private per-operation caches; no cached admission survives a call."""
    def __init__(self, db, archive, scope):
        self.db, self.archive, self.scope = db, archive, scope
        self.params = dict(project=scope.project_id, actor=scope.actor_id)
        self.snapshots, self.members, self.raw, self.sources = {}, {}, {}, {}

    def rows(self, query, **params):
        return [dict(r) for r in self.db.execute(query, dict(self.params, **params)).fetchall()]

    def snapshot(self, sid):
        if sid not in self.snapshots:
            snap = get_snapshot(self.db, self.scope.project_id, sid)
            rows = self.rows(_SNAPSHOT, snapshot=sid, key=_legacy_key("snapshot", self.scope.project_id, sid))
            if len(rows) != 1:
                _fail("STORE_INTEGRITY")
            self.snapshots[sid] = (snap, rows[0]["node_id"])
        return self.snapshots[sid]

    def source(self, evidence):
        rev = evidence.revision_id
        if rev not in self.sources:
            rows = self.rows(_SOURCE, revision=rev, key=_legacy_key("source", self.scope.project_id, rev))
            if len(rows) != 1 or rows[0]["p"].get("sha256") != evidence.source_sha256:
                _fail("SOURCE_BINDING_INVALID")
            self.sources[rev] = rows[0]
        if self.sources[rev]["p"].get("sha256") != evidence.source_sha256:
            _fail("SOURCE_BINDING_INVALID")
        return self.sources[rev]["node_id"]


def _clean(db, archive):
    if not isinstance(archive, EvidenceArchive):
        _fail("INVALID_INPUT")
    if not db.autocommit or db._transaction_open():
        _fail("STORE_UNAVAILABLE")


def _admit(db, archive, scope, expected_head=None):
    _clean(db, archive)
    state = _State(db, archive, scope)
    heads = state.rows(_HEAD)
    if len(heads) != 1 or not isinstance(heads[0]["snapshot_id"], str):
        _fail("FOUNDATION_NOT_READY")
    head = heads[0]["snapshot_id"]
    try:
        report = audit_foundation(db, archive, project_id=scope.project_id, expected_head=expected_head or head)
    except GateInputError:
        # Caller identities were validated already; this is a malformed stored
        # head, not an invalid request or an unavailable graph connection.
        raise EpisodeStoreError(EpisodeStoreErrorCode.FOUNDATION_NOT_READY) from None
    if not report.ready:
        _fail("FOUNDATION_NOT_READY")
    state.head = state.snapshot(head)[0]
    return state


def _episode_props(stored):
    e, scope = stored.episode, stored.episode.input.scope
    return dict(schema=1, key=e.event_key, project_id=scope.project_id, actor_id=scope.actor_id,
        producer_id=e.input.producer_id, event_id=e.input.event_id, sequence=stored.sequence,
        admitted_snapshot_id=stored.admitted_snapshot_id, admitted_snapshot_sequence=stored.admitted_snapshot_sequence,
        context_key=e.context_key, content_hash=e.content_hash, record_digest=e.record_digest, input_json=_C(e.input.to_wire()))


def _context_props(episode):
    scope = episode.input.scope
    return dict(schema=1, key=episode.context_key, project_id=scope.project_id, actor_id=scope.actor_id,
                context_json=_C(episode.input.to_wire()["context"]))


def _context(state, episode):
    rows = state.rows(_CONTEXT, context=episode.context_key)
    keys = state.rows(_CONTEXT_KEY, context=episode.context_key)
    if not rows and not keys:
        return None
    if len(rows) != 1 or len(keys) != 1 or rows[0]["node_id"] != keys[0]["node_id"] or _C(rows[0]["p"]) != _C(_context_props(episode)):
        _fail("STORE_INTEGRITY")
    return rows[0]["node_id"]


def _source_bindings(state, episode, admitted_sequence):
    prior = episode.input.context.prior_snapshot_id
    requested = ([prior] if prior is not None else []) + [s.snapshot_id for s in episode.input.source_refs]
    for sid in requested:
        try:
            if state.snapshot(sid)[0].sequence > admitted_sequence:
                _fail("SOURCE_NOT_IN_VIEW")
        except SnapshotNotFoundError:
            raise EpisodeStoreError(EpisodeStoreErrorCode.SOURCE_NOT_IN_VIEW) from None
    result = []
    for source, wire in zip(episode.input.source_refs, episode.input.to_wire()["source_refs"]):
        sid, candidate = source.snapshot_id, source.candidate
        evidence, occurrence = candidate.evidence, candidate.occurrence
        if sid not in state.members:
            state.members[sid] = (snapshot_nodes(state.db, state.scope.project_id, sid),
                                  snapshot_relationships(state.db, state.scope.project_id, sid))
        nodes, links = state.members[sid]
        if occurrence.kind is OccurrenceKind.SOURCE_REF:
            matches = [r for r in (*nodes, *links) if r["source_revision_id"] == evidence.revision_id]
        else:
            records = nodes if occurrence.kind is OccurrenceKind.SNAP_NODE else links
            matches = [r for r in records if r["key"] == occurrence.occurrence_id]
        if not matches:
            _fail("SOURCE_NOT_IN_VIEW")
        exact = [r for r in matches if (r["source_revision_id"], r["sha256"], r["source_location"]) ==
                 (evidence.revision_id, evidence.source_sha256, evidence.locator_literal)]
        if not exact or (occurrence.kind is not OccurrenceKind.SOURCE_REF and len(exact) != 1):
            _fail("SOURCE_BINDING_INVALID")
        endpoint = state.source(evidence)
        if evidence.revision_id not in state.raw:
            try:
                state.raw[evidence.revision_id] = read_archived_source(state.db, state.archive,
                    project_id=state.scope.project_id, revision_id=evidence.revision_id)
            except ArchiveError:
                raise EpisodeStoreError(EpisodeStoreErrorCode.SOURCE_UNAVAILABLE) from None
        raw = state.raw[evidence.revision_id]
        try:
            if hashlib.sha256(raw).hexdigest() != evidence.source_sha256:
                _fail("SOURCE_UNAVAILABLE")
            count = 0
            for line in io.BytesIO(raw):
                body = line[:-2] if line.endswith(b"\r\n") else line[:-1] if line.endswith(b"\n") else line
                if b"\r" in body:
                    _fail("SOURCE_UNAVAILABLE")
                body.decode("utf-8", "strict")
                count += 1
            match = re.fullmatch(r"L([0-9]+)(?:-L([0-9]+))?(?::.*)?", evidence.locator_literal)
            if match is None or not 1 <= int(match[1]) <= int(match[2] or match[1]) <= count:
                _fail("SOURCE_UNAVAILABLE")
        except (ValueError, TypeError):
            raise EpisodeStoreError(EpisodeStoreErrorCode.SOURCE_UNAVAILABLE) from None
        result.append((wire, endpoint))
    return result


def _edge_props(state, key, **extra):
    return dict(key=key, project_id=state.scope.project_id, actor_id=state.scope.actor_id, **extra)


def _validate_stored(state, row):
    p = row["p"]
    try:
        if type(p.get("schema")) is not int or p["schema"] != 1:
            _fail("STORE_INTEGRITY")
        for name in ("sequence", "admitted_snapshot_sequence"):
            if type(p.get(name)) is not int or not 1 <= p[name] <= MAX_SEQUENCE:
                _fail("STORE_INTEGRITY")
        episode = _json_input(p["input_json"])
        stored = StoredEpisode(episode, p["sequence"], p["admitted_snapshot_id"], p["admitted_snapshot_sequence"])
        if episode.input.scope != state.scope or _C(p) != _C(_episode_props(stored)):
            _fail("STORE_INTEGRITY")
        keys = state.rows(_EVENT_KEY, key=episode.event_key)
        if len(keys) != 1 or keys[0]["node_id"] != row["node_id"]:
            _fail("STORE_INTEGRITY")
        snap, snap_id = state.snapshot(stored.admitted_snapshot_id)
        if snap.sequence != stored.admitted_snapshot_sequence:
            _fail("STORE_INTEGRITY")
        context_id = _context(state, episode)
        if context_id is None:
            _fail("STORE_INTEGRITY")
        expected = [
            ("CF_EVENT_CONTEXT", _edge_props(state, _H(["event-context-binding/v1", episode.event_key, episode.context_key])), context_id, "CFEventContext"),
            ("CF_EVENT_ADMITTED", _edge_props(state, _H(["event-admitted/v1", episode.event_key, snap.snapshot_id])), snap_id, "CFExtractionSnapshot"),
        ]
        for wire, endpoint in _source_bindings(state, episode, snap.sequence):
            expected.append(("CF_EVENT_SOURCE", _edge_props(state, _H(["event-source/v1", episode.event_key, wire]), source_json=_C(wire)), endpoint, "CFSourceRevision"))
        outgoing = [r for r in state.rows(_OUT, key=episode.event_key) if r["type"].startswith("CF_EVENT_")]
        incoming = [r for r in state.rows(_IN, key=episode.event_key) if r["type"].startswith("CF_EVENT_")]
        if incoming or len(outgoing) != len(expected):
            _fail("STORE_INTEGRITY")
        actual = []
        for r in outgoing:
            matches = [(t, props, node, label) for t, props, node, label in expected
                       if t == r["type"] and node == r["node_id"] and label in r["labels"] and _C(props) == _C(r["p"])]
            if len(matches) != 1:
                _fail("STORE_INTEGRITY")
            actual.append((r["type"], r["p"]["key"]))
        if len(set(actual)) != len(expected):
            _fail("STORE_INTEGRITY")
        return stored
    except (KeyError, TypeError, EventError, WorkingMemoryError, ImportValidationError):
        raise EpisodeStoreError(EpisodeStoreErrorCode.STORE_INTEGRITY) from None
    except EpisodeStoreError as exc:
        if exc.code in (EpisodeStoreErrorCode.SOURCE_NOT_IN_VIEW, EpisodeStoreErrorCode.SOURCE_BINDING_INVALID):
            raise EpisodeStoreError(EpisodeStoreErrorCode.STORE_INTEGRITY) from None
        raise


def _ledger(state):
    rows = state.rows(_LEDGER)
    if len(rows) > MAX_EPISODES:
        _fail("LIMIT_EXCEEDED")
    stored = [_validate_stored(state, row) for row in rows]
    stored.sort(key=lambda s: s.sequence)
    if [s.sequence for s in stored] != list(range(1, len(stored) + 1)) or len({s.episode.event_key for s in stored}) != len(stored):
        _fail("STORE_INTEGRITY")
    return tuple(stored)


def _view(view):
    if not isinstance(view, EpisodeView):
        _fail("INVALID_INPUT")
    EpisodeView.__post_init__(view)


def _cutoff(state, view, ledger):
    if view.max_sequence > len(ledger):
        _fail("STALE_VIEW")
    try:
        return state.snapshot(view.snapshot_id)[0].sequence
    except SnapshotNotFoundError:
        raise EpisodeStoreError(EpisodeStoreErrorCode.STALE_VIEW) from None


@_public
def capture_view(db, archive, *, scope, expected_head) -> EpisodeView:
    _scope(scope)
    _id(expected_head)
    state = _admit(db, archive, scope, expected_head)
    return EpisodeView(scope, state.head.snapshot_id, len(_ledger(state)))


@_public
def read_episodes(db, archive, *, view) -> tuple[StoredEpisode, ...]:
    _view(view)
    state = _admit(db, archive, view.scope)
    ledger = _ledger(state)
    snapshot_sequence = _cutoff(state, view, ledger)
    return tuple(s for s in ledger if s.sequence <= view.max_sequence and s.admitted_snapshot_sequence <= snapshot_sequence)


@_public
def get_episode(db, archive, *, view, event_key) -> StoredEpisode:
    _view(view)
    if not isinstance(event_key, str) or re.fullmatch("[0-9a-f]{64}", event_key) is None:
        _fail("INVALID_INPUT")
    for stored in read_episodes(db, archive, view=view):
        if stored.episode.event_key == event_key:
            return stored
    _fail("NOT_FOUND")


_CREATE_CONTEXT = "CREATE (c:CFEventContext) SET c += $props"
_CREATE_EPISODE = "CREATE (e:CFEpisode) SET e += $props"
_BIND_CONTEXT = """MATCH (e:CFEpisode {project_id:$project,actor_id:$actor,key:$key}),
(c:CFEventContext {project_id:$project,actor_id:$actor,key:$context})
CREATE (e)-[r:CF_EVENT_CONTEXT]->(c) SET r += $props"""
_BIND_ADMITTED = """MATCH (e:CFEpisode {project_id:$project,actor_id:$actor,key:$key}),
(s:CFExtractionSnapshot {project_id:$project,snapshot_id:$snapshot,key:$snapshot_key})
CREATE (e)-[r:CF_EVENT_ADMITTED]->(s) SET r += $props"""
_BIND_SOURCE = """MATCH (e:CFEpisode {project_id:$project,actor_id:$actor,key:$key}),
(s:CFSourceRevision {project_id:$project,revision_id:$revision,key:$source_key})
CREATE (e)-[r:CF_EVENT_SOURCE]->(s) SET r += $props"""


def _commit(state, stored, new_context, bindings, fail_after):
    db, episode = state.db, stored.episode
    previous = db.autocommit
    writes = 0
    def write(query, **params):
        nonlocal writes
        state.db.execute(query, dict(state.params, key=episode.event_key, **params))
        writes += 1
        if fail_after is not None and writes == fail_after:
            _fail("STORE_UNAVAILABLE")
    db.autocommit = False
    try:
        if new_context:
            write(_CREATE_CONTEXT, props=_context_props(episode))
        write(_CREATE_EPISODE, props=_episode_props(stored))
        write(_BIND_CONTEXT, context=episode.context_key,
              props=_edge_props(state, _H(["event-context-binding/v1", episode.event_key, episode.context_key])))
        write(_BIND_ADMITTED, snapshot=stored.admitted_snapshot_id,
              snapshot_key=_legacy_key("snapshot", state.scope.project_id, stored.admitted_snapshot_id),
              props=_edge_props(state, _H(["event-admitted/v1", episode.event_key, stored.admitted_snapshot_id])))
        for wire, _ in bindings:
            revision = wire["candidate"]["evidence"]["revision_id"]
            write(_BIND_SOURCE, revision=revision, source_key=_legacy_key("source", state.scope.project_id, revision),
                  props=_edge_props(state, _H(["event-source/v1", episode.event_key, wire]), source_json=_C(wire)))
        rows = state.rows(_EVENT, key=episode.event_key)
        # Re-read endpoints and bindings inside the transaction; admission's
        # read caches are not evidence of the newly staged graph state.
        staged = _State(db, state.archive, state.scope)
        if len(rows) != 1 or _validate_stored(staged, rows[0]) != stored:
            _fail("STORE_INTEGRITY")
    except BaseException as exc:
        try:
            db.rollback()
            if db._transaction_open():
                _fail("COMMIT_UNCERTAIN")
            # Relate's public setter calls commit(); after confirmed rollback
            # and no open transaction that invocation is necessarily a no-op.
            db.autocommit = previous
        except BaseException:
            raise EpisodeStoreError(EpisodeStoreErrorCode.COMMIT_UNCERTAIN) from None
        if isinstance(exc, EpisodeStoreError):
            raise exc from None
        raise EpisodeStoreError(EpisodeStoreErrorCode.STORE_UNAVAILABLE) from None
    try:
        db.commit()
    except BaseException:
        try:
            db.rollback()
        except BaseException:
            pass
        # Never restore autocommit after an indeterminate native outcome.
        raise EpisodeStoreError(EpisodeStoreErrorCode.COMMIT_UNCERTAIN) from None
    try:
        if db._transaction_open():
            _fail("COMMIT_UNCERTAIN")
        db.autocommit = previous
    except BaseException:
        raise EpisodeStoreError(EpisodeStoreErrorCode.COMMIT_UNCERTAIN) from None


def _receipt(stored, disposition):
    return EpisodeReceipt(stored.episode.event_key, stored.episode.record_digest, stored.sequence,
                          stored.admitted_snapshot_id, disposition)


@_public
def append_episode(db, archive, *, view, request, fail_after=None) -> EpisodeReceipt:
    _view(view)
    prepared = prepare_event(request)  # all pure validation before store access
    if prepared.input.scope != view.scope:
        _fail("INVALID_INPUT")
    if fail_after is not None and (type(fail_after) is not int or fail_after < 1):
        _fail("INVALID_INPUT")
    state = _admit(db, archive, view.scope)
    ledger = _ledger(state)
    _cutoff(state, view, ledger)
    for existing in ledger:
        if existing.episode.event_key == prepared.event_key:
            encode(request, existing.episode)
            return _receipt(existing, EncodeDisposition.REUSED)
    if state.rows(_EVENT_KEY, key=prepared.event_key):
        _fail("STORE_INTEGRITY")
    if view.snapshot_id != state.head.snapshot_id or view.max_sequence != len(ledger):
        _fail("STALE_VIEW")
    if len(ledger) >= MAX_EPISODES:
        _fail("LIMIT_EXCEEDED")
    bindings = _source_bindings(state, prepared, state.head.sequence)
    new_context = _context(state, prepared) is None
    stored = StoredEpisode(prepared, len(ledger) + 1, state.head.snapshot_id, state.head.sequence)
    _commit(state, stored, new_context, bindings, fail_after)
    return _receipt(stored, EncodeDisposition.NEW)
