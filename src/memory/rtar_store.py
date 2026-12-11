"""Read-only RTAR over independently checked persistent associations.

Single controlled writer, authenticated caller Scope, trusted filesystem and
known-clean connection required. EVENT admission scans the whole bounded ledger
and archives; projection preflight is additional work outside pure traversal
budgets. Nothing here appends an episode, executes a tool or establishes truth.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum

from src.snapshot_membership import ImportValidationError, get_snapshot, snapshot_nodes, snapshot_relationships
from .encoding import EventError, PreparedEpisode
from .episode_store import EpisodeView, StoredEpisode, EpisodeStoreError, EpisodeStoreErrorCode, read_episodes
from .recognition import RecallEpisode, RecallView, RecallRequest, RecallLimits, RTARError, compare_context
from .recall import RecallResult, RecallStatus, NodeRef, NodeKind, EdgeKind, recall
from .working_contracts import OccurrenceKind


class RTARStoreErrorCode(str, Enum):
    INVALID_INPUT = "INVALID_INPUT"
    PROJECTION_INTEGRITY = "PROJECTION_INTEGRITY"
    STORE_NOT_READY = "STORE_NOT_READY"
    STORE_UNAVAILABLE = "STORE_UNAVAILABLE"


class RTARStoreError(ValueError):
    def __init__(self, code: RTARStoreErrorCode):
        self.code = RTARStoreErrorCode(code)
        super().__init__(self.code.value)


@dataclass(frozen=True, slots=True)
class StoredRecall:
    view: EpisodeView
    result: RecallResult
    projection_digest: str


def _fail(code="PROJECTION_INTEGRITY"):
    raise RTARStoreError(RTARStoreErrorCode(code))


def _C(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _H(value):
    return hashlib.sha256(_C(value).encode("utf-8")).hexdigest()


def _legacy_key(*parts):
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()


def _source_wire(source):
    return dict(snapshot_id=source.snapshot_id, candidate=source.candidate.to_wire())


# Queries expose no foreign endpoint payload/context/source bytes. Own-scope
# canonical records are read separately; endpoint IDs are transient checks only.
_EPISODE = """MATCH (e:CFEpisode {project_id:$project,actor_id:$actor,key:$key})
WHERE e.sequence <= $cutoff AND e.admitted_snapshot_sequence <= $snapshot_sequence
RETURN properties(e) AS p,id(e) AS node_id,labels(e) AS labels"""
_OUT = """MATCH (e:CFEpisode {project_id:$project,actor_id:$actor,key:$key})-[r]->(n)
WHERE e.sequence <= $cutoff AND e.admitted_snapshot_sequence <= $snapshot_sequence
RETURN type(r) AS type,properties(r) AS edge,id(n) AS endpoint_id,labels(n) AS endpoint_labels,
n.key AS endpoint_key,n.project_id AS project_id,n.actor_id AS actor_id,
n.snapshot_id AS snapshot_id,n.sequence AS sequence,n.revision_id AS revision_id,n.sha256 AS sha256"""
_IN = """MATCH (n)-[r]->(e:CFEpisode {project_id:$project,actor_id:$actor,key:$key})
WHERE e.sequence <= $cutoff AND e.admitted_snapshot_sequence <= $snapshot_sequence
RETURN type(r) AS type"""
_CONTEXT = """MATCH (c:CFEventContext {project_id:$project,actor_id:$actor,key:$context})
RETURN properties(c) AS p,id(c) AS node_id"""
_SNAPSHOT = """MATCH (s:CFExtractionSnapshot {project_id:$project,snapshot_id:$snapshot,key:$snapshot_key})
RETURN id(s) AS node_id"""
_SOURCE = """MATCH (s:CFSourceRevision {project_id:$project,revision_id:$revision,key:$source_key})
RETURN id(s) AS node_id,s.sha256 AS sha256"""


class _Projection:
    def __init__(self, db, view, snapshot_sequence):
        self.db, self.view = db, view
        self.params = dict(project=view.scope.project_id, actor=view.scope.actor_id,
                           cutoff=view.max_sequence, snapshot_sequence=snapshot_sequence)
        self.snapshots, self.members, self.sources = {}, {}, {}
        self.associations = set()

    def rows(self, query, **params):
        return [dict(r) for r in self.db.execute(query, dict(self.params, **params)).fetchall()]

    def snapshot(self, sid):
        if sid not in self.snapshots:
            snapshot = get_snapshot(self.db, self.view.scope.project_id, sid)
            rows = self.rows(_SNAPSHOT, snapshot=sid,
                             snapshot_key=_legacy_key("snapshot", self.view.scope.project_id, sid))
            if len(rows) != 1:
                _fail()
            self.snapshots[sid] = (snapshot, rows[0]["node_id"])
        return self.snapshots[sid]

    def source(self, source, admitted_sequence):
        if self.snapshot(source.snapshot_id)[0].sequence > admitted_sequence:
            _fail()
        if source.snapshot_id not in self.members:
            self.members[source.snapshot_id] = (
                snapshot_nodes(self.db, self.view.scope.project_id, source.snapshot_id),
                snapshot_relationships(self.db, self.view.scope.project_id, source.snapshot_id))
        nodes, links = self.members[source.snapshot_id]
        candidate = source.candidate
        evidence, occurrence = candidate.evidence, candidate.occurrence
        records = (*nodes, *links) if occurrence.kind is OccurrenceKind.SOURCE_REF else (
            nodes if occurrence.kind is OccurrenceKind.SNAP_NODE else links)
        matches = [r for r in records if
                   (occurrence.kind is OccurrenceKind.SOURCE_REF or r["key"] == occurrence.occurrence_id)
                   and (r["source_revision_id"], r["sha256"], r["source_location"]) ==
                   (evidence.revision_id, evidence.source_sha256, evidence.locator_literal)]
        if not matches or (occurrence.kind is not OccurrenceKind.SOURCE_REF and len(matches) != 1):
            _fail()
        if evidence.revision_id not in self.sources:
            key = _legacy_key("source", self.view.scope.project_id, evidence.revision_id)
            rows = self.rows(_SOURCE, revision=evidence.revision_id, source_key=key)
            if len(rows) != 1 or rows[0]["sha256"] != evidence.source_sha256:
                _fail()
            self.sources[evidence.revision_id] = rows[0]
        endpoint = self.sources[evidence.revision_id]
        if endpoint["sha256"] != evidence.source_sha256:
            _fail()
        return endpoint["node_id"]

    def associate(self, kind, left, right, witness=None):
        wire = None if witness is None else _C(_source_wire(witness))
        self.associations.add((kind, left, right, wire, True))
        self.associations.add((kind, right, left, wire, False))

    def episode(self, stored, *, include_associations=True):
        episode = stored.episode
        key, scope = episode.event_key, self.view.scope
        rows = self.rows(_EPISODE, key=key)
        expected = dict(schema=1, key=key, project_id=scope.project_id, actor_id=scope.actor_id,
            producer_id=episode.input.producer_id, event_id=episode.input.event_id, sequence=stored.sequence,
            admitted_snapshot_id=stored.admitted_snapshot_id, admitted_snapshot_sequence=stored.admitted_snapshot_sequence,
            context_key=episode.context_key, content_hash=episode.content_hash, record_digest=episode.record_digest,
            input_json=_C(episode.input.to_wire()))
        if len(rows) != 1 or "CFEpisode" not in rows[0]["labels"] or _C(rows[0]["p"]) != _C(expected):
            _fail()
        p = rows[0]["p"]
        admitted, admitted_id = self.snapshot(stored.admitted_snapshot_id)
        if admitted.sequence != stored.admitted_snapshot_sequence:
            _fail()
        contexts = self.rows(_CONTEXT, context=episode.context_key)
        context_props = dict(schema=1, key=episode.context_key, project_id=scope.project_id,
            actor_id=scope.actor_id, context_json=_C(episode.input.to_wire()["context"]))
        if len(contexts) != 1 or _C(contexts[0]["p"]) != _C(context_props):
            _fail()
        def edge_props(tag, target, **extra):
            return dict(key=_H([tag, key, target]), project_id=scope.project_id, actor_id=scope.actor_id, **extra)
        # (relationship type, exact edge props, endpoint ID, label, endpoint fields)
        expected_edges = [
            ("CF_EVENT_CONTEXT", edge_props("event-context-binding/v1", episode.context_key), contexts[0]["node_id"],
             "CFEventContext", dict(endpoint_key=episode.context_key, project_id=scope.project_id, actor_id=scope.actor_id)),
            ("CF_EVENT_ADMITTED", edge_props("event-admitted/v1", admitted.snapshot_id), admitted_id,
             "CFExtractionSnapshot", dict(endpoint_key=_legacy_key("snapshot", scope.project_id, admitted.snapshot_id),
                project_id=scope.project_id, snapshot_id=admitted.snapshot_id, sequence=admitted.sequence)),
        ]
        for source in episode.input.source_refs:
            wire, evidence = _source_wire(source), source.candidate.evidence
            endpoint = self.source(source, stored.admitted_snapshot_sequence)
            expected_edges.append(("CF_EVENT_SOURCE", edge_props("event-source/v1", wire, source_json=_C(wire)),
                endpoint, "CFSourceRevision", dict(endpoint_key=_legacy_key("source", scope.project_id, evidence.revision_id),
                    project_id=scope.project_id, revision_id=evidence.revision_id, sha256=evidence.source_sha256)))
        actual = [r for r in self.rows(_OUT, key=key) if r["type"].startswith("CF_EVENT_")]
        if any(r["type"].startswith("CF_EVENT_") for r in self.rows(_IN, key=key)) or len(actual) != len(expected_edges):
            _fail()
        seen, source_wires = set(), []
        for row in actual:
            matches = [x for x in expected_edges if x[0] == row["type"] and _C(x[1]) == _C(row["edge"])
                       and x[2] == row["endpoint_id"] and x[3] in row["endpoint_labels"]
                       and all(row[name] == value for name, value in x[4].items())]
            identity = (row["type"], row["edge"].get("key"))
            if len(matches) != 1 or identity in seen:
                _fail()
            seen.add(identity)
            if row["type"] == "CF_EVENT_SOURCE":
                source_wires.append(json.loads(row["edge"]["source_json"]))
        source_wires.sort(key=_C)
        if source_wires != episode.input.to_wire()["source_refs"]:
            _fail()
        wire = dict(event_key=p["key"], record_digest=p["record_digest"], sequence=p["sequence"],
            admitted_snapshot_id=p["admitted_snapshot_id"], admitted_snapshot_sequence=p["admitted_snapshot_sequence"],
            context_key=p["context_key"], source_refs=source_wires)
        # Validate and retain every admitted record in the diagnostic digest.
        # Only non-excluded contributors justify returned traversal steps;
        # their set union preserves witnesses independently supported elsewhere.
        if not include_associations:
            return wire
        event_node = NodeRef(NodeKind.EPISODE, key)
        self.associate(EdgeKind.EPISODE_CONTEXT, event_node, NodeRef(NodeKind.CONTEXT, episode.context_key))
        # Logical observation links are justified by actual source edges plus
        # the accepted SNAP membership check above, not a fictional DB edge.
        for source in episode.input.source_refs:
            occurrence = source.candidate.occurrence
            source_node = NodeRef(NodeKind.SOURCE, source.candidate.evidence.revision_id)
            self.associate(EdgeKind.EPISODE_SOURCE, event_node, source_node, source)
            if occurrence.kind in (OccurrenceKind.SNAP_NODE, OccurrenceKind.SNAP_LINK):
                observation = NodeRef(NodeKind.OBSERVATION, _H(["rtar-observation/v1", occurrence.kind.value, occurrence.occurrence_id]))
                self.associate(EdgeKind.EPISODE_OBSERVATION, event_node, observation, source)
                self.associate(EdgeKind.OBSERVATION_SOURCE, observation, source_node, source)
        return wire


def _validate_result(result, request, records, associations):
    """Check every returned adjacency/witness against independently read data."""
    try:
        if not isinstance(result, RecallResult) or not isinstance(result.status, RecallStatus):
            _fail()
        eligible = {r.episode.event_key: r for r in records}
        limits = request.limits
        excluded = request.new_event.event_key if request.new_event is not None else None
        if (len(result.seeds) > min(limits.seeds, limits.visited) or len(result.recalled) > limits.visited
                or len(result.evidence_refs) > limits.evidence
                or type(result.trace.visited_count) is not int or type(result.trace.scanned_edges) is not int
                or not 0 <= result.trace.visited_count <= limits.visited
                or not 0 <= result.trace.scanned_edges <= limits.max_edges_scanned):
            _fail()
        seed_keys = []
        for seed in result.seeds:
            key = seed.episode.episode.event_key
            if key == excluded or eligible.get(key) != seed.episode or key in seed_keys:
                _fail()
            seed_keys.append(key)
        if tuple(seed_keys) != result.trace.seed_ids:
            _fail()
        scores = tuple((s.event_key, s.exact, s.lexical_numerator, s.lexical_denominator,
                        s.goal_numerator, s.goal_denominator) for s in result.trace.seed_scores)
        expected_scores = tuple((s.episode.episode.event_key, s.exact, s.lexical_numerator, s.lexical_denominator,
                                 s.goal_numerator, s.goal_denominator) for s in result.seeds)
        if scores != expected_scores or result.trace.policy_version != "rtar/v1":
            _fail()
        recalled_keys, evidence, nodes = set(), [], set()
        for item in result.recalled:
            record, path = item.episode, item.path
            key = record.episode.event_key
            if (key == excluded or key in recalled_keys or eligible.get(key) != record
                    or not path.nodes or len(path.nodes) != len(path.steps) + 1
                    or len(path.steps) > limits.depth * limits.rounds or len(set(path.nodes)) != len(path.nodes)
                    or any(n.kind is NodeKind.EPISODE and (n.id == excluded or n.id not in eligible) for n in path.nodes)
                    or path.nodes[0] not in tuple(NodeRef(NodeKind.EPISODE, k) for k in seed_keys)
                    or path.nodes[-1] != NodeRef(NodeKind.EPISODE, key)):
                _fail()
            recalled_keys.add(key)
            if (item.relation != ("SEED" if key in seed_keys else "ASSOCIATED")
                    or item.context_relation != compare_context(request.query_context, record.episode.input.context)):
                _fail()
            nodes.update(path.nodes)
            for index, step in enumerate(path.steps):
                if step.from_node != path.nodes[index] or step.to_node != path.nodes[index + 1] or type(step.forward) is not bool:
                    _fail()
                witness = None if step.witness is None else _C(_source_wire(step.witness))
                if step.kind is EdgeKind.EPISODE_CONTEXT or (step.kind, step.from_node, step.to_node, witness, step.forward) not in associations:
                    _fail()
            if item.evidence_refs != tuple(s for s in record.episode.input.source_refs if s in result.evidence_refs):
                _fail()
            for source in item.evidence_refs:
                if source not in evidence:
                    evidence.append(source)
        if (tuple(evidence) != result.evidence_refs or len(nodes) > result.trace.visited_count
                or result.paths != tuple(item.path for item in result.recalled)
                or result.trace.path_ids != tuple(tuple(n.id for n in p.nodes) for p in result.paths)
                or result.trace.returned_source_ref_count != len(evidence)
                or result.trace.context_edges != tuple((NodeRef(NodeKind.EPISODE, item.episode.episode.event_key),
                    NodeRef(NodeKind.CONTEXT, item.episode.episode.context_key)) for item in result.recalled)
                or any(g.event_key is not None and g.event_key not in recalled_keys for g in result.gaps)):
            _fail()
        if (type(result.trace.exhausted) is not bool or type(result.ambiguous) is not bool
                or result.trace.ambiguous != result.ambiguous):
            _fail()
        expected_status = (RecallStatus.BUDGET_EXHAUSTED if result.trace.exhausted else
                           RecallStatus.AMBIGUOUS if result.ambiguous else
                           RecallStatus.NO_EVIDENCE if not evidence else RecallStatus.OK)
        if result.status is not expected_status:
            _fail()
    except (AttributeError, TypeError, KeyError, ValueError):
        raise RTARStoreError(RTARStoreErrorCode.PROJECTION_INTEGRITY) from None


def recall_from_store(db, archive, *, view, cue, goal, query_context,
                      new_event: PreparedEpisode | None = None, limits=RecallLimits()) -> StoredRecall:
    """Recall before an explicit caller append, without graph/filesystem writes."""
    try:
        if not isinstance(view, EpisodeView):
            _fail("INVALID_INPUT")
        try:
            EpisodeView.__post_init__(view)
        except EpisodeStoreError:
            raise RTARStoreError(RTARStoreErrorCode.INVALID_INPUT) from None
        # Provisional sequence is only a typed input check, never recall data.
        provisional = RecallRequest(RecallView(view.scope, view.snapshot_id, 0, view.max_sequence),
                                    cue, goal, query_context, new_event, limits)
        stored = read_episodes(db, archive, view=view)
        selected = get_snapshot(db, view.scope.project_id, view.snapshot_id)
        projection = _Projection(db, view, selected.sequence)
        if (not isinstance(stored, tuple) or len(stored) > 256
                or any(not isinstance(s, StoredEpisode) or not isinstance(s.episode, PreparedEpisode) for s in stored)):
            _fail()
        records, wires, sequences, keys = [], [], set(), set()
        for item in sorted(stored, key=lambda s:s.sequence):
            if (not isinstance(item, StoredEpisode) or item.episode.input.scope != view.scope
                    or type(item.sequence) is not int or not 1 <= item.sequence <= view.max_sequence
                    or type(item.admitted_snapshot_sequence) is not int or not 1 <= item.admitted_snapshot_sequence <= selected.sequence
                    or item.sequence in sequences or item.episode.event_key in keys):
                _fail()
            sequences.add(item.sequence)
            keys.add(item.episode.event_key)
            wires.append(projection.episode(item, include_associations=(
                new_event is None or item.episode.event_key != new_event.event_key)))
            records.append(RecallEpisode(item.episode, item.sequence, item.admitted_snapshot_id, item.admitted_snapshot_sequence))
        request = RecallRequest(RecallView(view.scope, view.snapshot_id, selected.sequence, view.max_sequence),
                                cue, goal, provisional.query_context, new_event, limits)
        wire = dict(scope=view.scope.to_wire(), snapshot_id=view.snapshot_id, max_sequence=view.max_sequence,
                    snapshot_sequence=selected.sequence, episodes=wires)
        result = recall(request, tuple(records))
        _validate_result(result, request, tuple(records), projection.associations)
        return StoredRecall(view, result, _H(["rtar-projection/v1", wire]))
    except (RTARStoreError, RTARError, EventError):
        raise
    except EpisodeStoreError as exc:
        code = ("INVALID_INPUT" if exc.code is EpisodeStoreErrorCode.INVALID_INPUT else
                "STORE_UNAVAILABLE" if exc.code is EpisodeStoreErrorCode.STORE_UNAVAILABLE else "STORE_NOT_READY")
        raise RTARStoreError(RTARStoreErrorCode(code)) from None
    except ImportValidationError:
        raise RTARStoreError(RTARStoreErrorCode.PROJECTION_INTEGRITY) from None
    except Exception:
        raise RTARStoreError(RTARStoreErrorCode.STORE_UNAVAILABLE) from None
