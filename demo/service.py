"""Demo orchestration for the CF-DEMO #21 3D Cognitive Memory Explorer.

The service owns the only writable Relate connection. Every graph fact that the
explorer renders is read back from that database: the sanitized synthetic
snapshot is imported through ``src.relate_adapter``, episodic memory is appended
through ``src.memory.episode_store``, associative recall runs through
``src.memory.rtar_store`` and evidence verification runs through
``src.memory.verification_store``. Nothing in this module re-implements or
modifies an accepted memory algorithm; it only calls them and translates their
results into the explorer's presentation vocabulary.
"""

from __future__ import annotations

import json
import hashlib
import threading
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

import relate

from src.evidence_archive import ArchiveError, EvidenceArchive
from src.memory.encoding import EventContext, EventKind, EventSource, OriginKind
from src.memory.episode_store import (
    EpisodeStoreError,
    append_episode,
    capture_view,
    read_episodes,
)
from src.memory.recognition import RecallLimits
from src.memory.rtar_store import (
    RTARStoreError,
    recall_from_store,
)
from src.memory.verification import VerificationTarget, VerificationVerdict
from src.memory.verification_store import (
    CaptureBinding,
    CapturePolicy,
    VerificationStoreError,
    verify_from_store,
)
from src.memory.working_contracts import (
    CandidateKey,
    EvidenceKey,
    LocatorKind,
    OccurrenceKind,
    OccurrenceRef,
    Scope,
)
from src.relate_adapter import import_graph
from src.snapshot_membership import snapshot_nodes

from demo import content


# --- presentation vocabulary ----------------------------------------------

PALETTE = {
    "TASK": "#4C9AFF",
    "EXPERIENCE": "#4C9AFF",
    "EPISODE": "#4C9AFF",
    "DOCUMENT": "#A56BFF",
    "EVIDENCE": "#A56BFF",
    "SOURCE": "#A56BFF",
    "OBSERVATION": "#A56BFF",
    "OUTCOME": "#3DDC97",
    "FAILURE": "#FF4D6D",
    "UNCERTAIN": "#FFA53D",
    "CONTEXT": "#64748B",
    "SNAPSHOT": "#64748B",
    "ACTIVE": "#FFFFFF",
}

CATEGORY_BY_FOLDER = {
    "tasks": "TASK",
    "experiences": "EXPERIENCE",
    "documents": "DOCUMENT",
    "evidence": "EVIDENCE",
    "outcomes": "OUTCOME",
    "failures": "FAILURE",
    "uncertain": "UNCERTAIN",
}

# --- read queries ---------------------------------------------------------

_HEAD = ("MATCH (s:CFExtractionSnapshot {project_id:$project,current:true}) "
         "RETURN s.snapshot_id AS snapshot_id")
_ENTITIES = """
MATCH (n:CFEntity {project_id:$project})
RETURN n.entity_id AS entity_id, n.key AS key, n.label AS label, n.current AS current
ORDER BY n.entity_id
"""
_SOURCES = """
MATCH (s:CFSourceRevision {project_id:$project})
RETURN s.revision_id AS revision_id, s.source_file AS source_file, s.sha256 AS sha256,
       s.archive_ref AS archive_ref, s.archive_size AS archive_size
ORDER BY s.source_file
"""
_EPISODES = """
MATCH (e:CFEpisode {project_id:$project,actor_id:$actor})
RETURN e.key AS key, e.sequence AS sequence, e.input_json AS input_json,
       e.admitted_snapshot_id AS admitted_snapshot_id, e.producer_id AS producer_id,
       e.event_id AS event_id, e.context_key AS context_key, e.content_hash AS content_hash
ORDER BY e.sequence
"""
_CONTEXTS = """
MATCH (c:CFEventContext {project_id:$project,actor_id:$actor})
RETURN c.key AS key, c.context_json AS context_json
ORDER BY c.key
"""
_SNAPSHOTS = """
MATCH (s:CFExtractionSnapshot {project_id:$project})
RETURN s.snapshot_id AS snapshot_id, s.sequence AS sequence, s.current AS current,
       s.committed_at AS committed_at, s.node_count AS node_count,
       s.link_count AS link_count, s.source_revision_count AS source_revision_count
ORDER BY s.sequence
"""
_NODE_OBSERVATIONS = """
MATCH (o:CFNodeObservation {project_id:$project})
RETURN o.key AS key, o.node_id AS node_id, o.label AS label, o.source_file AS source_file,
       o.source_location AS source_location, o.source_sha256 AS source_sha256,
       o.source_revision_id AS source_revision_id, o.observed_snapshot_id AS observed_snapshot_id
ORDER BY o.node_id
"""
_LINK_OBSERVATIONS = """
MATCH (o:CFLinkObservation {project_id:$project})
RETURN o.key AS key, o.relationship_id AS relationship_id, o.source_id AS source_id,
       o.target_id AS target_id, o.relation AS relation, o.source_file AS source_file,
       o.source_location AS source_location, o.source_revision_id AS source_revision_id,
       o.observed_snapshot_id AS observed_snapshot_id
ORDER BY o.relationship_id
"""
_RELATES = """
MATCH (a:CFEntity {project_id:$project})-[r:CF_RELATES {project_id:$project}]->(b:CFEntity {project_id:$project})
RETURN a.key AS source, b.key AS target, r.relation AS relation,
       r.relationship_id AS relationship_id, r.source_file AS source_file,
       r.source_location AS source_location, r.confidence AS confidence
"""
_ENTITY_EVIDENCE = """
MATCH (n:CFEntity {project_id:$project})-[r:CF_EVIDENCE {project_id:$project}]->(s:CFSourceRevision {project_id:$project})
RETURN n.key AS entity, s.revision_id AS revision, r.source_location AS source_location,
       r.active AS active
"""
_EPISODE_SOURCE = """
MATCH (e:CFEpisode {project_id:$project,actor_id:$actor})-[r:CF_EVENT_SOURCE]->(s:CFSourceRevision {project_id:$project})
RETURN e.key AS episode, s.revision_id AS revision
"""
_EPISODE_CONTEXT = """
MATCH (e:CFEpisode {project_id:$project,actor_id:$actor})-[:CF_EVENT_CONTEXT]->(c:CFEventContext {project_id:$project})
RETURN e.key AS episode, c.key AS context
"""
_EPISODE_SNAPSHOT = """
MATCH (e:CFEpisode {project_id:$project,actor_id:$actor})-[:CF_EVENT_ADMITTED]->(s:CFExtractionSnapshot {project_id:$project})
RETURN e.key AS episode, s.snapshot_id AS snapshot
"""
_OBSERVATION_SOURCE = """
MATCH (o:CFNodeObservation {project_id:$project})-[:CF_OBS_SOURCE]->(s:CFSourceRevision {project_id:$project})
RETURN o.key AS observation, s.revision_id AS revision
"""
_OBSERVATION_ENTITY = """
MATCH (o:CFNodeObservation {project_id:$project})-[:CF_OBS_ENTITY]->(n:CFEntity {project_id:$project})
RETURN o.key AS observation, n.key AS entity
"""
_OBSERVATION_ORIGIN = """
MATCH (o:CFNodeObservation {project_id:$project})-[:CF_OBS_ORIGIN]->(s:CFExtractionSnapshot {project_id:$project})
RETURN o.key AS observation, s.snapshot_id AS snapshot
"""
_ARCHIVE_COUNT = """
MATCH (s:CFSourceRevision {project_id:$project})
RETURN count(s) AS total
"""


def _now() -> str:
    """UTC timestamp in the accepted EVENT wire format (microsecond precision)."""

    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"


def _locator_bounds(literal: str) -> tuple[int, int]:
    text = literal[1:]
    if "-" in text:
        start, end = text.split("-", 1)
        return int(start), int(end)
    return int(text), int(text)


class DemoError(RuntimeError):
    """A demo operation failed; the message is safe to show to the operator."""


class DemoNotFound(DemoError):
    """The requested persisted record does not exist in this scope."""


@dataclass(frozen=True)
class DemoPaths:
    data_dir: Path
    source_root: Path
    archive_root: Path
    db_path: Path


class DemoService:
    """Owns the Relate connection and exposes the explorer's operations."""

    def __init__(self, data_dir: Path, *, project_id: str = content.PROJECT_ID,
                 actor_id: str = content.ACTOR_ID) -> None:
        self.paths = DemoPaths(
            data_dir=Path(data_dir).resolve(),
            source_root=Path(data_dir).resolve() / "sources",
            archive_root=Path(data_dir).resolve() / "archive",
            db_path=Path(data_dir).resolve() / "memory.rl",
        )
        self.project_id = project_id
        self.actor_id = actor_id
        self.scope = Scope(project_id, actor_id)
        self.archive = EvidenceArchive(self.paths.archive_root)
        self._lock = threading.RLock()
        self._db = None
        self._verification_cache: Optional[tuple] = None
        self._activity: deque[dict] = deque(maxlen=200)
        self._activity.append({"at": _now(), "kind": "service",
                               "message": "Demo service started", "level": "info"})

    # -- connection lifecycle ----------------------------------------------

    def connect(self) -> None:
        """Open the writable connection.

        Relate connections are thread-affine, so this must run on the thread
        that will use it. The demo server owns that thread explicitly.
        """

        with self._lock:
            if self._db is not None:
                return
            self.paths.data_dir.mkdir(parents=True, exist_ok=True)
            self.paths.archive_root.mkdir(parents=True, exist_ok=True)
            self.paths.source_root.mkdir(parents=True, exist_ok=True)
            self._db = relate.connect(str(self.paths.db_path))

    def close(self) -> None:
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None

    @property
    def db(self):
        if self._db is None:
            raise DemoError("the memory store connection is not open")
        return self._db

    def _query(self, statement: str, **params) -> list[dict]:
        rows = self.db.execute(statement, dict(params, project=self.project_id, actor=self.actor_id)).fetchall()
        return [dict(row) for row in rows]

    def _log(self, kind: str, message: str, level: str = "info", **detail) -> None:
        entry = {"at": _now(), "kind": kind, "message": message, "level": level}
        if detail:
            entry["detail"] = detail
        self._activity.append(entry)

    # -- seeding ------------------------------------------------------------

    def _head(self) -> Optional[str]:
        rows = self._query(_HEAD)
        return rows[0]["snapshot_id"] if rows else None

    def is_seeded(self) -> bool:
        with self._lock:
            return self._head() is not None

    def _write_sources(self) -> None:
        for relative, text in content.SOURCES.items():
            path = self.paths.source_root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)

    def _payload(self) -> dict:
        nodes = []
        for spec in content.NODES:
            text = content.SOURCES[spec["file"]]
            line = content.locate(text, spec["marker"])
            nodes.append({"id": spec["id"], "label": spec["label"],
                          "source_file": spec["file"], "source_location": f"L{line}"})
        links = []
        for spec in content.LINKS:
            text = content.SOURCES[spec["file"]]
            line = content.locate(text, spec["marker"])
            links.append({"id": spec["id"], "source": spec["source"], "target": spec["target"],
                          "relation": spec["relation"], "source_file": spec["file"],
                          "source_location": f"L{line}", "confidence": "high"})
        return {"graph": {"graphify_version": "cf-demo-3d/1"}, "nodes": nodes, "links": links}

    def seed(self) -> dict:
        """Import the synthetic snapshot and append the demonstration ledger."""

        with self._lock:
            head = self._head()
            if head is not None:
                self._log("seed", "Existing memory store reused", "info", snapshot=head)
                return {"status": "already-seeded", "snapshot_id": head}

            self._write_sources()
            result = import_graph(
                self.db, self._payload(),
                project_id=self.project_id, snapshot_id=content.SNAPSHOT_ID,
                source_root=self.paths.source_root, archive=self.archive, mode="FULL",
            )
            self._log("seed", "Synthetic snapshot imported into Relate", "success",
                      nodes=result.node_count, links=result.link_count,
                      snapshot=result.snapshot_id)

            members = {row["id"]: row for row in
                       snapshot_nodes(self.db, self.project_id, content.SNAPSHOT_ID)}
            for spec in content.EPISODE_SPECS:
                self._append_episode(spec, members)
            self._log("seed", "Episodic ledger written", "success",
                      episodes=len(content.EPISODE_SPECS))
            return {"status": "seeded", "snapshot_id": result.snapshot_id,
                    "nodes": result.node_count, "links": result.link_count}

    def _source_ref(self, snapshot_id: str, members: dict, entity_id: str):
        member = members[entity_id]
        start, end = _locator_bounds(member["source_location"])
        return EventSource(
            snapshot_id,
            CandidateKey(
                OccurrenceRef(self.project_id, OccurrenceKind.SNAP_NODE, member["key"]),
                EvidenceKey(self.project_id, member["source_revision_id"],
                            LocatorKind.LINE, member["source_location"],
                            start, end, member["sha256"]),
            ),
        )

    def _append_episode(self, spec: dict, members: dict) -> None:
        from src.memory.encoding import EpisodeInput

        source = self._source_ref(content.SNAPSHOT_ID, members, spec["source"])
        request = EpisodeInput(
            self.scope, content.PRODUCER_ID, spec["event_id"], spec["kind"], spec["origin"],
            None, spec["observed_at"],
            EventContext(spec["task_id"], content.ENVIRONMENT_ID, content.MODEL_ID,
                         content.COMPONENT_VERSIONS, None),
            spec["payload"], (source,),
        )
        view = capture_view(self.db, self.archive, scope=self.scope,
                            expected_head=content.SNAPSHOT_ID)
        append_episode(self.db, self.archive, view=view, request=request)

    # -- explorer reads -----------------------------------------------------

    def get_memory(self, node_id: str) -> dict:
        """Return a real projected record and its stored relationships."""
        state = self.state()
        by_id = {node["id"]: node for node in state["nodes"]}
        node = by_id.get(node_id)
        if node is None:
            raise DemoNotFound("memory not found in the configured project and actor")
        related = []
        for link in state["links"]:
            if node_id not in (link["source"], link["target"]):
                continue
            other_id = link["target"] if link["source"] == node_id else link["source"]
            other = by_id.get(other_id)
            if other is not None:
                related.append({"id": other_id, "label": other["label"],
                                "category": other["category"], "relation": link["relation"]})
        return {"memory": node, "related": related}

    def get_activity(self) -> dict:
        # Episode entries survive restart. Operational entries describe this
        # process only and are explicitly marked as session activity.
        return {"entries": self.state()["timeline"]}

    def get_projects(self) -> dict:
        projects = []
        if self._head() is not None:
            projects.append({"id": self.project_id, "name": self.project_id,
                             "actor_id": self.actor_id})
        return {"projects": projects}

    def get_snapshots(self) -> dict:
        return {"snapshots": [dict(row, id=row["snapshot_id"],
                                    name=row["snapshot_id"], active=bool(row["current"]))
                              for row in self._query(_SNAPSHOTS)]}

    # -- memory creation ----------------------------------------------------

    def create_memory(self, text: str, *, task_id: str = "",
                      source_entity_id: Optional[str] = None) -> dict:
        """Store one new episodic memory and report what was committed."""

        from src.memory.encoding import EpisodeInput

        body = (text or "").strip()
        if not body:
            raise DemoError("memory text must not be empty")
        if len(body.encode("utf-8")) > 16_384:
            raise DemoError("memory text exceeds the accepted payload limit")

        with self._lock:
            head = self._head()
            if head is None:
                raise DemoError("no memory store exists yet; seed the demo first")
            members = {row["id"]: row for row in
                       snapshot_nodes(self.db, self.project_id, head)}
            sources = ()
            if source_entity_id:
                if source_entity_id not in members:
                    raise DemoError(f"unknown source entity: {source_entity_id}")
                sources = (self._source_ref(head, members, source_entity_id),)
            event_id = "memory-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
            request = EpisodeInput(
                self.scope, content.PRODUCER_ID, event_id, EventKind.USER_MESSAGE,
                OriginKind.USER_REPORTED, None, _now(),
                EventContext(task_id.strip() or None, content.ENVIRONMENT_ID, content.MODEL_ID,
                             content.COMPONENT_VERSIONS, None),
                body, sources,
            )
            view = capture_view(self.db, self.archive, scope=self.scope, expected_head=head)
            try:
                receipt = append_episode(self.db, self.archive, view=view, request=request)
            except EpisodeStoreError as exc:
                raise DemoError(f"memory was not stored ({exc.code.value})") from None
            self._log("memory", "New memory stored", "success",
                      event_key=receipt.event_key, sequence=receipt.sequence,
                      disposition=receipt.disposition.value)
            return {"event_key": receipt.event_key, "sequence": receipt.sequence,
                    "disposition": receipt.disposition.value,
                    "admitted_snapshot_id": receipt.admitted_snapshot_id,
                    "text": body}

    # -- associative recall -------------------------------------------------

    def recall(self, cue: str, goal: str = "") -> dict:
        """Run the accepted associative recall over the persisted ledger."""

        with self._lock:
            head = self._head()
            if head is None:
                raise DemoError("no memory store exists yet; seed the demo first")
            view = capture_view(self.db, self.archive, scope=self.scope, expected_head=head)
            query_context = EventContext(None, content.ENVIRONMENT_ID, content.MODEL_ID,
                                         content.COMPONENT_VERSIONS, None)
            try:
                stored = recall_from_store(self.db, self.archive, view=view, cue=cue or "",
                                           goal=goal or "", query_context=query_context,
                                           limits=RecallLimits())
            except RTARStoreError as exc:
                raise DemoError(f"recall failed ({exc.code.value})") from None
            result = stored.result
            payload = self._translate_recall(stored)
            self._log("recall", f"Recall '{cue or 'empty cue'}'", "info",
                      status=result.status.value, recalled=len(result.recalled),
                      seeds=len(result.seeds))
            payload.update({"status": result.status.value,
                            "gaps": [{"code": gap.code.value, "event_key": gap.event_key}
                                     for gap in result.gaps],
                            "trace": {
                                "visited": result.trace.visited_count,
                                "edges_scanned": result.trace.scanned_edges,
                                "evidence_refs": result.trace.returned_source_ref_count,
                                "exhausted": result.trace.exhausted,
                                "ambiguous": result.trace.ambiguous,
                                "marker": result.trace.marker.value,
                                "policy_version": result.trace.policy_version,
                            }})
            return payload

    def _translate_recall(self, stored) -> dict:
        """Map accepted recall output onto the explorer's node vocabulary.

        Retrieval paths come directly from RTAR. Evidence bindings are exposed
        separately from those paths: they justify the recalled record but are
        not necessarily the route that the algorithm traversed.
        """

        entity_keys = {row["entity_id"]: row["key"] for row in self._query(_ENTITIES)}
        observations = {row["key"]: row for row in self._query(_NODE_OBSERVATIONS)}
        link_observations = {row["key"]: row for row in self._query(_LINK_OBSERVATIONS)}
        relates = {row["relationship_id"]: row for row in self._query(_RELATES)}

        routes = []
        for item in stored.result.recalled:
            observation_ids = {}
            for step in item.path.steps:
                if step.witness is not None:
                    for endpoint in (step.from_node, step.to_node):
                        if endpoint.kind.value == "OBSERVATION":
                            observation_ids[endpoint.id] = step.witness.candidate.occurrence.occurrence_id

            def graph_id(endpoint):
                key = observation_ids.get(endpoint.id, endpoint.id)
                return f"{endpoint.kind.value.lower()}:{key}"

            routes.append({
                "route_type": "retrieval",
                "nodes": [graph_id(node) for node in item.path.nodes],
                "steps": [{"from": graph_id(step.from_node), "to": graph_id(step.to_node),
                           "kind": step.kind.value, "forward": step.forward,
                           "witness": self._witness(step.witness, entity_keys, observations,
                                                    link_observations, relates)}
                          for step in item.path.steps],
                "relation": item.relation,
                "context_relation": item.context_relation.value,
            })
            episode_id = f"episode:{item.episode.episode.event_key}"
            for source in item.evidence_refs:
                occurrence = source.candidate.occurrence
                evidence = source.candidate.evidence
                source_id = f"source:{evidence.revision_id}"
                nodes = [episode_id]
                steps = []
                if occurrence.kind.value in ("SNAP_NODE", "SNAP_LINK"):
                    observation_id = f"observation:{occurrence.occurrence_id}"
                    nodes.append(observation_id)
                    steps.append({"from": episode_id, "to": observation_id,
                                  "kind": "EPISODE_OBSERVATION",
                                  "witness": self._witness(source, entity_keys,
                                                          observations, link_observations, relates)})
                nodes.append(source_id)
                steps.append({"from": nodes[-2], "to": source_id,
                              "kind": "EPISODE_SOURCE" if len(nodes) == 2 else "OBSERVATION_SOURCE",
                              "witness": self._witness(source, entity_keys,
                                                      observations, link_observations, relates)})
                routes.append({"route_type": "evidence", "nodes": nodes, "steps": steps,
                               "relation": item.relation,
                               "context_relation": item.context_relation.value})

        seeds = []
        for candidate in stored.result.seeds:
            seeds.append({
                "episode": f"episode:{candidate.episode.episode.event_key}",
                "exact": candidate.exact,
                "reason": candidate.reason.value,
                "context_relation": candidate.context_relation.value,
                "lexical": f"{candidate.lexical_numerator}/{candidate.lexical_denominator}",
                "goal": f"{candidate.goal_numerator}/{candidate.goal_denominator}",
            })
        recalled = []
        for item in stored.result.recalled:
            episode = item.episode.episode
            recalled.append({
                "episode": f"episode:{episode.event_key}",
                "sequence": item.episode.sequence,
                "relation": item.relation,
                "context_relation": item.context_relation.value,
                "kind": episode.input.kind.value,
                "origin": episode.input.origin.value,
                "payload": episode.input.payload,
                "evidence": [self._source_wire(source) for source in item.evidence_refs],
                "path_nodes": [f"{node.kind.value.lower()}:{node.id}"
                               for node in item.path.nodes],
            })
        return {"seeds": seeds, "recalled": recalled, "routes": routes}

    def _witness(self, witness, entity_keys, observations, link_observations, relates):
        if witness is None:
            return None
        occurrence = witness.candidate.occurrence
        evidence = witness.candidate.evidence
        detail = {
            "occurrence_kind": occurrence.kind.value,
            "occurrence_id": occurrence.occurrence_id,
            "revision_id": evidence.revision_id,
            "source_sha256": evidence.source_sha256,
            "locator": evidence.locator_literal,
        }
        if occurrence.kind.value == "SNAP_NODE":
            record = observations.get(occurrence.occurrence_id)
            if record is not None:
                detail["entity_id"] = record["node_id"]
                detail["entity_key"] = entity_keys.get(record["node_id"])
                detail["source_file"] = record["source_file"]
                detail["source_location"] = record["source_location"]
        elif occurrence.kind.value == "SNAP_LINK":
            record = link_observations.get(occurrence.occurrence_id)
            if record is not None:
                relation = relates.get(record["relationship_id"])
                detail["relationship_id"] = record["relationship_id"]
                detail["relation"] = record["relation"]
                if relation is not None:
                    detail["entity_key"] = relation["source"]
        else:
            detail["source_file"] = None
        return detail

    @staticmethod
    def _source_wire(source) -> dict:
        candidate = source.candidate
        evidence = candidate.evidence
        occurrence = candidate.occurrence
        return {
            "snapshot_id": source.snapshot_id,
            "occurrence_kind": occurrence.kind.value,
            "occurrence_id": occurrence.occurrence_id,
            "revision_id": evidence.revision_id,
            "source_sha256": evidence.source_sha256,
            "locator": evidence.locator_literal,
        }

    # -- verification -------------------------------------------------------

    def _capture_policy(self, view) -> CapturePolicy:
        """Authorize capture of the archived bytes behind recorded test results."""

        bindings = []
        for stored in read_episodes(self.db, self.archive, view=view):
            episode = stored.episode
            if (episode.input.kind is EventKind.TEST_RESULT and
                    episode.input.origin is OriginKind.TOOL_REPORTED):
                for source in episode.input.source_refs:
                    bindings.append(CaptureBinding(self.scope, episode.event_key,
                                                   episode.record_digest, source))
        return CapturePolicy(self.scope, tuple(bindings))

    def verify(self, solution_id: str) -> dict:
        """Verify one recorded outcome through the accepted verification store."""

        with self._lock:
            head = self._head()
            if head is None:
                raise DemoError("no memory store exists yet; seed the demo first")
            spec = next((item for item in content.VERIFICATION_TARGETS
                         if item["solution_id"] == solution_id), None)
            if spec is None:
                raise DemoError(f"unknown verification target: {solution_id}")
            view = capture_view(self.db, self.archive, scope=self.scope, expected_head=head)
            target = VerificationTarget(self.scope, spec["solution_id"], spec["test_id"],
                                        spec["environment_id"], spec["component_versions"])
            policy = self._capture_policy(view)
            try:
                stored = verify_from_store(self.db, self.archive, view=view, target=target,
                                           cue="", goal="", capture_policy=policy)
            except VerificationStoreError as exc:
                raise DemoError(f"verification failed ({exc.code.value})") from None
            decision = stored.decision
            self._log("verify", f"Verified {spec['solution_id']}", "success",
                      verdict=decision.verdict.value, claim=decision.claim_status.value)
            return {
                "solution_id": spec["solution_id"],
                "test_id": spec["test_id"],
                "environment_id": spec["environment_id"],
                "component_versions": [list(pair) for pair in spec["component_versions"]],
                "outcome_entity": spec["outcome_entity"],
                "verdict": decision.verdict.value,
                "claim_status": decision.claim_status.value,
                "reasons": [reason.value for reason in decision.reasons],
                "independent_lineages": decision.independent_lineages,
                "assessed_event_keys": list(stored.assessed_event_keys),
                "capture_gaps": [gap.event_key for gap in stored.capture_gaps],
                "outcomes": [
                    {
                        "event_key": outcome.recorded.event_key,
                        "attempt_id": outcome.recorded.attempt_id,
                        "result": outcome.recorded.result.value,
                        "solution_id": outcome.recorded.solution_id,
                        "test_id": outcome.recorded.test_id,
                        "applicability": outcome.applicability.value,
                    }
                    for outcome in decision.outcomes
                ],
                "checks": [
                    {
                        "event_key": check.event_key,
                        "integrity": check.integrity.value,
                        "attribution": check.attribution.value,
                        "reasons": [reason.value for reason in check.reasons],
                        "excerpt_sha256": check.excerpt_sha256,
                    }
                    for check in decision.checks
                ],
                "policy_version": decision.policy_version,
            }

    def _verification_state(self) -> dict:
        """Run every registered verification target and summarise the outcomes.

        Cache only while both the ledger and the verified archived bytes agree.
        """

        with self._lock:
            head = self._head()
            episodes = self.db.execute(
                "MATCH (e:CFEpisode {project_id:$project,actor_id:$actor}) RETURN count(e) AS total",
                {"project": self.project_id, "actor": self.actor_id}).fetchall()[0]["total"]
            archive_state = []
            for source in self._query(_SOURCES):
                try:
                    raw = self.archive.read_bytes(source["archive_ref"], project_id=self.project_id)
                    archive_state.append((source["revision_id"], hashlib.sha256(raw).hexdigest()))
                except ArchiveError as exc:
                    archive_state.append((source["revision_id"], exc.code))
            cache_key = (head, episodes, tuple(archive_state))
            cached = self._verification_cache
            if cached is not None and cached[0] == cache_key:
                return cached[1]

        state: dict[str, Any] = {"targets": [], "entity_verdict": {}, "event_verdict": {}}
        for spec in content.VERIFICATION_TARGETS:
            try:
                report = self.verify(spec["solution_id"])
            except DemoError as exc:
                state["targets"].append({"solution_id": spec["solution_id"],
                                         "verdict": "UNAVAILABLE", "error": str(exc)})
                continue
            state["targets"].append(report)
            state["entity_verdict"][spec["outcome_entity"]] = report["verdict"]
            for outcome in report["outcomes"]:
                state["event_verdict"][outcome["event_key"]] = {
                    "result": outcome["result"],
                    "verdict": report["verdict"],
                    "solution_id": outcome["solution_id"],
                }
        with self._lock:
            self._verification_cache = (cache_key, state)
        return state

    # -- graph projection ---------------------------------------------------

    def state(self) -> dict:
        """Read the whole explorer state back out of Relate."""

        with self._lock:
            head = self._head()
            if head is None:
                return {"seeded": False, "nodes": [], "links": [], "stats": {},
                        "timeline": list(self._activity), "verifications": [],
                        "project": {"project_id": self.project_id, "actor_id": self.actor_id}}
            verification = self._verification_state()
            entities = self._query(_ENTITIES)
            sources = self._query(_SOURCES)
            episodes = self._query(_EPISODES)
            contexts = self._query(_CONTEXTS)
            snapshots = self._query(_SNAPSHOTS)
            node_observations = self._query(_NODE_OBSERVATIONS)
            link_observations = self._query(_LINK_OBSERVATIONS)
            relates = self._query(_RELATES)
            entity_evidence = self._query(_ENTITY_EVIDENCE)
            episode_source = self._query(_EPISODE_SOURCE)
            episode_context = self._query(_EPISODE_CONTEXT)
            episode_snapshot = self._query(_EPISODE_SNAPSHOT)
            observation_source = self._query(_OBSERVATION_SOURCE)
            observation_entity = self._query(_OBSERVATION_ENTITY)
            observation_origin = self._query(_OBSERVATION_ORIGIN)

            source_by_revision = {row["revision_id"]: row for row in sources}
            evidence_by_entity = {row["entity"]: row for row in entity_evidence}
            observations_by_entity = {row["observation"]: row for row in observation_entity}
            node_observation_by_entity = {
                row["node_id"]: row for row in node_observations
            }

            nodes: list[dict] = []
            links: list[dict] = []

            # Snapshot entities.
            for row in entities:
                evidence = evidence_by_entity.get(row["key"])
                source = source_by_revision.get(evidence["revision"]) if evidence else None
                category = "DOCUMENT"
                if source is not None:
                    folder = source["source_file"].split("/", 1)[0]
                    category = CATEGORY_BY_FOLDER.get(folder, "DOCUMENT")
                verdict = verification["entity_verdict"].get(row["entity_id"])
                color = PALETTE.get(category, PALETTE["DOCUMENT"])
                if category == "OUTCOME":
                    color = self._outcome_color(verdict)
                observation = node_observation_by_entity.get(row["entity_id"])
                nodes.append({
                    "id": f"entity:{row['key']}",
                    "label": row["label"],
                    "group": "entity",
                    "category": category,
                    "color": color,
                    "radius": 7.5,
                    "detail": {
                        "kind": "Snapshot entity",
                        "entity_id": row["entity_id"],
                        "category": category,
                        "source_file": source["source_file"] if source else None,
                        "source_location": evidence["source_location"] if evidence else None,
                        "source_sha256": source["sha256"] if source else None,
                        "archive_ref": source["archive_ref"] if source else None,
                        "archive_size": source["archive_size"] if source else None,
                        "observation_key": observation["key"] if observation else None,
                        "verification": verdict,
                    },
                })

            # Archived source revisions.
            for row in sources:
                nodes.append({
                    "id": f"source:{row['revision_id']}",
                    "label": row["source_file"].split("/")[-1],
                    "group": "source",
                    "category": "SOURCE",
                    "color": PALETTE["SOURCE"],
                    "radius": 5.0,
                    "detail": {
                        "kind": "Archived source revision",
                        "source_file": row["source_file"],
                        "sha256": row["sha256"],
                        "archive_ref": row["archive_ref"],
                        "archive_size": row["archive_size"],
                    },
                })

            # Snapshot observations.
            for row in node_observations:
                nodes.append({
                    "id": f"observation:{row['key']}",
                    "label": row["label"],
                    "group": "observation",
                    "category": "OBSERVATION",
                    "color": PALETTE["OBSERVATION"],
                    "radius": 3.6,
                    "detail": {
                        "kind": "Snapshot node observation",
                        "node_id": row["node_id"],
                        "source_file": row["source_file"],
                        "source_location": row["source_location"],
                        "source_sha256": row["source_sha256"],
                        "observed_snapshot_id": row["observed_snapshot_id"],
                    },
                })
            for row in link_observations:
                nodes.append({
                    "id": f"observation:{row['key']}",
                    "label": f"{row['relation']} relation",
                    "group": "observation",
                    "category": "OBSERVATION",
                    "color": PALETTE["OBSERVATION"],
                    "radius": 3.2,
                    "detail": {
                        "kind": "Snapshot link observation",
                        "relationship_id": row["relationship_id"],
                        "relation": row["relation"],
                        "source_id": row["source_id"],
                        "target_id": row["target_id"],
                        "source_file": row["source_file"],
                        "source_location": row["source_location"],
                        "observed_snapshot_id": row["observed_snapshot_id"],
                    },
                })

            # Episodes.
            for row in episodes:
                try:
                    payload = json.loads(row["input_json"])
                except (TypeError, ValueError):
                    payload = {}
                kind = payload.get("kind", "UNKNOWN")
                origin = payload.get("origin", "UNKNOWN")
                for source_ref in payload.get("source_refs", []):
                    occurrence = source_ref["candidate"]["occurrence"]
                    if occurrence["kind"] in ("SNAP_NODE", "SNAP_LINK"):
                        links.append({
                            "source": f"episode:{row['key']}",
                            "target": f"observation:{occurrence['occurrence_id']}",
                            "kind": "EPISODE_OBSERVATION", "label": "evidence binding",
                            "relation": "source reference (derived)", "confidence": None,
                        })
                verdict = verification["event_verdict"].get(row["key"])
                category = "EPISODE"
                color = PALETTE["EPISODE"]
                if verdict is not None:
                    if verdict["result"] == "PASS" and verdict["verdict"] == VerificationVerdict.REUSE.value:
                        category, color = "OUTCOME", PALETTE["OUTCOME"]
                    elif verdict["result"] == "FAIL":
                        category, color = "FAILURE", PALETTE["FAILURE"]
                    else:
                        category, color = "UNCERTAIN", PALETTE["UNCERTAIN"]
                nodes.append({
                    "id": f"episode:{row['key']}",
                    "label": payload.get("payload", "")[:64] or row["event_id"],
                    "group": "episode",
                    "category": category,
                    "color": color,
                    "radius": 6.2,
                    "detail": {
                        "kind": "Episodic memory",
                        "observed_at": payload.get("observed_at"),
                        "event_kind": kind,
                        "origin": origin,
                        "sequence": row["sequence"],
                        "event_id": row["event_id"],
                        "producer_id": row["producer_id"],
                        "admitted_snapshot_id": row["admitted_snapshot_id"],
                        "content_hash": row["content_hash"],
                        "context_key": row["context_key"],
                        "payload": payload.get("payload"),
                        "verification": verdict,
                    },
                })

            # Event contexts.
            for row in contexts:
                try:
                    context = json.loads(row["context_json"])
                except (TypeError, ValueError):
                    context = {}
                nodes.append({
                    "id": f"context:{row['key']}",
                    "label": context.get("task_id") or "event context",
                    "group": "context",
                    "category": "CONTEXT",
                    "color": PALETTE["CONTEXT"],
                    "radius": 4.4,
                    "detail": {
                        "kind": "Event context",
                        "task_id": context.get("task_id"),
                        "environment_id": context.get("environment_id"),
                        "model_id": context.get("model_id"),
                        "component_versions": context.get("component_versions"),
                    },
                })

            # Snapshots.
            for row in snapshots:
                nodes.append({
                    "id": f"snapshot:{row['snapshot_id']}",
                    "label": row["snapshot_id"],
                    "group": "snapshot",
                    "category": "SNAPSHOT",
                    "color": PALETTE["SNAPSHOT"],
                    "radius": 5.4,
                    "detail": {
                        "kind": "Extraction snapshot",
                        "snapshot_id": row["snapshot_id"],
                        "sequence": row["sequence"],
                        "current": row["current"],
                        "committed_at": row["committed_at"],
                        "node_count": row["node_count"],
                        "link_count": row["link_count"],
                        "source_revision_count": row["source_revision_count"],
                    },
                })

            # Stored relationships.
            for row in relates:
                links.append({
                    "source": f"entity:{row['source']}",
                    "target": f"entity:{row['target']}",
                    "kind": "RELATES",
                    "label": row["relation"],
                    "relation": row["relation"],
                    "confidence": row["confidence"],
                })
            for row in entity_evidence:
                links.append({
                    "source": f"entity:{row['entity']}",
                    "target": f"source:{row['revision']}",
                    "kind": "EVIDENCE",
                    "label": "observed at",
                    "relation": "CF_EVIDENCE",
                    "confidence": None,
                })
            for row in episode_source:
                links.append({
                    "source": f"episode:{row['episode']}",
                    "target": f"source:{row['revision']}",
                    "kind": "EPISODE_SOURCE",
                    "label": "binds evidence",
                    "relation": "CF_EVENT_SOURCE",
                    "confidence": None,
                })
            for row in episode_context:
                links.append({
                    "source": f"episode:{row['episode']}",
                    "target": f"context:{row['context']}",
                    "kind": "EPISODE_CONTEXT",
                    "label": "context",
                    "relation": "CF_EVENT_CONTEXT",
                    "confidence": None,
                })
            for row in episode_snapshot:
                links.append({
                    "source": f"episode:{row['episode']}",
                    "target": f"snapshot:{row['snapshot']}",
                    "kind": "EPISODE_ADMITTED",
                    "label": "admitted in",
                    "relation": "CF_EVENT_ADMITTED",
                    "confidence": None,
                })
            for row in observation_source:
                links.append({
                    "source": f"observation:{row['observation']}",
                    "target": f"source:{row['revision']}",
                    "kind": "OBSERVATION_SOURCE",
                    "label": "archived at",
                    "relation": "CF_OBS_SOURCE",
                    "confidence": None,
                })
            for row in observation_entity:
                links.append({
                    "source": f"observation:{row['observation']}",
                    "target": f"entity:{row['entity']}",
                    "kind": "OBSERVATION_ENTITY",
                    "label": "observes",
                    "relation": "CF_OBS_ENTITY",
                    "confidence": None,
                })

            stats = {
                "nodes": len(nodes),
                "links": len(links),
                "entities": len(entities),
                "episodes": len(episodes),
                "sources": len(sources),
                "contexts": len(contexts),
                "snapshots": len(snapshots),
                "observations": len(node_observations) + len(link_observations),
                "archived_bytes": sum(row["archive_size"] or 0 for row in sources),
                "head": head,
            }
            return {
                "seeded": True,
                "project": {"project_id": self.project_id, "actor_id": self.actor_id},
                "head": head,
                "nodes": nodes,
                "links": links,
                "stats": stats,
                "verifications": verification["targets"],
                "timeline": self._timeline(episodes),
                "suggestions": list(content.SUGGESTED_QUERIES),
            }

    @staticmethod
    def _outcome_color(verdict: Optional[str]) -> str:
        if verdict == VerificationVerdict.REUSE.value:
            return PALETTE["OUTCOME"]
        if verdict == VerificationVerdict.REJECT.value:
            return PALETTE["FAILURE"]
        return PALETTE["UNCERTAIN"]

    def _timeline(self, episodes: Iterable[dict]) -> list[dict]:
        entries = []
        for row in episodes:
            try:
                payload = json.loads(row["input_json"])
            except (TypeError, ValueError):
                payload = {}
            entries.append({
                "at": payload.get("observed_at"),
                "kind": "episode",
                "level": "info",
                "message": payload.get("payload", "")[:120],
                "persistence": "ledger",
                "detail": {"sequence": row["sequence"], "event_kind": payload.get("kind"),
                           "origin": payload.get("origin")},
            })
        entries.extend(dict(entry, persistence="session") for entry in self._activity)
        entries.sort(key=lambda entry: str(entry.get("at") or ""))
        return entries[-120:]
