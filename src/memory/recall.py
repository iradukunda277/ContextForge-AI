"""Bounded, pure associative traversal over earlier prepared episodes."""

from __future__ import annotations

import hashlib
import json
from collections import deque
from dataclasses import dataclass
from enum import Enum

from .encoding import EventSource
from .recognition import (
    POLICY_VERSION, ContextRelation, RecallEpisode, RecallRequest,
    RecognitionCandidate, RecognitionMarker, compare_context, eligible_records,
    _id, _fail, _recognize, RTARErrorCode,
)
from .working_contracts import OccurrenceKind


class NodeKind(str, Enum):
    EPISODE = "EPISODE"
    SOURCE = "SOURCE"
    CONTEXT = "CONTEXT"
    OBSERVATION = "OBSERVATION"


class EdgeKind(str, Enum):
    EPISODE_CONTEXT = "EPISODE_CONTEXT"
    EPISODE_SOURCE = "EPISODE_SOURCE"
    EPISODE_OBSERVATION = "EPISODE_OBSERVATION"
    OBSERVATION_SOURCE = "OBSERVATION_SOURCE"


class RecallStatus(str, Enum):
    OK = "OK"
    NO_EVIDENCE = "NO_EVIDENCE"
    AMBIGUOUS = "AMBIGUOUS"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"


class GapCode(str, Enum):
    MISSING_SOURCE = "MISSING_SOURCE"
    CONTEXT_UNKNOWN = "CONTEXT_UNKNOWN"
    AMBIGUITY = "AMBIGUITY"
    FEATURES_TRUNCATED = "FEATURES_TRUNCATED"
    EVIDENCE_LIMIT = "EVIDENCE_LIMIT"


@dataclass(frozen=True, slots=True)
class NodeRef:
    kind: NodeKind
    id: str

    def __post_init__(self) -> None:
        if not isinstance(self.kind, NodeKind):
            _fail(RTARErrorCode.INVALID_INPUT)
        _id(self.id)


@dataclass(frozen=True, slots=True)
class PathStep:
    kind: EdgeKind
    from_node: NodeRef
    to_node: NodeRef
    witness: EventSource | None
    forward: bool


@dataclass(frozen=True, slots=True)
class RecallPath:
    nodes: tuple[NodeRef, ...]
    steps: tuple[PathStep, ...]


@dataclass(frozen=True, slots=True)
class RecalledEpisode:
    episode: RecallEpisode
    path: RecallPath
    evidence_refs: tuple[EventSource, ...]
    context_relation: ContextRelation
    relation: str


@dataclass(frozen=True, slots=True)
class RecallGap:
    code: GapCode
    event_key: str | None


@dataclass(frozen=True, slots=True)
class SeedTrace:
    event_key: str
    exact: bool
    lexical_numerator: int
    lexical_denominator: int
    goal_numerator: int
    goal_denominator: int


@dataclass(frozen=True, slots=True)
class RecallTrace:
    seed_ids: tuple[str, ...]
    seed_scores: tuple[SeedTrace, ...]
    visited_count: int
    scanned_edges: int
    path_ids: tuple[tuple[str, ...], ...]
    returned_source_ref_count: int
    exhausted: bool
    ambiguous: bool
    marker: RecognitionMarker
    context_edges: tuple[tuple[NodeRef, NodeRef], ...]
    policy_version: str = POLICY_VERSION


@dataclass(frozen=True, slots=True)
class RecallResult:
    status: RecallStatus
    seeds: tuple[RecognitionCandidate, ...]
    recalled: tuple[RecalledEpisode, ...]
    paths: tuple[RecallPath, ...]
    evidence_refs: tuple[EventSource, ...]
    gaps: tuple[RecallGap, ...]
    ambiguous: bool
    trace: RecallTrace


@dataclass(frozen=True, slots=True)
class _Neighbor:
    node: NodeRef
    kind: EdgeKind
    witness: EventSource | None
    forward: bool


def _source_key(source: EventSource | None) -> str:
    if source is None:
        return ""
    candidate = source.candidate
    occurrence, evidence = candidate.occurrence, candidate.evidence
    wire = {"candidate": {
        "evidence": {"end": evidence.end, "locator_kind": evidence.locator_kind.value,
                     "locator_literal": evidence.locator_literal,
                     "project_id": evidence.project_id, "revision_id": evidence.revision_id,
                     "source_sha256": evidence.source_sha256, "start": evidence.start},
        "occurrence": {"kind": occurrence.kind.value,
                       "occurrence_id": occurrence.occurrence_id,
                       "project_id": occurrence.project_id},
    }, "snapshot_id": source.snapshot_id}
    return json.dumps(wire, ensure_ascii=True, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)


def _observation_id(kind: OccurrenceKind, occurrence_id: str) -> str:
    wire = json.dumps(["rtar-observation/v1", kind.value, occurrence_id],
                      ensure_ascii=True, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")
    return hashlib.sha256(wire).hexdigest()


def _adjacency(records: tuple[RecallEpisode, ...]) -> tuple[
    dict[NodeRef, tuple[_Neighbor, ...]], dict[NodeRef, frozenset[NodeRef]]
]:
    edges: dict[NodeRef, set[_Neighbor]] = {}

    def connect(left: NodeRef, right: NodeRef, kind: EdgeKind,
                witness: EventSource | None) -> None:
        edges.setdefault(left, set()).add(_Neighbor(right, kind, witness, True))
        edges.setdefault(right, set()).add(_Neighbor(left, kind, witness, False))

    for record in records:
        episode = record.episode
        node = NodeRef(NodeKind.EPISODE, episode.event_key)
        # Context association is intentionally absent from traversable adjacency.
        for source in episode.input.source_refs:
            occurrence = source.candidate.occurrence
            revision = source.candidate.evidence.revision_id
            source_node = NodeRef(NodeKind.SOURCE, revision)
            connect(node, source_node, EdgeKind.EPISODE_SOURCE, source)
            if occurrence.kind in (OccurrenceKind.SNAP_NODE, OccurrenceKind.SNAP_LINK):
                observation = NodeRef(NodeKind.OBSERVATION,
                                      _observation_id(occurrence.kind, occurrence.occurrence_id))
                connect(node, observation, EdgeKind.EPISODE_OBSERVATION, source)
                connect(observation, source_node, EdgeKind.OBSERVATION_SOURCE, source)
    adjacent = {
        node: tuple(sorted(neighbors, key=lambda edge: (
            edge.kind.value, edge.node.kind.value, edge.node.id,
            _source_key(edge.witness), not edge.forward)))
        for node, neighbors in edges.items()
    }
    # Built once with the projection; the traversal can test whether any
    # unvisited neighbor remains without examining uncapped adjacency entries.
    neighbor_nodes = {node: frozenset(edge.node for edge in neighbors)
                      for node, neighbors in edges.items()}
    return adjacent, neighbor_nodes


def _incompatible_same_content(recalled: tuple[RecalledEpisode, ...]) -> bool:
    by_content: dict[str, list[RecalledEpisode]] = {}
    for item in recalled:
        by_content.setdefault(item.episode.episode.content_hash, []).append(item)
    for group in by_content.values():
        if len(group) < 2:
            continue
        contexts = [item.episode.episode.input.context for item in group]
        if any(compare_context(left, right) is ContextRelation.MISMATCH
               for index, left in enumerate(contexts) for right in contexts[index + 1:]):
            if sum(item.context_relation is ContextRelation.MATCH for item in group) != 1:
                return True
    return False


def recall(request: RecallRequest, episodes: tuple[RecallEpisode, ...]) -> RecallResult:
    """Recognize seeds, then walk only exact earlier source/observation bindings."""
    records = eligible_records(request, episodes)
    recognition = _recognize(request, records)
    if request.new_event is not None:
        records = tuple(item for item in records
                        if item.episode.event_key != request.new_event.event_key)
    by_key = {item.episode.event_key: item for item in records}
    adjacent, neighbor_nodes = _adjacency(records)
    limits = request.limits
    paths: dict[NodeRef, RecallPath] = {}
    visited_nodes: set[NodeRef] = set()
    origin: dict[NodeRef, int] = {}
    queue: deque[tuple[NodeRef, int]] = deque()
    exhausted = False
    active_seeds: list[RecognitionCandidate] = []
    for index, candidate in enumerate(recognition.seeds):
        node = NodeRef(NodeKind.EPISODE, candidate.episode.episode.event_key)
        if len(paths) >= limits.visited:
            exhausted = True
            break
        paths[node] = RecallPath((node,), ())
        visited_nodes.add(node)
        origin[node] = index
        queue.append((node, 0))
        active_seeds.append(candidate)

    scanned = 0
    max_depth = limits.depth * limits.rounds
    while queue and not exhausted:
        node, depth = queue.popleft()
        neighbors = adjacent.get(node, ())
        position = 0
        while position < len(neighbors):
            if scanned == limits.max_edges_scanned:
                if len(neighbor_nodes[node]) > len(neighbor_nodes[node] & visited_nodes):
                    exhausted = True
                break
            edge = neighbors[position]
            position += 1
            scanned += 1
            if edge.node in paths:
                continue
            if depth >= max_depth or len(paths) >= limits.visited:
                exhausted = True
                break
            previous = paths[node]
            step = PathStep(edge.kind, node, edge.node, edge.witness, edge.forward)
            paths[edge.node] = RecallPath(previous.nodes + (edge.node,),
                                          previous.steps + (step,))
            visited_nodes.add(edge.node)
            origin[edge.node] = origin[node]
            queue.append((edge.node, depth + 1))

    seeds_by_key = {candidate.episode.episode.event_key: index
                    for index, candidate in enumerate(active_seeds)}
    selected_nodes = [node for node in paths if node.kind is NodeKind.EPISODE]
    selected_nodes.sort(key=lambda node: (
        0 if node.id in seeds_by_key else 1,
        seeds_by_key.get(node.id, 0) if node.id in seeds_by_key else len(paths[node].steps),
        0 if node.id in seeds_by_key else origin[node], node.id))

    evidence: list[EventSource] = []
    seen_sources: set[str] = set()
    recalled: list[RecalledEpisode] = []
    gaps: list[RecallGap] = []
    for node in selected_nodes:
        record = by_key[node.id]
        own_refs: list[EventSource] = []
        if not record.episode.input.source_refs:
            gaps.append(RecallGap(GapCode.MISSING_SOURCE, node.id))
        relation = compare_context(request.query_context, record.episode.input.context)
        if relation is ContextRelation.UNKNOWN:
            gaps.append(RecallGap(GapCode.CONTEXT_UNKNOWN, node.id))
        if record.episode.features_truncated:
            gaps.append(RecallGap(GapCode.FEATURES_TRUNCATED, node.id))
        for source in record.episode.input.source_refs:
            key = _source_key(source)
            if key not in seen_sources:
                if len(evidence) == limits.evidence:
                    exhausted = True
                    if RecallGap(GapCode.EVIDENCE_LIMIT, None) not in gaps:
                        gaps.append(RecallGap(GapCode.EVIDENCE_LIMIT, None))
                    continue
                evidence.append(source)
                seen_sources.add(key)
            own_refs.append(source)
        recalled.append(RecalledEpisode(record, paths[node], tuple(own_refs), relation,
                                        "SEED" if node.id in seeds_by_key else "ASSOCIATED"))
    recalled_tuple = tuple(recalled)
    ambiguous = (recognition.top_ambiguous or recognition.budget_ambiguous
                 or _incompatible_same_content(recalled_tuple))
    if ambiguous:
        gaps.append(RecallGap(GapCode.AMBIGUITY, None))
    status = (RecallStatus.BUDGET_EXHAUSTED if exhausted else
              RecallStatus.AMBIGUOUS if ambiguous else
              RecallStatus.NO_EVIDENCE if not evidence else RecallStatus.OK)
    seed_scores = tuple(SeedTrace(
        item.episode.episode.event_key, item.exact, item.lexical_numerator,
        item.lexical_denominator, item.goal_numerator, item.goal_denominator)
        for item in active_seeds)
    trace = RecallTrace(
        tuple(item.event_key for item in seed_scores), seed_scores, len(paths), scanned,
        tuple(tuple(node.id for node in item.path.nodes) for item in recalled_tuple),
        len(evidence), exhausted, ambiguous, recognition.marker,
        tuple((NodeRef(NodeKind.EPISODE, item.episode.episode.event_key),
               NodeRef(NodeKind.CONTEXT, item.episode.episode.context_key))
              for item in recalled_tuple))
    return RecallResult(status, tuple(active_seeds), recalled_tuple,
                        tuple(item.path for item in recalled_tuple), tuple(evidence),
                        tuple(gaps), ambiguous, trace)
