"""Validated, project-scoped import of Graphify JSON into Relate.

The adapter deliberately keeps Graphify as a provisional extraction source.
It validates the complete batch before opening a write transaction and stores
source revisions and relationship history rather than replacing evidence.
"""

from __future__ import annotations

import hashlib
import json
import re

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Optional


class ImportValidationError(ValueError):
    """Raised when an extraction cannot be safely admitted to Relate."""


@dataclass(frozen=True)
class SourceRevision:
    source_file: str
    source_location: str
    sha256: str
    revision_id: str


@dataclass(frozen=True)
class PreparedNode:
    node_id: str
    label: str
    node_key: str
    source: SourceRevision


@dataclass(frozen=True)
class PreparedLink:
    relationship_id: str
    source_id: str
    target_id: str
    source_key: str
    target_key: str
    edge_key: str
    relation: str
    source: SourceRevision
    confidence: Optional[str]
    confidence_score: Optional[float]
    context: Optional[str]
    weight: Optional[float]


@dataclass(frozen=True)
class PreparedImport:
    project_id: str
    snapshot_id: str
    graphify_version: str
    snapshot_key: str
    nodes: tuple[PreparedNode, ...]
    links: tuple[PreparedLink, ...]


@dataclass(frozen=True)
class ImportResult:
    project_id: str
    snapshot_id: str
    node_count: int
    link_count: int
    source_revision_count: int


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_LOCATOR = re.compile(r"^L[0-9]+(?:-L[0-9]+)?(?::.*)?$")
_LOCATOR_RANGE = re.compile(r"^L([0-9]+)(?:-L([0-9]+))?(?::.*)?$")


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ImportValidationError(f"{field} must be a non-empty string")
    return value.strip()


def _key(*parts: str) -> str:
    material = "\x1f".join(parts).encode("utf-8")
    return hashlib.sha256(material).hexdigest()


def _safe_source_path(source_root: Path, source_file: str) -> Path:
    normalized = source_file.replace("\\", "/")
    relative = PurePosixPath(normalized)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ImportValidationError(
            f"source_file must be relative to source_root: {source_file!r}"
        )

    root = source_root.expanduser().resolve()
    candidate = (root / Path(*relative.parts)).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ImportValidationError(
            f"source_file escapes source_root: {source_file!r}"
        ) from exc
    if not candidate.is_file():
        raise ImportValidationError(f"source file does not exist: {source_file}")
    return candidate


def observe_text_source(path: Path) -> tuple[str, int]:
    """Hash source bytes and count physical lines from one binary observation.

    Returns the SHA-256 hex digest and the physical line count. Lines may use
    LF or CRLF endings; a bare CR or invalid UTF-8 is rejected under the
    initial text policy. Bytes are never normalized or re-encoded.
    """

    digest = hashlib.sha256()
    line_count = 0

    try:
        with path.open("rb") as stream:
            for raw_line in stream:
                digest.update(raw_line)

                if raw_line.endswith(b"\r\n"):
                    body = raw_line[:-2]
                elif raw_line.endswith(b"\n"):
                    body = raw_line[:-1]
                else:
                    body = raw_line

                if b"\r" in body:
                    raise ImportValidationError(
                        f"unsupported bare CR in text source: {path.name}"
                    )

                body.decode("utf-8", errors="strict")
                line_count += 1

    except (OSError, UnicodeDecodeError) as exc:
        raise ImportValidationError(
            f"source read or encoding failure: {path.name}"
        ) from exc

    return digest.hexdigest(), line_count


def _locator_bounds(source_location: str, source_file: str) -> tuple[int, int]:
    """Extract the inclusive line range of a grammar-checked locator."""

    match = _LOCATOR_RANGE.fullmatch(source_location)
    if match is None:
        raise ImportValidationError(
            f"source_location must use a line locator (for example L3): {source_location!r}"
        )
    start_text = match.group(1)
    end_text = match.group(2) if match.group(2) is not None else start_text
    try:
        start_line = int(start_text)
        end_line = int(end_text)
    except ValueError as exc:
        raise ImportValidationError(
            f"source_location line number is unusable for {source_file}: {source_location!r}"
        ) from exc
    if start_line < 1:
        raise ImportValidationError(
            f"source_location line numbers start at 1 for {source_file}: {source_location!r}"
        )
    if end_line < start_line:
        raise ImportValidationError(
            f"source_location range is reversed for {source_file}: {source_location!r}"
        )
    return start_line, end_line


def _source_revision(
    record: Mapping[str, Any],
    *,
    source_root: Path,
    expected_hashes: Mapping[str, str],
    observations: dict[Path, tuple[str, int]],
) -> SourceRevision:
    source_file = _text(record.get("source_file"), "source_file")
    source_location = _text(record.get("source_location"), "source_location")
    if not _LOCATOR.fullmatch(source_location):
        raise ImportValidationError(
            f"source_location must use a line locator (for example L3): {source_location!r}"
        )
    start_line, end_line = _locator_bounds(source_location, source_file)

    source_path = _safe_source_path(source_root, source_file)
    observation = observations.get(source_path)
    if observation is None:
        observation = observe_text_source(source_path)
        observations[source_path] = observation
    actual_hash, line_count = observation

    if end_line > line_count:
        raise ImportValidationError(
            f"source_location exceeds the {line_count} observed line(s) of "
            f"{source_file}: {source_location!r}"
        )

    expected = expected_hashes.get(source_file)
    declared = record.get("source_sha256")
    for label, value in (("expected", expected), ("declared", declared)):
        if value is not None:
            if not isinstance(value, str) or not _SHA256.fullmatch(value.lower()):
                raise ImportValidationError(f"{label} SHA-256 is invalid for {source_file}")
            if value.lower() != actual_hash:
                raise ImportValidationError(
                    f"{label} SHA-256 mismatch for {source_file}: {value} != {actual_hash}"
                )

    revision_id = _key("source-revision", source_file, actual_hash)
    return SourceRevision(source_file, source_location, actual_hash, revision_id)


def _graphify_version(payload: Mapping[str, Any]) -> str:
    graph = payload.get("graph")
    if not isinstance(graph, Mapping):
        return "unknown"
    value = graph.get("graphify_version", "unknown")
    return value if isinstance(value, str) and value else "unknown"


def prepare_import(
    payload: Mapping[str, Any],
    *,
    project_id: str,
    snapshot_id: str,
    source_root: Path,
    expected_hashes: Optional[Mapping[str, str]] = None,
) -> PreparedImport:
    """Validate and enrich a Graphify export without changing a database."""

    project_id = _text(project_id, "project_id")
    snapshot_id = _text(snapshot_id, "snapshot_id")
    if not isinstance(payload, Mapping):
        raise ImportValidationError("Graphify export must be a JSON object")

    raw_nodes = payload.get("nodes")
    raw_links = payload.get("links")
    if not isinstance(raw_nodes, list) or not isinstance(raw_links, list):
        raise ImportValidationError("Graphify export must contain nodes and links lists")

    hashes = expected_hashes or {}
    observations: dict[Path, tuple[str, int]] = {}
    node_ids: set[str] = set()
    nodes: list[PreparedNode] = []
    for raw in raw_nodes:
        if not isinstance(raw, Mapping):
            raise ImportValidationError("each node must be an object")
        node_id = _text(raw.get("id"), "node.id")
        if node_id in node_ids:
            raise ImportValidationError(f"duplicate node id: {node_id}")
        node_ids.add(node_id)
        label = _text(raw.get("label"), f"node[{node_id}].label")
        nodes.append(
            PreparedNode(
                node_id=node_id,
                label=label,
                node_key=_key("entity", project_id, node_id),
                source=_source_revision(
                    raw,
                    source_root=source_root,
                    expected_hashes=hashes,
                    observations=observations,
                ),
            )
        )

    link_ids: set[str] = set()
    links: list[PreparedLink] = []
    for index, raw in enumerate(raw_links):
        if not isinstance(raw, Mapping):
            raise ImportValidationError(f"link[{index}] must be an object")
        source_id = _text(raw.get("source"), f"link[{index}].source")
        target_id = _text(raw.get("target"), f"link[{index}].target")
        if source_id not in node_ids or target_id not in node_ids:
            raise ImportValidationError(
                f"link[{index}] has missing endpoint: {source_id!r} -> {target_id!r}"
            )
        relation = _text(raw.get("relation"), f"link[{index}].relation")
        source = _source_revision(
            raw,
            source_root=source_root,
            expected_hashes=hashes,
            observations=observations,
        )
        supplied_id = raw.get("id")
        relationship_id = (
            _text(supplied_id, f"link[{index}].id")
            if supplied_id is not None
            else _key(
                "relationship",
                source_id,
                target_id,
                relation,
                source.source_file,
                source.source_location,
            )
        )
        if relationship_id in link_ids:
            raise ImportValidationError(f"duplicate relationship id: {relationship_id}")
        link_ids.add(relationship_id)

        score = raw.get("confidence_score")
        if score is not None and (isinstance(score, bool) or not isinstance(score, (int, float))):
            raise ImportValidationError(
                f"link[{index}].confidence_score must be numeric when present"
            )
        weight = raw.get("weight")
        if weight is not None and (isinstance(weight, bool) or not isinstance(weight, (int, float))):
            raise ImportValidationError(
                f"link[{index}].weight must be numeric when present"
            )
        confidence = raw.get("confidence")
        if confidence is not None:
            confidence = _text(confidence, f"link[{index}].confidence")
        context = raw.get("context")
        if context is not None:
            context = _text(context, f"link[{index}].context")

        links.append(
            PreparedLink(
                relationship_id=relationship_id,
                source_id=source_id,
                target_id=target_id,
                source_key=_key("entity", project_id, source_id),
                target_key=_key("entity", project_id, target_id),
                edge_key=_key(
                    "edge", project_id, relationship_id, source.revision_id
                ),
                relation=relation,
                source=source,
                confidence=confidence,
                confidence_score=float(score) if score is not None else None,
                context=context,
                weight=float(weight) if weight is not None else None,
            )
        )

    return PreparedImport(
        project_id=project_id,
        snapshot_id=snapshot_id,
        graphify_version=_graphify_version(payload),
        snapshot_key=_key("snapshot", project_id, snapshot_id),
        nodes=tuple(nodes),
        links=tuple(links),
    )


def load_export(path: Path) -> Mapping[str, Any]:
    """Load a Graphify JSON export; validation happens in ``prepare_import``."""

    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ImportValidationError(f"cannot read Graphify export {path}: {exc}") from exc
    if not isinstance(value, Mapping):
        raise ImportValidationError("Graphify export must be a JSON object")
    return value


def import_graph(
    db: Any,
    payload: Mapping[str, Any] | Path,
    *,
    project_id: str,
    snapshot_id: str,
    source_root: Path,
    expected_hashes: Optional[Mapping[str, str]] = None,
    fail_after: Optional[int] = None,
) -> ImportResult:
    """Validate then atomically import one complete Graphify snapshot."""

    if isinstance(payload, Path):
        payload = load_export(payload)
    prepared = prepare_import(
        payload,
        project_id=project_id,
        snapshot_id=snapshot_id,
        source_root=source_root,
        expected_hashes=expected_hashes,
    )

    if fail_after is not None and (not isinstance(fail_after, int) or fail_after < 1):
        raise ValueError("fail_after must be a positive integer or None")

    previous_autocommit = db.autocommit
    db.autocommit = False
    writes = 0

    def execute(query: str, params: Mapping[str, Any]) -> None:
        nonlocal writes
        db.execute(query, dict(params))
        writes += 1
        if fail_after is not None and writes >= fail_after:
            raise RuntimeError("injected import failure")

    try:
        params = {"project_id": prepared.project_id}
        execute(
            "MATCH (n:CFEntity {project_id: $project_id}) "
            "SET n.current = false",
            params,
        )
        execute(
            "MATCH ()-[r:CF_RELATES {project_id: $project_id}]->() "
            "SET r.active = false",
            params,
        )
        execute(
            "MATCH ()-[r:CF_EVIDENCE {project_id: $project_id}]->() "
            "SET r.active = false",
            params,
        )
        execute(
            "MATCH (s:CFExtractionSnapshot {project_id: $project_id}) "
            "SET s.current = false",
            params,
        )
        execute(
            "MERGE (s:CFExtractionSnapshot {key: $snapshot_key}) "
            "SET s.project_id = $project_id, s.snapshot_id = $snapshot_id, "
            "s.graphify_version = $graphify_version, s.current = true",
            {
                **params,
                "snapshot_key": prepared.snapshot_key,
                "snapshot_id": prepared.snapshot_id,
                "graphify_version": prepared.graphify_version,
            },
        )

        sources: dict[str, SourceRevision] = {}
        for node in prepared.nodes:
            sources[node.source.revision_id] = node.source
        for link in prepared.links:
            sources[link.source.revision_id] = link.source

        for source in sources.values():
            execute(
                "MERGE (s:CFSourceRevision {key: $source_key}) "
                "SET s.project_id = $project_id, s.source_file = $source_file, "
                "s.sha256 = $sha256, s.revision_id = $revision_id",
                {
                    **params,
                    "source_key": _key(
                        "source", prepared.project_id, source.revision_id
                    ),
                    "source_file": source.source_file,
                    "sha256": source.sha256,
                    "revision_id": source.revision_id,
                },
            )

        for node in prepared.nodes:
            source_key = _key("source", prepared.project_id, node.source.revision_id)
            execute(
                "MERGE (n:CFEntity {key: $node_key}) "
                "SET n.project_id = $project_id, n.entity_id = $entity_id, "
                "n.label = $label, n.current = true, n.current_snapshot = $snapshot_id "
                "WITH n "
                "MATCH (s:CFSourceRevision {key: $source_key}) "
                "MERGE (n)-[p:CF_EVIDENCE {key: $evidence_key}]->(s) "
                "SET p.project_id = $project_id, p.snapshot_id = $snapshot_id, "
                "p.source_location = $source_location, p.active = true",
                {
                    **params,
                    "node_key": node.node_key,
                    "entity_id": node.node_id,
                    "label": node.label,
                    "snapshot_id": prepared.snapshot_id,
                    "source_key": source_key,
                    "evidence_key": _key(
                        "evidence", prepared.project_id, node.node_key, source_key
                    ),
                    "source_location": node.source.source_location,
                },
            )

        for link in prepared.links:
            execute(
                "MATCH (a:CFEntity {key: $source_key}) "
                "MATCH (b:CFEntity {key: $target_key}) "
                "MERGE (a)-[r:CF_RELATES {key: $edge_key}]->(b) "
                "SET r.project_id = $project_id, r.relationship_id = $relationship_id, "
                "r.relation = $relation, r.snapshot_id = $snapshot_id, "
                "r.source_revision_id = $source_revision_id, "
                "r.source_file = $source_file, r.source_location = $source_location, "
                "r.confidence = $confidence, r.confidence_score = $confidence_score, "
                "r.context = $context, r.weight = $weight, r.active = true",
                {
                    **params,
                    "source_key": link.source_key,
                    "target_key": link.target_key,
                    "edge_key": link.edge_key,
                    "relationship_id": link.relationship_id,
                    "relation": link.relation,
                    "snapshot_id": prepared.snapshot_id,
                    "source_revision_id": link.source.revision_id,
                    "source_file": link.source.source_file,
                    "source_location": link.source.source_location,
                    "confidence": link.confidence,
                    "confidence_score": link.confidence_score,
                    "context": link.context,
                    "weight": link.weight,
                },
            )

        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.autocommit = previous_autocommit

    return ImportResult(
        project_id=prepared.project_id,
        snapshot_id=prepared.snapshot_id,
        node_count=len(prepared.nodes),
        link_count=len(prepared.links),
        source_revision_count=len({n.source.revision_id for n in prepared.nodes}
                                  | {l.source.revision_id for l in prepared.links}),
    )


CURRENT_RELATIONSHIPS = """
MATCH (a:CFEntity)-[r:CF_RELATES {project_id: $project_id, active: true}]->(b:CFEntity)
RETURN a.entity_id AS source, r.relation AS relation, b.entity_id AS target,
       r.snapshot_id AS snapshot, r.source_file AS source_file,
       r.source_location AS source_location, r.source_revision_id AS source_revision
ORDER BY source, relation, target
"""

HISTORICAL_RELATIONSHIPS = """
MATCH (a:CFEntity)-[r:CF_RELATES {project_id: $project_id}]->(b:CFEntity)
WHERE r.active = false
RETURN a.entity_id AS source, r.relation AS relation, b.entity_id AS target,
       r.snapshot_id AS snapshot, r.source_file AS source_file,
       r.source_location AS source_location, r.source_revision_id AS source_revision
ORDER BY snapshot, source, relation, target
"""


def current_relationships(db: Any, project_id: str) -> list[dict[str, Any]]:
    return [dict(row) for row in db.execute(CURRENT_RELATIONSHIPS, {"project_id": project_id}).fetchall()]


def historical_relationships(db: Any, project_id: str) -> list[dict[str, Any]]:
    return [dict(row) for row in db.execute(HISTORICAL_RELATIONSHIPS, {"project_id": project_id}).fetchall()]
