"""SNAP v1.1: canonical occurrence identities and materialized membership.

Metadata reads verify bindings and digests, never live source bytes. ARCH owns
byte recovery. Assumes one controlled writer and exclusive connection ownership.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from types import MappingProxyType


class ImportValidationError(ValueError):
    """An extraction cannot safely be admitted to Relate."""


class SnapshotConflictError(ImportValidationError):
    """An immutable identity or expected parent conflicts."""


class SnapshotIntegrityError(ImportValidationError):
    """Stored snapshot metadata or bindings are inconsistent."""


class LegacySnapshotError(ImportValidationError):
    """Unversioned projects require explicit migration at GATE."""


class SnapshotNotFoundError(ImportValidationError):
    """The scoped snapshot does not exist."""


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True,
                      separators=(",", ":"), allow_nan=False)


def H(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def K(tag, *parts):
    return H([tag, *parts])


def finite_number(value, field):
    if value is None:
        return None
    try:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("not numeric")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("not finite")
        return number if number else 0.0
    except (ValueError, OverflowError) as exc:
        raise ImportValidationError(f"{field} must be a finite number") from exc


@dataclass(frozen=True)
class Observation:
    key: str
    logical_id: str
    origin: str
    record_json: str


def bind(project, snapshot, kind, records):
    result = {}
    for record in records:
        ident = record["id"]
        if ident in result:
            raise ImportValidationError("duplicate logical ID")
        result[ident] = Observation(K(kind + "-observation/v1", project, snapshot, ident),
                                    ident, snapshot, canonical(record))
    return result


def membership_digest(project, snapshot, nodes, links):
    def entries(records):
        return [[ident, obs.key, H(json.loads(obs.record_json))]
                for ident, obs in sorted(records.items())]
    return H(["membership/v1", project, snapshot, entries(nodes), entries(links)])


def plan(project, snapshot, mode, parent_nodes, parent_links, nodes, links):
    if mode not in ("FULL", "INCREMENTAL"):
        raise ImportValidationError("mode must be FULL or INCREMENTAL")
    new_nodes = bind(project, snapshot, "node", nodes)
    new_links = bind(project, snapshot, "link", links)
    target_nodes = dict(parent_nodes) if mode == "INCREMENTAL" else {}
    target_links = dict(parent_links) if mode == "INCREMENTAL" else {}
    target_nodes.update(new_nodes)
    target_links.update(new_links)
    for obs in target_links.values():
        r = json.loads(obs.record_json)
        if r["source"] not in target_nodes or r["target"] not in target_nodes:
            raise ImportValidationError("dangling snapshot endpoint")
    return (target_nodes, target_links, new_nodes, new_links,
            membership_digest(project, snapshot, target_nodes, target_links))


def batch_object(prepared, mode):
    def provenance(source):
        return dict(source_file=source.source_file, source_location=source.source_location,
                    sha256=source.sha256)
    nodes = [dict(id=n.node_id, label=n.label, **provenance(n.source)) for n in prepared.nodes]
    links = [dict(id=l.relationship_id, source=l.source_id, target=l.target_id,
                  relation=l.relation, confidence=l.confidence,
                  confidence_score=l.confidence_score, context=l.context, weight=l.weight,
                  **provenance(l.source)) for l in prepared.links]
    return dict(schema=1, project_id=prepared.project_id, snapshot_id=prepared.snapshot_id,
                mode=mode, graphify_version=prepared.graphify_version,
                nodes=sorted(nodes, key=lambda x: x["id"]),
                links=sorted(links, key=lambda x: x["id"]))


def legacy_key(*parts):
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()


def rows(db, query, **params):
    return [dict(row) for row in db.execute(query, params).fetchall()]


def normalized_id(value):
    if not isinstance(value, str) or not value.strip():
        raise ImportValidationError("identity must be a nonempty string")
    return value.strip()


@dataclass(frozen=True)
class Snapshot:
    project_id: str
    snapshot_id: str
    graphify_version: str
    mode: str
    batch_digest: str
    membership_digest: str
    parent_snapshot_id: str | None
    sequence: int
    committed_at: str
    node_count: int
    link_count: int
    source_revision_count: int
    current: bool


_SNAPSHOTS = "MATCH (s:CFExtractionSnapshot {project_id:$project}) RETURN properties(s) AS p, id(s) AS node_id"
_NODE_MEMBERS = """MATCH (s:CFExtractionSnapshot {project_id:$project, snapshot_id:$snapshot})
-[m:CF_SNAP_NODE]->(o) RETURN properties(m) AS m, properties(o) AS o, labels(o) AS labels"""
_LINK_MEMBERS = """MATCH (s:CFExtractionSnapshot {project_id:$project, snapshot_id:$snapshot})
-[m:CF_SNAP_LINK]->(o) RETURN properties(m) AS m, properties(o) AS o, labels(o) AS labels"""
_SOURCE_BINDING = """MATCH (o {key:$key})-[e:CF_OBS_SOURCE]->(s)
RETURN properties(o) AS o, properties(e) AS e, properties(s) AS s, labels(s) AS labels"""
_ENTITY_BINDING = """MATCH (o {key:$key})-[e:CF_OBS_ENTITY]->(n)
RETURN properties(e) AS e, properties(n) AS n, labels(n) AS labels"""
_ORIGIN_BINDING = """MATCH (s)-[e:CF_OBS_ORIGIN]->(o {key:$key})
RETURN properties(s) AS s, properties(e) AS e,
       labels(s) AS snapshot_labels, id(s) AS snapshot_node_id"""
_MEMBERSHIP_BINDINGS = """MATCH (s)-[m]->(o {key:$key})
WHERE type(m) IN ['CF_SNAP_NODE', 'CF_SNAP_LINK']
RETURN properties(s) AS s, properties(m) AS m, type(m) AS membership_type,
       labels(s) AS snapshot_labels, id(s) AS snapshot_node_id"""


def _snapshots(db, project):
    # Internal node IDs are session-local validation evidence, never persisted
    # in canonical records, digests, receipts or public snapshot values.
    values = [dict(r["p"], _node_id=r["node_id"]) for r in rows(db, _SNAPSHOTS, project=project)]
    if any(type(v.get("snap_schema")) is not int or v["snap_schema"] != 1 for v in values):
        raise LegacySnapshotError("unversioned/unknown snapshot schema; migration deferred to GATE")
    by_id = {}
    for v in values:
        ident = v.get("snapshot_id")
        if not isinstance(ident, str) or ident in by_id or v.get("key") != legacy_key("snapshot", project, ident):
            raise SnapshotIntegrityError("snapshot identity mismatch")
        if (type(v.get("sequence")) is not int or type(v.get("current")) is not bool
                or v.get("mode") not in ("FULL", "INCREMENTAL")):
            raise SnapshotIntegrityError("invalid snapshot sequence/head/mode")
        try:
            timestamp = datetime.fromisoformat(v["committed_at"])
            if timestamp.utcoffset() != timezone.utc.utcoffset(timestamp):
                raise ValueError("commit timestamp must be UTC")
            if not isinstance(v.get("graphify_version"), str) or not v["graphify_version"]:
                raise ValueError("missing extractor version")
        except (ValueError, KeyError, TypeError) as exc:
            raise SnapshotIntegrityError("invalid snapshot commit metadata") from exc
        for field in ("batch_digest", "membership_digest"):
            if not isinstance(v.get(field), str) or not re.fullmatch("[0-9a-f]{64}", v[field]):
                raise SnapshotIntegrityError("invalid snapshot digest")
        for field in ("node_count", "link_count", "source_revision_count"):
            if type(v.get(field)) is not int or v[field] < 0:
                raise SnapshotIntegrityError("invalid snapshot receipt")
        by_id[ident] = v
    ordered = sorted(values, key=lambda v: v["sequence"])
    for index, v in enumerate(ordered):
        if (v["sequence"] != index + 1 or v.get("parent_snapshot_id") != (ordered[index-1]["snapshot_id"] if index else None)
                or v["current"] != (index == len(ordered)-1)):
            raise SnapshotIntegrityError("inconsistent scoped snapshot chain/head")
    return by_id, ordered[-1] if ordered else None


def _snapshot_record(value):
    return Snapshot(**{name: value.get(name) for name in Snapshot.__dataclass_fields__})


def _record_properties(kind, obs, project):
    r = json.loads(obs.record_json)
    props = dict(key=obs.key, project_id=project, observed_snapshot_id=obs.origin,
                 record_json=obs.record_json, source_file=r["source_file"],
                 source_location=r["source_location"], source_sha256=r["sha256"],
                 source_revision_id=legacy_key("source-revision", r["source_file"], r["sha256"]))
    if kind == "node":
        props.update(node_id=r["id"], label=r["label"])
    else:
        props.update(relationship_id=r["id"], source_id=r["source"], target_id=r["target"],
                     **{k:r[k] for k in ("relation", "confidence", "confidence_score", "context", "weight")})
    return props


def _validate_record(kind, record):
    from src.relate_adapter import _locator_bounds
    names = ("id", "source_file", "source_location", "label") if kind == "node" else (
        "id", "source_file", "source_location", "source", "target", "relation")
    for name in names:
        value = record[name]
        if not isinstance(value, str) or not value or value != value.strip():
            raise ValueError("invalid normalized record string")
    if not isinstance(record["sha256"], str) or not re.fullmatch("[0-9a-f]{64}", record["sha256"]):
        raise ValueError("invalid canonical source digest")
    _locator_bounds(record["source_location"], record["source_file"])
    if kind == "link":
        for name in ("weight", "confidence_score"):
            value = record[name]
            if value is not None and (type(value) is not float or not math.isfinite(value)
                                      or (value == 0 and math.copysign(1, value) < 0)):
                raise ValueError("invalid canonical number")
        for name in ("confidence", "context"):
            value = record[name]
            if value is not None and (not isinstance(value, str) or not value.strip() or value != value.strip()):
                raise ValueError("invalid optional record string")


def _snapshot_endpoint(row, project, chain):
    """Resolve an unfiltered binding endpoint to the actual scoped snapshot."""
    source = row["s"]
    sid = source.get("snapshot_id")
    expected = chain.get(sid)
    if (expected is None or "CFExtractionSnapshot" not in row["snapshot_labels"]
            or source.get("project_id") != project
            or source.get("key") != legacy_key("snapshot", project, sid)
            or row["snapshot_node_id"] != expected["_node_id"]):
        raise ValueError("binding endpoint is not the canonical scoped snapshot")
    return sid


def _validate_origin_bindings(db, project, kind, obs, chain):
    origins = rows(db, _ORIGIN_BINDING, key=obs.key)
    if (len(origins) != 1 or _snapshot_endpoint(origins[0], project, chain) != obs.origin
            or origins[0]["e"].get("project_id") != project
            or origins[0]["e"].get("key") != K("origin/v1", project, obs.key)):
        raise ValueError("origin binding")

    # Inspect all incoming membership bindings. Later snapshots may legitimately
    # inherit this observation; malformed extras must not disappear behind scope,
    # label, origin-ID or edge-kind filters.
    seen = set()
    for row in rows(db, _MEMBERSHIP_BINDINGS, key=obs.key):
        sid = _snapshot_endpoint(row, project, chain)
        membership = row["m"]
        if (sid in seen or row["membership_type"] != ("CF_SNAP_NODE" if kind == "node" else "CF_SNAP_LINK")
                or chain[sid]["sequence"] < chain[obs.origin]["sequence"]
                or membership.get("project_id") != project
                or membership.get("key") != K("membership/v1", project, sid, kind, obs.logical_id)):
            raise ValueError("ambiguous or invalid snapshot membership binding")
        seen.add(sid)
    if obs.origin not in seen:
        raise ValueError("missing original membership")


def _members(db, project, snapshot, kind, chain):
    result = {}
    query = _NODE_MEMBERS if kind == "node" else _LINK_MEMBERS
    for row in rows(db, query, project=project, snapshot=snapshot):
        o, m = row["o"], row["m"]
        try:
            record = json.loads(o["record_json"])
            _validate_record(kind, record)
            if ("CFNodeObservation" if kind == "node" else "CFLinkObservation") not in row["labels"]:
                raise ValueError("wrong observation type")
            ident, origin = record["id"], o["observed_snapshot_id"]
            obs = Observation(K(kind+"-observation/v1", project, origin, ident), ident, origin, canonical(record))
            if (ident in result or origin not in chain or chain[origin]["sequence"] > chain[snapshot]["sequence"]
                    or o["record_json"] != obs.record_json
                    or set(record) != ({"id", "label", "source_file", "source_location", "sha256"} if kind == "node" else
                                       {"id", "source", "target", "relation", "source_file", "source_location", "sha256", "confidence", "confidence_score", "context", "weight"})):
                raise ValueError("duplicate ID, bad origin, or record shape")
            if any(canonical(o.get(k)) != canonical(v) for k,v in _record_properties(kind, obs, project).items()):
                raise ValueError("observation properties disagree with canonical record")
            if kind == "link" and o.get("implicit_identity") is not None:
                _validate_implicit(o, record)
            if (m.get("project_id") != project or m.get("key") != K("membership/v1", project, snapshot, kind, ident)):
                raise ValueError("membership scope/key")
            source = rows(db, _SOURCE_BINDING, key=obs.key)
            revision = legacy_key("source-revision", record["source_file"], record["sha256"])
            expected_source = dict(key=legacy_key("source", project, revision), project_id=project,
                                   revision_id=revision, source_file=record["source_file"], sha256=record["sha256"])
            if (len(source) != 1 or "CFSourceRevision" not in source[0]["labels"]
                    or source[0]["e"].get("key") != K("observation-source/v1", project, obs.key)
                    or source[0]["e"].get("project_id") != project or any(source[0]["s"].get(k) != v for k,v in expected_source.items())):
                raise ValueError("source identity/binding")
            _validate_archive_metadata(source[0]["s"], project, record["sha256"])
            _validate_origin_bindings(db, project, kind, obs, chain)
            if kind == "node":
                entities = rows(db, _ENTITY_BINDING, key=obs.key)
                if (len(entities) != 1 or "CFEntity" not in entities[0]["labels"]
                        or entities[0]["e"].get("key") != K("observation-entity/v1", project, obs.key)
                        or entities[0]["e"].get("project_id") != project
                        or entities[0]["n"].get("project_id") != project or entities[0]["n"].get("entity_id") != ident
                        or entities[0]["n"].get("key") != legacy_key("entity", project, ident)):
                    raise ValueError("entity binding")
            result[ident] = obs
        except (ValueError, KeyError, TypeError) as exc:
            raise SnapshotIntegrityError(f"invalid {kind} membership: {exc}") from exc
    return result


def load_membership(db, project, snapshot, chain=None):
    if chain is None:
        chain, _ = _snapshots(db, project)
    if snapshot not in chain:
        raise SnapshotNotFoundError(snapshot)
    n = _members(db, project, snapshot, "node", chain)
    l = _members(db, project, snapshot, "link", chain)
    for obs in l.values():
        r = json.loads(obs.record_json)
        if r["source"] not in n or r["target"] not in n:
            raise SnapshotIntegrityError("dangling historical endpoint")
    s = chain[snapshot]
    if membership_digest(project, snapshot, n, l) != s["membership_digest"]:
        raise SnapshotIntegrityError("membership digest mismatch")
    supplied_n = [json.loads(o.record_json) for o in n.values() if o.origin == snapshot]
    supplied_l = [json.loads(o.record_json) for o in l.values() if o.origin == snapshot]
    batch = dict(schema=1, project_id=project, snapshot_id=snapshot, mode=s["mode"], graphify_version=s["graphify_version"],
                 nodes=sorted(supplied_n, key=lambda x:x["id"]), links=sorted(supplied_l, key=lambda x:x["id"]))
    revisions = {legacy_key("source-revision", r["source_file"], r["sha256"]) for r in supplied_n+supplied_l}
    if (H(batch) != s["batch_digest"] or len(supplied_n) != s["node_count"]
            or len(supplied_l) != s["link_count"] or len(revisions) != s["source_revision_count"]):
        raise SnapshotIntegrityError("batch digest/receipt mismatch")
    return n, l


def get_snapshot(db, project_id, snapshot_id):
    project, snapshot = normalized_id(project_id), normalized_id(snapshot_id)
    chain, _ = _snapshots(db, project)
    load_membership(db, project, snapshot, chain)
    return _snapshot_record(chain[snapshot])


def _public(obs):
    r = json.loads(obs.record_json)
    r.update(key=obs.key, observed_snapshot_id=obs.origin,
             source_revision_id=legacy_key("source-revision", r["source_file"], r["sha256"]))
    return MappingProxyType(r)


def snapshot_nodes(db, project_id, snapshot_id):
    n, _ = load_membership(db, normalized_id(project_id), normalized_id(snapshot_id))
    return tuple(_public(o) for _,o in sorted(n.items()))


def snapshot_relationships(db, project_id, snapshot_id):
    _, l = load_membership(db, normalized_id(project_id), normalized_id(snapshot_id))
    return tuple(_public(o) for _,o in sorted(l.items()))


@dataclass(frozen=True)
class SnapshotPlan:
    metadata: dict
    nodes: dict
    links: dict
    new_nodes: dict
    new_links: dict
    reused: bool = False


def receipt(prepared, target):
    from src.relate_adapter import ImportResult
    s = target.metadata
    return ImportResult(prepared.project_id, prepared.snapshot_id, s["node_count"], s["link_count"],
                        s["source_revision_count"], target.reused, s["batch_digest"],
                        s.get("parent_snapshot_id"), s["sequence"])


def _check_key(db, query, key, expected):
    found = rows(db, query, key=key)
    if len(found) > 1 or any(any(r["p"].get(k) != v for k,v in expected.items()) for r in found):
        raise SnapshotConflictError("legacy key identity tuple collision")
    return found


_SNAPSHOT_KEY = "MATCH (n:CFExtractionSnapshot {key:$key}) RETURN properties(n) AS p"
_ENTITY_KEY = "MATCH (n:CFEntity {key:$key}) RETURN properties(n) AS p"
_SOURCE_KEY = "MATCH (n:CFSourceRevision {key:$key}) RETURN properties(n) AS p"
_OBSERVATION_KEY = "MATCH (n {key:$key}) RETURN properties(n) AS p"
_IMPLICIT_IDS = """MATCH (o:CFLinkObservation {project_id:$project, relationship_id:$ident})
RETURN properties(o) AS p"""


def _link_tuple(r):
    return canonical([r[k] for k in ("source", "target", "relation", "source_file", "source_location")])


def _validate_archive_metadata(source, project, digest):
    ref, size = source.get("archive_ref"), source.get("archive_size")
    if ref is None and size is None:
        return
    namespace = hashlib.sha256(project.encode()).hexdigest()
    expected = f"v1/{namespace}/sha256/{digest[:2]}/{digest}"
    if ref != expected or type(size) is not int or size < 0:
        raise SnapshotIntegrityError("inconsistent source archive metadata")


def _validate_implicit(stored, record):
    if stored.get("implicit_identity") != _link_tuple(record) or record["id"] != legacy_key(
        "relationship", *(record[k] for k in ("source", "target", "relation", "source_file", "source_location"))
    ):
        raise SnapshotIntegrityError("implicit relationship tuple/identity mismatch")


def prepare_snapshot(db, prepared, mode, expected_parent):
    if not db.autocommit or db._transaction_open():
        raise SnapshotConflictError("SNAP requires a clean caller-owned connection")
    p, sid = prepared.project_id, prepared.snapshot_id
    batch = batch_object(prepared, mode)
    digest = H(batch)
    _check_key(db, _SNAPSHOT_KEY, prepared.snapshot_key, dict(project_id=p, snapshot_id=sid))
    chain, head = _snapshots(db, p)
    existing = chain.get(sid)
    if existing is not None:
        if existing["batch_digest"] != digest or (expected_parent is not None and existing.get("parent_snapshot_id") != expected_parent):
            raise SnapshotConflictError("snapshot retry digest or original parent conflict")
        n, l = load_membership(db, p, sid, chain)
        return SnapshotPlan(existing, n, l, {}, {}, True)
    parent = head["snapshot_id"] if head else None
    if expected_parent is not None and parent != expected_parent:
        raise SnapshotConflictError("expected parent differs from project head")
    pn, pl = load_membership(db, p, parent, chain) if head else ({}, {})
    n, l, nn, nl, md = plan(p, sid, mode, pn, pl, batch["nodes"], batch["links"])
    for ident in n:
        _check_key(db, _ENTITY_KEY, legacy_key("entity", p, ident), dict(project_id=p, entity_id=ident))
    for kind, supplied in (("node", nn), ("link", nl)):
        for obs in supplied.values():
            if rows(db, _OBSERVATION_KEY, key=obs.key):
                raise SnapshotConflictError("observation key already exists without its snapshot")
            r = json.loads(obs.record_json)
            revision = legacy_key("source-revision", r["source_file"], r["sha256"])
            found = _check_key(db, _SOURCE_KEY, legacy_key("source", p, revision),
                               dict(project_id=p, revision_id=revision, source_file=r["source_file"], sha256=r["sha256"]))
            for row in found:
                _validate_archive_metadata(row["p"], p, r["sha256"])
    implicit = {x.relationship_id: x.implicit_identity for x in prepared.links}
    for r in batch["links"]:
        for row in rows(db, _IMPLICIT_IDS, project=p, ident=r["id"]):
            old = row["p"]
            try:
                old_record = json.loads(old["record_json"])
                if old.get("implicit_identity") is not None:
                    _validate_implicit(old, old_record)
            except (KeyError, ValueError, TypeError) as exc:
                raise SnapshotIntegrityError("invalid prior relationship identity") from exc
            if implicit[r["id"]] is not None or old.get("implicit_identity") is not None:
                if _link_tuple(old_record) != _link_tuple(r):
                    raise SnapshotConflictError("ambiguous implicit/explicit relationship identity collision")
    sources = {legacy_key("source-revision", r["source_file"], r["sha256"]) for r in batch["nodes"]+batch["links"]}
    metadata = dict(key=prepared.snapshot_key, project_id=p, snapshot_id=sid, graphify_version=prepared.graphify_version,
                    snap_schema=1, mode=mode, batch_digest=digest, membership_digest=md,
                    parent_snapshot_id=parent, sequence=len(chain)+1, current=True,
                    committed_at=datetime.now(timezone.utc).isoformat(), node_count=len(nn), link_count=len(nl),
                    source_revision_count=len(sources))
    return SnapshotPlan(metadata, n, l, nn, nl)


_CREATE_SNAPSHOT = "CREATE (s:CFExtractionSnapshot) SET s += $props"
_UPSERT_SOURCE = "MERGE (s:CFSourceRevision {key:$key}) SET s += $props"
_UPSERT_ENTITY = "MERGE (n:CFEntity {key:$key}) SET n += $props"
_CREATE_NODE = "CREATE (o:CFNodeObservation) SET o += $props"
_CREATE_LINK = "CREATE (o:CFLinkObservation) SET o += $props"
_BIND_SOURCE = """MATCH (o {key:$observation, project_id:$project}),
(s:CFSourceRevision {key:$source, project_id:$project}) CREATE (o)-[e:CF_OBS_SOURCE]->(s) SET e += $props"""
_BIND_ENTITY = """MATCH (o:CFNodeObservation {key:$observation, project_id:$project}),
(n:CFEntity {key:$entity, project_id:$project}) CREATE (o)-[e:CF_OBS_ENTITY]->(n) SET e += $props"""
_BIND_ORIGIN = """MATCH (s:CFExtractionSnapshot {key:$snapshot, project_id:$project}),
(o {key:$observation, project_id:$project}) CREATE (s)-[e:CF_OBS_ORIGIN]->(o) SET e += $props"""
_MEMBER_NODE = """MATCH (s:CFExtractionSnapshot {key:$snapshot, project_id:$project}),
(o:CFNodeObservation {key:$observation, project_id:$project}) CREATE (s)-[m:CF_SNAP_NODE]->(o) SET m += $props"""
_MEMBER_LINK = """MATCH (s:CFExtractionSnapshot {key:$snapshot, project_id:$project}),
(o:CFLinkObservation {key:$observation, project_id:$project}) CREATE (s)-[m:CF_SNAP_LINK]->(o) SET m += $props"""
_PROJECT_EVIDENCE = """MATCH (n:CFEntity {key:$entity, project_id:$project}),
(s:CFSourceRevision {key:$source, project_id:$project}) CREATE (n)-[e:CF_EVIDENCE]->(s) SET e += $props"""
_PROJECT_LINK = """MATCH (a:CFEntity {key:$source, project_id:$project}),
(b:CFEntity {key:$target, project_id:$project}) CREATE (a)-[r:CF_RELATES]->(b) SET r += $props"""


def write_graph(execute, prepared, target, published):
    """Write inside the adapter's sole transaction; never commit here."""
    p, sid = prepared.project_id, prepared.snapshot_id
    base = dict(project=p)
    execute("MATCH (s:CFExtractionSnapshot {project_id:$project}) SET s.current=false", base)
    execute(_CREATE_SNAPSHOT, dict(props=target.metadata))
    supplied = list(target.new_nodes.values()) + list(target.new_links.values())
    sources = {}
    for obs in supplied:
        r = json.loads(obs.record_json)
        rev = legacy_key("source-revision", r["source_file"], r["sha256"])
        sources[rev] = dict(project_id=p, source_file=r["source_file"], sha256=r["sha256"], revision_id=rev,
                            key=legacy_key("source", p, rev))
    for props in sources.values():
        if published is not None:
            props["archive_ref"], props["archive_size"] = published[props["sha256"]]
        execute(_UPSERT_SOURCE, dict(key=props["key"], props=props))
    if target.metadata["mode"] == "FULL":
        execute("MATCH (n:CFEntity {project_id:$project}) SET n.current=false", base)
        execute("MATCH ()-[e:CF_EVIDENCE {project_id:$project}]->() SET e.active=false", base)
        execute("MATCH ()-[r:CF_RELATES {project_id:$project}]->() SET r.active=false", base)
    implicit = {x.relationship_id: x.implicit_identity for x in prepared.links}
    for kind, supplied_map, all_map in (("node", target.new_nodes, target.nodes), ("link", target.new_links, target.links)):
        for ident, obs in sorted(supplied_map.items()):
            r = json.loads(obs.record_json)
            props = _record_properties(kind, obs, p)
            source_key = legacy_key("source", p, props["source_revision_id"])
            if kind == "node":
                entity = legacy_key("entity", p, ident)
                execute(_UPSERT_ENTITY, dict(key=entity, props=dict(key=entity, project_id=p, entity_id=ident,
                        label=r["label"], current=True, current_snapshot=sid)))
            else:
                props["implicit_identity"] = implicit[ident]
            execute(_CREATE_NODE if kind == "node" else _CREATE_LINK, dict(props=props))
            execute(_BIND_SOURCE, dict(base, observation=obs.key, source=source_key,
                                      props=dict(key=K("observation-source/v1", p, obs.key), project_id=p)))
            execute(_BIND_ORIGIN, dict(base, snapshot=prepared.snapshot_key, observation=obs.key,
                                      props=dict(key=K("origin/v1", p, obs.key), project_id=p)))
            if kind == "node":
                execute(_BIND_ENTITY, dict(base, observation=obs.key, entity=entity,
                                          props=dict(key=K("observation-entity/v1", p, obs.key), project_id=p)))
                execute("MATCH (n:CFEntity {key:$entity, project_id:$project})-[e:CF_EVIDENCE]->() SET e.active=false",
                        dict(base, entity=entity))
                execute(_PROJECT_EVIDENCE, dict(base, entity=entity, source=source_key, props=dict(
                        key=K("projection-evidence/v1", p, obs.origin, ident), project_id=p, snapshot_id=obs.origin,
                        source_location=r["source_location"], active=True)))
            else:
                execute("MATCH ()-[r:CF_RELATES {project_id:$project, relationship_id:$ident}]->() SET r.active=false",
                        dict(base, ident=ident))
                execute(_PROJECT_LINK, dict(base, source=legacy_key("entity", p, r["source"]),
                        target=legacy_key("entity", p, r["target"]), props=dict(
                        key=K("projection-link/v1", p, obs.origin, ident), project_id=p, relationship_id=ident,
                        snapshot_id=obs.origin, source_revision_id=props["source_revision_id"],
                        active=True, **{k:r[k] for k in ("relation", "source_file", "source_location", "confidence", "confidence_score", "context", "weight")})))
        for ident, obs in sorted(all_map.items()):
            execute(_MEMBER_NODE if kind == "node" else _MEMBER_LINK,
                    dict(base, snapshot=prepared.snapshot_key, observation=obs.key,
                         props=dict(key=K("membership/v1", p, sid, kind, ident), project_id=p)))


def relationship_projection(db, project_id, *, historical=False):
    project = normalized_id(project_id)
    scoped = rows(db, _SNAPSHOTS, project=project)
    if not scoped or all(r["p"].get("snap_schema") is None for r in scoped):
        return None  # Explicit compatibility reads for pre-SNAP stores only.
    chain, head = _snapshots(db, project)
    _, current = load_membership(db, project, head["snapshot_id"], chain)
    chosen = dict((o.key,o) for o in current.values())
    if historical:
        older = {}
        for sid in chain:
            _, members = load_membership(db, project, sid, chain)
            older.update((o.key,o) for o in members.values() if o.key not in chosen)
        chosen = older
    result = []
    for obs in chosen.values():
        r = json.loads(obs.record_json)
        result.append(dict(source=r["source"], relation=r["relation"], target=r["target"],
                           snapshot=obs.origin, source_file=r["source_file"], source_location=r["source_location"],
                           source_revision=legacy_key("source-revision", r["source_file"], r["sha256"])))
    return sorted(result, key=lambda r: tuple(r[k] for k in (("snapshot", "source", "relation", "target") if historical else ("source", "relation", "target"))))
