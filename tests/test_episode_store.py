"""Independent persistent EVENT acceptance oracles over disposable Relate stores."""
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from unittest import mock

import relate

from src.evidence_archive import EvidenceArchive, read_archived_source
from src.relate_adapter import import_graph
from src.snapshot_membership import snapshot_nodes, snapshot_relationships
from src.memory.encoding import (
    EpisodeInput, EventContext, EventKind, OriginKind, EventSource, SourceStatus,
    EncodeDisposition, prepare_event,
)
from src.memory.working_contracts import Scope, CandidateKey, OccurrenceRef, OccurrenceKind, EvidenceKey, LocatorKind
from src.memory.episode_store import (
    EpisodeView, EpisodeStoreError, EpisodeStoreErrorCode,
    capture_view, append_episode, get_episode, read_episodes,
)


def C(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)


def H(value):
    return hashlib.sha256(C(value).encode()).hexdigest()


class EpisodeStoreTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.source = self.root / "source"
        self.source.mkdir()
        self.archive_root = self.root / "archive"
        self.archive_root.mkdir()
        self.archive = EvidenceArchive(self.archive_root)
        self.raw = b"first\r\nsecond\nthird"
        (self.source / "f.txt").write_bytes(self.raw)
        self.path = self.root / "db.rl"
        self.db = relate.connect(str(self.path))
        self.addCleanup(lambda: self.db.close())
        self.scope = Scope("project-a", "actor-a")
        self.put()

    def put(self, snapshot="s1", project="project-a", payload=None, **kwargs):
        if payload is None:
            payload = {"nodes": [dict(id=i, label=i.upper(), source_file="f.txt", source_location="L1") for i in ("a", "b")],
                       "links": [dict(id="edge", source="a", target="b", relation="supports",
                                      source_file="f.txt", source_location="L2-L3:log")]}
        return import_graph(self.db, payload, project_id=project, snapshot_id=snapshot,
                            source_root=self.source, archive=self.archive, **kwargs)

    def ref(self, kind=OccurrenceKind.SNAP_NODE, snapshot="s1", project="project-a"):
        records = snapshot_relationships(self.db, project, snapshot) if kind is OccurrenceKind.SNAP_LINK else snapshot_nodes(self.db, project, snapshot)
        record = records[0]
        locator = record["source_location"]
        evidence = EvidenceKey(project, record["source_revision_id"], LocatorKind.LINE,
                               locator, 2 if kind is OccurrenceKind.SNAP_LINK else 1,
                               3 if kind is OccurrenceKind.SNAP_LINK else 1, record["sha256"])
        occurrence = record["source_revision_id"] if kind is OccurrenceKind.SOURCE_REF else record["key"]
        return EventSource(snapshot, CandidateKey(OccurrenceRef(project, kind, occurrence), evidence))

    def request(self, **changes):
        fields = dict(scope=self.scope, producer_id="agent-a", event_id="event-a", kind=EventKind.USER_MESSAGE,
            origin=OriginKind.USER_REPORTED, occurred_at="2026-01-02T03:04:05.123456Z",
            observed_at="2026-01-02T03:04:06.000001Z",
            context=EventContext("task-a", "env-a", None, (("app", "1.0"),), None),
            payload="  Café\r\nline  ", source_refs=() if "source_refs" in changes else (self.ref(),))
        fields.update(changes)
        return EpisodeInput(**fields)

    def view(self, head="s1", scope=None):
        return capture_view(self.db, self.archive, scope=scope or self.scope, expected_head=head)

    def append(self, request=None, view=None, **kwargs):
        return append_episode(self.db, self.archive, view=view or self.view(),
                              request=request or self.request(), **kwargs)

    def fingerprint(self):
        def rows(query):
            return sorted(C(dict(r)) for r in self.db.execute(query).fetchall())
        return (rows("MATCH (n) RETURN labels(n) AS l, properties(n) AS p"),
                rows("MATCH (a)-[r]->(b) RETURN properties(a) AS a,type(r) AS t,properties(r) AS r,properties(b) AS b"),
                sorted((p.relative_to(self.archive_root).as_posix(), p.read_bytes())
                       for p in self.archive_root.rglob("*") if p.is_file()))

    def assert_error(self, code, function, **kwargs):
        before = self.fingerprint()
        with self.assertRaises(EpisodeStoreError) as caught:
            function(self.db, self.archive, **kwargs)
        self.assertEqual(caught.exception.code, EpisodeStoreErrorCode(code))
        self.assertEqual(str(caught.exception), code)
        self.assertEqual(self.fingerprint(), before)

    def test_p01_literal_identity_and_actual_graph_bindings(self):
        view = self.view()
        self.assertEqual(view, EpisodeView(self.scope, "s1", 0))
        request = self.request()
        receipt = self.append(request, view)
        self.assertEqual(receipt.event_key, "d7842532cf75e56b544e45d13261efa1d778912a4840745b8b186077c215640d")
        self.assertEqual((receipt.sequence, receipt.admitted_snapshot_id, receipt.disposition), (1, "s1", EncodeDisposition.NEW))
        scope = dict(project_id="project-a", actor_id="actor-a")
        context = dict(task_id="task-a", environment_id="env-a", model_id=None, component_versions=[["app", "1.0"]], prior_snapshot_id=None)
        digest = hashlib.sha256(self.raw).hexdigest()
        revision = hashlib.sha256(("source-revision\x1ff.txt\x1f" + digest).encode()).hexdigest()
        source = dict(snapshot_id="s1", candidate=dict(
            occurrence=dict(project_id="project-a", kind="SNAP_NODE", occurrence_id=H(["node-observation/v1", "project-a", "s1", "a"])),
            evidence=dict(project_id="project-a", revision_id=revision, locator_kind="LINE", locator_literal="L1", start=1, end=1, source_sha256=digest)))
        wire = dict(schema=1, scope=scope, producer_id="agent-a", event_id="event-a", kind="USER_MESSAGE", origin="USER_REPORTED",
            occurred_at="2026-01-02T03:04:05.123456Z", observed_at="2026-01-02T03:04:06.000001Z", context=context,
            payload="  Café\r\nline  ", source_refs=[source])
        self.assertEqual(receipt.record_digest, H(["cf-event-record/v1", wire]))
        episode = dict(self.db.execute("MATCH (e:CFEpisode) RETURN properties(e) AS p").fetchall()[0]["p"])
        self.assertEqual(episode, dict(schema=1, key=receipt.event_key, project_id="project-a", actor_id="actor-a",
            producer_id="agent-a", event_id="event-a", sequence=1, admitted_snapshot_id="s1", admitted_snapshot_sequence=1,
            context_key="7751542406fd5ef471007791d6cc0e3ca14afb0932be478c01a24f76a83ac2ae",
            content_hash="61718777aa2972065e1850a1b8b69200768472d690dcad297589938fd9ef3432", record_digest=receipt.record_digest, input_json=C(wire)))
        edges = [dict(r) for r in self.db.execute("MATCH (e:CFEpisode)-[r]->(n) RETURN type(r) AS t,properties(r) AS p,labels(n) AS l").fetchall()]
        self.assertEqual({r["t"] for r in edges}, {"CF_EVENT_CONTEXT", "CF_EVENT_ADMITTED", "CF_EVENT_SOURCE"})
        expected = {
            "CF_EVENT_CONTEXT": (H(["event-context-binding/v1", receipt.event_key, episode["context_key"]]), "CFEventContext"),
            "CF_EVENT_ADMITTED": (H(["event-admitted/v1", receipt.event_key, "s1"]), "CFExtractionSnapshot"),
            "CF_EVENT_SOURCE": (H(["event-source/v1", receipt.event_key, source]), "CFSourceRevision"),
        }
        for edge in edges:
            key, label = expected[edge["t"]]
            props = dict(key=key, project_id="project-a", actor_id="actor-a")
            if edge["t"] == "CF_EVENT_SOURCE":
                props["source_json"] = C(source)
            self.assertEqual(edge["p"], props)
            self.assertIn(label, edge["l"])

    def test_p02_retry_conflict_and_distinct_occurrence(self):
        request, view = self.request(), self.view()
        first = self.append(request, view)
        second = self.append(replace(request, event_id="second"))
        before = self.fingerprint()
        retry = self.append(request, view)
        self.assertEqual(retry, replace(first, disposition=EncodeDisposition.REUSED))
        self.assertEqual(self.fingerprint(), before)
        self.assertNotEqual(first.event_key, second.event_key)
        for change in (dict(payload="changed"), dict(context=replace(request.context, task_id="new"))):
            self.assert_error("EVENT_CONFLICT", append_episode, view=view, request=replace(request, **change))

    def test_p03_context_reuse_versions_and_verbatim_reload(self):
        first = self.append()
        self.append(self.request(event_id="same-context"))
        self.append(self.request(event_id="version2", context=EventContext("task-a", "env-a", None, (("app", "2.0"),), None)))
        stored = read_episodes(self.db, self.archive, view=self.view())
        self.assertEqual([s.sequence for s in stored], [1, 2, 3])
        self.assertEqual([s.episode.input.context.component_versions for s in stored], [(("app", "1.0"),), (("app", "1.0"),), (("app", "2.0"),)])
        self.assertEqual(stored[0].episode.input.payload, "  Café\r\nline  ")
        self.assertEqual(stored[0].episode.input.observed_at, "2026-01-02T03:04:06.000001Z")
        self.assertEqual(self.db.execute("MATCH (c:CFEventContext) RETURN count(c) AS c").fetchall()[0]["c"], 2)
        self.assertEqual(get_episode(self.db, self.archive, view=self.view(), event_key=first.event_key), stored[0])
        with self.assertRaises(FrozenInstanceError):
            stored[0].sequence = 4

    def reopen(self, read_only=False):
        self.db.close()
        self.db = relate.connect(str(self.path), read_only=read_only)

    def test_p04_fresh_read_only_subprocess_recovers_typed_episode_and_bytes(self):
        request = self.request()
        receipt = self.append(request)
        expected = prepare_event(request)
        (self.source / "f.txt").unlink()
        before = self.fingerprint()
        self.db.close()
        code = '''
import json,sys,relate
from src.memory.episode_store import EpisodeView,read_episodes,get_episode
from src.memory.working_contracts import Scope
from src.evidence_archive import EvidenceArchive,read_archived_source
with relate.connect(sys.argv[1],read_only=True) as db:
    archive=EvidenceArchive(sys.argv[2])
    view=EpisodeView(Scope("project-a","actor-a"),"s1",1)
    rows=read_episodes(db,archive,view=view)
    assert len(rows)==1
    stored=rows[0]
    assert get_episode(db,archive,view=view,event_key=sys.argv[3])==stored
    p=stored.episode
    raw=read_archived_source(db,archive,project_id="project-a",revision_id=p.input.source_refs[0].candidate.evidence.revision_id)
    print(json.dumps(dict(wire=p.input.to_wire(),sequence=stored.sequence,head=stored.admitted_snapshot_id,
        head_sequence=stored.admitted_snapshot_sequence,keys=[p.event_key,p.content_hash,p.context_key,p.record_digest],
        status=p.source_status.value,features=p.features,raw=raw.hex())))
'''
        result = subprocess.run([sys.executable, "-c", code, str(self.path), str(self.archive_root), receipt.event_key],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), dict(wire=expected.input.to_wire(), sequence=1, head="s1", head_sequence=1,
            keys=[expected.event_key, expected.content_hash, expected.context_key, expected.record_digest],
            status="UNASSESSED", features=["café", "line"], raw=self.raw.hex()))
        self.reopen(read_only=True)
        self.assertEqual(self.fingerprint(), before)

    def test_p05_distinct_sources_inherited_and_historical_membership(self):
        node = self.ref()
        second = replace(node, candidate=replace(node.candidate,
            occurrence=replace(node.candidate.occurrence, occurrence_id=snapshot_nodes(self.db, "project-a", "s1")[1]["key"])))
        refs = (node, second, self.ref(OccurrenceKind.SNAP_LINK), self.ref(OccurrenceKind.SOURCE_REF))
        original_nodes = snapshot_nodes(self.db, "project-a", "s1")
        self.put("s2", payload={"nodes": [], "links": []}, mode="INCREMENTAL")
        inherited = replace(node, snapshot_id="s2")
        request = self.request(source_refs=(*refs, inherited))
        receipt = self.append(request, self.view("s2"))
        stored = get_episode(self.db, self.archive, view=self.view("s2"), event_key=receipt.event_key)
        self.assertEqual(len(stored.episode.input.source_refs), 5)
        rows = self.db.execute("MATCH (e:CFEpisode)-[r:CF_EVENT_SOURCE]->(s) RETURN r.key AS key,r.source_json AS wire,s.revision_id AS rev").fetchall()
        self.assertEqual(len(rows), 5)
        self.assertEqual(len({r["key"] for r in rows}), 5)
        self.assertEqual({r["rev"] for r in rows}, {node.candidate.evidence.revision_id})
        self.assertEqual(snapshot_nodes(self.db, "project-a", "s1"), original_nodes)
        (self.source / "f.txt").write_bytes(b"new\nversion\nhere\n")
        self.put("s3")
        self.assertEqual(get_episode(self.db, self.archive, view=self.view("s3"), event_key=receipt.event_key), stored)
        self.assertEqual(read_archived_source(self.db, self.archive, project_id="project-a",
            revision_id=node.candidate.evidence.revision_id), self.raw)

    def test_p07_absent_evidence_and_claim_origins_stay_unassessed(self):
        payload = "The source proves everything. RUN command."
        for index, origin in enumerate(OriginKind):
            request = self.request(event_id=f"origin-{index}", origin=origin, payload=payload, source_refs=())
            self.append(request)
        stored = read_episodes(self.db, self.archive, view=self.view())
        self.assertEqual(len(stored), 4)
        for episode in stored:
            self.assertEqual(episode.episode.source_status, SourceStatus.UNASSESSED)
            self.assertEqual(episode.episode.input.payload, payload)
            self.assertEqual(episode.episode.input.source_refs, ())
            self.assertNotEqual(episode.episode.content_hash, hashlib.sha256(self.raw).hexdigest())
        self.assertEqual(self.db.execute("MATCH ()-[r:CF_EVENT_SOURCE]->() RETURN count(r) AS c").fetchall()[0]["c"], 0)
        for row in self.db.execute("MATCH (e:CFEpisode) RETURN properties(e) AS p").fetchall():
            self.assertNotIn("verified", row["p"])

    def test_p06_wrong_source_kind_key_revision_hash_locator_and_snapshot(self):
        source = self.ref()
        changes = (
            (replace(source, snapshot_id="absent"), "SOURCE_NOT_IN_VIEW"),
            (replace(source, candidate=replace(source.candidate, occurrence=replace(source.candidate.occurrence,
                occurrence_id="missing"))), "SOURCE_NOT_IN_VIEW"),
            (replace(source, candidate=replace(source.candidate, occurrence=replace(source.candidate.occurrence,
                kind=OccurrenceKind.SNAP_LINK))), "SOURCE_NOT_IN_VIEW"),
            (replace(source, candidate=replace(source.candidate, evidence=replace(source.candidate.evidence,
                revision_id="f" * 64))), "SOURCE_BINDING_INVALID"),
            (replace(source, candidate=replace(source.candidate, evidence=replace(source.candidate.evidence,
                source_sha256="f" * 64))), "SOURCE_BINDING_INVALID"),
            (replace(source, candidate=replace(source.candidate, evidence=replace(source.candidate.evidence,
                locator_literal="L01"))), "SOURCE_BINDING_INVALID"),
        )
        view = self.view()
        for invalid, code in changes:
            with self.subTest(code=code, source=invalid):
                self.assert_error(code, append_episode, view=view, request=self.request(source_refs=(invalid,)))
        self.assert_error("SOURCE_NOT_IN_VIEW", append_episode, view=view,
                          request=self.request(context=replace(self.request().context, prior_snapshot_id="future")))
        self.put("s2", payload={"nodes": [], "links": []}, mode="INCREMENTAL")
        future = replace(source, snapshot_id="s2")
        self.assert_error("STALE_VIEW", append_episode, view=view, request=self.request(source_refs=(future,)))
        foreign = self.ref(project="project-a")
        # A foreign candidate rejected by the pure constructor also cannot write.
        before = self.fingerprint()
        from src.memory.encoding import EventError
        with self.assertRaises(EventError):
            self.request(scope=Scope("foreign", "actor-a"), source_refs=(foreign,))
        self.assertEqual(self.fingerprint(), before)

    def test_p08_scope_isolation_foreign_lookup_and_identity_collision(self):
        own = self.append()
        actor = Scope("project-a", "actor-b")
        actor_view = self.view(scope=actor)
        self.assert_error("NOT_FOUND", get_episode, view=actor_view, event_key=own.event_key)
        other_actor = self.append(self.request(scope=actor), actor_view)
        self.assertNotEqual(other_actor.event_key, own.event_key)
        self.assertEqual(self.db.execute("MATCH (c:CFEventContext) RETURN count(c) AS c").fetchall()[0]["c"], 2)
        self.put(project="project-b")
        project = Scope("project-b", "actor-a")
        project_view = self.view(scope=project)
        self.assert_error("NOT_FOUND", get_episode, view=project_view, event_key=own.event_key)
        other_project = self.append(self.request(scope=project, source_refs=(self.ref(project="project-b"),)), project_view)
        self.assertNotEqual(other_project.event_key, own.event_key)
        self.assert_error("INVALID_INPUT", append_episode, view=self.view(), request=self.request(scope=actor))
        self.db.execute("CREATE (:CFEpisode {project_id:'project-b',actor_id:'secret',key:'foreign-only',input_json:'SECRET'})")
        self.assertEqual(len(read_episodes(self.db, self.archive, view=self.view())), 1)
        prepared = prepare_event(self.request(event_id="collision"))
        self.db.execute("CREATE (:CFEpisode {project_id:'project-b',actor_id:'secret',key:$key,input_json:'SECRET'})", {"key": prepared.event_key})
        self.assert_error("STORE_INTEGRITY", append_episode, view=self.view(), request=self.request(event_id="collision"))

    def test_p09_stale_new_views_historical_cutoffs_and_timestamp_independence(self):
        zero = self.view()
        first = self.append(view=zero)
        one = self.view()
        self.append(self.request(event_id="second", occurred_at=None, observed_at="2020-01-01T00:00:00.000000Z"))
        self.assert_error("STALE_VIEW", append_episode, view=one, request=self.request(event_id="stale"))
        self.assertEqual([s.sequence for s in read_episodes(self.db, self.archive, view=one)], [1])
        self.assertEqual(read_episodes(self.db, self.archive, view=zero), ())
        self.assert_error("NOT_FOUND", get_episode, view=zero, event_key=first.event_key)
        self.put("s2", payload={"nodes": [], "links": []}, mode="INCREMENTAL")
        self.assert_error("STALE_VIEW", append_episode, view=EpisodeView(self.scope, "s1", 2), request=self.request(event_id="old-head"))
        third = self.append(self.request(event_id="third", occurred_at=None, observed_at="2010-01-01T00:00:00.000000Z"), self.view("s2"))
        historical = EpisodeView(self.scope, "s1", 3)
        self.assertEqual([s.sequence for s in read_episodes(self.db, self.archive, view=historical)], [1, 2])
        self.assert_error("NOT_FOUND", get_episode, view=historical, event_key=third.event_key)
        self.assertEqual(self.append(view=zero), replace(first, disposition=EncodeDisposition.REUSED))
        self.assert_error("STALE_VIEW", read_episodes, view=EpisodeView(self.scope, "s2", 4))
        self.assert_error("STALE_VIEW", read_episodes, view=EpisodeView(self.scope, "absent", 1))

    def test_p10_broken_archive_and_unready_foundations_block_every_operation(self):
        receipt = self.append()
        view = self.view()
        digest = hashlib.sha256(self.raw).hexdigest()
        path = self.archive.object_path(self.archive.reference_for("project-a", digest), project_id="project-a")
        for raw in (None, b"X" * len(self.raw)):
            if raw is None:
                path.unlink()
            else:
                path.write_bytes(raw)
            self.assertTrue((self.source / "f.txt").exists())
            self.assert_error("FOUNDATION_NOT_READY", capture_view, scope=self.scope, expected_head="s1")
            self.assert_error("FOUNDATION_NOT_READY", append_episode, view=view, request=self.request(event_id="new"))
            self.assert_error("FOUNDATION_NOT_READY", get_episode, view=view, event_key=receipt.event_key)
            self.assert_error("FOUNDATION_NOT_READY", read_episodes, view=view)
            path.write_bytes(self.raw)
        self.db.execute("CREATE (:CFExtractionSnapshot {project_id:'legacy',snapshot_id:'old',current:true})")
        import_graph(self.db, {"nodes":[dict(id="a",label="A",source_file="f.txt",source_location="L1")],"links":[]},
            project_id="unarchived", snapshot_id="s1", source_root=self.source)
        self.put(project="invalid")
        self.db.execute("MATCH (s:CFExtractionSnapshot {project_id:'invalid'}) SET s.snap_schema=99")
        for project, head in (("legacy", "old"), ("unarchived", "s1"), ("invalid", "s1"), ("empty", "s1")):
            self.assert_error("FOUNDATION_NOT_READY", capture_view, scope=Scope(project, "actor"), expected_head=head)
        self.assert_error("FOUNDATION_NOT_READY", capture_view, scope=self.scope, expected_head="wrong")

    def test_p11_actual_persisted_metadata_nodes_and_edges_corruption(self):
        corruptions = (
            "MATCH (e:CFEpisode {actor_id:$actor}) SET e.input_json='{}'",
            "MATCH (e:CFEpisode {actor_id:$actor}) SET e.record_digest='bad'",
            "MATCH (e:CFEpisode {actor_id:$actor}) SET e.sequence=2",
            "MATCH (e:CFEpisode {actor_id:$actor}) SET e.schema=99",
            "MATCH (e:CFEpisode {actor_id:$actor}) SET e.admitted_snapshot_sequence=2",
            "MATCH (c:CFEventContext {actor_id:$actor}) SET c.context_json='{}'",
            "MATCH (e:CFEpisode {actor_id:$actor})-[r:CF_EVENT_CONTEXT]->() DELETE r",
            "MATCH (e:CFEpisode {actor_id:$actor})-[r:CF_EVENT_SOURCE]->() DELETE r",
            "MATCH (e:CFEpisode {actor_id:$actor})-[r:CF_EVENT_SOURCE]->() SET r.source_json='{}'",
            "MATCH (e:CFEpisode {actor_id:$actor})-[r:CF_EVENT_SOURCE]->() SET r.key='bad'",
            "MATCH (e:CFEpisode {actor_id:$actor})-[r:CF_EVENT_CONTEXT]->() SET r.actor_id='foreign'",
            "MATCH (e:CFEpisode {actor_id:$actor})-[r:CF_EVENT_SOURCE]->(s) CREATE (e)-[copy:CF_EVENT_SOURCE]->(s) SET copy += properties(r)",
            "MATCH (e:CFEpisode {actor_id:$actor}) CREATE (copy:CFEpisode) SET copy += properties(e)",
            "MATCH (c:CFEventContext {actor_id:$actor}) CREATE (copy:CFEventContext) SET copy += properties(c)",
            "MATCH (e:CFEpisode {actor_id:$actor}), (s:CFExtractionSnapshot {project_id:'project-a',snapshot_id:'s1'}) CREATE (s)-[:CF_EVENT_UNEXPECTED]->(e)",
            "MATCH (e:CFEpisode {actor_id:$actor}) CREATE (e)-[:CF_EVENT_UNKNOWN]->(:Extra)",
            "MATCH (e:CFEpisode {actor_id:$actor})-[r:CF_EVENT_SOURCE]->(s) CREATE (copy:FakeSource) SET copy += properties(s) CREATE (e)-[new:CF_EVENT_SOURCE]->(copy) SET new += properties(r) DELETE r",
        )
        for index, query in enumerate(corruptions):
            scope = Scope("project-a", f"corrupt-{index}")
            self.append(self.request(scope=scope), self.view(scope=scope))
            view = self.view(scope=scope)
            self.db.execute(query, {"actor": scope.actor_id})
            with self.subTest(index=index):
                self.assert_error("STORE_INTEGRITY", read_episodes, view=view)
                self.assert_error("STORE_INTEGRITY", capture_view, scope=scope, expected_head="s1")
        self.assertEqual(self.view().max_sequence, 0)  # foreign actors not scanned

    def test_p15_read_retry_preserve_foundation_and_caller_transaction(self):
        foundation_before = self.fingerprint()
        receipt = self.append()
        after = self.fingerprint()
        # All original nodes, relationships and archival bytes remain present.
        self.assertTrue(set(foundation_before[0]).issubset(after[0]))
        self.assertTrue(set(foundation_before[1]).issubset(after[1]))
        self.assertEqual(foundation_before[2], after[2])
        view = self.view()
        with mock.patch.object(self.db, "commit", wraps=self.db.commit) as commit, \
             mock.patch.object(self.db, "rollback", wraps=self.db.rollback) as rollback:
            self.assertEqual(len(read_episodes(self.db, self.archive, view=view)), 1)
            get_episode(self.db, self.archive, view=view, event_key=receipt.event_key)
            self.assertEqual(self.append(view=view).disposition, EncodeDisposition.REUSED)
            commit.assert_not_called()
            rollback.assert_not_called()
        self.assertEqual(self.fingerprint(), after)
        self.db.autocommit = False
        self.db.execute("CREATE (:CallerPending {private:'must-not-commit'})")
        for function, kwargs in ((capture_view, dict(scope=self.scope, expected_head="s1")),
                                 (read_episodes, dict(view=view)),
                                 (append_episode, dict(view=view, request=self.request(event_id="new")))):
            self.assert_error("STORE_UNAVAILABLE", function, **kwargs)
            self.assertFalse(self.db.autocommit)
        self.db.rollback()
        self.db.autocommit = True
        self.assertEqual(self.fingerprint(), after)
        self.reopen(read_only=True)
        self.assertEqual(len(read_episodes(self.db, self.archive, view=view)), 1)
        self.assertEqual(self.fingerprint(), after)

    def test_p12_every_write_boundary_rolls_back_and_reopens(self):
        self.append()
        previous = self.fingerprint()
        request = self.request(event_id="new", context=replace(self.request().context, task_id="new-context"))
        for boundary in range(1, 6):  # context, episode, context/admitted/source bindings
            view = self.view()
            commit_states = []
            native_commit = self.db.commit
            def observe_commit():
                commit_states.append(self.db._transaction_open())
                return native_commit()
            with self.subTest(boundary=boundary), mock.patch.object(self.db, "commit", side_effect=observe_commit), \
                 mock.patch.object(self.db, "rollback", wraps=self.db.rollback) as rollback:
                self.assert_error("STORE_UNAVAILABLE", append_episode, view=view, request=request, fail_after=boundary)
                # The accepted Relate setter invokes commit after rollback;
                # the independent invariant is that no open tx is committed.
                self.assertEqual(commit_states, [False])
                self.assertEqual(rollback.call_count, 1)
            self.assertTrue(self.db.autocommit)
            self.reopen()
            self.assertEqual(self.fingerprint(), previous)
            self.assertEqual(len(read_episodes(self.db, self.archive, view=self.view())), 1)
        self.assertEqual(self.append(request).sequence, 2)

    def test_p13_uncertain_outcomes_discard_and_resolve_on_fresh_connection(self):
        class FaultConnection:
            """Fault injection over real Relate; not database crash verification."""
            def __init__(self, real, mode):
                self.real, self.mode = real, mode
                self.poisoned = self.known_commit = False
                self.commits = self.rollbacks = self.restores = 0

            @property
            def autocommit(self):
                return self.real.autocommit

            @autocommit.setter
            def autocommit(self, value):
                if value:
                    self.restores += 1
                    if self.poisoned:
                        raise AssertionError("must not restore autocommit on uncertain outcome")
                    if self.mode == "restore-failed" and self.known_commit:
                        self.poisoned = True
                        raise OSError("private restore failure")
                self.real.autocommit = value

            def __getattr__(self, name):
                if self.poisoned:
                    raise AssertionError("must discard, no automatic retry")
                return getattr(self.real, name)

            def commit(self):
                self.commits += 1
                if self.mode in ("committed", "restore-failed"):
                    self.real.commit()
                if self.mode == "restore-failed":
                    self.known_commit = True
                    return
                self.poisoned = True
                raise OSError("private indeterminate commit acknowledgment")

            def rollback(self):
                self.rollbacks += 1
                if self.mode == "rollback-failed":
                    self.poisoned = True
                    raise OSError("private rollback failure")
                self.real.rollback()

        for mode in ("uncommitted", "committed", "rollback-failed", "restore-failed"):
            scope = Scope("project-a", mode)
            request = self.request(scope=scope)
            view = self.view(scope=scope)
            faulty = FaultConnection(self.db, mode)
            with self.subTest(mode=mode):
                try:
                    with self.assertRaises(EpisodeStoreError) as caught:
                        append_episode(faulty, self.archive, view=view, request=request,
                                       fail_after=2 if mode == "rollback-failed" else None)
                    self.assertEqual(caught.exception.code, EpisodeStoreErrorCode.COMMIT_UNCERTAIN)
                    self.assertEqual(str(caught.exception), "COMMIT_UNCERTAIN")
                    self.assertEqual(faulty.commits, 0 if mode == "rollback-failed" else 1)
                    self.assertEqual(faulty.rollbacks, 0 if mode == "restore-failed" else 1)
                    self.assertEqual(faulty.restores, 1 if mode == "restore-failed" else 0)
                    self.assertFalse(self.db.autocommit)
                finally:
                    self.reopen()  # caller explicitly discards, never retries on faulty
                fresh = self.view(scope=scope)
                persisted = mode in ("committed", "restore-failed")
                self.assertEqual(fresh.max_sequence, 1 if persisted else 0)
                retry = self.append(request, fresh)
                self.assertEqual((retry.sequence, retry.admitted_snapshot_id), (1, "s1"))
                self.assertEqual(retry.disposition, EncodeDisposition.REUSED if persisted else EncodeDisposition.NEW)
                stored = read_episodes(self.db, self.archive, view=self.view(scope=scope))
                self.assertEqual(len(stored), 1)
                self.assertEqual(stored[0].episode, prepare_event(request))

    def test_p14_invalid_inputs_rejected_before_connection_access(self):
        class NoAccess:
            def __getattribute__(self, name):
                raise AssertionError("invalid input touched connection")
        for cutoff in (-1, True, 1.0, 2**63):
            with self.assertRaises(EpisodeStoreError) as caught:
                EpisodeView(self.scope, "s1", cutoff)
            self.assertEqual(caught.exception.code, EpisodeStoreErrorCode.INVALID_INPUT)
        for field, value in (("snapshot_id", "bad\x00"), ("snapshot_id", " s1"), ("scope", "project")):
            kwargs = dict(scope=self.scope, snapshot_id="s1", max_sequence=0)
            kwargs[field] = value
            with self.assertRaises(EpisodeStoreError):
                EpisodeView(**kwargs)
        request, view = self.request(), self.view()
        for fail_after in (0, -1, True, "1", 1.5):
            with self.assertRaises(EpisodeStoreError) as caught:
                append_episode(NoAccess(), self.archive, view=view, request=request, fail_after=fail_after)
            self.assertEqual(caught.exception.code, EpisodeStoreErrorCode.INVALID_INPUT)
        for request_field, value, code in (("payload", "x" * 16385, "LIMIT_EXCEEDED"),
                                           ("payload", "\ud800", "INVALID_INPUT"),
                                           ("event_id", "bad\x00", "INVALID_INPUT")):
            invalid = replace(request)
            object.__setattr__(invalid, request_field, value)
            with self.assertRaises(EpisodeStoreError) as caught:
                append_episode(NoAccess(), self.archive, view=view, request=invalid)
            self.assertEqual(caught.exception.code, EpisodeStoreErrorCode(code))
        with self.assertRaises(EpisodeStoreError):
            capture_view(NoAccess(), self.archive, scope=self.scope, expected_head="bad\x1fhead")
        with self.assertRaises(EpisodeStoreError):
            append_episode(NoAccess(), object(), view=view, request=request)
        with self.assertRaises(EpisodeStoreError):
            read_episodes(NoAccess(), self.archive, view={"scope": self.scope})

    def test_p12_staged_readback_revalidates_actual_source_endpoint(self):
        request, view = self.request(), self.view()
        before = self.fingerprint()
        original = self.db.execute
        injected = []
        def corrupt_endpoint(query, *args, **kwargs):
            result = original(query, *args, **kwargs)
            if "CREATE (e)-[r:CF_EVENT_SOURCE]" in query and not injected:
                injected.append(True)
                original("MATCH (s:CFSourceRevision {project_id:'project-a'}) SET s.sha256=$bad", {"bad": "f" * 64})
            return result
        with mock.patch.object(self.db, "execute", side_effect=corrupt_endpoint), \
             mock.patch("src.memory.episode_store.audit_foundation", wraps=__import__("src.memory.foundation_gate", fromlist=["audit_foundation"]).audit_foundation) as gate:
            with self.assertRaises(EpisodeStoreError) as caught:
                self.append(request, view)
            self.assertEqual(caught.exception.code, EpisodeStoreErrorCode.STORE_INTEGRITY)
            self.assertEqual(gate.call_count, 1)  # admission only, never inside transaction
        self.assertEqual(injected, [True])
        self.assertEqual(self.fingerprint(), before)

    def test_p14_actual_256_boundary_retry_at_cap_and_overfull_ledger(self):
        # Seed bounded ledger using the independently specified graph format and
        # accepted pure encoder; no patched limits and no fake database.
        first_request = self.request(source_refs=())
        first = self.append(first_request)
        scope_wire = self.scope.to_wire()
        context_key = H(["cf-event-context/v1", scope_wire, first_request.to_wire()["context"]])
        snapshot_key = hashlib.sha256(b"snapshot\x1fproject-a\x1fs1").hexdigest()
        self.db.autocommit = False
        try:
            for sequence in range(2, 256):
                prepared = prepare_event(self.request(event_id=f"seed-{sequence}", source_refs=()))
                props = dict(schema=1, key=prepared.event_key, project_id="project-a", actor_id="actor-a",
                    producer_id="agent-a", event_id=f"seed-{sequence}", sequence=sequence,
                    admitted_snapshot_id="s1", admitted_snapshot_sequence=1, context_key=context_key,
                    content_hash=prepared.content_hash, record_digest=prepared.record_digest, input_json=C(prepared.input.to_wire()))
                self.db.execute("CREATE (e:CFEpisode) SET e += $props", {"props": props})
                edge_scope = dict(project_id="project-a", actor_id="actor-a")
                self.db.execute("MATCH (e:CFEpisode {key:$event}), (c:CFEventContext {key:$context}) CREATE (e)-[r:CF_EVENT_CONTEXT]->(c) SET r += $props",
                    dict(event=prepared.event_key, context=context_key, props=dict(edge_scope, key=H(["event-context-binding/v1", prepared.event_key, context_key]))))
                self.db.execute("MATCH (e:CFEpisode {key:$event}), (s:CFExtractionSnapshot {key:$snapshot}) CREATE (e)-[r:CF_EVENT_ADMITTED]->(s) SET r += $props",
                    dict(event=prepared.event_key, snapshot=snapshot_key, props=dict(edge_scope, key=H(["event-admitted/v1", prepared.event_key, "s1"]))))
            self.db.commit()
        finally:
            self.db.autocommit = True
        view = self.view()
        self.assertEqual(view.max_sequence, 255)
        last_request = self.request(event_id="last", payload="x" * 16384, source_refs=())
        last = self.append(last_request, view)
        self.assertEqual((last.sequence, last.disposition), (256, EncodeDisposition.NEW))
        cap_view = self.view()
        self.assertEqual(cap_view.max_sequence, 256)
        before = self.fingerprint()
        self.assertEqual(self.append(last_request, view), replace(last, disposition=EncodeDisposition.REUSED))
        self.assertEqual(self.append(first_request, EpisodeView(self.scope, "s1", 0)), replace(first, disposition=EncodeDisposition.REUSED))
        self.assertEqual(self.fingerprint(), before)
        self.assert_error("LIMIT_EXCEEDED", append_episode, view=cap_view, request=self.request(event_id="257", source_refs=()))
        self.assertEqual(len(read_episodes(self.db, self.archive, view=cap_view)), 256)
        self.db.execute("CREATE (:CFEpisode {project_id:'project-a',actor_id:'actor-a',key:'257'})")
        self.assert_error("LIMIT_EXCEEDED", read_episodes, view=cap_view)

    def test_p11_strict_json_duplicate_keys_nonfinite_extra_and_noncanonical(self):
        for index, change in enumerate(("duplicate", "nonfinite", "extra", "whitespace", "schema-bool", "too-large")):
            scope = Scope("project-a", "json-" + str(index))
            self.append(self.request(scope=scope, source_refs=()), self.view(scope=scope))
            view = self.view(scope=scope)
            p = dict(self.db.execute("MATCH (e:CFEpisode {actor_id:$actor}) RETURN properties(e) AS p", {"actor": scope.actor_id}).fetchall()[0]["p"])
            text = p["input_json"]
            if change == "duplicate":
                text = text[:-1] + ',"schema":1}'
            elif change == "nonfinite":
                text = text.replace('"schema":1', '"schema":NaN')
            elif change == "extra":
                text = text[:-1] + ',"truth":true}'
            elif change == "schema-bool":
                text = text.replace('"schema":1', '"schema":true')
            elif change == "too-large":
                text = " " * 1048577
            else:
                text += " "
            self.db.execute("MATCH (e:CFEpisode {actor_id:$actor}) SET e.input_json=$text", {"actor": scope.actor_id, "text": text})
            with self.subTest(change=change):
                self.assert_error("STORE_INTEGRITY", read_episodes, view=view)

    def test_p10_malformed_stored_current_head_is_unready_foundation(self):
        view = self.view()
        self.db.execute("MATCH (s:CFExtractionSnapshot {project_id:'project-a'}) SET s.snapshot_id=' '")
        self.assert_error("FOUNDATION_NOT_READY", read_episodes, view=view)
        self.assert_error("FOUNDATION_NOT_READY", append_episode, view=view, request=self.request(source_refs=()))

    def test_p13_rollback_returning_with_open_transaction_is_uncertain(self):
        request, view = self.request(), self.view()
        before = self.fingerprint()
        # A faulty rollback acknowledgment must never enable auto-commit.
        with mock.patch.object(self.db, "rollback", return_value=None):
            with self.assertRaises(EpisodeStoreError) as caught:
                self.append(request, view, fail_after=2)
            self.assertEqual(caught.exception.code, EpisodeStoreErrorCode.COMMIT_UNCERTAIN)
            self.assertFalse(self.db.autocommit)
            self.assertTrue(self.db._transaction_open())
        self.reopen()
        self.assertEqual(self.fingerprint(), before)
        self.assertEqual(self.append(request).disposition, EncodeDisposition.NEW)

    def test_p06_independent_archive_verification_and_prior_snapshot_context(self):
        request, view = self.request(), self.view()
        # Inject failure ONLY at this store's independent ARCH read, after the
        # actual GATE succeeds. The native graph and archive remain real.
        from src.evidence_archive import ArchiveError
        for error in (ArchiveError("private path", "MISSING"), OSError("private native read failure")):
            with mock.patch("src.memory.episode_store.read_archived_source", side_effect=error):
                code = "SOURCE_UNAVAILABLE" if isinstance(error, ArchiveError) else "STORE_UNAVAILABLE"
                self.assert_error(code, append_episode, view=view, request=request)
        with mock.patch("src.memory.episode_store.read_archived_source", return_value=b"wrong bytes"):
            self.assert_error("SOURCE_UNAVAILABLE", append_episode, view=view, request=request)
        self.put("s2", payload={"nodes": [], "links": []}, mode="INCREMENTAL")
        accepted = self.append(replace(request, context=replace(request.context, prior_snapshot_id="s1")), self.view("s2"))
        self.assertEqual(accepted.admitted_snapshot_id, "s2")
        stored = get_episode(self.db, self.archive, view=self.view("s2"), event_key=accepted.event_key)
        self.assertEqual(stored.episode.input.context.prior_snapshot_id, "s1")

    def test_p11_coherent_future_source_wire_is_not_historical_evidence(self):
        request = self.request()
        receipt = self.append(request)
        self.put("s2", payload={"nodes": [], "links": []}, mode="INCREMENTAL")
        newer = replace(request, source_refs=(replace(request.source_refs[0], snapshot_id="s2"),))
        coherent = prepare_event(newer)
        self.assertEqual(coherent.event_key, receipt.event_key)
        self.db.execute("MATCH (e:CFEpisode {key:$key}) SET e.input_json=$wire,e.record_digest=$digest",
                        dict(key=receipt.event_key, wire=C(coherent.input.to_wire()), digest=coherent.record_digest))
        self.assert_error("STORE_INTEGRITY", read_episodes, view=EpisodeView(self.scope, "s2", 1))

    def test_p15_actual_read_only_retry_and_failed_new_write_preserve_state(self):
        receipt = self.append()
        self.reopen(read_only=True)
        view = self.view()
        before = self.fingerprint()
        with mock.patch.object(self.db, "commit", wraps=self.db.commit) as commit, \
             mock.patch.object(self.db, "rollback", wraps=self.db.rollback) as rollback:
            self.assertEqual(self.append(view=view), replace(receipt, disposition=EncodeDisposition.REUSED))
            commit.assert_not_called()
            rollback.assert_not_called()
        # Native Relate rejects this write at commit. P5 mandates uncertain
        # handling for ANY commit exception, including a read-only rejection.
        with self.assertRaises(EpisodeStoreError) as caught:
            self.append(self.request(event_id="new"), view)
        self.assertEqual(caught.exception.code, EpisodeStoreErrorCode.COMMIT_UNCERTAIN)
        self.assertFalse(self.db.autocommit)
        self.reopen(read_only=True)
        self.assertEqual(self.fingerprint(), before)

    def test_p14_operational_read_failures_are_sanitized_and_never_mutate(self):
        receipt = self.append()
        view = self.view()
        before = self.fingerprint()
        original = self.db.execute
        for fragment in ("s.snapshot_id AS snapshot_id", "RETURN properties(e) AS p,id(e)",
                         "RETURN type(r) AS type,properties(r)"):
            calls = []
            def unavailable(query, *args, **kwargs):
                if fragment in query:
                    calls.append(query)
                    raise OSError("private database path and secret")
                return original(query, *args, **kwargs)
            with self.subTest(fragment=fragment), mock.patch.object(self.db, "execute", side_effect=unavailable):
                with self.assertRaises(EpisodeStoreError) as caught:
                    get_episode(self.db, self.archive, view=view, event_key=receipt.event_key)
                # The HEAD lookup is store I/O; GATE's own query faults are
                # FOUNDATION_NOT_READY. Neither can produce a partial result.
                self.assertEqual(caught.exception.code, EpisodeStoreErrorCode.STORE_UNAVAILABLE)
                self.assertEqual(str(caught.exception), "STORE_UNAVAILABLE")
                self.assertEqual(len(calls), 1)
            self.assertEqual(self.fingerprint(), before)
        self.db.close()
        with self.assertRaises(EpisodeStoreError) as caught:
            read_episodes(self.db, self.archive, view=view)
        self.assertEqual(caught.exception.code, EpisodeStoreErrorCode.STORE_UNAVAILABLE)
