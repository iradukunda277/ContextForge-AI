"""SNAP v1.1 independent acceptance tests using isolated Relate 1.5.0 stores."""
import copy
import hashlib
import json
import tempfile
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import relate

from src.snapshot_membership import (
    canonical, H, K, plan, batch_object, SnapshotConflictError,
    SnapshotIntegrityError, LegacySnapshotError, SnapshotNotFoundError,
)
from src.relate_adapter import (
    import_graph, prepare_import, ImportValidationError,
    get_snapshot, snapshot_nodes, snapshot_relationships,
    current_relationships, historical_relationships,
)
from src.evidence_archive import EvidenceArchive, ArchiveError


class SnapshotTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.source = self.root / "source"
        self.source.mkdir()
        self.archive_root = self.root / "archive"
        self.archive_root.mkdir()
        self.archive = EvidenceArchive(self.archive_root)
        (self.source / "f.txt").write_bytes(b"first\nsecond\n")
        self.path = self.root / "db.rl"
        self.db = relate.connect(str(self.path))
        self.addCleanup(self.db.close)

    def payload(self):
        return {"nodes": [self.node("a", "A"), self.node("b", "B")],
                "links": [self.link()]}

    def node(self, ident, label):
        return dict(id=ident, label=label, source_file="f.txt", source_location="L1")

    def link(self, ident="e", source="a", target="b"):
        return dict(id=ident, source=source, target=target, relation="supports",
                    source_file="f.txt", source_location="L2")

    def put(self, snapshot="s1", payload=None, **kwargs):
        return import_graph(self.db, self.payload() if payload is None else payload,
                            project_id=kwargs.pop("project_id", "p"), snapshot_id=snapshot,
                            source_root=self.source, **kwargs)

    def test_reference_plan_and_independent_digest(self):
        nodes = [dict(id="a", label="A", sha256="a"*64), dict(id="x", label="X", sha256="c"*64)]
        links = [dict(id="e", source="a", target="x")]
        n, l, nn, nl, digest = plan("p", "s1", "FULL", {}, {}, nodes, links)
        self.assertEqual(digest, "3cbaf83d76b791b2646d223d7fc57ac23d4fb16a193dabfdaeb22f63a6838fd7")
        self.assertNotEqual(K("node-observation/v1", "p\x1fs", "x", "a"),
                            K("node-observation/v1", "p", "s\x1fx", "a"))
        inherited = plan("p", "s2", "INCREMENTAL", n, l, [], [])
        self.assertEqual(inherited[0]["a"], n["a"])
        self.assertEqual(inherited[2], {})

    def test_canonical_batch_literal_and_numeric_normalization(self):
        payload = self.payload()
        payload["links"][0].update(weight=-0.0, confidence_score=1)
        prepared = prepare_import(payload, project_id="p", snapshot_id="s", source_root=self.source)
        actual = batch_object(prepared, "FULL")
        sha = hashlib.sha256(b"first\nsecond\n").hexdigest()
        expected = dict(schema=1, project_id="p", snapshot_id="s", mode="FULL", graphify_version="unknown",
                        nodes=[dict(id=i, label=i.upper(), source_file="f.txt", source_location="L1", sha256=sha) for i in ("a", "b")],
                        links=[dict(id="e", source="a", target="b", relation="supports", source_file="f.txt", source_location="L2", sha256=sha,
                                    confidence=None, confidence_score=1.0, context=None, weight=0.0)])
        literal = json.dumps(expected, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
        self.assertEqual(canonical(actual), literal)
        self.assertEqual(H(actual), hashlib.sha256(literal.encode()).hexdigest())

    def test_invalid_numbers_rejected_before_database_contact(self):
        class Sentinel:
            def __getattr__(self, attr):
                raise AssertionError("unexpected database access")
        for field in ("weight", "confidence_score"):
            for value in (True, float("nan"), float("inf"), -float("inf"), 10**400):
                with self.subTest(field=field, value=type(value).__name__):
                    payload = self.payload()
                    payload["links"][0][field] = value
                    with self.assertRaises(ImportValidationError):
                        import_graph(Sentinel(), payload, project_id="p", snapshot_id="s", source_root=self.source)

    def test_full_snapshot_has_complete_immutable_membership(self):
        receipt = self.put()
        snap = get_snapshot(self.db, "p", "s1")
        self.assertEqual((snap.sequence, snap.parent_snapshot_id), (1, None))
        self.assertEqual(receipt.batch_digest, snap.batch_digest)
        nodes = snapshot_nodes(self.db, "p", "s1")
        self.assertEqual([(n["id"], n["label"], n["observed_snapshot_id"]) for n in nodes],
                         [("a", "A", "s1"), ("b", "B", "s1")])
        self.assertEqual(snapshot_relationships(self.db, "p", "s1")[0]["id"], "e")
        with self.assertRaises((TypeError, AttributeError)):
            nodes[0]["label"] = "mutate"

    def test_identical_and_historical_retry_do_not_write_or_move_head(self):
        first = self.put()
        second = self.put("s2", {"nodes": [], "links": []})
        payload = self.payload()
        payload["nodes"].reverse()
        with mock.patch.object(self.db, "execute", wraps=self.db.execute) as execute:
            retry = self.put(payload=payload)
        self.assertTrue(retry.reused)
        self.assertEqual((retry.batch_digest, retry.sequence), (first.batch_digest, 1))
        self.assertFalse(any(any(w in c.args[0] for w in ("CREATE", " SET ", "MERGE", "DELETE"))
                             for c in execute.call_args_list))
        self.assertTrue(get_snapshot(self.db, "p", "s2").current)
        self.assertEqual(snapshot_nodes(self.db, "p", "s2"), ())
        self.assertEqual(second.node_count, 0)

    def test_same_id_material_conflict_rejected_without_new_blobs(self):
        self.put(archive=self.archive)
        for field, value in (("label", "changed"), ("source_location", "L2")):
            with self.subTest(field=field):
                payload = self.payload()
                payload["nodes"][0][field] = value
                before = self.fingerprint()
                with self.assertRaises(SnapshotConflictError):
                    self.put(payload=payload, archive=self.archive)
                self.assertEqual(self.fingerprint(), before)

    def fingerprint(self):
        return ({p.relative_to(self.archive_root).as_posix(): p.read_bytes()
                 for p in self.archive_root.rglob("*") if p.is_file()},
                self.db.execute("MATCH (n) RETURN properties(n) AS p ORDER BY n.key").fetchall(),
                self.db.execute("MATCH (a)-[r]->(b) RETURN properties(a) AS a, properties(r) AS r, properties(b) AS b ORDER BY r.key").fetchall())

    def test_incremental_inheritance_label_and_empty_boundary(self):
        self.put()
        old = snapshot_nodes(self.db, "p", "s1")
        result = self.put("s2", {"nodes":[self.node("a", "new")], "links":[]}, mode="INCREMENTAL")
        self.assertEqual((result.node_count, result.link_count, result.sequence, result.parent_snapshot_id), (1, 0, 2, "s1"))
        now = snapshot_nodes(self.db, "p", "s2")
        self.assertEqual([(n["label"],n["observed_snapshot_id"]) for n in now], [("new","s2"),("B","s1")])
        self.assertEqual(snapshot_nodes(self.db, "p", "s1"), old)
        self.assertEqual(current_relationships(self.db, "p")[0]["snapshot"], "s1")
        self.assertEqual(historical_relationships(self.db, "p"), [])
        empty = self.put("s3", {"nodes":[],"links":[]}, mode="INCREMENTAL")
        self.assertEqual(empty.node_count, 0)
        self.assertEqual(snapshot_nodes(self.db, "p", "s3"), now)
        self.assertEqual(snapshot_relationships(self.db, "p", "s3")[0]["observed_snapshot_id"], "s1")

    def test_incremental_new_edge_and_replaced_endpoints_have_one_projection(self):
        self.put()
        self.put("s2", {"nodes":[self.node("c", "C")], "links":[self.link("e", "a", "c")]}, mode="INCREMENTAL")
        current = current_relationships(self.db, "p")
        self.assertEqual([(r["source"],r["target"]) for r in current], [("a","c")])
        self.assertEqual(historical_relationships(self.db, "p")[0]["target"], "b")
        raw = self.db.execute("MATCH ()-[r:CF_RELATES {project_id:'p', active:true}]->() RETURN count(r) AS c").fetchall()
        self.assertEqual(raw[0]["c"], 1)
        self.put("s3", {"nodes":[], "links":[self.link("another", "b", "c")]}, mode="INCREMENTAL")
        self.assertEqual(len(current_relationships(self.db, "p")), 2)

    def test_as_of_relationships_reject_corrupt_member_instead_of_projection_fallback(self):
        self.put()
        self.db.execute("MATCH (o:CFLinkObservation {project_id:'p'}) SET o.context='corrupt'")
        for read in (snapshot_relationships,):
            with self.assertRaises(SnapshotIntegrityError):
                read(self.db, "p", "s1")
        with self.assertRaises(SnapshotIntegrityError):
            current_relationships(self.db, "p")

    def test_a_b_a_occurrences_retain_original_attributes_and_deduplicate_bytes(self):
        originals = []
        for sid, data, locator, score in (("s1", b"A\nline\n", "L1", .2),
                                          ("s2", b"B\nline\n", "L2", .4),
                                          ("s3", b"A\nline\n", "L1", .2)):
            (self.source / "f.txt").write_bytes(data)
            payload = self.payload()
            payload["links"][0].update(source_location=locator, confidence_score=score)
            self.put(sid, payload, archive=self.archive)
            originals.append(snapshot_relationships(self.db, "p", sid)[0])
        self.assertEqual(len({o["key"] for o in originals}), 3)
        self.assertEqual(originals[0]["sha256"], originals[2]["sha256"])
        self.assertEqual(len(list((self.archive_root/"v1").glob("*/sha256/*/*"))), 2)
        self.assertEqual(self.db.execute("MATCH (s:CFSourceRevision) RETURN count(s) AS c").fetchall()[0]["c"], 2)
        for index, obs in enumerate(originals):
            self.assertEqual(snapshot_relationships(self.db, "p", f"s{index+1}")[0], obs)
        self.put("s4", dict(nodes=self.payload()["nodes"], links=[dict(self.link(), confidence_score=.7)]))
        self.assertEqual(snapshot_relationships(self.db, "p", "s1")[0]["confidence_score"], .2)
        self.assertEqual(len(historical_relationships(self.db, "p")), 3)

    def test_full_omissions_and_empty_full_preserve_old_history(self):
        self.put()
        self.put("s2", {"nodes":[self.node("a", "single")], "links":[]})
        self.assertEqual(len(snapshot_nodes(self.db, "p", "s1")), 2)
        self.assertEqual(len(snapshot_nodes(self.db, "p", "s2")), 1)
        self.assertEqual(current_relationships(self.db, "p"), [])
        self.assertEqual(len(historical_relationships(self.db, "p")), 1)
        self.put("s3", {"nodes":[],"links":[]})
        self.assertEqual(snapshot_nodes(self.db, "p", "s3"), ())
        self.assertEqual(self.db.execute("MATCH (n:CFEntity {current:true}) RETURN count(n) AS c").fetchall()[0]["c"], 0)
        self.assertEqual(len(snapshot_relationships(self.db, "p", "s1")), 1)

    def test_invalid_batches_and_parent_assertions_fail_before_publication(self):
        self.put(archive=self.archive)
        before = self.fingerprint()
        for kwargs in (dict(mode="bad"), dict(expected_parent_snapshot_id="wrong"), dict(fail_after=True), dict(fail_after=0)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ImportValidationError):
                self.put("s2", archive=self.archive, **kwargs)
            self.assertEqual(self.fingerprint(), before)
        payload = self.payload()
        payload["links"][0]["target"] = "missing"
        for mode in ("FULL", "INCREMENTAL"):
            with self.subTest(mode=mode), self.assertRaises(ImportValidationError):
                self.put("s2", payload, mode=mode, archive=self.archive)
            self.assertEqual(self.fingerprint(), before)
        duplicate = self.payload()
        duplicate["nodes"].append(duplicate["nodes"][0])
        with self.assertRaises(ImportValidationError):
            self.put("s2", duplicate, archive=self.archive)
        self.put("s2", archive=self.archive, expected_parent_snapshot_id="s1")
        self.put("s3")
        self.assertTrue(self.put("s2", archive=self.archive, expected_parent_snapshot_id="s1").reused)
        with self.assertRaises(SnapshotConflictError):
            self.put("s2", archive=self.archive, expected_parent_snapshot_id="s3")

    def test_project_isolation_and_legacy_delimiter_key_collisions(self):
        self.put(project_id="p")
        self.put(project_id="q")
        self.assertNotEqual(snapshot_nodes(self.db, "p", "s1")[0]["key"],
                            snapshot_nodes(self.db, "q", "s1")[0]["key"])
        with self.assertRaises(SnapshotNotFoundError):
            get_snapshot(self.db, "foreign", "s1")
        self.put("x", project_id="p\x1fs")
        before = self.fingerprint()
        with self.assertRaises(SnapshotConflictError):
            self.put("s\x1fx", project_id="p")
        self.assertEqual(self.fingerprint(), before)
        self.put("one", {"nodes":[self.node("b", "B")], "links":[]}, project_id="scope\x1fa")
        before = self.fingerprint()
        with self.assertRaises(SnapshotConflictError):
            self.put("two", {"nodes":[self.node("a\x1fb", "B")], "links":[]}, project_id="scope")
        self.assertEqual(self.fingerprint(), before)

    def test_implicit_and_explicit_link_collisions_rejected_but_explicit_changes_allowed(self):
        payload = dict(nodes=[self.node(i,i) for i in ("a","b","b\x1fc")], links=[])
        first = self.link(source="a",target="b\x1fc")
        first.pop("id")
        first["relation"] = "d"
        payload["links"] = [first]
        self.put(payload=payload)
        ident = snapshot_relationships(self.db,"p","s1")[0]["id"]
        changed = copy.deepcopy(payload)
        changed["links"][0].update(target="b", relation="c\x1fd")
        for explicit in (False,True):
            if explicit:
                changed["links"][0]["id"] = ident
            before = self.fingerprint()
            with self.assertRaises(SnapshotConflictError):
                self.put("s2", changed)
            self.assertEqual(self.fingerprint(), before)

    def test_unversioned_projects_fail_closed_and_legacy_reads_remain_usable(self):
        self.db.execute("CREATE (:CFExtractionSnapshot {key:$key, project_id:'legacy',snapshot_id:'old',current:true})",
                        {"key":hashlib.sha256(b"snapshot\x1flegacy\x1fold").hexdigest()})
        self.assertEqual(current_relationships(self.db, "legacy"), [])
        self.assertEqual(historical_relationships(self.db, "legacy"), [])
        before = self.fingerprint()
        with self.assertRaises(LegacySnapshotError):
            self.put("new", project_id="legacy", archive=self.archive)
        self.assertEqual(self.fingerprint(), before)
        with self.assertRaises(LegacySnapshotError):
            get_snapshot(self.db, "legacy", "old")
        self.put()  # A fresh project in the mixed database is allowed.

    def test_archived_retry_verifies_missing_and_corrupt_bytes_without_repair(self):
        self.put(archive=self.archive)
        digest = hashlib.sha256((self.source/"f.txt").read_bytes()).hexdigest()
        path = self.archive.path_for("p", digest)
        original = path.read_bytes()
        for data, code in ((None,"MISSING"), (b"X"*len(original),"HASH_MISMATCH")):
            with self.subTest(code=code):
                if data is None:
                    path.unlink()
                else:
                    path.write_bytes(data)
                before = self.fingerprint()
                with self.assertRaises(ArchiveError) as ctx:
                    self.put(archive=self.archive)
                self.assertEqual(ctx.exception.code, code)
                self.assertEqual(self.fingerprint(), before)
                path.write_bytes(original)
        with mock.patch.object(self.db, "execute", wraps=self.db.execute) as execute:
            self.assertTrue(self.put(archive=self.archive).reused)
        self.assertFalse(any(" SET " in c.args[0] or "CREATE" in c.args[0] for c in execute.call_args_list))

    def test_same_id_archive_upgrade_conflicts_new_id_backfills_without_observation_mutation(self):
        self.put()
        old = snapshot_nodes(self.db, "p", "s1")
        before = self.fingerprint()
        with self.assertRaisesRegex(SnapshotConflictError, "new snapshot ID"):
            self.put(archive=self.archive)
        self.assertEqual(self.fingerprint(), before)
        self.put("s2", archive=self.archive)
        self.assertEqual(snapshot_nodes(self.db, "p", "s1"), old)
        self.assertTrue(self.put(archive=self.archive).reused)
        # Backfilled revision permits a later archived retry, without an upgrade write.
        self.assertEqual(self.db.execute("MATCH (s:CFSourceRevision) RETURN s.archive_ref AS r").fetchall()[0]["r"],
                         self.archive.reference_for("p",old[0]["sha256"]))

    def test_populated_rollback_at_membership_projection_and_head_writes(self):
        self.put()
        # Determine actual transaction write boundaries from a rolled-back trial.
        from src import snapshot_membership as sm
        writes = []
        real_write = sm.write_graph
        def capture_write(execute, *args):
            def track(query, params):
                writes.append(query)
                return execute(query, params)
            real_write(track, *args)
        with mock.patch.object(sm, "write_graph", capture_write):
            self.put("trial")
        points = {i+1 for i,q in enumerate(writes) if any(x in q for x in ("CF_SNAP_", "CF_RELATES", "CF_EVIDENCE", "CFExtractionSnapshot"))}
        before = self.fingerprint()
        for point in sorted(points):
            with self.subTest(write=point), self.assertRaises(RuntimeError):
                self.put("failed", fail_after=point)
            self.assertEqual(self.fingerprint(), before)
        with mock.patch.object(self.db,"commit",side_effect=RuntimeError("commit failure")):
            with self.assertRaises(RuntimeError):
                self.put("commit-failed")
        self.assertEqual(self.fingerprint(), before)

    def assert_corrupt_read_rejected(self, query, params=None, snapshot="s2"):
        self.db.autocommit = False
        try:
            self.db.execute(query, params or {})
            with self.assertRaises((SnapshotIntegrityError, LegacySnapshotError)):
                get_snapshot(self.db, "p", snapshot)
        finally:
            self.db.rollback()
            self.db.autocommit = True

    def test_deleted_member_altered_field_and_swapped_origin_fail_closed(self):
        self.put()
        self.put("s2", {"nodes":[self.node("a","changed")],"links":[]}, mode="INCREMENTAL")
        mutations = [
            "MATCH (s:CFExtractionSnapshot {snapshot_id:'s2'})-[m:CF_SNAP_NODE]->() DELETE m",
            "MATCH (o:CFNodeObservation {observed_snapshot_id:'s1'}) SET o.label='corrupt'",
            "MATCH (o:CFNodeObservation {observed_snapshot_id:'s2'}) SET o.observed_snapshot_id='s1'",
            "MATCH (s:CFExtractionSnapshot {snapshot_id:'s2'}) SET s.membership_digest='"+"0"*64+"'",
            "MATCH (s:CFExtractionSnapshot {snapshot_id:'s2'}) SET s.batch_digest='"+"0"*64+"'",
            "MATCH (s:CFExtractionSnapshot {snapshot_id:'s1'}) SET s.sequence=99",
        ]
        for query in mutations:
            with self.subTest(query=query):
                self.assert_corrupt_read_rejected(query)

    def test_cross_scope_membership_source_and_origin_bindings_fail_closed(self):
        self.put()
        self.put("s2", {"nodes":[],"links":[]}, mode="INCREMENTAL")
        self.put(project_id="foreign")
        mutations = [
            "MATCH (s:CFExtractionSnapshot {project_id:'p',snapshot_id:'s2'})-[m:CF_SNAP_NODE]->() SET m.project_id='foreign'",
            "MATCH (o:CFLinkObservation {project_id:'p'}) SET o.project_id='foreign'",
            "MATCH (s:CFSourceRevision {project_id:'p'}) SET s.project_id='foreign'",
            "MATCH (s:CFSourceRevision {project_id:'p'}) SET s.revision_id='wrong'",
            "MATCH (s:CFExtractionSnapshot {project_id:'p',snapshot_id:'s1'})-[e:CF_OBS_ORIGIN]->() SET e.project_id='foreign'",
            "MATCH (o:CFNodeObservation {project_id:'p'})-[e:CF_OBS_SOURCE]->(s) DELETE e",
        ]
        for query in mutations:
            with self.subTest(query=query):
                self.assert_corrupt_read_rejected(query)

    def test_restart_read_only_subprocess_recovers_exact_history_and_current(self):
        self.put(archive=self.archive)
        self.put("s2", {"nodes":[self.node("a","changed")],"links":[]}, mode="INCREMENTAL",archive=self.archive)
        expected = dict(nodes=[dict(x) for x in snapshot_nodes(self.db,"p","s1")],
                        current=current_relationships(self.db,"p"),
                        digest=get_snapshot(self.db,"p","s1").batch_digest)
        (self.source/"f.txt").unlink()
        self.db.close()
        code = '''
import json,sys,relate
from src.relate_adapter import snapshot_nodes,current_relationships,get_snapshot
from src.evidence_archive import read_archived_source,EvidenceArchive
with relate.connect(sys.argv[1],read_only=True) as db:
    nodes=[dict(x) for x in snapshot_nodes(db,"p","s1")]
    assert get_snapshot(db,"p","s2").sequence == 2
    original=read_archived_source(db,EvidenceArchive(sys.argv[2]),project_id="p",revision_id=nodes[0]["source_revision_id"])
    assert original == b"first\\nsecond\\n"
    print(json.dumps(dict(nodes=nodes,current=current_relationships(db,"p"),digest=get_snapshot(db,"p","s1").batch_digest)))
'''
        result = subprocess.run([sys.executable,"-c",code,str(self.path),str(self.archive_root)],capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(json.loads(result.stdout),expected)

    def test_typed_observation_source_and_entity_labels_are_required(self):
        self.put()
        self.put("s2", {"nodes":[],"links":[]}, mode="INCREMENTAL")
        for label in ("CFNodeObservation", "CFLinkObservation", "CFSourceRevision", "CFEntity"):
            with self.subTest(label=label):
                self.assert_corrupt_read_rejected(f"MATCH (o:{label} {{project_id:'p'}}) REMOVE o:{label}")

    def test_evidence_origin_keys_and_schema_boolean_are_rejected(self):
        self.put()
        self.put("s2", {"nodes":[],"links":[]}, mode="INCREMENTAL")
        for edge in ("CF_OBS_SOURCE", "CF_OBS_ORIGIN", "CF_OBS_ENTITY"):
            with self.subTest(edge=edge):
                self.assert_corrupt_read_rejected(f"MATCH ()-[e:{edge} {{project_id:'p'}}]->() SET e.key='wrong'")
        self.assert_corrupt_read_rejected("MATCH (s:CFExtractionSnapshot {project_id:'p'}) SET s.snap_schema=true")

    def test_canonical_optional_order_unknown_fields_and_material_change(self):
        payload = self.payload()
        payload["links"][0].update(weight=-0.0,confidence_score=1,context=None)
        first = self.put(payload=payload)
        retry = copy.deepcopy(payload)
        retry["nodes"].reverse()
        retry["links"][0].update(weight=0,confidence_score=1.0,unknown="ignored")
        self.assertTrue(self.put(payload=retry).reused)
        self.assertEqual(self.put(payload=retry).batch_digest,first.batch_digest)
        for changed in (dict(mode="INCREMENTAL"),):
            with self.assertRaises(SnapshotConflictError):
                self.put(payload=payload,**changed)
        for field in ("weight", "confidence_score", "context", "confidence"):
            candidate=copy.deepcopy(payload)
            candidate["links"][0][field] = "changed" if field in ("context","confidence") else .5
            with self.subTest(field=field), self.assertRaises(SnapshotConflictError):
                self.put(payload=candidate)

    def test_hash_conflict_and_archived_populated_rollback_report_orphans(self):
        from src.evidence_archive import reconcile_archive
        self.put(archive=self.archive)
        original_nodes = snapshot_nodes(self.db,"p","s1")
        (self.source/"f.txt").write_bytes(b"new content\nsecond\n")
        before = self.fingerprint()
        with self.assertRaises(SnapshotConflictError):
            self.put(archive=self.archive)
        self.assertEqual(self.fingerprint(),before)
        with self.assertRaises(ArchiveError) as ctx:
            self.put("s2",archive=self.archive,fail_after=12)
        self.assertEqual(ctx.exception.code,"GRAPH_COMMIT_FAILURE")
        after = self.fingerprint()
        self.assertEqual(after[1:],before[1:])
        self.assertEqual(snapshot_nodes(self.db,"p","s1"),original_nodes)
        digest=hashlib.sha256(b"new content\nsecond\n").hexdigest()
        self.assertIn(self.archive.reference_for("p",digest),reconcile_archive(self.db,self.archive,project_id="p").unreferenced)
        self.assertEqual(list(self.archive_root.glob("v1/*/.staging/*")),[])

    def test_cross_scope_endpoint_rewire_and_reverse_implicit_collision(self):
        self.put()
        self.put("s2",{"nodes":[],"links":[]},mode="INCREMENTAL")
        self.put(project_id="foreign")
        self.assert_corrupt_read_rejected("""MATCH (o:CFNodeObservation {project_id:'p',node_id:'a'})-[e:CF_OBS_ENTITY]->(),
            (n:CFEntity {project_id:'foreign',entity_id:'a'}) DELETE e
            CREATE (o)-[:CF_OBS_ENTITY {project_id:'p',key:'foreign-rewire'}]->(n)""")
        implicit=self.link()
        implicit.pop("id")
        ident=hashlib.sha256("\x1f".join(["relationship","a","b","supports","f.txt","L2"]).encode()).hexdigest()
        explicit=dict(self.link(ident),relation="different")
        self.put("explicit",dict(nodes=self.payload()["nodes"],links=[explicit]),project_id="reverse")
        before=self.fingerprint()
        with self.assertRaises(SnapshotConflictError):
            self.put("implicit",dict(nodes=self.payload()["nodes"],links=[implicit]),project_id="reverse")
        self.assertEqual(self.fingerprint(),before)

    def test_read_only_retry_and_transaction_ownership(self):
        self.put(archive=self.archive)
        self.db.close()
        with relate.connect(str(self.path),read_only=True) as db:
            with mock.patch.object(db,"execute",wraps=db.execute) as execute:
                result=import_graph(db,self.payload(),project_id="p",snapshot_id="s1",source_root=self.source,archive=self.archive)
            self.assertTrue(result.reused)
            self.assertFalse(any("CREATE" in c.args[0] or " SET " in c.args[0] for c in execute.call_args_list))
        self.db=relate.connect(str(self.path))
        self.addCleanup(self.db.close)
        self.db.autocommit=False
        self.db.execute("CREATE (:CallerPending {id:'keep'})")
        with self.assertRaises(SnapshotConflictError):
            self.put("blocked")
        self.assertFalse(self.db.autocommit)
        self.db.rollback()
        self.db.autocommit=True
        self.assertEqual(self.db.execute("MATCH (n:CallerPending) RETURN count(n) AS c").fetchall()[0]["c"],0)

    def test_inherited_origin_membership_scope_and_implicit_tuple_corruption(self):
        payload=self.payload()
        payload["links"][0].pop("id")
        self.put(payload=payload)
        self.put("s2",{"nodes":[],"links":[]},mode="INCREMENTAL")
        self.assert_corrupt_read_rejected("MATCH (s:CFExtractionSnapshot {snapshot_id:'s1'})-[m:CF_SNAP_NODE]->() SET m.project_id='foreign'")
        self.assert_corrupt_read_rejected("MATCH (o:CFLinkObservation) SET o.implicit_identity='wrong tuple'")

    def test_numeric_property_types_and_first_empty_incremental(self):
        self.put("s1",{"nodes":[],"links":[]},mode="INCREMENTAL")
        self.assertEqual(get_snapshot(self.db,"p","s1").sequence,1)
        payload=self.payload()
        payload["links"][0]["confidence_score"]=1.0
        self.put("s2",payload)
        self.assert_corrupt_read_rejected("MATCH (o:CFLinkObservation {observed_snapshot_id:'s2'}) SET o.confidence_score=true")

    def test_incomplete_snapshot_and_source_metadata_fail_with_typed_errors(self):
        self.put(archive=self.archive)
        self.put("s2",{"nodes":[],"links":[]},mode="INCREMENTAL")
        for query in (
            "MATCH (s:CFExtractionSnapshot {snapshot_id:'s2'}) SET s.graphify_version=null",
            "MATCH (s:CFExtractionSnapshot {snapshot_id:'s2'}) SET s.committed_at='invalid'",
            "MATCH (s:CFSourceRevision {project_id:'p'}) SET s.archive_size=null",
            "MATCH (s:CFSourceRevision {project_id:'p'}) SET s.archive_ref='invalid'",
        ):
            with self.subTest(query=query):
                self.assert_corrupt_read_rejected(query)

    def test_preexisting_source_archive_metadata_is_validated_before_first_snapshot(self):
        prepared=prepare_import(self.payload(),project_id="p",snapshot_id="s1",source_root=self.source)
        source=prepared.nodes[0].source
        key=hashlib.sha256("\x1f".join(["source","p",source.revision_id]).encode()).hexdigest()
        props=dict(key=key,project_id="p",revision_id=source.revision_id,source_file="f.txt",sha256=source.sha256,
                   archive_ref="invalid",archive_size=1)
        self.db.execute("CREATE (s:CFSourceRevision) SET s += $props",{"props":props})
        before=self.fingerprint()
        with self.assertRaises(SnapshotIntegrityError):
            self.put()
        self.assertEqual(self.fingerprint(),before)

    def assert_origin_corruption_rejected(self, query, params, snapshots=("s1", "s2")):
        before = self.fingerprint()
        digests = self.db.execute(
            "MATCH (s:CFExtractionSnapshot) RETURN s.batch_digest AS b, s.membership_digest AS m ORDER BY s.key"
        ).fetchall()
        self.db.autocommit = False
        try:
            self.db.execute(query, params)
            self.assertEqual(self.db.execute(
                "MATCH (s:CFExtractionSnapshot) RETURN s.batch_digest AS b, s.membership_digest AS m ORDER BY s.key"
            ).fetchall(), digests)
            for snapshot in snapshots:
                with self.subTest(read_snapshot=snapshot):
                    with self.assertRaises(SnapshotIntegrityError):
                        get_snapshot(self.db, "p", snapshot)
        finally:
            self.db.rollback()
            self.db.autocommit = True
        self.assertEqual(self.fingerprint(), before)

    def test_origin_rewired_to_impostor_with_identical_scope_ids_is_rejected(self):
        from src.snapshot_membership import legacy_key
        self.put()
        self.put("s2", {"nodes": [], "links": []}, mode="INCREMENTAL")
        for label, field, ident in (("CFNodeObservation", "node_id", "a"),
                                    ("CFLinkObservation", "relationship_id", "e")):
            for key in (legacy_key("snapshot", "p", "s1"), "wrong-key"):
                with self.subTest(kind=label, key=key):
                    query = f"""MATCH ()-[e:CF_OBS_ORIGIN]->(o:{label} {{{field}:$ident, project_id:'p'}})
                    DELETE e CREATE (fake:Impostor) SET fake += $fake
                    CREATE (fake)-[replacement:CF_OBS_ORIGIN]->(o) SET replacement += $edge"""
                    observation = K("node-observation/v1" if label == "CFNodeObservation" else "link-observation/v1", "p", "s1", ident)
                    self.assert_origin_corruption_rejected(query, dict(
                        ident=ident, fake=dict(project_id="p", snapshot_id="s1", key=key),
                        edge=dict(project_id="p", key=K("origin/v1", "p", observation))))

    def test_original_membership_rewired_to_impostor_is_rejected_for_inherited_observations(self):
        from src.snapshot_membership import legacy_key
        self.put()
        self.put("s2", {"nodes": [], "links": []}, mode="INCREMENTAL")
        for kind, label, field, ident, edge_type in (
            ("node", "CFNodeObservation", "node_id", "a", "CF_SNAP_NODE"),
            ("link", "CFLinkObservation", "relationship_id", "e", "CF_SNAP_LINK"),
        ):
            for key in (legacy_key("snapshot", "p", "s1"), "wrong-key"):
                with self.subTest(kind=kind, key=key):
                    query = f"""MATCH (s:CFExtractionSnapshot {{project_id:'p', snapshot_id:'s1'}})
                    -[m:{edge_type}]->(o:{label} {{{field}:$ident}})
                    DELETE m CREATE (fake:Impostor) SET fake += $fake
                    CREATE (fake)-[replacement:{edge_type}]->(o) SET replacement += $edge"""
                    self.assert_origin_corruption_rejected(query, dict(
                        ident=ident, fake=dict(project_id="p", snapshot_id="s1", key=key),
                        edge=dict(project_id="p", key=K("membership/v1", "p", "s1", kind, ident))))

    def test_malformed_extra_and_duplicate_bindings_are_not_filtered_out(self):
        self.put()
        self.put("s2", {"nodes": [], "links": []}, mode="INCREMENTAL")
        for kind, label, field, ident, membership in (
            ("node", "CFNodeObservation", "node_id", "a", "CF_SNAP_NODE"),
            ("link", "CFLinkObservation", "relationship_id", "e", "CF_SNAP_LINK"),
        ):
            for edge_type in ("CF_OBS_ORIGIN", membership,
                              "CF_SNAP_LINK" if kind == "node" else "CF_SNAP_NODE"):
                for duplicate in (False, True):
                    with self.subTest(kind=kind, edge=edge_type, duplicate=duplicate):
                        match = f"MATCH (o:{label} {{{field}:$ident,project_id:'p'}}) "
                        source = ("MATCH (s:CFExtractionSnapshot {project_id:'p',snapshot_id:'s1'}) "
                                  if duplicate else "CREATE (s:Impostor {project_id:'foreign',snapshot_id:'wrong',key:'forged'}) ")
                        query = match + source + f"CREATE (s)-[extra:{edge_type}]->(o) SET extra += $edge"
                        observation = K(kind+"-observation/v1", "p", "s1", ident)
                        edge_key = K("origin/v1", "p", observation) if edge_type == "CF_OBS_ORIGIN" else K("membership/v1", "p", "s1", kind, ident)
                        self.assert_origin_corruption_rejected(query, dict(ident=ident, edge=dict(project_id="p",key=edge_key)))


if __name__ == "__main__":
    unittest.main()
