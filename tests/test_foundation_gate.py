"""CF-004R-GATE acceptance oracles; every store is disposable Relate 1.5.0."""
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import FrozenInstanceError, asdict
from pathlib import Path
from unittest import mock

import relate

from src.evidence_archive import EvidenceArchive, ArchiveError, read_archived_source
from src.relate_adapter import import_graph
from src.snapshot_membership import get_snapshot, snapshot_nodes, snapshot_relationships
from src.memory.foundation_gate import audit_foundation, GateReason, GateWarning, GateInputError


class FoundationGateTest(unittest.TestCase):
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

    def payload(self, label="A"):
        return {"nodes": [dict(id=i, label=label if i == "a" else "B",
                                source_file="f.txt", source_location="L1") for i in ("a", "b")],
                "links": [dict(id="e", source="a", target="b", relation="supports",
                               source_file="f.txt", source_location="L2-L3:log")]}

    def put(self, sid="s1", payload=None, project="p", archived=True, **kwargs):
        return import_graph(self.db, self.payload() if payload is None else payload,
                            project_id=project, snapshot_id=sid, source_root=self.source,
                            archive=self.archive if archived else None, **kwargs)

    def fingerprint(self):
        def canonical_rows(query):
            return sorted(json.dumps(dict(r), sort_keys=True) for r in self.db.execute(query).fetchall())
        return (canonical_rows("MATCH (n) RETURN labels(n) AS labels, properties(n) AS p"),
                canonical_rows("MATCH (a)-[r]->(b) RETURN properties(a) AS a, type(r) AS t, properties(r) AS r, properties(b) AS b"),
                sorted((p.relative_to(self.archive_root).as_posix(), p.read_bytes())
                       for p in self.archive_root.rglob("*") if p.is_file()))

    def audit(self, head="s1", project="p"):
        # G16: compare full canonical graph and archive bytes/list for EVERY audit,
        # including negative/corruption fixtures, rather than only counts.
        before = self.fingerprint()
        with mock.patch.object(self.db, "commit", wraps=self.db.commit) as commit, \
             mock.patch.object(self.db, "rollback", wraps=self.db.rollback) as rollback:
            report = audit_foundation(self.db, self.archive, project_id=project, expected_head=head)
            commit.assert_not_called()
            rollback.assert_not_called()
        self.assertEqual(self.fingerprint(), before)
        return report

    def test_g01_full_and_incremental_exact_report(self):
        self.put()
        self.put("s2", {"nodes": [], "links": []}, mode="INCREMENTAL")
        report = self.audit("s2")
        self.assertEqual(asdict(report), dict(project_id="p", expected_head="s2", observed_head="s2",
            checked_snapshots=("s1", "s2"), checked_source_refs=2, reasons=(), warnings=()))
        self.assertTrue(report.ready)
        with self.assertRaises(FrozenInstanceError):
            report.observed_head = "other"

    def test_g03_full_replacement_keeps_original_inherited_refs(self):
        self.put()
        original = snapshot_nodes(self.db, "p", "s1")
        original_links = snapshot_relationships(self.db, "p", "s1")
        self.put("s2", {"nodes": [], "links": []}, mode="INCREMENTAL")
        (self.source / "f.txt").write_bytes(b"new\nbytes\nhere\n")
        self.put("s3", self.payload("replacement"))
        self.assertEqual(snapshot_nodes(self.db, "p", "s1"), original)
        self.assertEqual(snapshot_nodes(self.db, "p", "s2"), original)
        self.assertEqual(snapshot_relationships(self.db, "p", "s2"), original_links)
        for node in original:
            self.assertEqual(read_archived_source(self.db, self.archive, project_id="p",
                             revision_id=node["source_revision_id"]), self.raw)
        report = self.audit("s3")
        self.assertTrue(report.ready)
        self.assertEqual(report.checked_snapshots, ("s1", "s2", "s3"))
        self.assertEqual(report.checked_source_refs, 4)

    def test_g08_head_mismatch_and_old_report_obsolescence(self):
        self.put()
        previous = self.audit()
        self.assertTrue(previous.ready)
        self.assertEqual(self.audit("wrong").reasons, (GateReason.HEAD_MISMATCH,))
        self.put("s2", {"nodes": [], "links": []}, mode="INCREMENTAL")
        self.assertTrue(previous.ready)  # diagnostic is immutable, never permission
        self.assertEqual(self.audit().reasons, (GateReason.HEAD_MISMATCH,))
        self.assertTrue(self.audit("s2").ready)

    def object_path(self, project="p", raw=None):
        digest = hashlib.sha256(self.raw if raw is None else raw).hexdigest()
        return self.archive.object_path(self.archive.reference_for(project, digest), project_id=project)

    def test_g04_missing_object_never_uses_live_source(self):
        self.put()
        self.object_path().unlink()
        self.assertTrue((self.source / "f.txt").exists())
        report = self.audit()
        self.assertEqual(report.reasons, (GateReason.SOURCE_MISSING,))
        self.assertFalse(report.ready)
        self.assertEqual(report.checked_source_refs, 0)

    def test_g05_same_size_tampering_is_corrupt(self):
        self.put()
        self.object_path().write_bytes(b"X" * len(self.raw))
        report = self.audit()
        self.assertEqual(report.reasons, (GateReason.SOURCE_CORRUPT,))
        self.assertEqual(report.checked_source_refs, 0)
        self.object_path().write_bytes(self.raw)  # disposable fixture only
        self.assertTrue(self.audit().ready)

    def test_g10_empty_unarchived_unknown_and_mixed(self):
        self.assertEqual(self.audit().reasons, (GateReason.NO_SNAPSHOT,))
        self.put(archived=False)
        self.assertEqual(self.audit().reasons, (GateReason.SOURCE_UNARCHIVED,))
        self.db.execute("MATCH (s:CFExtractionSnapshot {project_id:'p'}) SET s.snap_schema=99")
        self.assertEqual(self.audit().reasons, (GateReason.LEGACY_SCHEMA,))
        self.put(project="mixed")
        self.db.execute("CREATE (:CFExtractionSnapshot {project_id:'mixed', snapshot_id:'old'})")
        self.assertEqual(self.audit(project="mixed").reasons, (GateReason.LEGACY_SCHEMA,))

    def reseal_locator(self, project, locator):
        # Deliberately corrupt a disposable one-node FULL snapshot. Recompute
        # the two published digests independently so LOC is checked against
        # archived bytes rather than merely detected as stale metadata.
        row = dict(self.db.execute("MATCH (o:CFNodeObservation {project_id:$p}) RETURN properties(o) AS o",
                                   {"p": project}).fetchall()[0]["o"])
        record = json.loads(row["record_json"])
        record["source_location"] = locator
        def encoded(value):
            return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
        def digest(value):
            return hashlib.sha256(encoded(value).encode()).hexdigest()
        batch = dict(schema=1, project_id=project, snapshot_id="s1", mode="FULL",
                     graphify_version="unknown", nodes=[record], links=[])
        membership = ["membership/v1", project, "s1", [["a", row["key"], digest(record)]], []]
        self.db.execute("MATCH (o:CFNodeObservation {project_id:$p}) SET o.source_location=$loc, o.record_json=$record",
                        {"p": project, "loc": locator, "record": encoded(record)})
        self.db.execute("MATCH (s:CFExtractionSnapshot {project_id:$p}) SET s.batch_digest=$b, s.membership_digest=$m",
                        {"p": project, "b": digest(batch), "m": digest(membership)})

    def test_g06_actual_locator_and_revision_binding_corruption(self):
        for index, locator in enumerate(("L0", "L1x", "L3-L1", "L999", "L1\n")):
            project = f"range-{index}"
            self.put(payload={"nodes": [self.payload()["nodes"][0]], "links": []}, project=project)
            self.reseal_locator(project, locator)
            report = self.audit(project=project)
            self.assertFalse(report.ready)
            self.assertIn(GateReason.SOURCE_INVALID if locator == "L999" else GateReason.SNAPSHOT_INTEGRITY,
                          report.reasons)
        self.put(project="foreign")
        for project, change in (("mismatch", "SET s.revision_id='wrong'"),
                                ("foreign-binding", "SET s.project_id='foreign'")):
            self.put(project=project)
            self.db.execute("MATCH (s:CFSourceRevision {project_id:$p}) " + change, {"p": project})
            self.assertEqual(self.audit(project=project).reasons, (GateReason.SNAPSHOT_INTEGRITY,))

    def test_g07_foreign_same_ids_and_broken_archive_are_isolated(self):
        self.put()
        self.put(project="foreign-secret")
        self.object_path("foreign-secret").unlink()
        healthy = self.audit()
        self.assertTrue(healthy.ready)
        self.assertEqual(healthy.checked_source_refs, 2)
        self.assertNotIn("foreign-secret", repr(healthy))
        self.assertEqual(self.audit(project="foreign-secret").reasons, (GateReason.SOURCE_MISSING,))

    def test_g11_historical_membership_origin_and_record_corruption(self):
        corruptions = (
            "MATCH (s:CFExtractionSnapshot {project_id:$p, snapshot_id:'s1'})-[m:CF_SNAP_NODE]->() DELETE m",
            "MATCH (s:CFExtractionSnapshot {project_id:$p, snapshot_id:'s1'})-[e:CF_OBS_ORIGIN]->() DELETE e",
            "MATCH (o:CFNodeObservation {project_id:$p, observed_snapshot_id:'s1'}) SET o.label='tampered'",
        )
        for index, query in enumerate(corruptions):
            project = f"history-{index}"
            self.put(project=project)
            self.put("s2", self.payload("replacement"), project=project)
            self.db.execute(query, {"p": project})
            self.assertEqual(len(snapshot_nodes(self.db, project, "s2")), 2)
            report = self.audit("s2", project)
            self.assertEqual(report.reasons, (GateReason.SNAPSHOT_INTEGRITY,))
            self.assertFalse(report.ready)

    def reopen(self, read_only=False):
        self.db.close()
        self.db = relate.connect(str(self.path), read_only=read_only)

    def probe(self, head="s1"):
        code = '''
import json,sys,relate
from dataclasses import asdict
from src.memory.foundation_gate import audit_foundation
from src.snapshot_membership import snapshot_nodes,snapshot_relationships
from src.evidence_archive import EvidenceArchive,read_archived_source,reconcile_archive
with relate.connect(sys.argv[1],read_only=True) as db:
    archive=EvidenceArchive(sys.argv[2])
    nodes=[dict(r) for r in snapshot_nodes(db,"p","s1")]
    links=[dict(r) for r in snapshot_relationships(db,"p","s1")]
    raw=read_archived_source(db,archive,project_id="p",revision_id=nodes[0]["source_revision_id"])
    rec=reconcile_archive(db,archive,project_id="p")
    print(json.dumps(dict(report=asdict(audit_foundation(db,archive,project_id="p",expected_head=sys.argv[3])),
        nodes=nodes,links=links,raw=raw.hex(),orphans=rec.unreferenced,staging=rec.stale_staging)))
'''
        result = subprocess.run([sys.executable, "-c", code, str(self.path), str(self.archive_root), head],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_g02_fresh_read_only_subprocess_after_live_change_and_delete(self):
        self.put()
        self.put("s2", {"nodes": [], "links": []}, mode="INCREMENTAL")
        expected = dict(report=json.loads(json.dumps(asdict(self.audit("s2")))),
                        nodes=[dict(r) for r in snapshot_nodes(self.db, "p", "s1")],
                        links=[dict(r) for r in snapshot_relationships(self.db, "p", "s1")],
                        raw=self.raw.hex(), orphans=[], staging=[])
        (self.source / "f.txt").write_bytes(b"changed live source")
        self.db.close()
        self.assertEqual(self.probe("s2"), expected)
        (self.source / "f.txt").unlink()
        self.assertEqual(self.probe("s2"), expected)
        self.reopen(read_only=True)
        self.assertTrue(self.audit("s2").ready)

    def test_g12_graph_failure_after_publication_retains_old_state(self):
        self.put()
        old_nodes = snapshot_nodes(self.db, "p", "s1")
        old_graph = self.fingerprint()[:2]
        new_raw = b"new first\nnew second\nnew third\n"
        (self.source / "f.txt").write_bytes(new_raw)
        with self.assertRaises(ArchiveError) as caught:
            self.put("failed", fail_after=4)
        self.assertEqual(caught.exception.code, "GRAPH_COMMIT_FAILURE")
        self.reopen(read_only=True)
        self.assertEqual(self.fingerprint()[:2], old_graph)
        self.assertEqual(snapshot_nodes(self.db, "p", "s1"), old_nodes)
        self.assertEqual(read_archived_source(self.db, self.archive, project_id="p",
                         revision_id=old_nodes[0]["source_revision_id"]), self.raw)
        self.assertEqual(self.object_path(raw=new_raw).read_bytes(), new_raw)
        report = self.audit()
        self.assertTrue(report.ready)
        self.assertEqual(report.checked_snapshots, ("s1",))
        self.assertEqual(report.warnings, (GateWarning.ORPHAN_OBJECT,))

    def test_g13_subprocess_exit_after_archive_before_graph_then_fresh_probe(self):
        self.put()
        old_graph = self.fingerprint()[:2]
        old_nodes = [dict(r) for r in snapshot_nodes(self.db, "p", "s1")]
        new_raw = b"interrupted\npublication\nonly\n"
        (self.source / "f.txt").write_bytes(new_raw)
        self.db.close()
        code = '''
import os,sys,relate
from pathlib import Path
from unittest import mock
from src.evidence_archive import EvidenceArchive
from src.relate_adapter import import_graph
with relate.connect(sys.argv[1]) as db:
    with mock.patch("src.relate_adapter._commit_prepared",side_effect=lambda *a,**k:os._exit(73)):
        import_graph(db,{"nodes":[dict(id="a",label="new",source_file="f.txt",source_location="L1")],"links":[]},
            project_id="p",snapshot_id="interrupted",source_root=Path(sys.argv[3]),archive=EvidenceArchive(sys.argv[2]))
'''
        result = subprocess.run([sys.executable, "-c", code, str(self.path), str(self.archive_root), str(self.source)],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 73, result.stderr)
        recovered = self.probe()
        self.assertEqual(recovered["nodes"], old_nodes)
        self.assertEqual(recovered["raw"], self.raw.hex())
        self.assertEqual(recovered["report"], dict(project_id="p", expected_head="s1", observed_head="s1",
            checked_snapshots=["s1"], checked_source_refs=2, reasons=[], warnings=["ORPHAN_OBJECT"]))
        self.assertEqual(recovered["orphans"], [self.archive.reference_for("p", hashlib.sha256(new_raw).hexdigest())])
        self.assertEqual(recovered["staging"], [])
        self.reopen(read_only=True)
        self.assertEqual(self.fingerprint()[:2], old_graph)
        self.assertTrue(self.audit().ready)

    def test_g15_archived_exact_outcome_and_cf003_historical_rows(self):
        from src.engineering_memory import seed_demo, retrieve_experiences
        from src.memory.foundation_gate import classify_exact_outcome, ExactOutcome
        seed_demo(self.db)
        rows = [dict(r) for r in retrieve_experiences(self.db, "P003")]
        self.assertEqual(rows, [dict(solution="S003", attempt="A003-" + n, environment=env,
            component="demo-parser", version=version, result=status, evidence="E003-" + n,
            evidence_status=status, synthetic=True)
            for n, env, version, status in (("1", "ENV-A", "1.0", "passed"), ("2", "ENV-B", "2.0", "failed"))])
        # Fixed sanitized records, specified independently of classifier results.
        logs = b"p|fix|demo-parser|1.0|PASS\np|fix|demo-parser|2.0|FAIL\n"
        (self.source / "f.txt").write_bytes(logs)
        payload = {"nodes": [dict(id="log-" + str(i), label="synthetic", source_file="f.txt",
                                   source_location=f"L{i}") for i in (1, 2)], "links": []}
        self.put(payload=payload)
        admitted = self.audit()
        self.assertTrue(admitted.ready)
        self.assertEqual(admitted.checked_source_refs, 2)
        observations = []
        for node in snapshot_nodes(self.db, "p", "s1"):
            raw = read_archived_source(self.db, self.archive, project_id="p", revision_id=node["source_revision_id"])
            self.assertEqual(hashlib.sha256(raw).hexdigest(), node["sha256"])
            line = int(node["source_location"][1:])
            project, solution, component, version, outcome = raw.split(b"\n")[line - 1].decode().split("|")
            self.assertEqual((version, outcome), ("1.0", "PASS") if line == 1 else ("2.0", "FAIL"))
            observations.append((project, solution, ((component, version),), outcome, admitted.ready))
        for version, expected in (("1.0", ExactOutcome.PASS), ("2.0", ExactOutcome.FAIL), ("3.0", ExactOutcome.UNKNOWN)):
            self.assertEqual(classify_exact_outcome(("p", "fix", (("demo-parser", version),)), observations), expected)
        self.assertEqual(classify_exact_outcome(("p", "fix", (("demo-parser", "1.0"), ("os", "linux"))), observations), ExactOutcome.UNKNOWN)

    def test_g15_unknown_unverified_conflicting_foreign_and_empty_config(self):
        from src.memory.foundation_gate import classify_exact_outcome, ExactOutcome
        request = ("p", "fix", (("parser", "1.0"),))
        passed, failed = (*request, "PASS", True), (*request, "FAIL", True)
        unverified = (*request, "PASS", False)
        foreign = ("foreign", *request[1:], "PASS", True)
        other_solution = ("p", "other", request[2], "PASS", True)
        prefix = ("p", "fix", (("parser", "1.0.1"),), "PASS", True)
        for rows, expected in (([], "UNKNOWN"), ([passed], "PASS"), ([passed, passed], "PASS"),
                               ([failed], "FAIL"), ([failed, failed], "FAIL"),
                               ([passed, failed], "UNKNOWN"), ([passed, unverified], "UNKNOWN"),
                               ([foreign, other_solution, prefix], "UNKNOWN"),
                               ([failed, foreign], "FAIL")):
            with self.subTest(rows=rows):
                self.assertEqual(classify_exact_outcome(request, rows), ExactOutcome(expected))
        self.assertEqual(classify_exact_outcome(("p", "fix", ()), [("p", "fix", (), "PASS", True)]), ExactOutcome.UNKNOWN)

    def test_g15_invalid_typed_records_rejected_before_use(self):
        from src.memory.foundation_gate import classify_exact_outcome
        valid = ("p", "fix", (("a", "1"), ("b", "2")))
        bad_configs = ([('a', '1')], (("b", "2"), ("a", "1")), (("a", "1"), ("a", "2")),
                       (("a",),), (("a", True),), (("a", ""),), (("a", "\ud800"),))
        for config in bad_configs:
            with self.subTest(config=repr(config)), self.assertRaises(GateInputError):
                classify_exact_outcome(("p", "fix", config), [])
        for request in ([*valid], ("p", "fix"), (None, *valid[1:]), (" p", *valid[1:])):
            with self.assertRaises(GateInputError):
                classify_exact_outcome(request, [])
        for row in ((*valid, "UNKNOWN", True), (*valid, "PASS", 1), (*valid, True, True),
                    (*valid, "PASS"), ("foreign", "fix", (("a", ""),), "PASS", True)):
            with self.assertRaises(GateInputError):
                classify_exact_outcome(valid, [(*valid, "PASS", True), row])

    def test_g09_legacy_reads_write_quarantine_and_no_migration(self):
        from src.relate_adapter import current_relationships, historical_relationships
        from src.snapshot_membership import LegacySnapshotError
        self.db.execute("CREATE (:CFExtractionSnapshot {project_id:'p', snapshot_id:'old', current:true})")
        self.db.execute("CREATE (a:CFEntity {project_id:'p',entity_id:'a'})-[:CF_RELATES {project_id:'p',active:true,"
                        "relation:'legacy',snapshot_id:'old',source_file:'f.txt',source_location:'L1',source_revision_id:'unarchived'}]"
                        "->(:CFEntity {project_id:'p',entity_id:'b'})")
        expected = [dict(source="a", relation="legacy", target="b", snapshot="old", source_file="f.txt",
                         source_location="L1", source_revision="unarchived")]
        self.assertEqual(current_relationships(self.db, "p"), expected)
        self.assertEqual(historical_relationships(self.db, "p"), [])
        before = self.fingerprint()
        self.assertEqual(self.audit("old").reasons, (GateReason.LEGACY_SCHEMA,))
        with self.assertRaises(LegacySnapshotError):
            self.put("modern")
        self.assertEqual(self.fingerprint(), before)
        self.assertEqual(current_relationships(self.db, "p"), expected)
        # ARCH explicitly permits empty staging directories after a rejected
        # archived import. G09/G16 compare graph data and archive FILES/bytes.
        with self.assertRaises(LegacySnapshotError):
            self.put("modern-unarchived", archived=False)
        self.assertEqual(self.fingerprint(), before)

    def test_g14_invalid_input_before_any_store_access(self):
        class NoAccess:
            def __getattribute__(self, name):
                raise AssertionError("invalid input touched store")
        for value in (None, 1, True, b"p", "", " p", "p ", "p\x1fx", "\ud800", "x" * 257, "é" * 129):
            for field in ("project_id", "expected_head"):
                kwargs = dict(project_id="p", expected_head="s1")
                kwargs[field] = value
                with self.subTest(field=field, value=repr(value)), self.assertRaises(GateInputError):
                    audit_foundation(NoAccess(), self.archive, **kwargs)
        with self.assertRaises(GateInputError):
            audit_foundation(NoAccess(), object(), project_id="p", expected_head="s1")
        # Limits are bytes; exactly 256 bytes remains valid (but no snapshot).
        self.assertEqual(self.audit(project="é" * 128).reasons, (GateReason.NO_SNAPSHOT,))

    def test_g14_query_reconciliation_and_archive_read_failures_are_sanitized(self):
        self.put()
        original = self.db.execute
        secret = "private-path-and-exception-secret"
        seams = (("s.snapshot_id AS snapshot_id", GateReason.STORE_UNAVAILABLE),
                 ("RETURN properties(s) AS p, id(s)", GateReason.STORE_UNAVAILABLE),
                 ("CFSourceRevision {project_id: $project_id})", GateReason.RECONCILIATION_FAILED),
                 ("CFSourceRevision {project_id: $project_id, revision_id:", GateReason.STORE_UNAVAILABLE))
        for fragment, expected in seams:
            failed_calls = []
            def fail(query, *args, **kwargs):
                if fragment in query:
                    failed_calls.append(query)
                    raise OSError(secret)
                return original(query, *args, **kwargs)
            with self.subTest(fragment=fragment), mock.patch.object(self.db, "execute", side_effect=fail):
                report = self.audit()
            self.assertEqual(report.reasons, (expected,))
            self.assertEqual(len(failed_calls), 1)
            self.assertNotIn(secret, repr(report))
            self.assertFalse(report.ready)
        self.db.autocommit = False
        self.db.execute("CREATE (:CallerPending {value:'do-not-commit'})")
        self.assertEqual(self.audit().reasons, (GateReason.STORE_UNAVAILABLE,))
        self.assertFalse(self.db.autocommit)
        self.db.rollback()
        self.db.autocommit = True
        self.assertEqual(self.db.execute("MATCH (n:CallerPending) RETURN count(n) AS c").fetchall()[0]["c"], 0)
        self.db.close()
        self.assertEqual(audit_foundation(self.db, self.archive, project_id="p", expected_head="s1").reasons,
                         (GateReason.STORE_UNAVAILABLE,))

    def test_g14_failed_rollback_and_indeterminate_commit_discard_then_reaudit(self):
        class FaultConnection:
            """Native outcome fault injection over an actual disposable Relate DB.

            This models lost acknowledgments, NOT a database crash/power loss.
            """
            def __init__(self, real, persist):
                self.real, self.persist, self.poisoned = real, persist, False
                self.commits = self.rollbacks = 0
                self.closed = False

            @property
            def autocommit(self):
                return self.real.autocommit

            @autocommit.setter
            def autocommit(self, value):
                if self.poisoned:
                    raise AssertionError("must not restore autocommit after failed rollback")
                self.real.autocommit = value

            def __getattr__(self, name):
                if self.poisoned:
                    raise AssertionError("must discard poisoned connection, never retry")
                return getattr(self.real, name)

            def commit(self):
                self.commits += 1
                if self.persist:
                    self.real.commit()
                self.poisoned = True
                raise RuntimeError("indeterminate native commit acknowledgment (injected)")

            def rollback(self):
                self.rollbacks += 1
                self.poisoned = True
                raise RuntimeError("native rollback unavailable (injected)")

            def close(self):
                self.closed = True
                self.real.close()

        for mode, persist in (("rollback", False), ("uncommitted", False), ("committed", True)):
            with self.subTest(mode=mode):
                project = "fault-" + mode
                (self.source / "f.txt").write_bytes(self.raw)
                self.put(project=project)
                old_revision = snapshot_nodes(self.db, project, "s1")[0]["source_revision_id"]
                (self.source / "f.txt").write_bytes(b"new\nuncertain\nbytes\n")
                faulty = FaultConnection(self.db, persist)
                # Caller protocol: exactly ONE attempt, always discard on the
                # uncertain outcome, then obtain independent fresh-state evidence.
                try:
                    with self.assertRaises(ArchiveError) as caught:
                        import_graph(faulty, self.payload(), project_id=project, snapshot_id="s2",
                                     source_root=self.source, archive=self.archive,
                                     fail_after=4 if mode == "rollback" else None)
                    self.assertEqual(caught.exception.code, "GRAPH_COMMIT_FAILURE")
                    self.assertEqual(faulty.commits, 0 if mode == "rollback" else 1)
                    self.assertEqual(faulty.rollbacks, 1)
                    self.assertFalse(faulty.real.autocommit)
                finally:
                    faulty.close()
                self.assertTrue(faulty.closed)
                self.reopen()
                report = self.audit("s2" if persist else "s1", project)
                self.assertTrue(report.ready)
                self.assertEqual(report.checked_snapshots, ("s1", "s2") if persist else ("s1",))
                self.assertEqual(report.warnings, () if persist else (GateWarning.ORPHAN_OBJECT,))
                self.assertEqual(read_archived_source(self.db, self.archive, project_id=project,
                                 revision_id=old_revision), self.raw)

    def test_g16_orphan_and_staging_warn_unexpected_and_unlisted_revisions_block(self):
        self.put()
        capture = self.archive.begin_capture(project_id="p")
        capture.write(b"orphan\n")
        self.archive.publish(capture, project_id="p")
        capture.discard()
        staging = self.archive_root / "v1" / self.archive.project_digest("p") / ".staging"
        (staging / "stale.tmp").write_bytes(b"stale")
        report = self.audit()
        self.assertTrue(report.ready)
        self.assertEqual(report.warnings, (GateWarning.ORPHAN_OBJECT, GateWarning.STALE_STAGING))
        namespace = staging.parent
        (namespace / "unexpected.txt").write_bytes(b"leave me alone")
        self.db.execute("CREATE (:CFSourceRevision {project_id:'p',revision_id:'unlisted',sha256:$sha})",
                        {"sha": "0" * 64})
        report = self.audit()
        self.assertFalse(report.ready)
        self.assertEqual(report.reasons, (GateReason.SOURCE_UNARCHIVED, GateReason.UNEXPECTED_ARCHIVE_ENTRY))
        self.assertEqual(report.warnings, (GateWarning.ORPHAN_OBJECT, GateWarning.STALE_STAGING))
        self.assertEqual(report.checked_source_refs, 2)

    def test_g14_archive_error_codes_and_io_failures_fail_closed(self):
        self.put()
        codes = dict(UNARCHIVED=GateReason.SOURCE_UNARCHIVED, MISSING=GateReason.SOURCE_MISSING,
                     HASH_MISMATCH=GateReason.SOURCE_CORRUPT, UNREADABLE=GateReason.SOURCE_UNREADABLE,
                     INVALID_REFERENCE=GateReason.SOURCE_INVALID, NOT_FOUND=GateReason.SOURCE_INVALID,
                     UNKNOWN_NATIVE_ERROR=GateReason.STORE_UNAVAILABLE)
        for code, expected in codes.items():
            with self.subTest(code=code), mock.patch("src.memory.foundation_gate.read_archived_source",
                    side_effect=ArchiveError("private secret", code)) as read:
                report = self.audit()
                self.assertEqual(report.reasons, (expected,))
                self.assertEqual(report.checked_source_refs, 0)
                self.assertEqual(read.call_count, 1)
                self.assertNotIn("private secret", repr(report))
        real_open = Path.open
        target = self.object_path()
        def denied(path, *args, **kwargs):
            if path == target:
                raise PermissionError("private secret")
            return real_open(path, *args, **kwargs)
        before = self.fingerprint()
        with mock.patch.object(Path, "open", denied):
            report = audit_foundation(self.db, self.archive, project_id="p", expected_head="s1")
        self.assertEqual(report.reasons, (GateReason.SOURCE_UNREADABLE,))
        self.assertEqual(self.fingerprint(), before)

    def reseal_source(self, project, raw, locator):
        """Real corruption fixture with coherent metadata, never a reader mock."""
        digest = hashlib.sha256(raw).hexdigest()
        revision = hashlib.sha256(("source-revision\x1ff.txt\x1f" + digest).encode()).hexdigest()
        key = hashlib.sha256(("source\x1f" + project + "\x1f" + revision).encode()).hexdigest()
        reference = self.archive.reference_for(project, digest)
        path = self.archive.object_path(reference, project_id=project)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        self.db.execute("MATCH (s:CFSourceRevision {project_id:$p}) SET s.key=$key, s.revision_id=$rev,"
                        " s.sha256=$sha, s.archive_ref=$ref, s.archive_size=$size",
                        dict(p=project, key=key, rev=revision, sha=digest, ref=reference, size=len(raw)))
        row = dict(self.db.execute("MATCH (o:CFNodeObservation {project_id:$p}) RETURN properties(o) AS o",
                                   {"p": project}).fetchall()[0]["o"])
        record = json.loads(row["record_json"])
        record["sha256"] = digest
        self.db.execute("MATCH (o:CFNodeObservation {project_id:$p}) SET o.source_sha256=$sha,"
                        " o.source_revision_id=$rev, o.record_json=$record",
                        dict(p=project, sha=digest, rev=revision,
                             record=json.dumps(record, sort_keys=True, separators=(",", ":"))))
        self.reseal_locator(project, locator)

    def test_g06_archived_text_policy_and_physical_line_bounds(self):
        cases = ((b"", "L1", False), (b"\n", "L1", True), (b"\n", "L2", False),
                 (b"a\n\n", "L2", True), (b"a\n\n", "L3", False),
                 (b"a\r\nb\nc", "L3", True), (b"a\r\nb\nc", "L4", False),
                 (b"a", "L1", True), (b"a", "L2", False), (b"a\rb", "L1", False),
                 (b"\xff\n", "L1", False), ("é\u2028text".encode(), "L1", True),
                 ("é\u2028text".encode(), "L2", False), (b"\xef\xbb\xbftext", "L01:", True))
        for index, (raw, locator, valid) in enumerate(cases):
            project = f"text-{index}"
            self.put(payload={"nodes": [self.payload()["nodes"][0]], "links": []}, project=project)
            self.reseal_source(project, raw, locator)
            # Accepted reader really succeeds: the gate adds byte-level LOC.
            self.assertEqual(snapshot_nodes(self.db, project, "s1")[0]["source_location"], locator)
            report = self.audit(project=project)
            self.assertEqual(report.ready, valid, (raw, locator, report))
            self.assertEqual(report.reasons, () if valid else (GateReason.SOURCE_INVALID,))
            self.assertEqual(report.checked_source_refs, 1 if valid else 0)

    def test_g14_duplicate_malformed_snapshot_ids_and_invalid_heads(self):
        cases = ("CREATE (:CFExtractionSnapshot {project_id:$p,snapshot_id:'s1',snap_schema:1})",
                 "MATCH (s:CFExtractionSnapshot {project_id:$p}) SET s.snapshot_id=''",
                 "MATCH (s:CFExtractionSnapshot {project_id:$p}) SET s.current=false",
                 "MATCH (s:CFExtractionSnapshot {project_id:$p}) SET s.sequence=2")
        for index, query in enumerate(cases):
            project = f"snapshot-{index}"
            self.put(project=project)
            self.db.execute(query, {"p": project})
            report = self.audit(project=project)
            self.assertEqual(report.reasons, (GateReason.SNAPSHOT_INTEGRITY,))
            self.assertEqual(report.checked_snapshots, ())
            self.assertEqual(report.checked_source_refs, 0)

    def test_g16_distinct_locator_literals_memoization_and_independent_digest(self):
        payload = self.payload()
        payload["nodes"][1]["source_location"] = "L01"
        self.put(payload=payload)
        with mock.patch("src.memory.foundation_gate.read_archived_source", wraps=read_archived_source) as read:
            report = self.audit()
        self.assertEqual(report.checked_source_refs, 3)  # L1 and L01 distinct
        self.assertEqual(read.call_count, 1)
        with mock.patch("src.memory.foundation_gate.read_archived_source", return_value=b"wrong bytes\n"):
            report = self.audit()
        self.assertEqual(report.reasons, (GateReason.SOURCE_CORRUPT,))
        self.assertEqual(report.checked_source_refs, 0)
        self.db.execute("CREATE (:CFSourceRevision {project_id:'p',revision_id:'invalid',archive_ref:'bad',archive_size:0})")
        report = self.audit()
        self.assertEqual(report.reasons, (GateReason.SOURCE_INVALID,))
