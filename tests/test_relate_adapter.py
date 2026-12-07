import hashlib
import tempfile
import unittest

from pathlib import Path
from unittest import mock

import relate

from src.relate_adapter import (
    ImportValidationError,
    current_relationships,
    historical_relationships,
    import_graph,
    observe_text_source,
    prepare_import,
)


class TestRelateAdapter(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "app.py").write_text(
            "from helpers import normalize\n\n"
            "def run(value):\n    return normalize(value)\n",
            encoding="utf-8",
        )
        (self.root / "helpers.py").write_text(
            "def normalize(value):\n    return value / 100\n",
            encoding="utf-8",
        )
        (self.root / "other.py").write_text(
            "def normalize(value):\n    return value / 1000\n",
            encoding="utf-8",
        )
        self.path = self.root / "memory.rl"

    def graph(self, target="helpers"):
        return {
            "graph": {"graphify_version": "0.9.126"},
            "nodes": [
                {"id": "app", "label": "app.py", "source_file": "app.py", "source_location": "L1"},
                {"id": target, "label": f"{target}.py", "source_file": f"{target}.py", "source_location": "L1"},
            ],
            "links": [
                {
                    "id": "import-normalize",
                    "source": "app",
                    "target": target,
                    "relation": "imports_from",
                    "confidence": "EXTRACTED",
                    "confidence_score": 1.0,
                    "source_file": "app.py",
                    "source_location": "L1",
                }
            ],
        }

    def connect(self):
        db = relate.connect(str(self.path))
        self.addCleanup(db.close)
        return db

    def test_repeated_import_is_idempotent_and_read_only_reopen_works(self):
        db = self.connect()

        first = import_graph(
            db, self.graph(), project_id="demo", snapshot_id="s1", source_root=self.root
        )
        second = import_graph(
            db, self.graph(), project_id="demo", snapshot_id="s1", source_root=self.root
        )

        self.assertEqual((first.node_count, first.link_count), (2, 1))
        self.assertEqual((second.node_count, second.link_count), (2, 1))
        self.assertEqual(len(current_relationships(db, "demo")), 1)
        self.assertEqual(historical_relationships(db, "demo"), [])
        db.close()

        with relate.connect(str(self.path), read_only=True) as reopened:
            self.assertEqual(len(current_relationships(reopened, "demo")), 1)

    def test_projects_are_isolated(self):
        db = self.connect()
        import_graph(db, self.graph(), project_id="project-a", snapshot_id="s1", source_root=self.root)
        import_graph(db, self.graph(), project_id="project-b", snapshot_id="s1", source_root=self.root)

        self.assertEqual(len(current_relationships(db, "project-a")), 1)
        self.assertEqual(len(current_relationships(db, "project-b")), 1)
        self.assertEqual(
            db.execute("MATCH (n:CFEntity) RETURN count(n) AS total").fetchall()[0]["total"],
            4,
        )

    def test_validation_rejects_bad_batches_before_any_write(self):
        db = self.connect()
        db.execute("CREATE (:Sentinel {id: 'keep'})")

        bad_endpoint = self.graph()
        bad_endpoint["links"][0]["target"] = "missing"
        with self.assertRaises(ImportValidationError):
            import_graph(db, bad_endpoint, project_id="demo", snapshot_id="bad", source_root=self.root)

        duplicate = self.graph()
        duplicate["nodes"].append(dict(duplicate["nodes"][0]))
        with self.assertRaises(ImportValidationError):
            import_graph(db, duplicate, project_id="demo", snapshot_id="bad", source_root=self.root)

        with self.assertRaises(ImportValidationError):
            import_graph(
                db,
                self.graph(),
                project_id="demo",
                snapshot_id="bad",
                source_root=self.root,
                expected_hashes={"app.py": "0" * 64},
            )

        missing = self.graph()
        missing["nodes"][1]["source_file"] = "missing.py"
        with self.assertRaises(ImportValidationError):
            import_graph(db, missing, project_id="demo", snapshot_id="bad", source_root=self.root)

        self.assertEqual(
            db.execute("MATCH (n) RETURN count(n) AS total").fetchall()[0]["total"], 1
        )

    def test_locator_beyond_last_line_is_rejected_for_node_evidence(self):
        db = self.connect()
        graph = self.graph()
        graph["nodes"][0]["source_location"] = "L99999"

        with self.assertRaises(ImportValidationError):
            import_graph(
                db, graph, project_id="demo", snapshot_id="bad-loc", source_root=self.root
            )

    def test_locator_beyond_last_line_is_rejected_for_relationship_evidence(self):
        db = self.connect()
        graph = self.graph()
        graph["links"][0]["source_location"] = "L99999"

        with self.assertRaises(ImportValidationError):
            import_graph(
                db, graph, project_id="demo", snapshot_id="bad-loc", source_root=self.root
            )

    def test_injected_failure_rolls_back_the_whole_import(self):
        db = self.connect()
        import_graph(db, self.graph(), project_id="demo", snapshot_id="s1", source_root=self.root)
        before = current_relationships(db, "demo")

        changed = self.graph(target="other")
        with self.assertRaisesRegex(RuntimeError, "injected import failure"):
            import_graph(
                db,
                changed,
                project_id="demo",
                snapshot_id="s2",
                source_root=self.root,
                fail_after=6,
            )

        self.assertEqual(current_relationships(db, "demo"), before)
        self.assertEqual(
            db.execute(
                "MATCH (s:CFExtractionSnapshot {project_id: $project_id}) "
                "RETURN s.snapshot_id AS id ORDER BY id",
                {"project_id": "demo"},
            ).fetchall(),
            [{"id": "s1"}],
        )

    def test_changed_source_creates_history_and_new_current_relationship(self):
        db = self.connect()
        import_graph(db, self.graph(), project_id="demo", snapshot_id="s1", source_root=self.root)

        (self.root / "app.py").write_text(
            "from other import normalize\n\n"
            "def run(value):\n    return normalize(value)\n",
            encoding="utf-8",
        )
        changed = self.graph(target="other")
        import_graph(db, changed, project_id="demo", snapshot_id="s2", source_root=self.root)

        current = current_relationships(db, "demo")
        history = historical_relationships(db, "demo")
        self.assertEqual([(row["source"], row["target"]) for row in current], [("app", "other")])
        self.assertEqual([(row["source"], row["target"]) for row in history], [("app", "helpers")])
        self.assertEqual(current[0]["snapshot"], "s2")
        self.assertEqual(history[0]["snapshot"], "s1")
        self.assertNotEqual(current[0]["source_revision"], history[0]["source_revision"])

    def test_existing_relates_stores_are_not_modified(self):
        repo_root = Path(__file__).resolve().parents[1]
        stores = [repo_root / "cf002.rl", repo_root / "contextforge.rl"]
        if not all(path.exists() for path in stores):
            self.skipTest("local Relate stores are not present in this checkout")

        def digest(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()

        before = {path: digest(path) for path in stores}
        db = self.connect()
        import_graph(db, self.graph(), project_id="isolated", snapshot_id="s1", source_root=self.root)
        after = {path: digest(path) for path in stores}
        self.assertEqual(before, after)


class TestSourceEvidenceIntegrity(unittest.TestCase):
    """CF-004R-LOC acceptance scenarios for locator bounds and observation."""

    FOUR_LINES = "alpha\nbeta\ngamma\ndelta\n"

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "four.txt").write_bytes(self.FOUR_LINES.encode("utf-8"))

    def payload(self, location="L1", source_file="four.txt"):
        return {
            "nodes": [
                {
                    "id": "n1",
                    "label": "n1",
                    "source_file": source_file,
                    "source_location": location,
                }
            ],
            "links": [
                {
                    "id": "e1",
                    "source": "n1",
                    "target": "n1",
                    "relation": "references",
                    "source_file": source_file,
                    "source_location": location,
                }
            ],
        }

    def prepare(self, payload, **kwargs):
        return prepare_import(
            payload, project_id="p", snapshot_id="s", source_root=self.root, **kwargs
        )

    def assertLocatorAccepted(self, location, source_file="four.txt"):
        prepared = self.prepare(self.payload(location=location, source_file=source_file))
        self.assertEqual(prepared.nodes[0].source.source_location, location)
        self.assertEqual(prepared.links[0].source.source_location, location)

    def assertLocatorRejected(self, location, source_file="four.txt"):
        with self.assertRaises(ImportValidationError):
            self.prepare(self.payload(location=location, source_file=source_file))

    def test_single_line_range_and_malformed_grammar_are_handled(self):
        self.assertLocatorAccepted("L2-L2")
        for location in ("L1-L0", "L-1", "L1-3", "l1", "L1x"):
            with self.subTest(location=location):
                self.assertLocatorRejected(location)

    def test_non_ascii_numeric_digits_are_rejected(self):
        for location in ("Ｌ１", "L１", "L١", "L1٢"):
            with self.subTest(location=location):
                self.assertLocatorRejected(location)

    def test_u2028_is_content_and_not_a_physical_line(self):
        content = "alpha\u2028beta\n"
        raw = content.encode("utf-8")
        (self.root / "sep.txt").write_bytes(raw)

        self.assertLocatorAccepted("L1", source_file="sep.txt")
        self.assertLocatorRejected("L2", source_file="sep.txt")

        prepared = self.prepare(self.payload(location="L1", source_file="sep.txt"))
        self.assertEqual(
            prepared.nodes[0].source.sha256, hashlib.sha256(raw).hexdigest()
        )

    def test_locator_acceptance_table_for_four_line_source(self):
        for location in ("L1", "L4", "L1-L4", "L2:note", "L02"):
            with self.subTest(location=location):
                self.assertLocatorAccepted(location)
        for location in ("L0", "L4-L2", "L5", "L2-L5", "L99999"):
            with self.subTest(location=location):
                self.assertLocatorRejected(location)

    def test_leading_zero_locator_keeps_its_representation(self):
        prepared = self.prepare(self.payload(location="L0004"))
        self.assertEqual(prepared.nodes[0].source.source_location, "L0004")
        self.assertEqual(
            prepared.nodes[0].source.sha256,
            hashlib.sha256(self.FOUR_LINES.encode("utf-8")).hexdigest(),
        )

    def test_empty_file_rejects_every_locator(self):
        (self.root / "empty.txt").write_bytes(b"")
        for location in ("L1", "L1-L1", "L1:note"):
            with self.subTest(location=location):
                self.assertLocatorRejected(location, source_file="empty.txt")

    def test_newline_only_file_has_exactly_one_line(self):
        (self.root / "newline.txt").write_bytes(b"\n")
        self.assertLocatorAccepted("L1", source_file="newline.txt")
        self.assertLocatorRejected("L2", source_file="newline.txt")

    def test_consecutive_empty_lines_are_valid_targets(self):
        (self.root / "gaps.txt").write_bytes(b"a\n\n\nb\n")
        for location in ("L2", "L3", "L2-L3", "L1-L4"):
            with self.subTest(location=location):
                self.assertLocatorAccepted(location, source_file="gaps.txt")
        self.assertLocatorRejected("L5", source_file="gaps.txt")

    def test_crlf_lines_are_counted(self):
        (self.root / "crlf.txt").write_bytes(b"a\r\nb\r\nc\r\n")
        self.assertLocatorAccepted("L3", source_file="crlf.txt")
        self.assertLocatorRejected("L4", source_file="crlf.txt")

    def test_mixed_lf_crlf_lines_are_counted(self):
        (self.root / "mixed.txt").write_bytes(b"a\r\nb\nc\n")
        self.assertLocatorAccepted("L3", source_file="mixed.txt")
        self.assertLocatorRejected("L4", source_file="mixed.txt")

    def test_missing_final_newline_does_not_add_a_line(self):
        (self.root / "tail.txt").write_bytes(b"a\nb")
        self.assertLocatorAccepted("L2", source_file="tail.txt")
        self.assertLocatorRejected("L3", source_file="tail.txt")

    def test_bare_cr_is_rejected(self):
        (self.root / "cr.txt").write_bytes(b"a\rb\n")
        with self.assertRaisesRegex(ImportValidationError, "bare CR"):
            self.prepare(self.payload(source_file="cr.txt"))

    def test_invalid_utf8_is_rejected(self):
        (self.root / "invalid.txt").write_bytes(b"ok\n\xff\xfe\n")
        with self.assertRaises(ImportValidationError):
            self.prepare(self.payload(source_file="invalid.txt"))

    def test_multibyte_utf8_is_accepted_and_hashed_verbatim(self):
        content = "héllo → world\nnaïve\n"
        (self.root / "uni.txt").write_bytes(content.encode("utf-8"))
        prepared = self.prepare(self.payload(location="L2", source_file="uni.txt"))
        self.assertEqual(
            prepared.nodes[0].source.sha256, hashlib.sha256(content.encode("utf-8")).hexdigest()
        )

    def test_extremely_long_numeric_locator_is_rejected(self):
        self.assertLocatorRejected("L" + "9" * 5000)
        self.assertLocatorRejected("L" + "1" * 5000)

    def test_expected_and_declared_hashes_are_validated(self):
        actual = hashlib.sha256(self.FOUR_LINES.encode("utf-8")).hexdigest()

        self.prepare(self.payload(), expected_hashes={"four.txt": actual})
        with self.assertRaises(ImportValidationError):
            self.prepare(self.payload(), expected_hashes={"four.txt": "0" * 64})

        declared = self.payload()
        declared["nodes"][0]["source_sha256"] = actual
        declared["links"][0]["source_sha256"] = actual
        self.prepare(declared)

        wrong = self.payload()
        wrong["nodes"][0]["source_sha256"] = actual
        wrong["links"][0]["source_sha256"] = "f" * 64
        with self.assertRaises(ImportValidationError):
            self.prepare(wrong)

        malformed = self.payload()
        malformed["nodes"][0]["source_sha256"] = "not-a-hash"
        with self.assertRaises(ImportValidationError):
            self.prepare(malformed)

    def test_missing_source_and_path_traversal_are_rejected(self):
        self.assertLocatorRejected("L1", source_file="missing.txt")
        self.assertLocatorRejected("L1", source_file="../outside.txt")
        self.assertLocatorRejected("L1", source_file="a/../../outside.txt")

    def test_records_sharing_a_source_share_one_revision(self):
        payload = {
            "nodes": [
                {"id": "n1", "label": "n1", "source_file": "four.txt", "source_location": "L1"},
                {"id": "n2", "label": "n2", "source_file": "four.txt", "source_location": "L2"},
            ],
            "links": [
                {
                    "id": "e1",
                    "source": "n1",
                    "target": "n2",
                    "relation": "follows",
                    "source_file": "four.txt",
                    "source_location": "L1",
                }
            ],
        }
        prepared = self.prepare(payload)
        revisions = {node.source.revision_id for node in prepared.nodes}
        revisions.add(prepared.links[0].source.revision_id)
        self.assertEqual(len(revisions), 1)

    def test_observation_cache_is_scoped_to_one_import(self):
        payload = {
            "nodes": [
                {"id": "n1", "label": "n1", "source_file": "four.txt", "source_location": "L1"},
                {"id": "n2", "label": "n2", "source_file": "four.txt", "source_location": "L2"},
            ],
            "links": [],
        }
        with mock.patch(
            "src.relate_adapter.observe_text_source", wraps=observe_text_source
        ) as spy:
            self.prepare(payload)
            self.assertEqual(spy.call_count, 1)
            self.prepare(payload)
            self.assertEqual(spy.call_count, 2)

    def test_source_change_between_imports_is_re_observed(self):
        (self.root / "grow.txt").write_bytes(b"one\ntwo\n")
        first = self.prepare(self.payload(location="L2", source_file="grow.txt"))
        self.assertLocatorRejected("L3", source_file="grow.txt")

        (self.root / "grow.txt").write_bytes(b"one\ntwo\nthree\n")
        second = self.prepare(self.payload(location="L3", source_file="grow.txt"))

        self.assertNotEqual(
            first.nodes[0].source.sha256, second.nodes[0].source.sha256
        )
        self.assertNotEqual(
            first.nodes[0].source.revision_id, second.nodes[0].source.revision_id
        )


class _DatabaseSentinel:
    """Stands in for a database and fails on any attribute access or assignment."""

    def __getattr__(self, name):
        raise AssertionError(f"unexpected database attribute access: {name}")

    def __setattr__(self, name, value):
        raise AssertionError(f"unexpected database attribute assignment: {name}")


class TestLocatorDatabaseIntegration(unittest.TestCase):
    """CF-004R-LOC: an invalid locator never reaches the database."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "four.txt").write_bytes(b"alpha\nbeta\ngamma\ndelta\n")
        self.path = self.root / "demo.rl"

    def valid_batch(self):
        return {
            "nodes": [
                {"id": "n1", "label": "alpha", "source_file": "four.txt", "source_location": "L1"},
                {"id": "n2", "label": "beta", "source_file": "four.txt", "source_location": "L2"},
            ],
            "links": [
                {
                    "id": "e1",
                    "source": "n1",
                    "target": "n2",
                    "relation": "follows",
                    "source_file": "four.txt",
                    "source_location": "L1",
                }
            ],
        }

    def snapshot_ids(self, db):
        rows = db.execute(
            "MATCH (s:CFExtractionSnapshot {project_id: $project_id}) "
            "RETURN s.snapshot_id AS id",
            {"project_id": "demo"},
        ).fetchall()
        return sorted(row["id"] for row in rows)

    def test_invalid_late_locator_blocks_the_batch_before_database_access(self):
        db = relate.connect(str(self.path))
        self.addCleanup(db.close)

        result = import_graph(
            db, self.valid_batch(), project_id="demo", snapshot_id="s1", source_root=self.root
        )
        self.assertEqual((result.node_count, result.link_count), (2, 1))
        self.assertEqual(result.source_revision_count, 1)

        current_before = current_relationships(db, "demo")
        historical_before = historical_relationships(db, "demo")
        self.assertEqual(len(current_before), 1)
        self.assertEqual(historical_before, [])

        bad = self.valid_batch()
        bad["links"].append(
            {
                "id": "e2",
                "source": "n2",
                "target": "n1",
                "relation": "backref",
                "source_file": "four.txt",
                "source_location": "L99999",
            }
        )

        with mock.patch.object(db, "execute", wraps=db.execute) as spy:
            with self.assertRaises(ImportValidationError):
                import_graph(
                    db, bad, project_id="demo", snapshot_id="s2", source_root=self.root
                )
            spy.assert_not_called()

        self.assertEqual(current_relationships(db, "demo"), current_before)
        self.assertEqual(historical_relationships(db, "demo"), historical_before)
        self.assertEqual(self.snapshot_ids(db), ["s1"])

        db.close()
        with relate.connect(str(self.path), read_only=True) as reopened:
            self.assertEqual(current_relationships(reopened, "demo"), current_before)
            self.assertEqual(historical_relationships(reopened, "demo"), historical_before)
            self.assertEqual(self.snapshot_ids(reopened), ["s1"])

    def test_source_open_failure_is_rejected_before_database_access(self):
        (self.root / "boom.txt").write_bytes(b"one\ntwo\n")
        batch = {
            "nodes": [
                {"id": "n1", "label": "n1", "source_file": "boom.txt", "source_location": "L1"}
            ],
            "links": [],
        }
        db = relate.connect(str(self.path))
        self.addCleanup(db.close)

        real_open = Path.open

        def failing_open(path, *args, **kwargs):
            if path.name == "boom.txt":
                raise OSError("simulated open failure")
            return real_open(path, *args, **kwargs)

        with mock.patch.object(Path, "open", new=failing_open):
            with mock.patch.object(db, "execute", wraps=db.execute) as spy:
                with self.assertRaises(ImportValidationError):
                    import_graph(
                        db, batch, project_id="demo", snapshot_id="s-openfail", source_root=self.root
                    )
                spy.assert_not_called()

    def test_source_read_failure_is_rejected_before_database_access(self):
        (self.root / "boom.txt").write_bytes(b"one\ntwo\n")
        batch = {
            "nodes": [
                {"id": "n1", "label": "n1", "source_file": "boom.txt", "source_location": "L1"}
            ],
            "links": [],
        }
        db = relate.connect(str(self.path))
        self.addCleanup(db.close)

        real_open = Path.open

        class ReadFailingStream:
            def __init__(self, handle):
                self._handle = handle

            def __enter__(self):
                return self

            def __exit__(self, *exc_info):
                self._handle.close()
                return False

            def __iter__(self):
                raise OSError("simulated read failure")

        def failing_read(path, *args, **kwargs):
            handle = real_open(path, *args, **kwargs)
            if path.name == "boom.txt":
                return ReadFailingStream(handle)
            handle.close()
            raise AssertionError(f"unexpected source open: {path}")

        with mock.patch.object(Path, "open", new=failing_read):
            with mock.patch.object(db, "execute", wraps=db.execute) as spy:
                with self.assertRaises(ImportValidationError):
                    import_graph(
                        db, batch, project_id="demo", snapshot_id="s-readfail", source_root=self.root
                    )
                spy.assert_not_called()

    def test_invalid_locator_is_rejected_before_any_database_sentinel_access(self):
        batch = self.valid_batch()
        batch["links"].append(
            {
                "id": "e2",
                "source": "n2",
                "target": "n1",
                "relation": "backref",
                "source_file": "four.txt",
                "source_location": "L99999",
            }
        )

        with self.assertRaises(ImportValidationError):
            import_graph(
                _DatabaseSentinel(),
                batch,
                project_id="demo",
                snapshot_id="s-sentinel",
                source_root=self.root,
            )

    def project_state(self, db, project_id):
        def rows(query):
            return [
                dict(row)
                for row in db.execute(query, {"project_id": project_id}).fetchall()
            ]

        return {
            "entities": rows(
                "MATCH (n:CFEntity {project_id: $project_id}) "
                "RETURN n.entity_id AS entity_id, n.label AS label, "
                "n.current AS is_current, n.current_snapshot AS current_snapshot "
                "ORDER BY entity_id"
            ),
            "evidence": rows(
                "MATCH (n:CFEntity {project_id: $project_id})-[p:CF_EVIDENCE]"
                "->(s:CFSourceRevision {project_id: $project_id}) "
                "RETURN n.entity_id AS entity_id, p.snapshot_id AS snapshot_id, "
                "p.source_location AS source_location, p.active AS is_active, "
                "s.source_file AS source_file, s.sha256 AS sha256 "
                "ORDER BY entity_id, snapshot_id, source_location"
            ),
            "sources": rows(
                "MATCH (s:CFSourceRevision {project_id: $project_id}) "
                "RETURN s.source_file AS source_file, s.sha256 AS sha256, "
                "s.revision_id AS revision_id ORDER BY revision_id"
            ),
            "snapshots": rows(
                "MATCH (s:CFExtractionSnapshot {project_id: $project_id}) "
                "RETURN s.snapshot_id AS snapshot_id, s.current AS is_current "
                "ORDER BY snapshot_id"
            ),
            "relationships": rows(
                "MATCH (a:CFEntity {project_id: $project_id})-[r:CF_RELATES]->(b:CFEntity) "
                "RETURN a.entity_id AS source, r.relation AS relation, "
                "b.entity_id AS target, r.snapshot_id AS snapshot, "
                "r.source_location AS source_location, r.active AS is_active "
                "ORDER BY snapshot, source, target"
            ),
            "current": current_relationships(db, project_id),
            "historical": historical_relationships(db, project_id),
        }

    def test_invalid_locator_leaves_all_project_state_untouched(self):
        db = relate.connect(str(self.path))
        self.addCleanup(db.close)

        import_graph(
            db, self.valid_batch(), project_id="alpha", snapshot_id="s1", source_root=self.root
        )
        # Change the source bytes between imports so the s1 relationship gets a new
        # revision_id and deactivates into history (same content would re-MERGE the
        # identical edge_key and reactivate it instead of preserving history).
        (self.root / "four.txt").write_bytes(b"alpha\nbeta\ngamma\ndelta\nepsilon\n")
        second = self.valid_batch()
        second["links"].append(
            {
                "id": "e2",
                "source": "n2",
                "target": "n1",
                "relation": "backref",
                "source_file": "four.txt",
                "source_location": "L2",
            }
        )
        import_graph(
            db, second, project_id="alpha", snapshot_id="s2", source_root=self.root
        )
        import_graph(
            db, self.valid_batch(), project_id="beta", snapshot_id="b1", source_root=self.root
        )

        self.assertEqual(len(historical_relationships(db, "alpha")), 1)
        self.assertEqual(len(current_relationships(db, "alpha")), 2)
        self.assertEqual(len(historical_relationships(db, "beta")), 0)

        alpha_before = self.project_state(db, "alpha")
        beta_before = self.project_state(db, "beta")

        bad = second
        bad["links"].append(
            {
                "id": "e3",
                "source": "n1",
                "target": "n2",
                "relation": "forwardref",
                "source_file": "four.txt",
                "source_location": "L99999",
            }
        )
        with self.assertRaises(ImportValidationError):
            import_graph(
                db, bad, project_id="alpha", snapshot_id="s3", source_root=self.root
            )

        self.assertEqual(self.project_state(db, "alpha"), alpha_before)
        self.assertEqual(self.project_state(db, "beta"), beta_before)
        snapshot_rows = db.execute(
            "MATCH (s:CFExtractionSnapshot {project_id: $project_id}) "
            "RETURN s.snapshot_id AS snapshot_id ORDER BY snapshot_id",
            {"project_id": "alpha"},
        ).fetchall()
        self.assertEqual(
            [row["snapshot_id"] for row in snapshot_rows], ["s1", "s2"]
        )

        db.close()
        with relate.connect(str(self.path), read_only=True) as reopened:
            self.assertEqual(self.project_state(reopened, "alpha"), alpha_before)
            self.assertEqual(self.project_state(reopened, "beta"), beta_before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
