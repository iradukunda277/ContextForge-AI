import hashlib
import tempfile
import unittest

from pathlib import Path

import relate

from src.relate_adapter import (
    ImportValidationError,
    current_relationships,
    historical_relationships,
    import_graph,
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
