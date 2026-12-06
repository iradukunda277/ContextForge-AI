import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import relate

from src.engineering_memory import retrieve_experiences, seed_demo


class TestEngineeringMemory(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "engineering.rl"

    def test_seed_is_idempotent(self):
        with relate.connect(str(self.path)) as db:
            for _ in range(3):
                seed_demo(db)
                self.assertEqual(db.execute("MATCH (n) RETURN count(n) AS total").fetchall()[0]["total"], 15)
                self.assertEqual(db.execute("MATCH ()-[r]->() RETURN count(r) AS total").fetchall()[0]["total"], 18)

    def test_evidence_paths_and_unknown_problem(self):
        with relate.connect(str(self.path)) as db:
            seed_demo(db)
            rows = retrieve_experiences(db, "P003")
            self.assertEqual([(r["attempt"], r["environment"], r["version"], r["result"], r["evidence"], r["evidence_status"], r["synthetic"]) for r in rows], [
                ("A003-1", "ENV-A", "1.0", "passed", "E003-1", "passed", True),
                ("A003-2", "ENV-B", "2.0", "failed", "E003-2", "failed", True),
            ])
            self.assertEqual(retrieve_experiences(db, "unknown"), [])

    def test_fresh_process_reopens_history(self):
        with relate.connect(str(self.path)) as db:
            seed_demo(db)
            expected = retrieve_experiences(db, "P003")
        code = """
import json, sys, relate
from src.engineering_memory import retrieve_experiences
with relate.connect(sys.argv[1], read_only=True) as db:
    print(json.dumps(retrieve_experiences(db, 'P003')))
"""
        output = subprocess.check_output([sys.executable, "-c", code, str(self.path)], text=True, timeout=30)
        self.assertEqual(json.loads(output), expected)


if __name__ == "__main__":
    unittest.main()
