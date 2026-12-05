import json
import subprocess
import sys
import tempfile
import unittest

from pathlib import Path
from importlib.metadata import version

import relate


SEED = """
MERGE (p:Problem {id: 'P001', name: 'PowerShell syntax error'})
MERGE (s:Solution {id: 'S001', name: 'Use PowerShell here-strings'})
MERGE (e:Evidence {id: 'E001', status: 'passed', synthetic: true})
MERGE (p)-[:RESOLVED_BY]->(s)
MERGE (s)-[:VERIFIED_BY]->(e)
"""

GROW = """
MATCH (p:Problem {id: 'P001'})
MATCH (s:Solution {id: 'S001'})
MERGE (a:Attempt {id: 'A002'})
ON CREATE SET a.status = 'failed', a.synthetic = true
MERGE (e:Evidence {id: 'E002'})
ON CREATE SET e.status = 'failed', e.synthetic = true
MERGE (a)-[:FOR_PROBLEM]->(p)
MERGE (a)-[:USED_SOLUTION]->(s)
MERGE (a)-[:HAS_EVIDENCE]->(e)
"""

ORIGINAL = """
MATCH (p:Problem)-[:RESOLVED_BY]->(s:Solution)
      -[:VERIFIED_BY]->(e:Evidence)
RETURN p.id AS problem, s.id AS solution,
       e.status AS status, e.synthetic AS synthetic
"""

CONNECTED = """
MATCH (a:Attempt)-[:FOR_PROBLEM]->(p:Problem)
MATCH (a)-[:USED_SOLUTION]->(s:Solution)
MATCH (a)-[:HAS_EVIDENCE]->(e:Evidence)
RETURN a.id AS attempt, p.id AS problem,
       s.id AS solution, e.status AS status
"""


def counts(db):
    nodes = db.execute(
        "MATCH (n) RETURN count(n) AS total"
    ).fetchall()[0]["total"]

    edges = db.execute(
        "MATCH ()-[r]->() RETURN count(r) AS total"
    ).fetchall()[0]["total"]

    return nodes, edges


def read_in_new_process(path, query):
    code = """
import json
import sys
import relate

db = relate.connect(sys.argv[1], read_only=True)
try:
    print(json.dumps(db.execute(sys.argv[2]).fetchall()))
finally:
    db.close()
"""
    output = subprocess.check_output(
        [sys.executable, "-c", code, str(path), query],
        text=True,
        timeout=30
    )
    return json.loads(output)


class TestRelateFoundation(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "test.rl"

    def test_01_dependency_version(self):
        self.assertEqual(version("relate-db"), "1.5.0")

    def test_02_cf001_persistence(self):
        db = relate.connect(str(self.path))

        try:
            db.execute(SEED)
            self.assertEqual(counts(db), (3, 2))
        finally:
            db.close()

        result = read_in_new_process(self.path, ORIGINAL)

        self.assertEqual(result, [{
            "problem": "P001",
            "solution": "S001",
            "status": "passed",
            "synthetic": True
        }])

    def test_03_cf002_growth(self):
        db = relate.connect(str(self.path))

        try:
            db.execute(SEED)
            self.assertEqual(counts(db), (3, 2))

            for _ in range(3):
                db.execute(GROW)
                self.assertEqual(counts(db), (5, 5))

            original = db.execute(ORIGINAL).fetchall()
            self.assertEqual(original[0]["status"], "passed")

            evidence = db.execute(
                "MATCH (e:Evidence) "
                "RETURN e.id AS id, e.status AS status "
                "ORDER BY e.id"
            ).fetchall()

            self.assertEqual(evidence, [
                {"id": "E001", "status": "passed"},
                {"id": "E002", "status": "failed"}
            ])

        finally:
            db.close()

        result = read_in_new_process(self.path, CONNECTED)

        self.assertEqual(result, [{
            "attempt": "A002",
            "problem": "P001",
            "solution": "S001",
            "status": "failed"
        }])

    def test_04_transaction_rollback(self):
        db = relate.connect(str(self.path))

        try:
            db.autocommit = False

            db.execute("CREATE (:Evidence {id: 'T001'})")
            db.commit()
            self.assertEqual(counts(db), (1, 0))

            db.execute("CREATE (:Evidence {id: 'T002'})")
            self.assertEqual(counts(db), (2, 0))

            db.rollback()
            self.assertEqual(counts(db), (1, 0))

            db.execute("CREATE (:Evidence {id: 'T003'})")
            db.commit()

        finally:
            db.close()

        result = read_in_new_process(
            self.path,
            "MATCH (e:Evidence) RETURN e.id AS id ORDER BY e.id"
        )

        self.assertEqual(result, [
            {"id": "T001"},
            {"id": "T003"}
        ])

    def test_05_invalid_query_recovery(self):
        db = relate.connect(str(self.path))

        try:
            db.autocommit = False
            db.execute("CREATE (:Evidence {id: 'SAFE'})")
            db.commit()

            db.execute("CREATE (:Evidence {id: 'TEMP'})")

            with self.assertRaises(Exception):
                db.execute("THIS IS NOT VALID CYPHER")

            db.rollback()
            self.assertEqual(counts(db), (1, 0))

            db.execute("CREATE (:Evidence {id: 'RECOVERED'})")
            db.commit()

        finally:
            db.close()

        result = read_in_new_process(
            self.path,
            "MATCH (e:Evidence) RETURN e.id AS id ORDER BY e.id"
        )

        self.assertEqual(result, [
            {"id": "RECOVERED"},
            {"id": "SAFE"}
        ])


if __name__ == "__main__":
    unittest.main(verbosity=2)
