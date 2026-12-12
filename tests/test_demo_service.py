"""Focused integration tests for the CF-DEMO #21 explorer service.

The tests drive the real accepted stack against a disposable Relate store and
evidence archive: the synthetic snapshot is imported through the adapter, the
ledger is appended through the episode store, recall runs through the RTAR
store and verification runs through the verification store.
"""

import tempfile
import unittest

from pathlib import Path

from demo import content
from demo.service import DemoError, DemoService


class DemoServiceIntegration(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.service = DemoService(self.root)
        self.addCleanup(self.service.close)
        self.service.connect()

    def test_01_seed_imports_snapshot_and_ledger(self):
        report = self.service.seed()
        self.assertEqual(report["status"], "seeded")
        self.assertEqual(report["snapshot_id"], content.SNAPSHOT_ID)
        self.assertGreater(report["nodes"], 0)
        self.assertGreater(report["links"], 0)

        state = self.service.state()
        self.assertTrue(state["seeded"])
        self.assertEqual(state["head"], content.SNAPSHOT_ID)
        self.assertEqual(state["stats"]["episodes"], len(content.EPISODE_SPECS))
        self.assertEqual(state["stats"]["snapshots"], 1)
        self.assertGreater(state["stats"]["archived_bytes"], 0)

        groups = {node["group"] for node in state["nodes"]}
        self.assertIn("entity", groups)
        self.assertIn("episode", groups)
        self.assertIn("source", groups)
        self.assertIn("observation", groups)

    def test_02_seed_is_idempotent(self):
        first = self.service.seed()
        second = self.service.seed()
        self.assertEqual(first["status"], "seeded")
        self.assertEqual(second["status"], "already-seeded")
        self.assertEqual(self.service.state()["stats"]["episodes"],
                         len(content.EPISODE_SPECS))

    def test_03_colors_follow_real_categories(self):
        self.service.seed()
        state = self.service.state()
        entities = {node["label"]: node["category"] for node in state["nodes"]
                    if node["group"] == "entity"}
        self.assertEqual(entities["Task · Rotate demo signing key"], "TASK")
        self.assertEqual(entities["Experience · Key rotation run"], "EXPERIENCE")
        self.assertEqual(entities["Document · Demo gateway architecture"], "DOCUMENT")
        self.assertEqual(entities["Evidence · Key rotation suite"], "EVIDENCE")
        self.assertEqual(entities["Outcome · Key rotation verified"], "OUTCOME")
        self.assertEqual(entities["Failure · Queue backpressure"], "FAILURE")
        self.assertEqual(entities["Uncertain · Cache invalidation gaps"], "UNCERTAIN")

        episodes = [node for node in state["nodes"] if node["group"] == "episode"]
        self.assertTrue(episodes)
        self.assertTrue(all(node["color"] for node in episodes))

    def test_04_new_memory_is_persisted_and_visible(self):
        self.service.seed()
        before = self.service.state()
        receipt = self.service.create_memory("Investigate the demo export checksum drift.")
        self.assertEqual(receipt["disposition"], "NEW")
        after = self.service.state()
        self.assertEqual(after["stats"]["episodes"], before["stats"]["episodes"] + 1)
        ids = {node["id"] for node in after["nodes"]}
        self.assertIn(f"episode:{receipt['event_key']}", ids)

    def test_05_new_memory_can_bind_real_evidence(self):
        self.service.seed()
        receipt = self.service.create_memory(
            "Re-check the demo key rotation suite output.",
            source_entity_id="ev-key-rotation-suite")
        state = self.service.state()
        episode_id = f"episode:{receipt['event_key']}"
        edges = [link for link in state["links"]
                 if link["source"] == episode_id and link["kind"] == "EPISODE_SOURCE"]
        self.assertEqual(len(edges), 1)

    def test_06_recall_returns_real_paths(self):
        self.service.seed()
        result = self.service.recall("Rotate the demo tenant signing key",
                                     "replace the expiring demo signing key")
        self.assertIn(result["status"], {"OK", "AMBIGUOUS", "BUDGET_EXHAUSTED"})
        self.assertTrue(result["recalled"], "recall returned no episodes")
        self.assertTrue(result["routes"], "recall returned no retrieval routes")
        episode_ids = {f"episode:{node['id'].split(':')[1]}"
                       for node in self.service.state()["nodes"]
                       if node["group"] == "episode"}
        for route in result["routes"]:
            self.assertTrue(route["nodes"])
            for node_id in route["nodes"]:
                self.assertIn(node_id.split(":")[0], {"episode", "source", "context", "observation"})
        self.assertTrue(result["seeds"])
        self.assertTrue(any(seed["episode"] in episode_ids for seed in result["seeds"]))

    def test_07_verification_reports_real_verdicts(self):
        self.service.seed()
        reuse = self.service.verify("fix-token-rotation")
        self.assertEqual(reuse["verdict"], "REUSE")
        self.assertEqual(reuse["claim_status"], "SUPPORTED_RECORDED_PASS")
        self.assertEqual(reuse["capture_gaps"], [])
        self.assertGreaterEqual(reuse["independent_lineages"], 1)

        failure = self.service.verify("fix-queue-backpressure")
        self.assertEqual(failure["verdict"], "REJECT")
        self.assertEqual(failure["claim_status"], "SUPPORTED_RECORDED_FAIL")

    def test_08_verified_outcomes_are_green_and_failures_red(self):
        self.service.seed()
        state = self.service.state()
        colors = {node["label"]: node["color"] for node in state["nodes"]
                  if node["group"] == "entity"}
        self.assertEqual(colors["Outcome · Key rotation verified"], "#3DDC97")
        self.assertEqual(colors["Outcome · Batch import verified"], "#3DDC97")
        self.assertEqual(colors["Failure · Queue backpressure"], "#FF4D6D")
        self.assertEqual(colors["Uncertain · Cache invalidation gaps"], "#FFA53D")
        self.assertEqual(colors["Task · Rotate demo signing key"], "#4C9AFF")
        self.assertEqual(colors["Document · Demo gateway architecture"], "#A56BFF")

    def test_09_state_survives_a_restart(self):
        self.service.seed()
        receipt = self.service.create_memory("Persist this demo memory across restarts.")
        self.service.close()

        reopened = DemoService(self.root)
        self.addCleanup(reopened.close)
        reopened.connect()
        state = reopened.state()
        self.assertTrue(state["seeded"])
        self.assertEqual(state["stats"]["episodes"],
                         len(content.EPISODE_SPECS) + 1)
        ids = {node["id"] for node in state["nodes"]}
        self.assertIn(f"episode:{receipt['event_key']}", ids)
        self.assertTrue(reopened.is_seeded())

    def test_10_unknown_verification_target_is_rejected(self):
        self.service.seed()
        with self.assertRaises(DemoError):
            self.service.verify("fix-does-not-exist")

    def test_11_empty_memory_is_rejected(self):
        self.service.seed()
        with self.assertRaises(DemoError):
            self.service.create_memory("   ")


if __name__ == "__main__":
    unittest.main()
