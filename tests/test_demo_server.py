"""Focused HTTP integration tests for the CF-DEMO #21 explorer server."""

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from pathlib import Path

from demo.server import DemoServer, DemoWorker
from demo.service import DemoService


class DemoServerIntegration(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.service = DemoService(Path(self.tmp.name).resolve())
        self.worker = DemoWorker(self.service)
        self.addCleanup(self.worker.close)
        self.server = DemoServer(("127.0.0.1", 0), self.service, self.worker)
        self.addCleanup(self.server.server_close)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.server.shutdown)

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))

    def post(self, path, payload=None):
        request = urllib.request.Request(
            self.base + path,
            data=json.dumps(payload or {}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST")
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))

    def test_01_index_and_static_assets_are_served(self):
        with urllib.request.urlopen(self.base + "/", timeout=30) as response:
            body = response.read().decode("utf-8")
        self.assertEqual(response.status, 200)
        self.assertIn("3D Cognitive Memory Explorer", body)
        for asset in ("/static/styles.css", "/static/app.js",
                      "/static/vendor/three.min.js",
                      "/static/vendor/3d-force-graph.min.js"):
            with urllib.request.urlopen(self.base + asset, timeout=30) as response:
                self.assertEqual(response.status, 200, asset)
                self.assertGreater(len(response.read()), 1000, asset)

    def test_02_seed_then_state_exposes_the_graph(self):
        self.assertFalse(self.get("/api/health")["seeded"])
        report = self.post("/api/seed")
        self.assertEqual(report["status"], "seeded")
        state = self.get("/api/state")
        self.assertTrue(state["seeded"])
        self.assertGreater(len(state["nodes"]), 20)
        self.assertGreater(len(state["links"]), 20)
        self.assertEqual(state["head"], report["snapshot_id"])

    def test_03_recall_returns_routes_over_stored_evidence(self):
        self.post("/api/seed")
        result = self.post("/api/recall", {
            "cue": "Rotate the demo tenant signing key",
            "goal": "replace the expiring demo signing key"})
        self.assertIn(result["status"], {"OK", "AMBIGUOUS", "BUDGET_EXHAUSTED"})
        self.assertTrue(result["routes"])
        state = self.get("/api/state")
        ids = {node["id"] for node in state["nodes"]}
        for route in result["routes"]:
            for node_id in route["nodes"]:
                self.assertIn(node_id, ids)

    def test_04_store_then_state_grows(self):
        self.post("/api/seed")
        before = self.get("/api/state")["stats"]["episodes"]
        receipt = self.post("/api/memory", {"text": "Remember the demo importer checksum."})
        self.assertEqual(receipt["disposition"], "NEW")
        after = self.get("/api/state")
        self.assertEqual(after["stats"]["episodes"], before + 1)
        ids = {node["id"] for node in after["nodes"]}
        self.assertIn(f"episode:{receipt['event_key']}", ids)

    def test_05_verify_endpoint_returns_the_backend_verdict(self):
        self.post("/api/seed")
        report = self.post("/api/verify", {"solution_id": "fix-token-rotation"})
        self.assertEqual(report["verdict"], "REUSE")
        self.assertEqual(report["claim_status"], "SUPPORTED_RECORDED_PASS")

    def test_06_unknown_route_returns_404(self):
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(self.base + "/api/nope", timeout=30)
        self.assertEqual(caught.exception.code, 404)

    def test_07_invalid_verify_target_is_a_client_error(self):
        self.post("/api/seed")
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.post("/api/verify", {"solution_id": "missing"})
        self.assertEqual(caught.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
