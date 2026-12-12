"""Real HTTP/API and fresh-process persistence checks; no fake memory stores."""
import hashlib
import json
import subprocess
import sys
import urllib.request
import urllib.error
import unittest
import test_demo_server as existing


class ExplorerApiSecurity(unittest.TestCase):
    setUp = existing.DemoServerIntegration.setUp
    get = existing.DemoServerIntegration.get
    post = existing.DemoServerIntegration.post

    def test_catalog_memory_and_activity_are_backed_by_the_store(self):
        self.assertEqual(self.get('/api/projects')['projects'], [])
        report = self.post('/api/seed')
        graph = self.get('/api/graph')
        self.assertEqual(self.get('/api/projects')['projects'][0]['id'], graph['project']['project_id'])
        self.assertEqual(self.get('/api/snapshots')['snapshots'][0]['id'], report['snapshot_id'])
        node = next(n for n in graph['nodes'] if n['group'] == 'source')
        memory = self.get('/api/memory?id=' + urllib.parse.quote(node['id'], safe=''))
        self.assertEqual(memory['memory'], node)
        raw = self.service.archive.read_bytes(node['detail']['archive_ref'], project_id=self.service.project_id)
        self.assertEqual(node['detail']['sha256'], hashlib.sha256(raw).hexdigest())
        ids = {n['id'] for n in graph['nodes']}
        self.assertTrue(memory['related'])
        self.assertTrue(all(n['id'] in ids for n in memory['related']))
        activity = self.get('/api/activity')['entries']
        self.assertTrue(any(e['persistence'] == 'ledger' for e in activity))
        self.assertTrue(all(e['persistence'] in ('ledger', 'session') for e in activity))

    def test_origin_json_and_path_security(self):
        with urllib.request.urlopen(self.base + '/') as response:
            self.assertEqual(response.headers['X-Content-Type-Options'], 'nosniff')
            self.assertIn("script-src 'self'", response.headers['Content-Security-Policy'])
            self.assertEqual(response.headers['X-Frame-Options'], 'DENY')
        cases = [
            (b'{}', {'Origin': 'https://evil.invalid', 'Content-Type': 'application/json'}),
            (b'{}', {'Origin': 'null', 'Content-Type': 'application/json'}),
            (b'{}', {'Sec-Fetch-Site': 'cross-site', 'Content-Type': 'application/json'}),
            (b'{}', {'Host': 'evil.invalid', 'Content-Type': 'application/json'}),
            (b'{"text":"bad"}', {'Content-Type': 'text/plain'}),
            (b'{"text":"a","text":"b"}', {'Content-Type': 'application/json'}),
            (b'{"text":NaN}', {'Content-Type': 'application/json'}),
            (b'[]', {'Content-Type': 'application/json'}),
            (b'{"text":"\\ud800"}', {'Content-Type': 'application/json'}),
            (b'x' * (256 * 1024 + 1), {'Content-Type': 'application/json'}),
        ]
        for body, headers in cases:
            with self.subTest(headers=headers, body=body[:40]):
                request = urllib.request.Request(self.base + '/api/memory', data=body, headers=headers)
                with self.assertRaises(urllib.error.HTTPError) as caught:
                    urllib.request.urlopen(request, timeout=30)
                self.assertEqual(caught.exception.code, 400)
                payload = json.loads(caught.exception.read().decode())
                self.assertNotIn('Traceback', payload['error'])
                if len(body) > 256 * 1024:
                    self.assertEqual(payload['error'], 'request body is too large')
        for path, code in [('/static/../demo/service.py', 404), ('/api/memory?id=missing', 404),
                           ('/api/memory?id=a&id=b', 400), ('/api/memory?' + '&'.join('x=1' for _ in range(17)), 400)]:
            with self.subTest(path=path), self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(self.base + path, timeout=30)
            self.assertEqual(caught.exception.code, code)
        self.assertFalse(self.get('/api/health')['seeded'])

    def test_unverified_memory_and_activity_survive_a_fresh_process(self):
        self.post('/api/seed')
        literal = '<img src=x onerror=alert(1)> & unverified user report'
        receipt = self.post('/api/memory', {'text': literal})
        node_id = 'episode:' + receipt['event_key']
        before = self.get('/api/memory?id=' + node_id)['memory']
        self.assertEqual(before['detail']['origin'], 'USER_REPORTED')
        self.assertIsNone(before['detail']['verification'])
        self.worker.close()
        script = """
import json, sys
from pathlib import Path
from demo.service import DemoService
service = DemoService(Path(sys.argv[1]))
service.connect()
try:
    print(json.dumps({'record': service.get_memory(sys.argv[2])['memory'],
                      'activity': service.get_activity()['entries']}))
finally:
    service.close()
"""
        completed = subprocess.run([sys.executable, '-c', script, str(self.service.paths.data_dir), node_id],
                                   check=True, capture_output=True, text=True, timeout=90)
        after = json.loads(completed.stdout)
        self.assertEqual(after['record'], before)
        self.assertEqual(after['record']['detail']['payload'], literal)
        self.assertTrue(any(e['message'] == literal and e['persistence'] == 'ledger' for e in after['activity']))


if __name__ == '__main__':
    unittest.main()
