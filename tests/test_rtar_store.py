"""Persistent RTAR: actual disposable Relate graphs and independent path oracles."""
import hashlib
import json
import random
import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict, replace, FrozenInstanceError
from pathlib import Path
from unittest import mock

import relate

from src.evidence_archive import EvidenceArchive
from src.relate_adapter import import_graph
from src.snapshot_membership import snapshot_nodes, snapshot_relationships
from src.memory.encoding import EpisodeInput, EventContext, EventKind, OriginKind, prepare_event
from src.memory.encoding import EventSource
from src.memory.working_contracts import Scope, CandidateKey, OccurrenceRef, OccurrenceKind, EvidenceKey, LocatorKind
from src.memory.episode_store import EpisodeView, capture_view, append_episode, read_episodes
from src.memory.recognition import RecallLimits, RecallView, RecallRequest, RecallEpisode, recognize, RTARError, RTARErrorCode
from src.memory.recall import NodeKind, EdgeKind, RecallStatus
from src.memory.rtar_store import recall_from_store, RTARStoreError, RTARStoreErrorCode


def C(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)


def H(value):
    return hashlib.sha256(C(value).encode()).hexdigest()


def source_wire(source):
    return dict(snapshot_id=source.snapshot_id, candidate=source.candidate.to_wire())


class RTARStoreTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.sources = self.root / "sources"
        self.sources.mkdir()
        self.archive_root = self.root / "archive"
        self.archive_root.mkdir()
        self.archive = EvidenceArchive(self.archive_root)
        self.path = self.root / "db.rl"
        self.db = relate.connect(str(self.path))
        self.addCleanup(lambda: self.db.close())
        self.scope = Scope("p", "actor")
        self.context = EventContext("task", "prod", None, (("engine", "1.0"),), None)
        for name in ("a", "b", "c"):
            (self.sources / f"{name}.txt").write_bytes(f"{name} first\r\n{name} second\n".encode())
        self.put()

    def put(self, sid="s1", project="p", incremental=False):
        nodes = [dict(id=name, label=name.upper(), source_file=f"{name}.txt", source_location="L1") for name in ("a", "b", "c")]
        links = [dict(id="link", source="a", target="b", relation="supports", source_file="a.txt", source_location="L1")]
        return import_graph(self.db, {"nodes": [] if incremental else nodes, "links": [] if incremental else links},
            project_id=project, snapshot_id=sid, source_root=self.sources, archive=self.archive,
            mode="INCREMENTAL" if incremental else "FULL")

    def ref(self, name="a", kind=OccurrenceKind.SOURCE_REF, sid="s1", project="p"):
        records = snapshot_relationships(self.db, project, sid) if kind is OccurrenceKind.SNAP_LINK else snapshot_nodes(self.db, project, sid)
        record = next(r for r in records if r["id"] == ("link" if kind is OccurrenceKind.SNAP_LINK else name))
        evidence = EvidenceKey(project, record["source_revision_id"], LocatorKind.LINE, "L1", 1, 1, record["sha256"])
        return EventSource(sid, CandidateKey(OccurrenceRef(project, kind,
            record["source_revision_id"] if kind is OccurrenceKind.SOURCE_REF else record["key"]), evidence))

    def request(self, event="seed", payload="compressor alarm", refs=None, scope=None, context=None, observed="2026-01-02T03:04:06.000001Z"):
        return EpisodeInput(scope or self.scope, "producer", event, EventKind.TEST_RESULT, OriginKind.TOOL_REPORTED,
            None, observed, context or self.context, payload, (self.ref(),) if refs is None else refs)

    def view(self, sid="s1", scope=None):
        return capture_view(self.db, self.archive, scope=scope or self.scope, expected_head=sid)

    def append(self, request, sid="s1"):
        return append_episode(self.db, self.archive, view=self.view(sid, request.scope), request=request)

    def fingerprint(self):
        def rows(query):
            return sorted(C(dict(r)) for r in self.db.execute(query).fetchall())
        return (rows("MATCH (n) RETURN labels(n) AS l,properties(n) AS p"),
                rows("MATCH (a)-[r]->(b) RETURN properties(a) AS a,type(r) AS t,properties(r) AS r,properties(b) AS b"),
                sorted((p.relative_to(self.archive_root).as_posix(), p.read_bytes())
                       for p in self.archive_root.rglob("*") if p.is_file()))

    def run_recall(self, view=None, **changes):
        args = dict(view=view or self.view(), cue="compressor alarm", goal="", query_context=self.context,
                    limits=RecallLimits(seeds=1))
        args.update(changes)
        before = self.fingerprint()
        try:
            with mock.patch.object(self.db, "commit", wraps=self.db.commit) as commit, \
                 mock.patch.object(self.db, "rollback", wraps=self.db.rollback) as rollback:
                try:
                    return recall_from_store(self.db, self.archive, **args)
                finally:
                    commit.assert_not_called()
                    rollback.assert_not_called()
        finally:
            self.assertEqual(self.fingerprint(), before)

    def expected_projection(self, view, requests, snapshot_sequence=1):
        episodes = []
        for sequence, request, admitted, admitted_sequence in requests:
            context = dict(task_id=request.context.task_id, environment_id=request.context.environment_id,
                model_id=request.context.model_id, component_versions=[list(p) for p in sorted(request.context.component_versions)],
                prior_snapshot_id=request.context.prior_snapshot_id)
            refs = sorted([source_wire(s) for s in request.source_refs], key=C)
            wire = dict(schema=1, scope=request.scope.to_wire(), producer_id=request.producer_id, event_id=request.event_id,
                kind=request.kind.value, origin=request.origin.value, occurred_at=request.occurred_at,
                observed_at=request.observed_at, context=context, payload=request.payload, source_refs=refs)
            episodes.append(dict(event_key=H(["cf-event/v1", request.scope.to_wire(), request.producer_id, request.event_id]),
                record_digest=H(["cf-event-record/v1", wire]), sequence=sequence, admitted_snapshot_id=admitted,
                admitted_snapshot_sequence=admitted_sequence, context_key=H(["cf-event-context/v1", request.scope.to_wire(), context]), source_refs=refs))
        return H(["rtar-projection/v1", dict(scope=view.scope.to_wire(), snapshot_id=view.snapshot_id,
            max_sequence=view.max_sequence, snapshot_sequence=snapshot_sequence, episodes=sorted(episodes, key=lambda e:e["sequence"]))])

    def seed_pair(self):
        seed = self.request()
        target = self.request("target", "replace gasket", refs=(self.ref(), self.ref("b")))
        self.append(seed)
        self.append(target)
        return seed, target

    def test_i01_actual_source_path_and_independent_projection_digest(self):
        seed, target = self.seed_pair()
        view = self.view()
        stored = self.run_recall(view)
        result = stored.result
        self.assertEqual(result.status, RecallStatus.OK)
        self.assertEqual([r.episode.episode.input.event_id for r in result.recalled], ["seed", "target"])
        self.assertEqual(stored.projection_digest, self.expected_projection(view, [(1, seed, "s1", 1), (2, target, "s1", 1)]))
        seed_key = H(["cf-event/v1", self.scope.to_wire(), "producer", "seed"])
        target_key = H(["cf-event/v1", self.scope.to_wire(), "producer", "target"])
        revision = self.ref().candidate.evidence.revision_id
        path = result.recalled[1].path
        self.assertEqual([(n.kind.value, n.id) for n in path.nodes], [("EPISODE", seed_key), ("SOURCE", revision), ("EPISODE", target_key)])
        self.assertEqual([(s.kind, s.forward, s.witness) for s in path.steps],
                         [(EdgeKind.EPISODE_SOURCE, True, self.ref()), (EdgeKind.EPISODE_SOURCE, False, self.ref())])
        actual = self.db.execute("MATCH (e:CFEpisode)-[r:CF_EVENT_SOURCE]->(s:CFSourceRevision) RETURN e.key AS e,s.revision_id AS rev,r.source_json AS wire").fetchall()
        self.assertEqual(sum(r["rev"] == revision for r in actual), 2)
        self.assertEqual(len(result.evidence_refs), 2)
        with self.assertRaises(FrozenInstanceError):
            stored.projection_digest = "changed"

    def test_i03_both_historical_cutoffs_and_old_timestamps(self):
        seed, target = self.seed_pair()
        earlier = EpisodeView(self.scope, "s1", 1)
        self.assertEqual([r.episode.episode.input.event_id for r in self.run_recall(earlier).result.recalled], ["seed"])
        self.put("s2", incremental=True)
        self.append(self.request("future", "compressor alarm", observed="2000-01-01T00:00:00.000000Z"), "s2")
        historical = EpisodeView(self.scope, "s1", 3)
        stored = self.run_recall(historical)
        self.assertEqual([r.episode.episode.input.event_id for r in stored.result.recalled], ["seed", "target"])
        self.assertEqual(stored.projection_digest, self.expected_projection(historical, [(1, seed, "s1", 1), (2, target, "s1", 1)]))

    def test_i05_prepare_recall_then_explicit_append_and_retry(self):
        self.seed_pair()
        view = self.view()
        request = self.request("new", "compressor alarm")
        prepared = prepare_event(request)
        result = self.run_recall(view, new_event=prepared)
        self.assertNotIn(prepared.event_key, [r.episode.episode.event_key for r in result.result.recalled])
        receipt = append_episode(self.db, self.archive, view=view, request=request)
        retry = self.run_recall(self.view(), new_event=prepared)
        self.assertEqual(retry.result.trace.marker.value, "EXACT_RETRY")
        self.assertNotIn(receipt.event_key, [r.episode.episode.event_key for r in retry.result.recalled])
        with self.assertRaises(RTARError) as caught:
            self.run_recall(new_event=prepare_event(replace(request, payload="changed")))
        self.assertEqual(caught.exception.code, RTARErrorCode.EVENT_CONFLICT)

    def reopen(self, read_only=False):
        self.db.close()
        self.db = relate.connect(str(self.path), read_only=read_only)

    def test_i02_fresh_read_only_subprocess_after_live_deletion(self):
        self.seed_pair()
        expected = json.loads(json.dumps(asdict(self.run_recall())))
        for path in self.sources.iterdir():
            path.unlink()
        before = self.fingerprint()
        self.db.close()
        code = '''
import json,sys,relate
from dataclasses import asdict
from src.evidence_archive import EvidenceArchive
from src.memory.encoding import EventContext
from src.memory.episode_store import EpisodeView
from src.memory.working_contracts import Scope
from src.memory.recognition import RecallLimits
from src.memory.rtar_store import recall_from_store
with relate.connect(sys.argv[1],read_only=True) as db:
    result=recall_from_store(db,EvidenceArchive(sys.argv[2]),view=EpisodeView(Scope("p","actor"),"s1",2),
        cue="compressor alarm",goal="",query_context=EventContext("task","prod",None,(("engine","1.0"),),None),limits=RecallLimits(seeds=1))
    print(json.dumps(asdict(result)))
'''
        result = subprocess.run([sys.executable, "-c", code, str(self.path), str(self.archive_root)],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), expected)
        self.reopen(read_only=True)
        self.assertEqual(self.fingerprint(), before)
        self.assertEqual(json.loads(json.dumps(asdict(self.run_recall()))), expected)

    def test_i04_foreign_project_actor_same_ids_and_content_are_isolated(self):
        self.seed_pair()
        before = self.run_recall()
        other_actor = Scope("p", "foreign-actor")
        self.append(self.request(scope=other_actor))
        self.put(project="foreign-project")
        other_project = Scope("foreign-project", "actor")
        self.append(self.request(scope=other_project, refs=(self.ref(project="foreign-project"),)))
        actual = self.run_recall()
        self.assertEqual(actual, before)
        self.assertNotIn("foreign", repr(actual))
        other = self.run_recall(self.view(scope=other_actor))
        self.assertEqual(len(other.result.recalled), 1)
        self.assertEqual(other.result.recalled[0].episode.episode.input.scope, other_actor)

    def test_i06_observation_link_source_ref_and_inherited_witnesses(self):
        node = self.ref(kind=OccurrenceKind.SNAP_NODE)
        link = self.ref(kind=OccurrenceKind.SNAP_LINK)
        direct = self.ref()
        self.append(self.request(refs=(node, link, direct)))
        self.put("s2", incremental=True)
        inherited = replace(node, snapshot_id="s2")
        self.append(self.request("target", "replace gasket", refs=(inherited, self.ref("b"))), "s2")
        result = self.run_recall(self.view("s2")).result
        self.assertEqual([r.episode.episode.input.event_id for r in result.recalled], ["seed", "target"])
        path = result.recalled[1].path
        self.assertEqual([s.kind for s in path.steps], [EdgeKind.EPISODE_OBSERVATION, EdgeKind.EPISODE_OBSERVATION])
        self.assertEqual(path.nodes[1].kind, NodeKind.OBSERVATION)
        self.assertEqual(path.nodes[1].id, H(["rtar-observation/v1", "SNAP_NODE", node.candidate.occurrence.occurrence_id]))
        self.assertEqual(path.steps[1].witness, inherited)
        self.assertEqual(len(result.evidence_refs), 5)
        self.assertEqual(self.db.execute("MATCH ()-[r:CF_EVENT_OBSERVATION]->() RETURN count(r) AS c").fetchall()[0]["c"], 0)
        self.assertEqual(self.db.execute("MATCH ()-[r:CF_EVENT_SOURCE]->() RETURN count(r) AS c").fetchall()[0]["c"], 5)

    def test_i07_actual_corrupt_missing_extra_duplicate_and_wrong_endpoints(self):
        corruptions = (
            "MATCH (e:CFEpisode {actor_id:$actor})-[r:CF_EVENT_SOURCE]->() DELETE r",
            "MATCH (e:CFEpisode {actor_id:$actor})-[r:CF_EVENT_SOURCE]->() SET r.source_json='{}'",
            "MATCH (e:CFEpisode {actor_id:$actor})-[r:CF_EVENT_SOURCE]->() SET r.key='wrong'",
            "MATCH (e:CFEpisode {actor_id:$actor})-[r:CF_EVENT_SOURCE]->(s) CREATE (e)-[copy:CF_EVENT_SOURCE]->(s) SET copy += properties(r)",
            "MATCH (e:CFEpisode {actor_id:$actor})-[r:CF_EVENT_CONTEXT]->() DELETE r",
            "MATCH (e:CFEpisode {actor_id:$actor})-[r:CF_EVENT_ADMITTED]->() DELETE r",
            "MATCH (e:CFEpisode {actor_id:$actor})-[r:CF_EVENT_ADMITTED]->() SET r.project_id='foreign'",
            "MATCH (e:CFEpisode {actor_id:$actor}) CREATE (e)-[:CF_EVENT_EXTRA]->(:Extra)",
            "MATCH (e:CFEpisode {actor_id:$actor}), (s:CFSourceRevision {project_id:'p'}) CREATE (s)-[:CF_EVENT_SOURCE]->(e)",
            "MATCH (e:CFEpisode {actor_id:$actor})-[r:CF_EVENT_SOURCE]->(s) CREATE (fake:Impostor) SET fake += properties(s) CREATE (e)-[copy:CF_EVENT_SOURCE]->(fake) SET copy += properties(r) DELETE r",
        )
        for index, query in enumerate(corruptions):
            scope = Scope("p", f"corrupt-{index}")
            self.append(self.request(scope=scope))
            view = self.view(scope=scope)
            self.db.execute(query, {"actor": scope.actor_id})
            with self.subTest(index=index), self.assertRaises(RTARStoreError) as caught:
                self.run_recall(view)
            self.assertEqual(caught.exception.code, RTARStoreErrorCode.STORE_NOT_READY)
        self.assertEqual(self.run_recall().result.recalled, ())

    def test_i08_independent_graph_projection_after_event_validation(self):
        for index, query in enumerate((
            "MATCH (e:CFEpisode {actor_id:$actor})-[r:CF_EVENT_SOURCE]->() SET r.source_json='{}'",
            "MATCH (e:CFEpisode {actor_id:$actor})-[r:CF_EVENT_ADMITTED]->() SET r.key='wrong'",
            "MATCH (e:CFEpisode {actor_id:$actor})-[r:CF_EVENT_CONTEXT]->() SET r.actor_id='foreign'",
        )):
            scope = Scope("p", f"seam-{index}")
            self.append(self.request(scope=scope))
            view = self.view(scope=scope)
            after_fault = []
            def after_validation(*args, **kwargs):
                rows = read_episodes(*args, **kwargs)  # real full EVENT validation
                self.db.execute(query, {"actor": scope.actor_id})
                after_fault.append(self.fingerprint())
                return rows
            with mock.patch("src.memory.rtar_store.read_episodes", side_effect=after_validation) as read:
                with self.assertRaises(RTARStoreError) as caught:
                    recall_from_store(self.db, self.archive, view=view, cue="compressor alarm", goal="", query_context=self.context)
                self.assertEqual(caught.exception.code, RTARStoreErrorCode.PROJECTION_INTEGRITY)
                self.assertEqual(str(caught.exception), "PROJECTION_INTEGRITY")
                self.assertEqual(read.call_count, 1)
            self.assertEqual(self.fingerprint(), after_fault[0])

    def test_i09_missing_tampered_archive_and_unready_gate(self):
        self.seed_pair()
        view = self.view()
        raw = (self.sources / "a.txt").read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        path = self.archive.object_path(self.archive.reference_for("p", digest), project_id="p")
        for data in (None, b"X" * len(raw)):
            if data is None:
                path.unlink()
            else:
                path.write_bytes(data)
            self.assertTrue((self.sources / "a.txt").exists())
            with self.assertRaises(RTARStoreError) as caught:
                self.run_recall(view)
            self.assertEqual(caught.exception.code, RTARStoreErrorCode.STORE_NOT_READY)
            path.write_bytes(raw)
        self.db.execute("CREATE (:CFExtractionSnapshot {project_id:'legacy',snapshot_id:'old',current:true})")
        with self.assertRaises(RTARStoreError) as caught:
            self.run_recall(EpisodeView(Scope("legacy", "actor"), "old", 0))
        self.assertEqual(caught.exception.code, RTARStoreErrorCode.STORE_NOT_READY)

    def test_i08_returned_path_direction_witness_and_trace_are_checked(self):
        self.seed_pair()
        clean = self.run_recall().result
        path = clean.recalled[1].path
        for change in ("direction", "witness", "trace"):
            if change == "trace":
                score = replace(clean.trace.seed_scores[0], event_key="foreign-secret")
                forged = replace(clean, trace=replace(clean.trace, seed_scores=(score,)))
            else:
                step = replace(path.steps[1], **(dict(forward=True) if change == "direction" else dict(witness=self.ref("c"))))
                wrong = replace(path, steps=(path.steps[0], step))
                recalled = (clean.recalled[0], replace(clean.recalled[1], path=wrong))
                forged = replace(clean, recalled=recalled, paths=(clean.paths[0], wrong))
            with self.subTest(change=change), mock.patch("src.memory.rtar_store.recall", return_value=forged):
                with self.assertRaises(RTARStoreError) as caught:
                    self.run_recall()
                self.assertEqual(caught.exception.code, RTARStoreErrorCode.PROJECTION_INTEGRITY)

    def test_i10_pure_budgets_no_evidence_ambiguity_and_context_labels(self):
        self.seed_pair()
        for limits in (RecallLimits(seeds=1, visited=1), RecallLimits(seeds=1, max_edges_scanned=1),
                       RecallLimits(seeds=1, depth=1, rounds=1), RecallLimits(seeds=1, evidence=1)):
            result = self.run_recall(limits=limits).result
            self.assertEqual(result.status, RecallStatus.BUDGET_EXHAUSTED)
            self.assertTrue(result.trace.exhausted)
            self.assertLessEqual(result.trace.visited_count, limits.visited)
            self.assertLessEqual(result.trace.scanned_edges, limits.max_edges_scanned)
            self.assertLessEqual(len(result.evidence_refs), limits.evidence)
        scope = Scope("p", "no-evidence")
        self.append(self.request(scope=scope, refs=()))
        result = self.run_recall(self.view(scope=scope)).result
        self.assertEqual(result.status, RecallStatus.NO_EVIDENCE)
        self.assertEqual(result.evidence_refs, ())
        self.assertIn("MISSING_SOURCE", [g.code.value for g in result.gaps])
        scope = Scope("p", "ambiguous")
        self.append(self.request(scope=scope))
        other_context = replace(self.context, component_versions=(("engine", "2.0"),))
        self.append(self.request("other-version", scope=scope, context=other_context))
        unknown = EventContext(None, None, None, (), None)
        result = self.run_recall(self.view(scope=scope), query_context=unknown).result
        self.assertEqual(result.status, RecallStatus.AMBIGUOUS)
        self.assertTrue(result.ambiguous)
        self.assertEqual({r.context_relation.value for r in result.recalled}, {"UNKNOWN"})
        result = self.run_recall(self.view(scope=scope)).result
        self.assertEqual(result.status, RecallStatus.OK)
        self.assertEqual({r.context_relation.value for r in result.recalled}, {"MATCH", "MISMATCH"})
        self.assertFalse(hasattr(result, "reuse_verdict"))
        self.assertEqual({r.episode.episode.source_status.value for r in result.recalled}, {"UNASSESSED"})

    def test_i11_read_only_pending_transaction_and_invalid_input_boundaries(self):
        self.seed_pair()
        view = self.view()
        class NoAccess:
            def __getattribute__(self, name):
                raise AssertionError("invalid input touched database")
        base = dict(view=view, cue="compressor alarm", goal="", query_context=self.context)
        for changes in (dict(view={}), dict(cue="\ud800"), dict(limits={}), dict(goal="x" * 16385)):
            with self.assertRaises((RTARStoreError, RTARError)):
                recall_from_store(NoAccess(), self.archive, **dict(base, **changes))
        corrupted = prepare_event(self.request("new"))
        object.__setattr__(corrupted, "record_digest", "0" * 64)
        with self.assertRaises(RTARError):
            recall_from_store(NoAccess(), self.archive, **dict(base, new_event=corrupted))
        self.db.autocommit = False
        self.db.execute("CREATE (:CallerPending {private:'must-not-commit'})")
        with self.assertRaises(RTARStoreError) as caught:
            self.run_recall(view)
        self.assertEqual(caught.exception.code, RTARStoreErrorCode.STORE_UNAVAILABLE)
        self.assertFalse(self.db.autocommit)
        self.db.rollback()
        self.db.autocommit = True
        self.assertEqual(self.db.execute("MATCH (n:CallerPending) RETURN count(n) AS c").fetchall()[0]["c"], 0)
        expected = self.run_recall(view)
        self.reopen(read_only=True)
        self.assertEqual(self.run_recall(view), expected)

    def test_i12_graph_backed_fixed_seed_benchmark(self):
        # Held-out expected targets are fixed independently of both algorithms.
        # Both receive one seed, a two-episode output cap and eight evidence refs.
        # Lexical baseline returns its seed without graph expansion.
        names = ("ra", "rb", "rc", "rd", "re", "lure")
        for name in names:
            (self.sources / f"{name}.txt").write_bytes(f"sanitized benchmark {name}\n".encode())
        import_graph(self.db, {"nodes":[dict(id=n,label=n,source_file=f"{n}.txt",source_location="L1") for n in names],"links":[]},
                     project_id="p",snapshot_id="bench",source_root=self.sources,archive=self.archive)
        scope = Scope("p", "benchmark")
        refs = {n:self.ref(n, sid="bench") for n in names}
        inputs = [
            self.request("seed-1", "compressor alarm", (refs["ra"],), scope),
            self.request("target-1", "replace gasket", (refs["ra"], refs["rb"]), scope),
            self.request("seed-2", "valve alert", (refs["rc"],), scope),
            self.request("target-2", "inspect seal", (refs["rc"], refs["rd"]), scope),
            self.request("seed-3", "battery warning", (refs["re"],), scope),
            self.request("weak-lure", "compressor orbit kaleidoscope meadow tulip drift galaxy", (refs["lure"],), scope),
            self.request("unrelated", "quiet lantern", (refs["lure"],), scope),
        ]
        random.Random(20261211).shuffle(inputs)
        for request in inputs:
            self.append(request, "bench")
        self.append(self.request("seed-1", "compressor alarm", (refs["lure"],), Scope("p", "foreign-benchmark")), "bench")
        view = self.view("bench", scope)
        limits = RecallLimits(seeds=1, evidence=8)
        expected = (("compressor alarm", "rb", "target-1", {"ra", "rb"}),
                    ("valve alert", "rd", "target-2", {"rc", "rd"}),
                    ("battery warning", "re", "seed-3", {"re"}))
        metrics = {name:dict(source_hits=0, episode_path_hits=0, misses=0, abstentions=0, leakage=0) for name in ("lexical", "connected")}
        records = tuple(RecallEpisode(s.episode,s.sequence,s.admitted_snapshot_id,s.admitted_snapshot_sequence)
                        for s in read_episodes(self.db,self.archive,view=view))
        for cue, target_name, target_event, allowed_names in expected:
            request = RecallRequest(RecallView(scope,"bench",2,view.max_sequence),cue,"",self.context,None,limits)
            lexical = recognize(request, records).seeds[:2]
            connected = self.run_recall(view, cue=cue, limits=limits).result
            selected = connected.recalled[:2]
            lexical_refs = list(dict.fromkeys(s for c in lexical for s in c.episode.episode.input.source_refs))[:8]
            connected_refs = list(dict.fromkeys(s for r in selected for s in r.evidence_refs))[:8]
            target_revision = refs[target_name].candidate.evidence.revision_id
            allowed = {refs[n].candidate.evidence.revision_id for n in allowed_names}
            for name, evidence, episode_hit in (
                ("lexical",lexical_refs,any(c.episode.episode.input.event_id==target_event for c in lexical)),
                ("connected",connected_refs,any(r.episode.episode.input.event_id==target_event and
                    len(r.path.steps)==(0 if target_event=="seed-3" else 2) for r in selected))):
                revisions = {s.candidate.evidence.revision_id for s in evidence}
                hit = target_revision in revisions
                metrics[name]["source_hits"] += hit
                metrics[name]["episode_path_hits"] += episode_hit
                metrics[name]["misses"] += not hit
                metrics[name]["leakage"] += len(revisions - allowed)
        abstain = RecallRequest(RecallView(scope,"bench",2,view.max_sequence),"marine eclipse","",self.context,None,limits)
        metrics["lexical"]["abstentions"] = int(not recognize(abstain,records).seeds)
        metrics["connected"]["abstentions"] = int(not self.run_recall(view,cue="marine eclipse",limits=limits).result.recalled)
        self.assertEqual(metrics, dict(
            lexical=dict(source_hits=1,episode_path_hits=1,misses=2,abstentions=1,leakage=0),
            connected=dict(source_hits=3,episode_path_hits=3,misses=0,abstentions=1,leakage=0)))
        print("RTAR graph benchmark seed=20261211 queries=3 abstention_queries=1 output_cap=2 evidence_cap=8 " + C(metrics))

    def test_i08_endpoint_properties_duplicates_and_record_agreement(self):
        faults = (
            "MATCH (e:CFEpisode {actor_id:$actor}) SET e.record_digest='wrong'",
            "MATCH (c:CFEventContext {actor_id:$actor}) SET c.context_json='{}'",
            "MATCH (e:CFEpisode {actor_id:$actor})-[r:CF_EVENT_SOURCE]->(s) CREATE (fake:Impostor {project_id:'foreign',input_json:'SECRET'}) CREATE (e)-[copy:CF_EVENT_SOURCE]->(fake) SET copy += properties(r) DELETE r",
        )
        for index, query in enumerate(faults):
            scope = Scope("p", f"endpoint-{index}")
            self.append(self.request(scope=scope))
            view = self.view(scope=scope)
            after_fault = []
            def after_validation(*args, **kwargs):
                stored = read_episodes(*args, **kwargs)
                self.db.execute(query, {"actor":scope.actor_id})
                after_fault.append(self.fingerprint())
                return stored
            with mock.patch("src.memory.rtar_store.read_episodes", side_effect=after_validation):
                with self.assertRaises(RTARStoreError) as caught:
                    recall_from_store(self.db,self.archive,view=view,cue="compressor alarm",goal="",query_context=self.context)
                self.assertEqual(caught.exception.code, RTARStoreErrorCode.PROJECTION_INTEGRITY)
                self.assertNotIn("SECRET", str(caught.exception))
            self.assertEqual(self.fingerprint(), after_fault[0])

    def test_i11_native_projection_read_failure_is_sanitized(self):
        self.seed_pair()
        view = self.view()
        original = self.db.execute
        failures = []
        def unavailable(query, *args, **kwargs):
            if "AS endpoint_labels" in query:
                failures.append(query)
                raise OSError("private native path and exception secret")
            return original(query, *args, **kwargs)
        with mock.patch.object(self.db, "execute", side_effect=unavailable):
            with self.assertRaises(RTARStoreError) as caught:
                self.run_recall(view)
            self.assertEqual(caught.exception.code, RTARStoreErrorCode.STORE_UNAVAILABLE)
            self.assertEqual(str(caught.exception), "STORE_UNAVAILABLE")
            self.assertEqual(len(failures), 1)

    def test_i13_projection_digest_and_result_ignore_native_row_order(self):
        self.seed_pair()
        view = self.view()
        expected = self.run_recall(view)
        original = self.db.execute
        class ReverseRows:
            def __init__(self, result):
                self.result = result
            def fetchall(self):
                return list(reversed(self.result.fetchall()))
        def reordered(query, *args, **kwargs):
            result = original(query, *args, **kwargs)
            return ReverseRows(result) if "AS endpoint_labels" in query else result
        def reordered_episodes(*args, **kwargs):
            return tuple(reversed(read_episodes(*args, **kwargs)))
        with mock.patch.object(self.db, "execute", side_effect=reordered), \
             mock.patch("src.memory.rtar_store.read_episodes", side_effect=reordered_episodes):
            self.assertEqual(self.run_recall(view), expected)

    def test_i05_exact_retry_cannot_be_a_path_intermediary(self):
        from src.memory.recall import NodeRef, PathStep, RecallPath, RecalledEpisode
        seed = self.request()
        retry_request = self.request("retry-bridge", "relay route", (self.ref(), self.ref("b")))
        target = self.request("target", "replace gasket", (self.ref("b"),))
        for request in (seed, retry_request, target):
            self.append(request)
        view = self.view()
        prepared = prepare_event(retry_request)
        clean = self.run_recall(view, new_event=prepared).result
        self.assertEqual([r.episode.episode.input.event_id for r in clean.recalled], ["seed"])
        stored = read_episodes(self.db, self.archive, view=view)
        target_record = next(s for s in stored if s.episode.input.event_id == "target")
        record = RecallEpisode(target_record.episode,target_record.sequence,target_record.admitted_snapshot_id,target_record.admitted_snapshot_sequence)
        a, b = self.ref(), self.ref("b")
        nodes = (clean.paths[0].nodes[0], NodeRef(NodeKind.SOURCE,a.candidate.evidence.revision_id),
                 NodeRef(NodeKind.EPISODE,prepared.event_key), NodeRef(NodeKind.SOURCE,b.candidate.evidence.revision_id),
                 NodeRef(NodeKind.EPISODE,record.episode.event_key))
        path = RecallPath(nodes, tuple(PathStep(EdgeKind.EPISODE_SOURCE,nodes[i],nodes[i+1],witness,forward)
            for i,(witness,forward) in enumerate(((a,True),(a,False),(b,True),(b,False)))))
        recalled = (*clean.recalled, RecalledEpisode(record,path,(b,),clean.recalled[0].context_relation,"ASSOCIATED"))
        paths = (*clean.paths,path)
        forged = replace(clean,recalled=recalled,paths=paths,evidence_refs=(a,b),trace=replace(clean.trace,
            visited_count=5,scanned_edges=8,returned_source_ref_count=2,
            path_ids=tuple(tuple(n.id for n in p.nodes) for p in paths),
            context_edges=tuple((NodeRef(NodeKind.EPISODE,r.episode.episode.event_key),
                                 NodeRef(NodeKind.CONTEXT,r.episode.episode.context_key)) for r in recalled)))
        with mock.patch("src.memory.rtar_store.recall",return_value=forged):
            with self.assertRaises(RTARStoreError) as caught:
                self.run_recall(view,new_event=prepared)
            self.assertEqual(caught.exception.code,RTARStoreErrorCode.PROJECTION_INTEGRITY)

    def inherited_retry_fixture(self):
        seed = self.request(refs=(self.ref(kind=OccurrenceKind.SNAP_NODE),))
        self.append(seed)
        self.put("s2", incremental=True)
        inherited = self.ref(kind=OccurrenceKind.SNAP_NODE, sid="s2")
        retry = self.request("retry-inherited", "relay route", (inherited,))
        target = self.request("target", "replace gasket", (self.ref(),))
        self.append(retry, "s2")
        self.append(target, "s2")
        return seed, retry, target, inherited

    def forge_observation_source_witness(self, clean, witness):
        from src.memory.recall import NodeRef, PathStep, RecallPath
        target_index = next(i for i, item in enumerate(clean.recalled)
                            if item.episode.episode.input.event_id == "target")
        target = clean.recalled[target_index]
        seed = clean.recalled[0]
        seed_witness = seed.episode.episode.input.source_refs[0]
        target_witness = target.episode.episode.input.source_refs[0]
        occurrence = witness.candidate.occurrence
        nodes = (seed.path.nodes[0],
                 NodeRef(NodeKind.OBSERVATION, H(["rtar-observation/v1", occurrence.kind.value, occurrence.occurrence_id])),
                 NodeRef(NodeKind.SOURCE, witness.candidate.evidence.revision_id), target.path.nodes[-1])
        path = RecallPath(nodes, (
            PathStep(EdgeKind.EPISODE_OBSERVATION, nodes[0], nodes[1], seed_witness, True),
            PathStep(EdgeKind.OBSERVATION_SOURCE, nodes[1], nodes[2], witness, True),
            PathStep(EdgeKind.EPISODE_SOURCE, nodes[2], nodes[3], target_witness, False)))
        items = list(clean.recalled)
        items[target_index] = replace(target, path=path)
        paths = tuple(item.path for item in items)
        return replace(clean, recalled=tuple(items), paths=paths,
                       trace=replace(clean.trace, path_ids=tuple(tuple(n.id for n in p.nodes) for p in paths)))

    def test_i05_i08_exclusive_inherited_retry_witness_is_rejected(self):
        seed, retry, target, inherited = self.inherited_retry_fixture()
        view, prepared = self.view("s2"), prepare_event(retry)
        clean = self.run_recall(view, new_event=prepared)
        self.assertEqual([r.episode.episode.input.event_id for r in clean.result.recalled], ["seed", "target"])
        # All three admitted records, including the excluded retry, remain in
        # the independently specified diagnostic digest.
        expected_digest = self.expected_projection(view,
            [(1, seed, "s1", 1), (2, retry, "s2", 2), (3, target, "s2", 2)], snapshot_sequence=2)
        self.assertEqual(clean.projection_digest, expected_digest)
        self.assertEqual(self.run_recall(view).projection_digest, expected_digest)
        forged = self.forge_observation_source_witness(clean.result, inherited)
        self.assertNotIn(prepared.event_key, [n.id for p in forged.paths for n in p.nodes if n.kind is NodeKind.EPISODE])
        with mock.patch("src.memory.rtar_store.recall", return_value=forged):
            with self.assertRaises(RTARStoreError) as caught:
                self.run_recall(view, new_event=prepared)
            self.assertEqual(caught.exception.code, RTARStoreErrorCode.PROJECTION_INTEGRITY)
        # Control: same path with the seed's independent s1 witness is valid.
        supported = self.forge_observation_source_witness(clean.result, seed.source_refs[0])
        with mock.patch("src.memory.rtar_store.recall", return_value=supported):
            self.assertEqual(self.run_recall(view, new_event=prepared).result, supported)
        after_fault = []
        def corrupt_excluded_after_admission(*args, **kwargs):
            records = read_episodes(*args, **kwargs)
            self.db.execute("MATCH (e:CFEpisode {key:$key})-[r:CF_EVENT_SOURCE]->() SET r.key='wrong'",
                            {"key": prepared.event_key})
            after_fault.append(self.fingerprint())
            return records
        # Exclusion affects association contribution, never validation itself.
        with mock.patch("src.memory.rtar_store.read_episodes", side_effect=corrupt_excluded_after_admission):
            with self.assertRaises(RTARStoreError) as caught:
                recall_from_store(self.db, self.archive, view=view, cue="compressor alarm", goal="",
                                  query_context=self.context, new_event=prepared)
            self.assertEqual(caught.exception.code, RTARStoreErrorCode.PROJECTION_INTEGRITY)
        self.assertEqual(self.fingerprint(), after_fault[0])

    def test_i05_i08_shared_inherited_retry_witness_remains_supported(self):
        seed, retry, target, inherited = self.inherited_retry_fixture()
        supporter = self.request("independent-support", "maintenance record", (inherited,))
        self.append(supporter, "s2")
        view, prepared = self.view("s2"), prepare_event(retry)
        clean = self.run_recall(view, new_event=prepared)
        self.assertNotIn(prepared.event_key, [r.episode.episode.event_key for r in clean.result.recalled])
        self.assertIn("independent-support", [r.episode.episode.input.event_id for r in clean.result.recalled])
        forged = self.forge_observation_source_witness(clean.result, inherited)
        # This exact witness is also contributed by a non-excluded episode.
        with mock.patch("src.memory.rtar_store.recall", return_value=forged):
            self.assertEqual(self.run_recall(view, new_event=prepared).result, forged)
        self.assertEqual(clean.projection_digest, self.expected_projection(view,
            [(1, seed, "s1", 1), (2, retry, "s2", 2), (3, target, "s2", 2), (4, supporter, "s2", 2)], snapshot_sequence=2))
