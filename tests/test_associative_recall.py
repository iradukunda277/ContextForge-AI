"""Independent graph-path and budget oracles for pure RTAR recall."""

import hashlib
import importlib
import itertools
import json
import unittest
from unittest.mock import patch

from src.memory.encoding import EventContext, EpisodeInput, EventKind, EventSource, OriginKind, prepare_event
from src.memory.recall import EdgeKind, GapCode, NodeKind, NodeRef, RecallStatus, recall
from src.memory.recognition import ContextRelation, RecallEpisode, RecallLimits, RecallRequest, RecallView, recognize
from src.memory.working_contracts import CandidateKey, EvidenceKey, LocatorKind, OccurrenceKind, OccurrenceRef, Scope


SCOPE = Scope("project", "actor")
CONTEXT = EventContext("task", "prod", None, (("engine", "v1"),), None)


def source(occurrence_id="obs", revision="rev", *, kind=OccurrenceKind.SNAP_NODE,
           snapshot="snap", line=1):
    actual_occurrence = revision if kind is OccurrenceKind.SOURCE_REF else occurrence_id
    key = CandidateKey(
        OccurrenceRef("project", kind, actual_occurrence),
        EvidenceKey("project", revision, LocatorKind.LINE, f"L{line}", line, line, "a" * 64),
    )
    return EventSource(snapshot, key)


def record(name, text, sequence, *, sources=(), context=CONTEXT, scope=SCOPE,
           admission=1):
    prepared = prepare_event(EpisodeInput(
        scope, "producer", name, EventKind.USER_MESSAGE, OriginKind.USER_REPORTED,
        None, "2026-01-02T03:04:05.000000Z", context, text, tuple(sources),
    ))
    return RecallEpisode(prepared, sequence, "snap", admission)


def query(cue, *, limits=None, goal="", context=CONTEXT, new_event=None, view=None):
    return RecallRequest(view or RecallView(SCOPE, "snap", 10, 10), cue, goal,
                         context, new_event, limits or RecallLimits())


class AssociativeRecallAcceptance(unittest.TestCase):
    def test_r07_literal_source_path_finds_nonlexical_older_episode(self):
        shared = source(kind=OccurrenceKind.SOURCE_REF)
        seed = record("seed", "disk failure alert", 2, sources=(shared,))
        older = record("older", "repair procedure", 1, sources=(shared,))
        result = recall(query("failure alert", limits=RecallLimits(seeds=1)), (older, seed))
        self.assertEqual(result.status, RecallStatus.OK)
        self.assertEqual(tuple(item.episode.episode.event_key for item in result.recalled),
                         (seed.episode.event_key, older.episode.event_key))
        path = result.recalled[1].path
        self.assertEqual(path.nodes, (
            NodeRef(NodeKind.EPISODE, seed.episode.event_key),
            NodeRef(NodeKind.SOURCE, "rev"),
            NodeRef(NodeKind.EPISODE, older.episode.event_key),
        ))
        self.assertEqual(tuple(step.kind for step in path.steps),
                         (EdgeKind.EPISODE_SOURCE, EdgeKind.EPISODE_SOURCE))
        self.assertEqual(tuple(step.forward for step in path.steps), (True, False))
        self.assertEqual(tuple(step.witness for step in path.steps), (shared, shared))
        self.assertEqual(result.evidence_refs, (shared,))

    def test_r08_context_only_does_not_expand_and_witness_types_remain_distinct(self):
        seed = record("seed", "unique cue", 2)
        context_only = record("context-only", "other words", 1)
        no_path = recall(query("unique cue", limits=RecallLimits(seeds=1)),
                         (context_only, seed))
        self.assertEqual(tuple(item.episode.episode.event_key for item in no_path.recalled),
                         (seed.episode.event_key,))
        self.assertEqual(no_path.status, RecallStatus.NO_EVIDENCE)
        self.assertEqual(no_path.trace.context_edges, (
            (NodeRef(NodeKind.EPISODE, seed.episode.event_key),
             NodeRef(NodeKind.CONTEXT, seed.episode.context_key)),
        ))

        direct = source(kind=OccurrenceKind.SOURCE_REF)
        observed = source("obs", kind=OccurrenceKind.SNAP_NODE)
        linked_seed = record("linked-seed", "unique cue", 3, sources=(direct,))
        linked_old = record("linked-old", "other words", 1, sources=(observed,))
        unrelated = record("unrelated", "none", 2, sources=(source("x", "different"),))
        connected = recall(query("unique cue", limits=RecallLimits(seeds=1)),
                           (unrelated, linked_old, linked_seed))
        self.assertEqual(tuple(item.episode.episode.event_key for item in connected.recalled),
                         (linked_seed.episode.event_key, linked_old.episode.event_key))
        self.assertEqual(connected.evidence_refs, (direct, observed))
        self.assertEqual(connected.recalled[1].path.nodes[1], NodeRef(NodeKind.SOURCE, "rev"))
        linked_link = record("linked-link", "unrelated link", 4,
                             sources=(source("link", kind=OccurrenceKind.SNAP_LINK),))
        link_result = recall(query("unrelated link", limits=RecallLimits(seeds=1)),
                             (linked_link,))
        self.assertEqual(link_result.recalled[0].evidence_refs[0].candidate.occurrence.kind,
                         OccurrenceKind.SNAP_LINK)

    def test_r09_cycles_and_permutation_choose_first_shortest_path(self):
        shared = source("shared", "rev")
        seed = record("seed", "unique cue", 3, sources=(shared,))
        older = record("older", "other words", 2, sources=(shared,))
        third = record("third", "elsewhere", 1, sources=(shared,))
        observation_id = hashlib.sha256(json.dumps(
            ["rtar-observation/v1", "SNAP_NODE", "shared"],
            ensure_ascii=True, sort_keys=True, separators=(",", ":"),
            allow_nan=False).encode()).hexdigest()
        outputs = []
        for ordering in itertools.permutations((seed, older, third)):
            result = recall(query("unique cue", limits=RecallLimits(seeds=1)), ordering)
            self.assertEqual(len(result.recalled), 3)
            self.assertEqual(result.trace.visited_count, 5)
            path = next(item.path for item in result.recalled if item.episode == older)
            self.assertEqual(path.nodes, (
                NodeRef(NodeKind.EPISODE, seed.episode.event_key),
                NodeRef(NodeKind.OBSERVATION, observation_id),
                NodeRef(NodeKind.EPISODE, older.episode.event_key),
            ))
            outputs.append(result)
        self.assertTrue(all(result == outputs[0] for result in outputs))

    def test_r09_canonical_source_pointer_precedes_snapshot_id(self):
        locator_first = source(kind=OccurrenceKind.SOURCE_REF, snapshot="zz", line=1)
        snapshot_first = source(kind=OccurrenceKind.SOURCE_REF, snapshot="aa", line=2)
        seed = record("seed", "unique cue", 2,
                      sources=(locator_first, snapshot_first))
        older = record("older", "other words", 1, sources=(locator_first,))
        result = recall(query("unique cue", limits=RecallLimits(seeds=1)),
                        (seed, older))
        path = result.recalled[1].path
        self.assertEqual(path.steps[0].witness, locator_first)

    def test_r10_two_round_depth_and_global_limits(self):
        first = source(kind=OccurrenceKind.SOURCE_REF, revision="first")
        second = source(kind=OccurrenceKind.SOURCE_REF, revision="second")
        third = source(kind=OccurrenceKind.SOURCE_REF, revision="third")
        seed = record("seed", "unique cue", 4, sources=(first,))
        bridge = record("bridge", "different words", 3, sources=(first, second))
        target = record("target", "quiet remedy", 2, sources=(second, third))
        distant = record("distant", "another entry", 1, sources=(third,))
        records = (seed, bridge, target, distant)
        complete = recall(query("unique cue", limits=RecallLimits(seeds=1)), records)
        self.assertEqual(tuple(item.episode for item in complete.recalled),
                         (seed, bridge, target))
        self.assertEqual(len(complete.recalled[-1].path.steps), 4)
        self.assertEqual(complete.status, RecallStatus.BUDGET_EXHAUSTED)
        self.assertEqual(complete.trace.visited_count, 5)
        self.assertLessEqual(complete.trace.scanned_edges, 256)
        one_round = recall(query("unique cue", limits=RecallLimits(
            seeds=1, depth=2, rounds=1)), records)
        self.assertEqual(tuple(item.episode for item in one_round.recalled),
                         (seed, bridge))
        self.assertEqual(one_round.status, RecallStatus.BUDGET_EXHAUSTED)
        small_nodes = recall(query("unique cue", limits=RecallLimits(
            seeds=1, visited=2)), records)
        self.assertEqual(small_nodes.trace.visited_count, 2)
        self.assertEqual(small_nodes.status, RecallStatus.BUDGET_EXHAUSTED)
        small_scan = recall(query("unique cue", limits=RecallLimits(
            seeds=1, max_edges_scanned=1)), records)
        self.assertEqual(small_scan.trace.scanned_edges, 1)
        self.assertEqual(small_scan.status, RecallStatus.BUDGET_EXHAUSTED)
        three = (record("one", "common", 1), record("two", "common", 2),
                 record("three", "common", 3))
        seed_limit = recall(query("common", limits=RecallLimits(visited=1)), three)
        self.assertEqual(len(seed_limit.seeds), 1)
        self.assertEqual(seed_limit.trace.visited_count, 1)
        self.assertEqual(seed_limit.status, RecallStatus.BUDGET_EXHAUSTED)

    def test_r10_scan_limit_bounds_actual_neighbor_examinations(self):
        recall_module = importlib.import_module("src.memory.recall")
        build_graph = recall_module._adjacency
        examinations = [0]

        class CountedNeighbors(tuple):
            def __iter__(self):
                for edge in super().__iter__():
                    examinations[0] += 1
                    yield edge

            def __getitem__(self, index):
                edge = super().__getitem__(index)
                if isinstance(index, slice):
                    return CountedNeighbors(edge)
                examinations[0] += 1
                return edge

        def counted_graph(records):
            graph = build_graph(records)
            adjacency, bookkeeping = graph if isinstance(graph, tuple) else (graph, None)
            watched = {node: CountedNeighbors(edges) for node, edges in adjacency.items()}
            return (watched, bookkeeping) if bookkeeping is not None else watched

        many_refs = tuple(source(kind=OccurrenceKind.SOURCE_REF, revision=f"rev-{i:03d}")
                          for i in range(32))
        crowded = record("crowded", "unique cue", 1, sources=many_refs)
        with patch.object(recall_module, "_adjacency", side_effect=counted_graph):
            truncated = recall(query("unique cue", limits=RecallLimits(
                seeds=1, max_edges_scanned=1)), (crowded,))
        self.assertEqual(truncated.trace.scanned_edges, 1)
        self.assertEqual(examinations[0], 1)
        self.assertEqual(truncated.status, RecallStatus.BUDGET_EXHAUSTED)

        examinations[0] = 0
        single = record("single", "unique cue", 1, sources=many_refs[:1])
        with patch.object(recall_module, "_adjacency", side_effect=counted_graph):
            complete = recall(query("unique cue", limits=RecallLimits(
                seeds=1, max_edges_scanned=1)), (single,))
        self.assertEqual(complete.trace.scanned_edges, 1)
        self.assertEqual(examinations[0], 1)
        self.assertEqual(complete.status, RecallStatus.OK)

    def test_r11_evidence_cap_preserves_prefix_and_exact_completion(self):
        refs = tuple(source(kind=OccurrenceKind.SOURCE_REF, revision=f"rev-{i:02d}")
                     for i in range(9))
        seed = record("seed", "unique cue", 1, sources=refs)
        limited = recall(query("unique cue", limits=RecallLimits(seeds=1)), (seed,))
        self.assertEqual(limited.evidence_refs, refs[:8])
        self.assertEqual(limited.recalled[0].evidence_refs, refs[:8])
        self.assertEqual(limited.status, RecallStatus.BUDGET_EXHAUSTED)
        self.assertIn(GapCode.EVIDENCE_LIMIT, tuple(gap.code for gap in limited.gaps))
        exactly = record("exactly", "unique cue", 1, sources=refs[:8])
        complete = recall(query("unique cue", limits=RecallLimits(seeds=1)), (exactly,))
        self.assertEqual(complete.evidence_refs, refs[:8])
        self.assertEqual(complete.status, RecallStatus.OK)
        self.assertFalse(complete.trace.exhausted)

    def test_r12_missing_evidence_and_incompatible_same_content_are_uncertain(self):
        empty = record("empty", "unique cue", 1)
        no_evidence = recall(query("unique cue", limits=RecallLimits(seeds=1)), (empty,))
        self.assertEqual(no_evidence.status, RecallStatus.NO_EVIDENCE)
        self.assertIn(GapCode.MISSING_SOURCE, tuple(gap.code for gap in no_evidence.gaps))
        self.assertEqual(no_evidence.evidence_refs, ())
        prod = record("prod", "same payload", 2, sources=(source(),))
        staging_context = EventContext("task", "staging", None, (("engine", "v1"),), None)
        staging = record("staging", "same payload", 1, sources=(source(),),
                         context=staging_context)
        unknown = EventContext(None, None, None, (), None)
        uncertain = recall(query("same payload", context=unknown), (prod, staging))
        self.assertEqual(uncertain.status, RecallStatus.AMBIGUOUS)
        self.assertTrue(uncertain.ambiguous)
        self.assertEqual(tuple(item.episode for item in uncertain.recalled),
                         (prod, staging))
        self.assertEqual(tuple(item.context_relation for item in uncertain.recalled),
                         (ContextRelation.UNKNOWN, ContextRelation.UNKNOWN))
        self.assertIn(GapCode.AMBIGUITY, tuple(gap.code for gap in uncertain.gaps))

    def test_r13_conflicting_historical_candidate_keeps_own_context_and_refs(self):
        shared = source(kind=OccurrenceKind.SOURCE_REF, revision="shared")
        other = source(kind=OccurrenceKind.SOURCE_REF, revision="other")
        seed = record("seed", "compressor stable", 3, sources=(shared,))
        conflict_context = EventContext("task", "staging", None,
                                        (("engine", "v2"),), None)
        conflict = record("conflict", "compressor failed", 2,
                          sources=(shared, other), context=conflict_context)
        result = recall(query("compressor stable", limits=RecallLimits(seeds=1)),
                        (seed, conflict))
        self.assertEqual(tuple(item.episode for item in result.recalled), (seed, conflict))
        self.assertEqual(result.recalled[1].relation, "ASSOCIATED")
        self.assertEqual(result.recalled[1].context_relation, ContextRelation.MISMATCH)
        self.assertEqual(result.recalled[1].evidence_refs, (other, shared))
        self.assertEqual(result.recalled[1].episode.episode.input.payload,
                         "compressor failed")
        self.assertEqual(result.status, RecallStatus.OK)
        self.assertFalse(hasattr(result, "reuse_verdict"))

    def test_r15_held_out_lexical_vs_connected_recall_benchmark(self):
        # Targets and source links are specified independently of recall output.
        cases = (
            ("compressor alarm", "replace gasket", "ra", "rb"),
            ("valve alert", "inspect seal", "rc", "rd"),
            ("battery warning", None, "re", "re"),
        )
        corpus = []
        expected = []
        for index, (cue, target_text, bridge, target_revision) in enumerate(cases, 1):
            bridge_ref = source(kind=OccurrenceKind.SOURCE_REF, revision=bridge)
            corpus.append(record(f"seed-{index}", cue, index * 2,
                                 sources=(bridge_ref,)))
            if target_text is not None:
                target_ref = source(kind=OccurrenceKind.SOURCE_REF,
                                    revision=target_revision)
                corpus.append(record(f"target-{index}", target_text, index * 2 - 1,
                                     sources=(bridge_ref, target_ref)))
                expected.append((cue, target_revision, f"target-{index}"))
            else:
                expected.append((cue, target_revision, f"seed-{index}"))
        view = RecallView(SCOPE, "snap", 10, 10)
        limits = RecallLimits(seeds=1, evidence=8)
        lexical_hits = connected_hits = lexical_paths = connected_paths = 0
        lexical_leakage = connected_leakage = 0
        all_revisions = {"ra", "rb", "rc", "rd", "re"}
        for cue, target_revision, target_id in expected:
            request = query(cue, view=view, limits=limits)
            lexical = tuple(candidate.episode for candidate in recognize(request, tuple(corpus)).seeds)
            connected = recall(request, tuple(corpus))
            lexical_revisions = {source.candidate.evidence.revision_id
                                 for item in lexical for source in item.episode.input.source_refs}
            connected_revisions = {source.candidate.evidence.revision_id
                                   for source in connected.evidence_refs}
            allowed = {"ra", "rb"} if cue == "compressor alarm" else (
                {"rc", "rd"} if cue == "valve alert" else {"re"})
            lexical_hits += target_revision in lexical_revisions
            connected_hits += target_revision in connected_revisions
            lexical_paths += any(item.episode.input.event_id == target_id for item in lexical)
            connected_paths += any(item.episode.episode.input.event_id == target_id
                                   for item in connected.recalled)
            lexical_leakage += len(lexical_revisions & (all_revisions - allowed))
            connected_leakage += len(connected_revisions & (all_revisions - allowed))
        unrelated = query("marine eclipse", view=view, limits=limits)
        lexical_abstains = not recognize(unrelated, tuple(corpus)).seeds
        connected_abstains = not recall(unrelated, tuple(corpus)).recalled
        self.assertEqual((lexical_hits, connected_hits), (1, 3))
        self.assertEqual((lexical_paths, connected_paths), (1, 3))
        self.assertEqual((3 - lexical_hits, 3 - connected_hits), (2, 0))
        self.assertEqual((lexical_abstains, connected_abstains), (True, True))
        self.assertEqual((lexical_leakage, connected_leakage), (0, 0))


if __name__ == "__main__":
    unittest.main()
