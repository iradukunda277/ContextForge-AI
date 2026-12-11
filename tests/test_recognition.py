"""Independent RTAR recognition oracles (R01–R06, R14)."""

import hashlib
import itertools
import json
import os
import subprocess
import sys
import unittest
from dataclasses import replace

from src.memory.encoding import EventContext, EpisodeInput, EventKind, OriginKind, prepare_event
from src.memory.recall import recall
from src.memory.recognition import (
    ContextRelation, RecallEpisode, RecallLimits, RecallRequest, RecallView,
    RTARError, RTARErrorCode, RecognitionMarker, compare_context, features, recognize,
)
from src.memory.working_contracts import Scope


SCOPE = Scope("project", "actor")
CONTEXT = EventContext("task", "prod", "model", (("engine", "v1"),), "previous")


def episode(event_id, payload, *, context=CONTEXT, scope=SCOPE, sources=()):
    return prepare_event(EpisodeInput(
        scope, "producer", event_id, EventKind.USER_MESSAGE, OriginKind.USER_REPORTED,
        None, "2026-01-02T03:04:05.000000Z", context, payload, tuple(sources),
    ))


def record(event_id, payload, sequence, *, context=CONTEXT, scope=SCOPE,
           snapshot="snap", admission=1, sources=()):
    return RecallEpisode(episode(event_id, payload, context=context, scope=scope,
                                 sources=sources), sequence, snapshot, admission)


def query(cue, *, goal="", context=CONTEXT, new_event=None, limits=None, view=None):
    return RecallRequest(
        view or RecallView(SCOPE, "snap", 10, 10), cue, goal, context,
        new_event, limits or RecallLimits(),
    )


class RecognitionAcceptance(unittest.TestCase):
    def test_r01_literal_features_scores_exact_and_permutation(self):
        self.assertEqual(features("Été été foo_bar"), ("bar", "foo", "été"))
        a = record("a", "red blue", 1)
        b = record("b", "red green", 2)
        expected = (a.episode.event_key, b.episode.event_key)
        for ordering in itertools.permutations((a, b)):
            result = recognize(query("red blue", goal="green"), ordering)
            self.assertEqual(tuple(c.episode.episode.event_key for c in result.seeds), expected)
            self.assertEqual((result.seeds[0].exact, result.seeds[0].lexical_numerator,
                              result.seeds[0].lexical_denominator), (True, 2, 2))
            self.assertEqual((result.seeds[1].exact, result.seeds[1].lexical_numerator,
                              result.seeds[1].lexical_denominator), (False, 1, 3))
            self.assertEqual((result.seeds[1].goal_numerator,
                              result.seeds[1].goal_denominator), (1, 2))
        expected_key = hashlib.sha256(json.dumps(
            ["cf-event/v1", {"actor_id":"actor","project_id":"project"}, "producer", "a"],
            ensure_ascii=True, sort_keys=True, separators=(",", ":"),
            allow_nan=False).encode()).hexdigest()
        self.assertEqual(a.episode.event_key, expected_key)

    def test_r02_occurrences_retry_conflict_and_no_self_seed(self):
        old = record("old", "same text", 1)
        other = record("other", "same text", 2)
        self.assertNotEqual(old.episode.event_key, other.episode.event_key)
        self.assertEqual(old.episode.content_hash, other.episode.content_hash)
        retry = recognize(query("", new_event=old.episode), (old, other))
        self.assertEqual(retry.marker, RecognitionMarker.EXACT_RETRY)
        self.assertEqual(tuple(c.episode.episode.event_key for c in retry.seeds),
                         (other.episode.event_key,))
        changed = episode("old", "changed text")
        with self.assertRaises(RTARError) as caught:
            recognize(query("", new_event=changed), (old, other))
        self.assertEqual(caught.exception.code, RTARErrorCode.EVENT_CONFLICT)
        fresh = recognize(query("", new_event=episode("new", "same text")), (old, other))
        self.assertEqual(fresh.marker, RecognitionMarker.SAME_CONTENT_NEW_EVENT)

    def test_r03_partial_cue_weak_lure_goal_only_and_empty(self):
        target = record("target", "solar array inverter fault", 1)
        weak = record("weak", "inverter alpha beta gamma delta epsilon zeta eta theta", 2)
        unrelated = record("unrelated", "ocean tide current", 3)
        corpus = (weak, unrelated, target)
        found = recognize(query("inverter fault", goal="ocean"), corpus)
        self.assertEqual(tuple(c.episode.episode.event_key for c in found.seeds),
                         (target.episode.event_key,))
        self.assertEqual((found.seeds[0].lexical_numerator,
                          found.seeds[0].lexical_denominator), (2, 4))
        self.assertEqual(recognize(query("", goal="solar"), corpus).seeds, ())
        self.assertEqual(recognize(query("absent", goal="solar"), corpus).seeds, ())

    def test_r04_context_match_mismatch_unknown_and_deltas(self):
        query_context = EventContext("task", "prod", "model", (("engine", "v1"), ("api", "v2")), "new")
        match = EventContext("other-task", "prod", "other-model", (("api", "v2"), ("engine", "v1")), "old")
        partial = EventContext("task", "prod", None, (("engine", "v1"),), None)
        missing_env = EventContext("task", None, None, (("engine", "v1"),), None)
        wrong_env = EventContext("task", "staging", None, (("engine", "v1"),), None)
        wrong_component = EventContext("task", "prod", None, (("engine", "v3"),), None)
        self.assertEqual(compare_context(query_context, match), ContextRelation.MATCH)
        self.assertEqual(compare_context(query_context, partial), ContextRelation.UNKNOWN)
        self.assertEqual(compare_context(query_context, missing_env), ContextRelation.UNKNOWN)
        self.assertEqual(compare_context(query_context, wrong_env), ContextRelation.MISMATCH)
        self.assertEqual(compare_context(query_context, wrong_component), ContextRelation.MISMATCH)
        corpus = tuple(record(name, "common", index, context=context)
                       for index, (name, context) in enumerate((
                           ("match", match), ("partial", partial), ("missing", missing_env),
                           ("environment", wrong_env), ("component", wrong_component)), 1))
        result = recognize(query("common", context=query_context), corpus)
        self.assertEqual(tuple(c.context_relation for c in result.candidates),
                         (ContextRelation.MATCH, ContextRelation.UNKNOWN, ContextRelation.UNKNOWN,
                          ContextRelation.MISMATCH, ContextRelation.MISMATCH))
        self.assertIn(("task_id", "other-task", "task"), result.candidates[0].context_deltas)

    def test_r05_foreign_and_future_excluded_before_payload_inspection(self):
        old = record("old", "target phrase", 1)
        foreign_project = record("foreign-project", "target phrase", 2,
                                 scope=Scope("foreign", "actor"))
        foreign_actor = record("foreign-actor", "target phrase", 3,
                               scope=Scope("project", "foreign"))
        future_sequence = record("future-sequence", "target phrase", 11)
        future_snapshot = record("future-snapshot", "target phrase", 4, admission=11)
        for excluded in (foreign_project, foreign_actor, future_sequence, future_snapshot):
            object.__setattr__(excluded.episode, "record_digest", "0" * 64)
        result = recognize(query("target phrase"),
                           (foreign_project, future_sequence, old, future_snapshot, foreign_actor))
        self.assertEqual(tuple(c.episode.episode.event_key for c in result.candidates),
                         (old.episode.event_key,))
        malformed = record("malformed", "target phrase", 5)
        object.__setattr__(malformed.episode, "record_digest", "0" * 64)
        with self.assertRaises(RTARError) as caught:
            recognize(query("target phrase"), (old, malformed))
        self.assertEqual(caught.exception.code, RTARErrorCode.INVALID_VIEW)

    def test_r06_top_three_ties_and_budget_limited_ambiguity(self):
        corpus = tuple(record(name, "common", sequence)
                       for sequence, name in enumerate(("a", "b", "c", "d"), 1))
        result = recognize(query("common"), tuple(reversed(corpus)))
        self.assertEqual(tuple(c.episode.sequence for c in result.seeds), (4, 3, 2))
        self.assertEqual(len(result.candidates), 4)
        self.assertTrue(result.ambiguous)
        self.assertTrue(result.top_ambiguous)
        self.assertTrue(result.budget_ambiguous)
        self.assertEqual(recognize(query(""), corpus).seeds, ())

    def test_r14_corrupt_records_duplicates_and_forged_request_are_typed(self):
        good = record("good", "target", 1)
        corrupt = record("corrupt", "target", 2)
        object.__setattr__(corrupt.episode, "source_status", "UNASSESSED")
        invalid_views = (
            (good, corrupt),
            (good, RecallEpisode(good.episode, 2, "snap", 1)),
            (good, record("other", "target", 1)),
        )
        for records in invalid_views:
            with self.subTest(records=records), self.assertRaises(RTARError) as caught:
                recognize(query("target"), records)
            self.assertEqual(caught.exception.code, RTARErrorCode.INVALID_VIEW)
        with self.assertRaises(RTARError) as caught:
            RecallLimits(seeds=0)
        self.assertEqual(caught.exception.code, RTARErrorCode.INVALID_INPUT)
        forged = query("target")
        object.__setattr__(forged, "cue", 7)
        with self.assertRaises(RTARError) as caught:
            recognize(forged, (good,))
        self.assertEqual(caught.exception.code, RTARErrorCode.INVALID_INPUT)
        forged_view = query("target")
        object.__setattr__(forged_view.view, "snapshot_sequence", True)
        with self.assertRaises(RTARError) as caught:
            recognize(forged_view, (good,))
        self.assertEqual(caught.exception.code, RTARErrorCode.INVALID_INPUT)
        self.assertEqual(good.episode.input.payload, "target")

    def test_r14_fresh_process_hash_seed_does_not_change_results(self):
        script = """import json
from tests.test_recognition import record, query
from src.memory.recognition import recognize
a,b = record('a','red blue',1),record('b','red green',2)
r = recognize(query('red blue'),(b,a))
print(json.dumps([(c.episode.episode.event_key,c.lexical_numerator,c.lexical_denominator) for c in r.seeds]))
"""
        results = []
        for seed in ("1", "54321"):
            completed = subprocess.run(
                (sys.executable, "-c", script), check=True, capture_output=True,
                text=True, env={**os.environ, "PYTHONHASHSEED": seed},
            )
            results.append(completed.stdout)
        self.assertEqual(results[0], results[1])

    def test_r14_runtime_validation_preserves_request_and_nested_identities(self):
        old = record("old", "target", 1)
        for operation in (recognize, recall):
            with self.subTest(operation=operation.__name__):
                request = query("target")
                context, view, limits = request.query_context, request.view, request.limits
                operation(request, (old,))
                self.assertIs(request.query_context, context)
                self.assertIs(request.view, view)
                self.assertIs(request.limits, limits)


if __name__ == "__main__":
    unittest.main()
