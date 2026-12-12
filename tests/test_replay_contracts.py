"""Independent wire and ordering oracles for the approved pure M07 contract."""

import copy
import hashlib
import itertools
import json
import os
import subprocess
import sys
import unittest
from dataclasses import FrozenInstanceError, replace
from unittest.mock import patch

from src.memory.replay_contracts import (
    ReplayCandidate, ReplayRequest, ReplaySelection, ReplayPair, ReplayPlan,
    ReplayMode, ReplayQueue, SelectionReason, PairReason, ReplayError,
    ReplayErrorCode, plan_replay, encode_plan, decode_plan,
    verify_plan_against_candidates,
)
from src.memory.claim_contracts import EvidenceRef
from src.memory.encoding import EventSource
from src.memory.episode_store import EpisodeView
from src.memory.verification import VerificationTarget
from src.memory.working_contracts import (
    Scope, CandidateKey, OccurrenceRef, OccurrenceKind, EvidenceKey, LocatorKind,
)


def C(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True,
                      separators=(',', ':'), allow_nan=False)


def H(value):
    return hashlib.sha256(C(value).encode('utf-8')).hexdigest()


def fixture(mode=ReplayMode.SINGLE_PRIORITY, **changes):
    scope = Scope('p', 'a')
    request = ReplayRequest(EpisodeView(scope, 's1', 5), 'c' * 64,
                            VerificationTarget(scope, 'fix', 'regression', 'prod',
                                               (('parser', '1'),)),
                            ('alarm',), 4, 3, 3, mode)
    request = replace(request, **changes)
    candidates = tuple(ReplayCandidate(scope, e * 64, r * 64, seq, ctx * 64,
                                      features, False, unresolved, ())
                       for e, r, ctx, seq, features, unresolved in (
                           ('a', '1', 'd', 2, ('alarm', 'parser'), True),
                           ('b', '2', 'd', 5, ('alarm', 'parser'), False),
                           ('c', '3', 'e', 4, ('alarm',), False),
                           ('d', '4', 'd', 3, ('other',), False)))
    return request, candidates


def resign(wire):
    wire['plan_digest'] = H(['replay-plan/v1', wire['request'],
                             wire['candidate_input_digest'], wire['selected'],
                             wire['examined_pairs'], wire['unrelated_count']])
    return C(wire)


class ReplayAcceptance(unittest.TestCase):
    def error(self, code, function, *args, **kwargs):
        with self.assertRaises(ReplayError) as caught:
            function(*args, **kwargs)
        self.assertEqual(caught.exception.code, ReplayErrorCode(code))

    def test_rp_t01_literal_digest_and_codec_oracles(self):
        for mode, order, digest in (
            (ReplayMode.SINGLE_PRIORITY, 'abc',
             '1dc5b4406da94196dfaaec8be03f47dbefd1f841a1ce2826f80dc934019c4087'),
            (ReplayMode.ALTERNATE, 'bac',
             '7da74867c09b1288f9d9a7a8276c5682571e4f5c0c9caf17d98de6fbd1274e90')):
            request, candidates = fixture(mode)
            plan = plan_replay(request, candidates)
            self.assertEqual(plan.candidate_input_digest,
                             'e446f32d148d7c6c0fbd1a48858b9bd1333bbd39ea8008515ee72615b82ef995')
            self.assertEqual(plan.plan_digest, digest)
            self.assertEqual([x.event_key[0] for x in plan.selected], list(order))
            wire = json.loads(encode_plan(plan))
            self.assertEqual(resign(copy.deepcopy(wire)), encode_plan(plan))
            self.assertEqual(decode_plan(encode_plan(plan)), plan)
            self.assertTrue(verify_plan_against_candidates(plan, candidates))

    def test_rp_t02_priority_and_sequence_uniqueness(self):
        request, candidates = fixture(max_episodes=4)
        self.assertEqual([x.sequence for x in plan_replay(request, candidates).selected],
                         [2, 5, 4, 3])
        self.error('CANDIDATE_CONFLICT', plan_replay, request,
                   candidates + (replace(candidates[0], event_key='e' * 64),))
        self.error('CANDIDATE_CONFLICT', plan_replay, request,
                   candidates + (replace(candidates[0], unresolved=False),))
        self.assertEqual(plan_replay(request, candidates),
                         plan_replay(request, candidates + candidates))

    def test_rp_t03_zero_budgets_both_modes_validate_full_corpus(self):
        for mode, pairs, empty in itertools.product(ReplayMode, (0, 20), (False, True)):
            request, candidates = fixture(mode, max_episodes=0, max_pairs=pairs)
            if empty:
                candidates = ()
            plan = plan_replay(request, candidates)
            self.assertEqual((plan.selected, plan.examined_pairs, plan.unrelated_count),
                             ((), (), 0))
            self.assertEqual(plan.request.max_pairs, pairs)
            self.assertEqual(decode_plan(encode_plan(plan)), plan)
            self.error('LIMIT_EXCEEDED', plan_replay, request, (fixture()[1][0],) * 129)
            self.error('SCOPE_MISMATCH', plan_replay, request,
                       (replace(fixture()[1][0], scope=Scope('foreign', 'a')),))
        request, candidates = fixture(max_pairs=0)
        self.assertEqual(len(plan_replay(request, candidates).selected), 3)
        self.assertEqual(plan_replay(request, candidates).examined_pairs, ())

    def test_rp_t05_oversized_request_rejected_before_sorting(self):
        request, candidates = fixture()
        object.__setattr__(request, 'cue_features', tuple(c * 262144 for c in 'abcde'))
        with patch('src.memory.replay_contracts.sorted', side_effect=AssertionError('sorted oversized input'), create=True):
            self.error('LIMIT_EXCEEDED', plan_replay, request, candidates)

    def test_rp_t01_missing_candidate_field_is_typed(self):
        request, candidates = fixture()
        object.__delattr__(candidates[0], '_raw_ref_count')
        self.error('INVALID_INPUT', plan_replay, request, candidates)

    def test_rp_t05_plan_limit_precedes_digest_serialization(self):
        request, candidates = fixture()
        with patch('src.memory.replay_contracts.MAX_PLAN_BYTES', 100), patch(
                'src.memory.replay_contracts._plan_identity',
                side_effect=AssertionError('hashed oversized output')):
            self.error('LIMIT_EXCEEDED', plan_replay, request, candidates)

    def test_rp_t05_aggregate_rejected_before_feature_sorting(self):
        request, candidates = fixture()
        request = replace(request, view=EpisodeView(request.view.scope, 's1', 9))
        corpus = tuple(replace(candidates[0], event_key=H(['e', i]), sequence=i + 1,
                               features=('a' * 262144,)) for i in range(9))
        def guard(values, *args, **kwargs):
            values = list(values)
            if any(type(x) is str and len(x) > 1000 for x in values):
                raise AssertionError('sorted before aggregate limit')
            return sorted(values, *args, **kwargs)
        with patch('src.memory.replay_contracts.sorted', side_effect=guard, create=True):
            self.error('LIMIT_EXCEEDED', plan_replay, request, corpus)

    def test_rp_t05_actual_request_byte_boundary_and_unicode(self):
        request, _ = fixture()
        wire = request.to_wire()
        wire['cue_features'] = ['a' * 262144, 'b' * 262144, 'c' * 262144, 'd']
        last = 1 + 1048576 - len(C(wire).encode('utf-8'))
        cues = ('a' * 262144, 'b' * 262144, 'c' * 262144, 'd' * last)
        exact = replace(request, cue_features=cues)
        self.assertEqual(len(C(exact.to_wire()).encode('utf-8')), 1048576)
        plan_replay(exact, ())
        self.error('LIMIT_EXCEEDED', replace, exact,
                   cue_features=cues[:-1] + ('d' * (last + 1),))
        unicode_cues = tuple(c * 43690 for c in ('é', 'ê', 'ë', 'ì', 'í'))
        wire['cue_features'] = list(unicode_cues)
        self.assertLess(sum(len(x.encode('utf-8')) for x in unicode_cues), 1048576)
        self.assertGreater(len(C(wire).encode('utf-8')), 1048576)
        self.error('LIMIT_EXCEEDED', replace, request, cue_features=unicode_cues)
        replace(request, cue_features=('é' * 131072,))
        self.error('LIMIT_EXCEEDED', replace, request, cue_features=('é' * 131073,))

    def test_rp_t01_nested_evidence_roundtrip_and_bindings(self):
        request, candidates = fixture()
        c = candidates[0]
        ref = EvidenceRef(c.scope, c.event_key, c.record_digest,
                          EventSource('snapshot', CandidateKey(
                              OccurrenceRef('p', OccurrenceKind.SNAP_NODE, 'chunk'),
                              EvidenceKey('p', 'revision', LocatorKind.LINE,
                                          'L1-L1', 1, 1, 'f' * 64))))
        candidate = replace(c, sources=(ref, ref))
        identities = (id(candidate.sources), id(ref), id(ref.source),
                      id(ref.source.candidate), id(ref.source.candidate.evidence))
        plan = plan_replay(request, (candidate,))
        self.assertEqual(plan.selected[0].sources, (ref,))
        self.assertEqual(decode_plan(encode_plan(plan)), plan)
        self.assertEqual(identities, (id(candidate.sources), id(ref), id(ref.source),
                                     id(ref.source.candidate), id(ref.source.candidate.evidence)))
        self.error('CANDIDATE_CONFLICT', replace, c,
                   sources=(replace(ref, record_digest='e' * 64),))
        self.error('SCOPE_MISMATCH', replace, c,
                   sources=(replace(ref, scope=Scope('p', 'foreign')),))
        # Locator literals retain the exact accepted LOC grammar, independently
        # of EVENT identifier restrictions; significant suffix bytes survive.
        literal = 'L01-L01:part\x00\x1f\x01x'
        literal_ref = replace(ref, source=EventSource('snapshot', CandidateKey(
            ref.source.candidate.occurrence,
            EvidenceKey('p', 'revision', LocatorKind.LINE, literal, 1, 1, 'f' * 64))))
        literal_plan = plan_replay(request, (replace(c, sources=(literal_ref,)),))
        self.assertEqual(decode_plan(encode_plan(literal_plan)).selected[0].sources[0], literal_ref)
        object.__setattr__(ref.source.candidate.evidence, 'start', True)
        self.error('INVALID_INPUT', plan_replay, request, (candidate,))

    def test_rp_t01_forged_decoded_structure(self):
        request, candidates = fixture()
        original = json.loads(encode_plan(plan_replay(request, candidates)))
        mutations = (
            lambda w: w['selected'][1].update(event_key=w['selected'][0]['event_key']),
            lambda w: w['selected'][1].update(sequence=w['selected'][0]['sequence']),
            lambda w: w['selected'][0].update(rank=2),
            lambda w: w['selected'][0].update(rank=True),
            lambda w: w['selected'][0].update(queue='RECENT'),
            lambda w: w['selected'][0].update(reason_codes=['HISTORICAL', 'UNRESOLVED']),
            lambda w: w['selected'][0].update(features_truncated=0),
            lambda w: w['selected'][0].update(sequence=True),
            lambda w: w['selected'][0].update(extra=1),
            lambda w: w['examined_pairs'].reverse(),
            lambda w: w['examined_pairs'].pop(),
            lambda w: (w['request'].update(max_pairs=4),
                       w['examined_pairs'].append(w['examined_pairs'][0])),
            lambda w: w['examined_pairs'][0].update(left_record_digest='0' * 64),
            lambda w: w['examined_pairs'][0].update(left_event_key='0' * 64),
            lambda w: w['examined_pairs'][0].update(left_context_key='0' * 64),
            lambda w: w['examined_pairs'][0].update(context_match=False),
            lambda w: w['examined_pairs'][0].update(features_incomplete=True),
            lambda w: w['examined_pairs'][0].update(reason='UNRELATED'),
            lambda w: w['examined_pairs'][0].update(shared_features=['parser', 'alarm']),
            lambda w: w.update(unrelated_count=1),
            lambda w: w.update(unrelated_count=False),
            lambda w: w.update(authority='VERIFIED'),
            lambda w: w['request'].update(cue_features=['alarm', 'alarm']),
            lambda w: w['request']['target'].update(component_versions=[['parser', '1'], ['parser', '1']]),
        )
        for index, mutate in enumerate(mutations):
            with self.subTest(index=index):
                wire = copy.deepcopy(original)
                mutate(wire)
                self.error('PLAN_INTEGRITY', decode_plan, resign(wire))
        corrupted = copy.deepcopy(plan_replay(request, candidates))
        object.__setattr__(corrupted.selected[0], 'features_truncated', 0)
        self.error('PLAN_INTEGRITY', encode_plan, corrupted)

    def test_rp_t01_codec_is_not_corpus_verification(self):
        request, candidates = fixture()
        wire = json.loads(encode_plan(plan_replay(request, candidates)))
        for mutate in (
                lambda w: w['selected'][0]['reason_codes'].remove('UNRESOLVED'),
                lambda w: w['examined_pairs'][0].update(shared_features=['invented']),
                lambda w: w.update(candidate_input_digest='0' * 64)):
            altered = copy.deepcopy(wire)
            mutate(altered)
            plan = decode_plan(resign(altered))
            self.error('PLAN_INTEGRITY', verify_plan_against_candidates, plan, candidates)
        plan = plan_replay(request, candidates)
        self.error('PLAN_INTEGRITY', verify_plan_against_candidates, plan,
                   candidates[:-1] + (replace(candidates[-1], features=('changed',)),))

    def test_rp_t01_strict_json_parser_boundary(self):
        request, candidates = fixture()
        encoded = encode_plan(plan_replay(request, candidates))
        for value in (None, {}, encoded.encode(), ' ' + encoded, encoded + '\n',
                      encoded.replace('"authority":', '"authority":"NOT_AUTHORITY","authority":', 1),
                      'NaN', '[]', '[' * 2000 + '0' + ']' * 2000,
                      encoded.replace('"s1"', '"\\ud800"')):
            with self.subTest(value=str(value)[:45]):
                self.error('PLAN_INTEGRITY', decode_plan, value)

    def test_rp_t04_bounded_actual_pair_examinations(self):
        request, candidates = fixture(max_episodes=10, max_pairs=20)
        request = replace(request, view=EpisodeView(request.view.scope, 's1', 10))
        corpus = tuple(replace(candidates[0], event_key=f'{i:064x}', sequence=i + 1,
                               features=('shared',), unresolved=False) for i in range(10))
        examinations = []
        def observe(values, *args, **kwargs):
            values = list(values)
            if len(values) == 2 and all(type(x) is ReplayCandidate for x in values):
                examinations.append(tuple(x.sequence for x in values))
            return sorted(values, *args, **kwargs)
        with patch('src.memory.replay_contracts.sorted', side_effect=observe, create=True):
            plan = plan_replay(request, corpus)
        self.assertEqual(len(plan.selected), 10)
        self.assertEqual(len(plan.examined_pairs), 20)
        self.assertEqual(examinations, [(10, j) for j in range(9, 0, -1)] +
                         [(9, j) for j in range(8, 0, -1)] + [(8, 7), (8, 6), (8, 5)])
        self.assertTrue(all(p.reason is PairReason.ASSOCIATION_CANDIDATE for p in plan.examined_pairs))
        self.error('LIMIT_EXCEEDED', replace, request, max_episodes=11)
        self.error('LIMIT_EXCEEDED', replace, request, max_pairs=21)
        self.assertEqual(len(plan_replay(replace(request, max_pairs=0), corpus).examined_pairs), 0)
        exact = plan_replay(replace(request, max_episodes=5, max_pairs=20), corpus)
        self.assertEqual(len(exact.examined_pairs), 10)

    def test_rp_t04_unrelated_spelling_context_and_truncation(self):
        request, candidates = fixture(max_episodes=2, max_pairs=1)
        a, b = candidates[:2]
        for same_context in (False, True):
            for truncated in (False, True):
                right = replace(b, features=('unrelated',), features_truncated=truncated,
                                context_key=a.context_key if same_context else '0' * 64)
                plan = plan_replay(request, (a, right))
                pair = plan.examined_pairs[0]
                self.assertEqual(pair.reason, PairReason.UNRELATED)
                self.assertEqual(pair.context_match, same_context)
                self.assertEqual(pair.features_incomplete, truncated)
                self.assertEqual(pair.shared_features, ())
                self.assertEqual(plan.unrelated_count, 1)
                wire = json.loads(encode_plan(plan))
                self.assertEqual(wire['examined_pairs'][0]['reason'], 'UNRELATED')
                self.assertEqual(decode_plan(encode_plan(plan)), plan)
                wire['examined_pairs'][0]['reason'] = 'NO_SHARED_FEATURES'
                self.error('PLAN_INTEGRITY', decode_plan, resign(wire))
        shared = plan_replay(request, (a, replace(b, context_key='0' * 64)))
        self.assertEqual(shared.examined_pairs[0].reason, PairReason.CONTEXT_DIFFERENT)
        self.assertEqual(shared.unrelated_count, 0)

    def test_rp_t03_alternation_drains_and_cutoff_extremes(self):
        request, candidates = fixture(ReplayMode.ALTERNATE, max_episodes=4)
        self.assertEqual([x.sequence for x in plan_replay(request, candidates).selected], [5, 2, 4, 3])
        for cutoff, queue in ((0, ReplayQueue.RECENT), (6, ReplayQueue.HISTORICAL)):
            plan = plan_replay(replace(request, recent_from_sequence=cutoff), candidates)
            self.assertEqual([x.sequence for x in plan.selected], [2, 5, 4, 3])
            self.assertTrue(all(x.queue is queue for x in plan.selected))
        plan = plan_replay(replace(request, recent_from_sequence=5), candidates)
        self.assertEqual([x.sequence for x in plan.selected], [5, 2, 4, 3])
        self.error('LIMIT_EXCEEDED', replace, request, recent_from_sequence=7)
        self.error('INVALID_INPUT', replace, request, recent_from_sequence=-1)

    def test_rp_t05_actual_candidate_document_boundary(self):
        request, candidates = fixture(max_episodes=0)
        request = replace(request, view=EpisodeView(request.view.scope, 's1', 8))
        corpus = tuple(replace(candidates[0], event_key=H(['e', i]), sequence=i + 1,
                               features=(('a' * 262144) if i < 7 else 'b',))
                       for i in range(8))
        wires = sorted((c.to_wire() for c in corpus), key=lambda w: w['event_key'])
        missing = 2097152 - len(C(['replay-candidates/v1', wires]).encode('utf-8'))
        corpus = corpus[:-1] + (replace(corpus[-1], features=('b' * (1 + missing),)),)
        wires = sorted((c.to_wire() for c in corpus), key=lambda w: w['event_key'])
        document = ['replay-candidates/v1', wires]
        self.assertEqual(len(C(document).encode('utf-8')), 2097152)
        self.assertEqual(plan_replay(request, corpus).candidate_input_digest, H(document))
        too_large = corpus[:-1] + (replace(corpus[-1], features=('b' * (2 + missing),)),)
        self.error('LIMIT_EXCEEDED', plan_replay, request, too_large)

    def test_rp_t05_actual_plan_byte_boundary(self):
        request, candidates = fixture(max_episodes=2, max_pairs=1)
        wire = json.loads(encode_plan(plan_replay(request, candidates)))
        features = [f'{i:02d}' + 'a' * (262144 - 2) for i in range(31)] + ['31']
        wire['examined_pairs'][0]['shared_features'] = features
        missing = 8388608 - len(resign(wire).encode('utf-8'))
        features[-1] += 'a' * missing
        exact = resign(wire)
        self.assertEqual(len(exact.encode('utf-8')), 8388608)
        decoded = decode_plan(exact)
        self.assertEqual(encode_plan(decoded), exact)
        self.error('PLAN_INTEGRITY', verify_plan_against_candidates, decoded, candidates)
        features[-1] += 'a'
        self.error('LIMIT_EXCEEDED', decode_plan, resign(wire))

    def test_rp_t02_raw_count_limits_and_normalization(self):
        request, candidates = fixture(max_episodes=0)
        request = replace(request, view=EpisodeView(request.view.scope, 's1', 128))
        corpus = tuple(replace(candidates[0], event_key=H(['e', i]), sequence=i + 1)
                       for i in range(128))
        plan_replay(request, corpus)
        self.error('LIMIT_EXCEEDED', plan_replay, request, corpus + (corpus[0],))
        self.error('LIMIT_EXCEEDED', replace, candidates[0], features=('alarm',) * 129)
        self.error('LIMIT_EXCEEDED', replace, request, cue_features=('alarm',) * 129)
        self.assertEqual(replace(request, cue_features=('alarm',) * 128).cue_features, ('alarm',))
        self.assertEqual(replace(candidates[0], features=('parser', 'alarm', 'alarm')).features,
                         ('alarm', 'parser'))
        features = tuple(f'x{i:03d}' for i in range(128))
        replace(candidates[0], features=features)
        replace(request, cue_features=features)
        with self.assertRaises(FrozenInstanceError):
            candidates[0].sequence = 8

    def test_rp_t01_decode_source_cap_before_nested_construction(self):
        request, candidates = fixture()
        wire = json.loads(encode_plan(plan_replay(request, candidates)))
        wire['selected'][0]['sources'] = [{}] * 129
        with patch('src.memory.replay_contracts._decode_ref',
                   side_effect=AssertionError('constructed reference before raw cap')):
            self.error('LIMIT_EXCEEDED', decode_plan, resign(wire))

    def test_rp_t05_existing_plan_size_checked_before_feature_sorting(self):
        request, candidates = fixture(max_episodes=2, max_pairs=1)
        plan = plan_replay(request, candidates)
        object.__setattr__(plan.examined_pairs[0], 'shared_features',
                           tuple(f'{i:02d}' + 'a' * 262140 for i in range(33)))
        def guard(values, *args, **kwargs):
            values = list(values)
            if any(type(x) is str and len(x) > 1000 for x in values):
                raise AssertionError('sorted oversized plan')
            return sorted(values, *args, **kwargs)
        with patch('src.memory.replay_contracts.sorted', side_effect=guard, create=True):
            self.error('LIMIT_EXCEEDED', encode_plan, plan)

    def test_rp_t02_source_raw_limits_before_deduplication(self):
        request, candidates = fixture(max_episodes=0)
        request = replace(request, view=EpisodeView(request.view.scope, 's1', 5))
        corpus = []
        for i in range(5):
            c = replace(candidates[0], event_key=H(['e', i]), sequence=i + 1)
            ref = EvidenceRef(c.scope, c.event_key, c.record_digest, EventSource('snapshot',
                              CandidateKey(OccurrenceRef('p', OccurrenceKind.SNAP_NODE, 'node'),
                                           EvidenceKey('p', 'revision', LocatorKind.LINE,
                                                       'L1', 1, 1, 'f' * 64))))
            corpus.append(replace(c, sources=(ref,) * (128 if i < 4 else 1)))
        plan_replay(request, tuple(corpus[:4]))
        self.error('LIMIT_EXCEEDED', plan_replay, request, tuple(corpus))
        self.error('LIMIT_EXCEEDED', replace, corpus[0], sources=corpus[0].sources * 129)

    def test_rp_t05_permutations_processes_and_no_io_or_mutation(self):
        request, candidates = fixture(ReplayMode.ALTERNATE)
        plan = plan_replay(request, candidates)
        encoded = encode_plan(plan)
        for permutation in itertools.permutations(candidates):
            self.assertEqual(encode_plan(plan_replay(request, permutation)), encoded)
        code = ("import sys; sys.path.insert(0, 'tests'); "
                "from test_replay_contracts import fixture; "
                "from src.memory.replay_contracts import *; "
                "r,c=fixture(ReplayMode.ALTERNATE); print(encode_plan(plan_replay(r,c)))")
        for seed in ('1', '123'):
            actual = subprocess.check_output([sys.executable, '-c', code], text=True,
                                             env={**os.environ, 'PYTHONHASHSEED': seed})
            self.assertEqual(actual.strip(), encoded)
        before = copy.deepcopy((request, candidates, plan))
        identities = (id(request.view), id(request.target), id(request.target.component_versions),
                      id(request.cue_features), *(id(c.features) for c in candidates))
        with patch('builtins.open', side_effect=AssertionError('I/O')), patch(
                'socket.socket', side_effect=AssertionError('network')), patch(
                'time.time', side_effect=AssertionError('clock')), patch(
                'random.random', side_effect=AssertionError('random')), patch(
                'os.urandom', side_effect=AssertionError('random')), patch(
                'subprocess.Popen', side_effect=AssertionError('execution')), patch(
                'builtins.__import__', side_effect=AssertionError('runtime import')):
            generated = plan_replay(request, candidates)
            decoded = decode_plan(encode_plan(generated))
            verified = verify_plan_against_candidates(plan, candidates)
        self.assertTrue(verified)
        self.assertEqual(decoded, plan)
        self.assertEqual((request, candidates, plan), before)
        self.assertEqual(identities,
                         (id(request.view), id(request.target), id(request.target.component_versions),
                          id(request.cue_features), *(id(c.features) for c in candidates)))

    def test_rp_t01_strict_types_scopes_tokens_and_future_sequences(self):
        request, candidates = fixture()
        for changes in ({'mode': 'SINGLE_PRIORITY'}, {'max_episodes': False},
                        {'max_pairs': True}, {'cue_features': ['alarm']},
                        {'cue_features': ('Alarm',)}, {'cue_features': ('two words',)},
                        {'cue_features': ('a_b',)}, {'cue_features': ('a\x01b',)},
                        {'cue_features': ('\ud800',)}, {'claim_version': 'A' * 64}):
            with self.subTest(changes=changes):
                self.error('INVALID_INPUT', replace, request, **changes)
        for changes in ({'sequence': True}, {'sequence': 0}, {'unresolved': 0},
                        {'features_truncated': 'false'}, {'context_key': 'x' * 64},
                        {'sources': []}, {'features': ('',)}):
            with self.subTest(changes=changes):
                self.error('INVALID_INPUT', replace, candidates[0], **changes)
        self.error('INVALID_INPUT', plan_replay, request,
                   (replace(candidates[0], sequence=6),))
        for scope in (Scope('foreign', 'a'), Scope('p', 'foreign')):
            self.error('SCOPE_MISMATCH', plan_replay, request,
                       (replace(candidates[0], scope=scope),))
            self.error('SCOPE_MISMATCH', replace, request,
                       target=replace(request.target, scope=scope))
        object.__setattr__(request.target, 'component_versions', (('parser', 1),))
        self.error('INVALID_INPUT', plan_replay, request, candidates)

    def test_rp_t01_decoded_plan_total_reference_limit(self):
        request, candidates = fixture(max_episodes=5, max_pairs=0)
        request = replace(request, view=EpisodeView(request.view.scope, 's1', 5))
        corpus = tuple(replace(candidates[0], event_key=H(['e', i]), sequence=i + 1)
                       for i in range(5))
        wire = json.loads(encode_plan(plan_replay(request, corpus)))
        for selected in wire['selected']:
            refs = []
            for i in range(128):
                ref = EvidenceRef(request.view.scope, selected['event_key'], selected['record_digest'],
                                  EventSource('snapshot', CandidateKey(
                                      OccurrenceRef('p', OccurrenceKind.SNAP_NODE, f'node{i:03d}'),
                                      EvidenceKey('p', 'revision', LocatorKind.LINE,
                                                  'L1', 1, 1, 'f' * 64))))
                refs.append(ref.to_wire())
            selected['sources'] = sorted(refs, key=C)
        self.error('LIMIT_EXCEEDED', decode_plan, resign(wire))
        with patch('src.memory.replay_contracts._decode_ref',
                   side_effect=AssertionError('constructed reference before aggregate cap')):
            self.error('LIMIT_EXCEEDED', decode_plan, resign(wire))

    def test_rp_t02_independent_priority_components(self):
        request, candidates = fixture(max_episodes=4, cue_features=('alarm', 'parser'))
        a, b, c, d = candidates
        corpus = (replace(a, unresolved=False), replace(b, features=('alarm',)), c, d)
        plan = plan_replay(request, corpus)
        self.assertEqual([x.sequence for x in plan.selected], [2, 5, 4, 3])
        empty_cue = plan_replay(replace(request, cue_features=()), corpus)
        self.assertEqual([x.sequence for x in empty_cue.selected], [5, 4, 3, 2])
        self.assertTrue(all(SelectionReason.CUE_MATCH not in x.reason_codes for x in empty_cue.selected))
        unresolved = plan_replay(request, corpus[:-1] + (replace(d, unresolved=True),))
        self.assertEqual([x.sequence for x in unresolved.selected], [3, 2, 5, 4])


if __name__ == '__main__':
    unittest.main()
