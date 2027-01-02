"""M06 immutable scoped ledger (issue-19-context-v4).

Controlled single writer and trusted filesystem/capture supervisor required.
Previews, historical receipts and verification diagnostics never authorize acts.
No migration, live-source fallback, correction authority or cached verdicts.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from functools import wraps
import json
import re

from src.evidence_archive import ArchiveError, read_archived_source
from src.snapshot_membership import ImportValidationError
from .working_contracts import (Scope, CandidateKey, OccurrenceRef, OccurrenceKind,
    EvidenceKey, LocatorKind, WorkingMemoryError, canonical_json, canonical_digest)
from .encoding import EventSource, EventError
from .episode_store import EpisodeView, EpisodeStoreError, capture_view, read_episodes
from .claim_contracts import (ClaimKey, ConceptKey, ConceptKind, Predicate,
    ClaimEntry, ClaimOrigin, EvidenceRef, ReplacementProposal, ValidityWindow,
    ValidityKind, ClaimPreview, ClaimError, concept_id, claim_id, slot_id, entry_id,
    replacement_id, encode_entry, decode_entry, project_claims)
from .verification import (VerificationTarget, TestResult, VerificationError,
    SourceMaterial, MaterialAvailability, assess)
from .verification_store import (CaptureBinding, CapturePolicy, StoredVerification,
    VerificationStoreError, verify_from_store)

MAX_BATCHES = 128
MAX_ENTRIES = 128
MAX_REPLACEMENTS = 128
MAX_REFS = 128
MAX_TOTAL_REFS = 512
MAX_ENTRY_BYTES = 2 * 1024 * 1024
MAX_TOTAL_BYTES = 8 * 1024 * 1024
MAX_HISTORY_BYTES = 32 * 1024 * 1024
MAX_INT = 2**63 - 1
_C = canonical_json
_H = canonical_digest


class ClaimStoreErrorCode(str, Enum):
    INVALID_INPUT = 'INVALID_INPUT'
    LIMIT_EXCEEDED = 'LIMIT_EXCEEDED'
    SCOPE_MISMATCH = 'SCOPE_MISMATCH'
    STALE_VIEW = 'STALE_VIEW'
    STALE_VERSION = 'STALE_VERSION'
    OPERATION_CONFLICT = 'OPERATION_CONFLICT'
    SOURCE_BINDING_INVALID = 'SOURCE_BINDING_INVALID'
    STORE_INTEGRITY = 'STORE_INTEGRITY'
    FOUNDATION_NOT_READY = 'FOUNDATION_NOT_READY'
    STORE_UNAVAILABLE = 'STORE_UNAVAILABLE'
    COMMIT_UNCERTAIN = 'COMMIT_UNCERTAIN'


class ClaimStoreError(ValueError):
    def __init__(self, code):
        self.code = ClaimStoreErrorCode(code)
        super().__init__(self.code.value)


def _fail(code='INVALID_INPUT'):
    raise ClaimStoreError(code)


def _public(fn):
    @wraps(fn)
    def call(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ClaimStoreError:
            raise
        except (ClaimError, EpisodeStoreError, VerificationStoreError,
                WorkingMemoryError, EventError, VerificationError) as exc:
            code = exc.code.value
            mapping = {'INVALID_REPLACEMENT':'INVALID_INPUT',
                'CONFLICTING_REFERENCE':'OPERATION_CONFLICT',
                'STORE_NOT_READY':'FOUNDATION_NOT_READY',
                'PROJECTION_INTEGRITY':'STORE_INTEGRITY',
                'SOURCE_UNAVAILABLE':'STORE_INTEGRITY',
                'CAPTURE_BINDING_INVALID':'SOURCE_BINDING_INVALID',
                'SOURCE_NOT_IN_VIEW':'SOURCE_BINDING_INVALID',
                'NOT_FOUND':'SOURCE_BINDING_INVALID',
                'RECALL_INCOMPLETE':'SOURCE_BINDING_INVALID'}
            _fail(mapping.get(code, code if code in ClaimStoreErrorCode._value2member_map_
                              else 'INVALID_INPUT'))
        except (ArchiveError, ImportValidationError):
            _fail('STORE_INTEGRITY')
        except (TypeError, ValueError, AttributeError, KeyError, UnicodeError,
                OverflowError, RecursionError):
            _fail()
    return call


def _counter(v):
    if type(v) is not int or not 0 <= v <= MAX_INT:
        _fail()


def _text(v, limit=16384):
    if type(v) is not str:
        _fail()
    if len(v.encode('utf-8', 'strict')) > limit:
        _fail('LIMIT_EXCEEDED')


def _digest(v):
    if type(v) is not str or re.fullmatch('[0-9a-f]{64}', v) is None:
        _fail()


def _time(v):
    if type(v) is not str or re.fullmatch(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z',v) is None:
        _fail()
    datetime.strptime(v,'%Y-%m-%dT%H:%M:%S.%fZ')


def _tuple(v, limit=128):
    if type(v) is not tuple:
        _fail()
    if len(v) > limit:
        _fail('LIMIT_EXCEEDED')


def _scope(s):
    if type(s) is not Scope or Scope(s.project_id,s.actor_id) != s:
        _fail()
    return s


def _view(v):
    if type(v) is not EpisodeView:
        _fail()
    _scope(v.scope)
    EpisodeView.__post_init__(v)
    return v


def _source(s):
    if type(s) is not EventSource:
        _fail()
    c = s.candidate
    c2 = CandidateKey(OccurrenceRef(c.occurrence.project_id,c.occurrence.kind,c.occurrence.occurrence_id),
        EvidenceKey(c.evidence.project_id,c.evidence.revision_id,c.evidence.locator_kind,
            c.evidence.locator_literal,c.evidence.start,c.evidence.end,c.evidence.source_sha256))
    # EvidenceRef invokes the accepted source validation including snapshot ID.
    EvidenceRef(Scope(c2.occurrence.project_id,'source-validation'),'0'*64,'0'*64,s)
    if c2 != c:
        _fail()
    return s


def _sw(s):
    return dict(snapshot_id=s.snapshot_id,candidate=s.candidate.to_wire())


def _vw(v):
    return dict(scope=v.scope.to_wire(),snapshot_id=v.snapshot_id,max_sequence=v.max_sequence)


def _tw(t):
    return None if t is None else dict(scope=t.scope.to_wire(),solution_id=t.solution_id,
        test_id=t.test_id,environment_id=t.environment_id,
        component_versions=[list(p) for p in t.component_versions])


def _target(t):
    if t is not None:
        if type(t) is not VerificationTarget or VerificationTarget(t.scope,t.solution_id,
            t.test_id,t.environment_id,t.component_versions) != t:
            _fail()


@dataclass(frozen=True, slots=True)
class ClaimAdmission:
    claim: ClaimKey
    event_key: str
    record_digest: str
    sources: tuple[EventSource,...]
    validity: ValidityWindow

    @_public
    def __post_init__(self):
        if type(self.claim) is not ClaimKey or type(self.validity) is not ValidityWindow:
            _fail()
        claim_id(self.claim)
        ValidityWindow.__post_init__(self.validity)
        _digest(self.event_key); _digest(self.record_digest)
        _tuple(self.sources,MAX_REFS)
        if not self.sources:
            _fail()
        for s in self.sources:
            _source(s)
            EvidenceRef(self.claim.subject.scope,self.event_key,self.record_digest,s)
        if self.claim.predicate is Predicate.TEST_OUTCOME and self.validity.kind is not ValidityKind.UNKNOWN:
            _fail()

    def to_wire(self):
        return dict(claim=self.claim.to_wire(),event_key=self.event_key,
            record_digest=self.record_digest,sources=_unique_wires(_sw(s) for s in self.sources),
            validity=self.validity.to_wire())


@dataclass(frozen=True, slots=True)
class ReplacementAdmission:
    old_claim_id: str
    new_claim_id: str
    event_key: str
    record_digest: str
    source: EventSource
    effective_at: str

    @_public
    def __post_init__(self):
        for v in (self.old_claim_id,self.new_claim_id,self.event_key,self.record_digest):
            _digest(v)
        if self.old_claim_id == self.new_claim_id:
            _fail()
        _source(self.source); _time(self.effective_at)

    def to_wire(self):
        return dict(old_claim_id=self.old_claim_id,new_claim_id=self.new_claim_id,
            event_key=self.event_key,record_digest=self.record_digest,
            source=_sw(self.source),effective_at=self.effective_at)


@dataclass(frozen=True, slots=True)
class ClaimBatchRequest:
    view: EpisodeView
    expected_version: int
    target: VerificationTarget | None
    cue: str
    goal: str
    admissions: tuple[ClaimAdmission,...]
    replacements: tuple[ReplacementAdmission,...]

    @_public
    def __post_init__(self):
        _view(self.view); _counter(self.expected_version); _target(self.target)
        _text(self.cue); _text(self.goal)
        _tuple(self.admissions,MAX_ENTRIES); _tuple(self.replacements,MAX_REPLACEMENTS)
        if not self.admissions and not self.replacements:
            _fail()
        if self.target is not None and self.target.scope != self.view.scope:
            _fail('SCOPE_MISMATCH')
        refs = 0
        for a in self.admissions:
            if type(a) is not ClaimAdmission:
                _fail()
            ClaimAdmission.__post_init__(a)
            refs += len(a.sources)
            if a.claim.subject.scope != self.view.scope:
                _fail('SCOPE_MISMATCH')
            if a.claim.predicate is Predicate.TEST_OUTCOME and a.claim.target != self.target:
                _fail()
        if refs > MAX_TOTAL_REFS:
            _fail('LIMIT_EXCEEDED')
        for r in self.replacements:
            if type(r) is not ReplacementAdmission:
                _fail()
            ReplacementAdmission.__post_init__(r)
            EvidenceRef(self.view.scope,r.event_key,r.record_digest,r.source)


class ClaimBatchDisposition(str, Enum):
    NEW='NEW'
    RETRY='RETRY'
    NOOP='NOOP'


@dataclass(frozen=True, slots=True)
class ClaimBatchReceipt:
    scope: Scope
    version: int
    batch_digest: str
    request_digest: str
    disposition: ClaimBatchDisposition
    entry_ids: tuple[str,...]
    replacement_ids: tuple[str,...]

    @_public
    def __post_init__(self):
        _scope(self.scope); _counter(self.version)
        if not 1 <= self.version <= MAX_BATCHES or type(self.disposition) is not ClaimBatchDisposition:
            _fail()
        _digest(self.batch_digest); _digest(self.request_digest)
        for ids in (self.entry_ids,self.replacement_ids):
            _tuple(ids)
            for ident in ids: _digest(ident)
            if ids != tuple(sorted(set(ids))): _fail()
        if self.disposition is ClaimBatchDisposition.NOOP and (self.entry_ids or self.replacement_ids):
            _fail()

    def to_wire(self):
        return dict(scope=self.scope.to_wire(),version=self.version,batch_digest=self.batch_digest,
            request_digest=self.request_digest,disposition=self.disposition.value,
            entry_ids=list(self.entry_ids),replacement_ids=list(self.replacement_ids))


@dataclass(frozen=True, slots=True)
class ClaimLedgerView:
    scope: Scope
    version: int
    episode_view: EpisodeView

    @_public
    def __post_init__(self):
        _scope(self.scope); _counter(self.version); _view(self.episode_view)
        if self.scope != self.episode_view.scope:
            _fail('SCOPE_MISMATCH')


@dataclass(frozen=True, slots=True)
class ClaimRead:
    view: ClaimLedgerView
    preview: ClaimPreview
    verification: StoredVerification | None


def _unique_wires(values):
    return [v for _,v in sorted({_C(v):v for v in values}.items())]


def _intent(request,policy):
    if type(request) is not ClaimBatchRequest or type(policy) is not CapturePolicy:
        _fail()
    ClaimBatchRequest.__post_init__(request)
    if CapturePolicy(policy.scope,policy.bindings) != policy:
        _fail()
    if policy.scope != request.view.scope:
        _fail('SCOPE_MISMATCH')
    return dict(schema=1,view=_vw(request.view),expected_version=request.expected_version,
        target=_tw(request.target),cue=request.cue,goal=request.goal,
        admissions=_unique_wires(a.to_wire() for a in request.admissions),
        replacements=_unique_wires(r.to_wire() for r in request.replacements),
        capture_bindings=_unique_wires(dict(scope=b.scope.to_wire(),event_key=b.event_key,
            record_digest=b.record_digest,source=_sw(b.source)) for b in policy.bindings))


def _fields(v,names):
    if type(v) is not dict or set(v) != set(names.split()): _fail()
    return v


def _json(raw,limit=MAX_HISTORY_BYTES):
    _text(raw,limit)
    def pairs(items):
        d={}
        for k,v in items:
            if k in d: _fail()
            d[k]=v
        return d
    def invalid(_): _fail()
    value=json.loads(raw,object_pairs_hook=pairs,parse_constant=invalid)
    if _C(value) != raw: _fail()
    return value


def _ds(w):
    _fields(w,'project_id actor_id')
    return Scope(**w)


def _dv(w):
    _fields(w,'scope snapshot_id max_sequence')
    return EpisodeView(_ds(w['scope']),w['snapshot_id'],w['max_sequence'])


def _dsource(w):
    _fields(w,'snapshot_id candidate')
    c=_fields(w['candidate'],'occurrence evidence')
    o=_fields(c['occurrence'],'project_id kind occurrence_id')
    e=_fields(c['evidence'],'project_id revision_id locator_kind locator_literal start end source_sha256')
    return EventSource(w['snapshot_id'],CandidateKey(
        OccurrenceRef(o['project_id'],OccurrenceKind(o['kind']),o['occurrence_id']),
        EvidenceKey(e['project_id'],e['revision_id'],LocatorKind(e['locator_kind']),
            e['locator_literal'],e['start'],e['end'],e['source_sha256'])))


def _dt(w):
    if w is None: return None
    _fields(w,'scope solution_id test_id environment_id component_versions')
    pairs=w['component_versions']
    if type(pairs) is not list or any(type(p) is not list or len(p)!=2 for p in pairs): _fail()
    return VerificationTarget(_ds(w['scope']),w['solution_id'],w['test_id'],w['environment_id'],tuple(tuple(p) for p in pairs))


def _dc(w):
    _fields(w,'scope kind namespace external_id')
    return ConceptKey(_ds(w['scope']),ConceptKind(w['kind']),w['namespace'],w['external_id'])


def _dclaim(w):
    _fields(w,'subject predicate object_value target')
    p=Predicate(w['predicate'])
    return ClaimKey(_dc(w['subject']),p,TestResult(w['object_value']) if p is Predicate.TEST_OUTCOME
        else _dc(w['object_value']),_dt(w['target']))


def _dintent(w):
    _fields(w,'schema view expected_version target cue goal admissions replacements capture_bindings')
    if type(w['schema']) is not int or w['schema']!=1: _fail()
    for k in ('admissions','replacements','capture_bindings'):
        if type(w[k]) is not list: _fail()
        if len(w[k])>128: _fail('LIMIT_EXCEEDED')
    admissions=[]
    for a in w['admissions']:
        _fields(a,'claim event_key record_digest sources validity')
        if type(a['sources']) is not list or len(a['sources'])>128: _fail()
        valid=_fields(a['validity'],'kind start end')
        admissions.append(ClaimAdmission(_dclaim(a['claim']),a['event_key'],a['record_digest'],
            tuple(_dsource(s) for s in a['sources']),ValidityWindow(ValidityKind(valid['kind']),valid['start'],valid['end'])))
    replacements=[]
    for r in w['replacements']:
        _fields(r,'old_claim_id new_claim_id event_key record_digest source effective_at')
        replacements.append(ReplacementAdmission(r['old_claim_id'],r['new_claim_id'],r['event_key'],
            r['record_digest'],_dsource(r['source']),r['effective_at']))
    bindings=[]
    for b in w['capture_bindings']:
        _fields(b,'scope event_key record_digest source')
        bindings.append(CaptureBinding(_ds(b['scope']),b['event_key'],b['record_digest'],_dsource(b['source'])))
    v=_dv(w['view'])
    request=ClaimBatchRequest(v,w['expected_version'],_dt(w['target']),w['cue'],w['goal'],tuple(admissions),tuple(replacements))
    policy=CapturePolicy(v.scope,tuple(bindings))
    if _intent(request,policy)!=w: _fail()
    return request,policy


def _rows(db,q,p=None):
    try:
        return [dict(r) for r in db.execute(q,p or {}).fetchall()]
    except Exception:
        _fail('STORE_UNAVAILABLE')


def _clean(db):
    try:
        clean=db.autocommit and not db._transaction_open()
    except Exception:
        _fail('STORE_UNAVAILABLE')
    if not clean: _fail('STORE_UNAVAILABLE')


def _params(scope):
    return dict(project=scope.project_id,actor=scope.actor_id)


def _current(db,archive,scope):
    _scope(scope); _clean(db)
    heads=_rows(db,'MATCH (s:CFExtractionSnapshot {project_id:$project,current:true}) RETURN s.snapshot_id AS head',_params(scope))
    if len(heads)!=1: _fail('FOUNDATION_NOT_READY')
    return capture_view(db,archive,scope=scope,expected_head=heads[0]['head'])


def _resolve(request,archive,db,policy,*,fresh=False,ledger=None):
    if ledger is None:
        ledger={s.episode.event_key:s for s in read_episodes(db,archive,view=request.view)}
    def resolve(key,record,sources):
        stored=ledger.get(key)
        if stored is None or stored.episode.record_digest!=record or any(
            s not in stored.episode.input.source_refs for s in sources):
            _fail('SOURCE_BINDING_INVALID')
        # EVENT has freshly checked exact snapshot membership and archived bytes.
        return stored
    approved={(b.event_key,b.source):b.record_digest for b in policy.bindings}
    for b in policy.bindings:
        s=resolve(b.event_key,b.record_digest,(b.source,))
        if s.episode.input.kind.value!='TEST_RESULT' or s.episode.input.origin.value!='TOOL_REPORTED':
            _fail('SOURCE_BINDING_INVALID')
    tests=[a for a in request.admissions if a.claim.predicate is Predicate.TEST_OUTCOME]
    decision=None
    if tests:
        if request.target.environment_id is None or not request.target.component_versions:
            _fail('SOURCE_BINDING_INVALID')
        if fresh:
            verification=verify_from_store(db,archive,view=request.view,target=request.target,
                cue=request.cue,goal=request.goal,capture_policy=policy)
            if (type(verification) is not StoredVerification or verification.view!=request.view
                    or verification.decision.target!=request.target): _fail('SOURCE_BINDING_INVALID')
            decision=verification.decision
        else:
            # Historical structural reconstruction: reparse original bound bytes,
            # never treat a historical outcome or computed verdict as current M05.
            stored_tests={a.event_key:resolve(a.event_key,a.record_digest,a.sources) for a in tests}
            materials=[]
            for key,stored in stored_tests.items():
                for source in stored.episode.input.source_refs:
                    trusted=approved.get((key,source))==stored.episode.record_digest
                    raw=read_archived_source(db,archive,project_id=request.view.scope.project_id,
                        revision_id=source.candidate.evidence.revision_id) if trusted else None
                    materials.append(SourceMaterial(request.view.scope,key,source,
                        MaterialAvailability.PRESENT if trusted else MaterialAvailability.UNAVAILABLE,raw))
            decision=assess(request.target,tuple(s.episode for s in stored_tests.values()),tuple(materials))
    raw_bytes=0
    def account(wire):
        nonlocal raw_bytes
        # Match the pure aggregate budget for every submitted occurrence before
        # immutable-ID collapse, including exact RETRY and NOOP requests.
        raw_bytes+=len(_C(wire).encode('utf-8'))
        if raw_bytes>MAX_TOTAL_BYTES: _fail('LIMIT_EXCEEDED')
    entries={}
    for a in request.admissions:
        stored=resolve(a.event_key,a.record_digest,a.sources)
        recorded=None
        if a.claim.predicate is Predicate.TEST_OUTCOME:
            for source in a.sources:
                checks=[c for c in decision.checks if c.event_key==a.event_key and c.source==source]
                if len(checks)!=1: _fail('SOURCE_BINDING_INVALID')
                check=checks[0];r=check.parsed_outcome
                if (check.integrity.value!='VERIFIED_BYTES' or check.attribution.value!='MATCH'
                        or r is None or approved.get((a.event_key,source))!=a.record_digest
                        or r.scope!=request.view.scope or r.event_key!=a.event_key
                        or (r.solution_id,r.test_id,r.environment_id,r.component_versions,r.result)!=
                        (request.target.solution_id,request.target.test_id,request.target.environment_id,
                         request.target.component_versions,a.claim.object_value)
                        or not any(o.recorded==r and source in o.sources and o.applicability.value=='MATCH'
                                   for o in decision.outcomes)):
                    _fail('SOURCE_BINDING_INVALID')
                if recorded is not None and recorded!=r: _fail('SOURCE_BINDING_INVALID')
                recorded=r
        e=ClaimEntry(a.claim,ClaimOrigin.REPORTED_TEST if recorded is not None else ClaimOrigin.PROPOSAL,
            a.event_key,a.record_digest,stored.sequence,
            stored.episode.input.occurred_at,stored.episode.input.observed_at,
            tuple(EvidenceRef(request.view.scope,a.event_key,a.record_digest,s) for s in a.sources),recorded,a.validity)
        account(e.to_wire())
        entries[entry_id(e)]=e
    replacements={}
    for r in request.replacements:
        stored=resolve(r.event_key,r.record_digest,(r.source,))
        proposal=ReplacementProposal(r.old_claim_id,r.new_claim_id,
            EvidenceRef(request.view.scope,r.event_key,r.record_digest,r.source),stored.sequence,
            r.effective_at,stored.episode.input.observed_at)
        account(proposal.to_wire())
        replacements[replacement_id(proposal)]=proposal
    return entries,replacements


_LABELS=('CFClaimBatch','CFConcept','CFClaim','CFClaimEntry','CFClaimReplacement')


def _batch(scope,version,previous,intent,entries,replacements):
    request_digest=_H(['claim-batch-request/v1',intent])
    return dict(version=version,previous_digest=previous,request_digest=request_digest,
        batch_digest=_H(['claim-batch-record/v1',scope.to_wire(),version,previous,request_digest,
            intent['view'],sorted(entries),sorted(replacements)]),view_json=_C(intent['view']),
        intent_json=_C(intent),entry_ids_json=_C(sorted(entries)),replacement_ids_json=_C(sorted(replacements)))


def _plan(scope,batches,entries,replacements,introduced):
    nodes={};edges={}
    def node(label,key,**fields):
        value=(label,dict(schema=1,key=key,project_id=scope.project_id,actor_id=scope.actor_id,**fields))
        if key in nodes and nodes[key]!=value: _fail('STORE_INTEGRITY')
        nodes[key]=value
    def edge(kind,start,end,source=None):
        key=_H(['claim-edge/v1',kind,start,end,source])
        props=dict(schema=1,key=key,project_id=scope.project_id,actor_id=scope.actor_id)
        if source is not None: props['source_json']=_C(source)
        edges[key]=(kind,start,end,props)
    for b in batches:
        key=_H(['claim-batch/v1',scope.to_wire(),b['version']])
        node('CFClaimBatch',key,**b)
        if b['version']>1: edge('CF_CLAIM_BATCH_PREVIOUS',key,_H(['claim-batch/v1',scope.to_wire(),b['version']-1]))
        for ident in _json(b['entry_ids_json']): edge('CF_CLAIM_BATCH_ENTRY',key,ident)
        for ident in _json(b['replacement_ids_json']): edge('CF_CLAIM_BATCH_REPLACEMENT',key,ident)
    for ident,e in entries.items():
        cid=claim_id(e.claim)
        node('CFClaimEntry',ident,entry_json=encode_entry(e),commit_version=introduced[ident],claim_id=cid,
            event_key=e.event_key,record_digest=e.record_digest,event_sequence=e.known_sequence)
        node('CFClaim',cid,claim_json=_C(e.claim.to_wire()),slot_id=slot_id(e.claim))
        sid=concept_id(e.claim.subject)
        node('CFConcept',sid,concept_json=_C(e.claim.subject.to_wire()))
        edge('CF_CLAIM_ENTRY',ident,cid);edge('CF_CLAIM_SUBJECT',cid,sid)
        if e.claim.target is None:
            oid=concept_id(e.claim.object_value)
            node('CFConcept',oid,concept_json=_C(e.claim.object_value.to_wire()))
            edge('CF_CLAIM_OBJECT',cid,oid)
        for ref in e.refs: edge('CF_CLAIM_EVIDENCE',ident,ref.event_key,_sw(ref.source))
    for ident,r in replacements.items():
        node('CFClaimReplacement',ident,replacement_json=_C(r.to_wire()),commit_version=introduced[ident])
        edge('CF_CLAIM_REPLACEMENT_OLD',ident,r.old_claim_id)
        edge('CF_CLAIM_REPLACEMENT_NEW',ident,r.new_claim_id)
        edge('CF_CLAIM_REPLACEMENT_EVIDENCE',ident,r.evidence.event_key,_sw(r.evidence.source))
    size=len(_C([sorted(nodes.items()),sorted(edges.items())]).encode('utf-8'))
    if size>MAX_HISTORY_BYTES: _fail('LIMIT_EXCEEDED')
    return nodes,edges


def _load_nodes(db,scope):
    found={}
    for label in _LABELS:
        cap=256 if label=='CFConcept' else 128
        rows=_rows(db,'MATCH (n:'+label+' {project_id:$project,actor_id:$actor}) RETURN id(n) AS id,labels(n) AS labels,properties(n) AS p LIMIT '+str(cap+1),_params(scope))
        if len(rows)>cap: _fail('LIMIT_EXCEEDED')
        for r in rows:
            key=r['p'].get('key')
            if key in found or r['labels']!=[label]: _fail('STORE_INTEGRITY')
            if label=='CFClaimEntry':
                raw=r['p'].get('entry_json')
                if type(raw) is not str: _fail('STORE_INTEGRITY')
                if len(raw.encode('utf-8','strict'))>MAX_ENTRY_BYTES: _fail('LIMIT_EXCEEDED')
            found[key]=(label,r['p'],r['id'])
    if len(_C(found).encode('utf-8'))>MAX_HISTORY_BYTES: _fail('LIMIT_EXCEEDED')
    return found


def _graph(db,scope,nodes,edges,actual=None):
    actual=_load_nodes(db,scope) if actual is None else actual
    if set(actual)!=set(nodes): _fail('STORE_INTEGRITY')
    owned_ids={r[2] for r in actual.values()}
    evidence_keys={end for _,_,end,_ in edges.values() if end not in actual}
    all_keys=set(nodes)|evidence_keys
    # One bounded global identity probe, including every evidence endpoint.
    global_rows=_rows(db,'MATCH (n) WHERE n.key IN $keys RETURN n.key AS key,id(n) AS id,labels(n) AS labels,n.project_id AS project,n.actor_id AS actor LIMIT '+str(len(all_keys)+1),dict(keys=list(all_keys)))
    identities={r['key']:r for r in global_rows}
    if len(global_rows)!=len(all_keys) or set(identities)!=all_keys: _fail('STORE_INTEGRITY')
    for key,(label,props) in nodes.items():
        a=actual[key]
        logical=dict(a[1])
        # Native Relate omits None properties. Only a valid first batch may
        # represent the required logical predecessor null by physical absence.
        if (label=='CFClaimBatch' and type(logical.get('version')) is int
                and logical['version']==1 and 'previous_digest' not in logical):
            if _rows(db,'MATCH (n {key:$key})-[r:CF_CLAIM_BATCH_PREVIOUS]->(p) RETURN id(r) AS id',dict(key=key)):
                _fail('STORE_INTEGRITY')
            logical['previous_digest']=None
        if (a[0],logical)!=(label,props) or _C(logical)!=_C(props): _fail('STORE_INTEGRITY')
        # Key collision anywhere (including foreign labels/scope) is never ignored.
        if identities[key]['id']!=a[2]: _fail('STORE_INTEGRITY')
    expected={}
    for k,(kind,start,end,props) in edges.items():
        if end in actual:
            endpoint=actual[end][2]
        else:
            row=identities[end]
            if row['labels']!=['CFEpisode'] or row['project']!=scope.project_id or row['actor']!=scope.actor_id:
                _fail('STORE_INTEGRITY')
            endpoint=row['id']
        expected[k]=(kind,actual[start][2],endpoint,props)
    # Inspect all edges touching owned nodes, and scoped owned edges even if orphaned.
    seen={}
    query='MATCH (a)-[r]->(b) WHERE a.project_id=$project OR b.project_id=$project OR r.project_id=$project OR r.key IN $keys RETURN id(a) AS a,id(b) AS b,type(r) AS type,properties(r) AS p'
    for row in _rows(db,query,dict(_params(scope),keys=list(edges))):
        p=row['p'];kind=row['type']
        if not kind.startswith('CF_CLAIM_') and p.get('key') not in edges: continue
        if row['a'] not in owned_ids and row['b'] not in owned_ids and not (
            p.get('project_id')==scope.project_id and p.get('actor_id')==scope.actor_id) and p.get('key') not in edges: continue
        key=p.get('key')
        if key in seen: _fail('STORE_INTEGRITY')
        seen[key]=(kind,row['a'],row['b'],p)
    if seen!=expected or _C(seen)!=_C(expected): _fail('STORE_INTEGRITY')


def _history(db,archive,scope):
    try:
        actual=_load_nodes(db,scope)
        # Use the accepted strict codec after byte preflight and before replay.
        for label,props,_ in actual.values():
            if label=='CFClaimEntry' and encode_entry(decode_entry(props['entry_json']))!=props['entry_json']:
                _fail()
        rows=[r[1] for r in actual.values() if r[0]=='CFClaimBatch']
        rows.sort(key=lambda p:p['version'])
        batches=[];entries={};replacements={};introduced={};previous=None
        event_views={};first_appearance={}
        for version,p in enumerate(rows,1):
            if type(p['version']) is not int or p['version']!=version: _fail()
            intent=_json(p['intent_json'])
            request,policy=_dintent(intent)
            if request.view.scope!=scope or request.expected_version!=version-1: _fail()
            view_key=_C(_vw(request.view))
            if view_key not in event_views:
                event_views[view_key]={s.episode.event_key:s for s in read_episodes(db,archive,view=request.view)}
            additions,new_r=_resolve(request,archive,db,policy,ledger=event_views[view_key])
            additions={k:e for k,e in additions.items() if k not in entries}
            new_r={k:r for k,r in new_r.items() if k not in replacements}
            if not additions and not new_r: _fail()
            entries.update(additions);replacements.update(new_r)
            introduced.update({k:version for k in (*additions,*new_r)})
            # Preserve prefix-time replacement validity: a future late insertion
            # must not retroactively make an invalid old proposal well formed.
            for entry in additions.values():
                cid=claim_id(entry.claim)
                first_appearance[cid]=min(first_appearance.get(cid,entry.known_sequence),entry.known_sequence)
            for proposal in new_r.values():
                if (proposal.old_claim_id not in first_appearance or proposal.new_claim_id not in first_appearance
                        or proposal.known_sequence<=first_appearance[proposal.old_claim_id]
                        or proposal.known_sequence<=first_appearance[proposal.new_claim_id]): _fail()
            b=_batch(scope,version,previous,intent,additions,new_r)
            batches.append(b);previous=b['batch_digest']
        # Full-ledger validation (identities, cross-reference consistency, slots,
        # chronology, cycles and aggregate limits) once per fresh history read.
        project_claims(scope,tuple(entries.values()),known_through=MAX_INT,
            effective_at='9999-12-31T23:59:59.999999Z',replacements=tuple(replacements.values()))
        nodes,edges=_plan(scope,batches,entries,replacements,introduced)
        _graph(db,scope,nodes,edges,actual)
        return batches,entries,replacements,introduced,nodes,edges
    except (ClaimStoreError,ClaimError,KeyError,TypeError,ValueError,RecursionError) as exc:
        if isinstance(exc,ClaimStoreError) and exc.code.value in ('STORE_UNAVAILABLE','FOUNDATION_NOT_READY','LIMIT_EXCEEDED'):
            raise
        _fail('STORE_INTEGRITY')


def _receipt(scope,b,disposition,request_digest=None):
    return ClaimBatchReceipt(scope,b['version'],b['batch_digest'],request_digest or b['request_digest'],
        ClaimBatchDisposition(disposition),tuple(_json(b['entry_ids_json'])) if disposition!='NOOP' else (),
        tuple(_json(b['replacement_ids_json'])) if disposition!='NOOP' else ())


def _write(db,scope,nodes,edges,old_nodes,old_edges,fail_after):
    writes=0
    def write(q,p):
        nonlocal writes
        _rows(db,q,p);writes+=1
        if writes==fail_after: _fail('STORE_UNAVAILABLE')
    new_keys=list(set(nodes)-set(old_nodes))
    new_edges=list(set(edges)-set(old_edges))
    if (_rows(db,'MATCH (n) WHERE n.key IN $keys RETURN id(n) AS id LIMIT 1',dict(keys=new_keys))
            or _rows(db,'MATCH ()-[r]->() WHERE r.key IN $keys RETURN id(r) AS id LIMIT 1',dict(keys=new_edges))):
        _fail('STORE_INTEGRITY')
    try:
        prior=db.autocommit
        db.autocommit=False
    except BaseException:
        # Ownership/state may already have changed; caller must discard it.
        _fail('COMMIT_UNCERTAIN')
    try:
        for key,(label,props) in nodes.items():
            if key not in old_nodes:
                write('CREATE (n:'+label+') SET n += $props',dict(props=props))
        for key,(kind,start,end,props) in edges.items():
            if key not in old_edges:
                write('MATCH (a {project_id:$project,actor_id:$actor,key:$start}),(b {project_id:$project,actor_id:$actor,key:$end}) CREATE (a)-[r:'+kind+']->(b) SET r += $props',dict(_params(scope),start=start,end=end,props=props))
        # Staged graph validation uses prepared data only, no nested admission.
        _graph(db,scope,nodes,edges)
    except BaseException as exc:
        try:
            db.rollback()
            if db._transaction_open(): _fail('COMMIT_UNCERTAIN')
            db.autocommit=prior
        except BaseException:
            _fail('COMMIT_UNCERTAIN')
        if isinstance(exc,ClaimStoreError): raise exc from None
        _fail('STORE_UNAVAILABLE')
    try:
        db.commit()
    except BaseException:
        # Commit may already have succeeded; never restore/retry this connection.
        _fail('COMMIT_UNCERTAIN')
    try:
        if db._transaction_open(): _fail('COMMIT_UNCERTAIN')
        db.autocommit=prior
    except BaseException:
        _fail('COMMIT_UNCERTAIN')


@_public
def commit_claims(db,archive,*,request: ClaimBatchRequest,capture_policy: CapturePolicy,
                  fail_after=None) -> ClaimBatchReceipt:
    intent=_intent(request,capture_policy)
    if fail_after is not None and (type(fail_after) is not int or fail_after<1): _fail()
    _clean(db);scope=request.view.scope
    current=_current(db,archive,scope)
    batches,entries,replacements,introduced,old_nodes,old_edges=_history(db,archive,scope)
    v=len(batches);rd=_H(['claim-batch-request/v1',intent])
    retry=v>0 and request.expected_version==v-1
    if retry:
        if batches[-1]['request_digest']!=rd: _fail('OPERATION_CONFLICT')
    elif request.expected_version!=v: _fail('STALE_VERSION')
    elif request.view!=current: _fail('STALE_VIEW')
    additions,new_r=_resolve(request,archive,db,capture_policy,fresh=True)
    additions={k:e for k,e in additions.items() if k not in entries}
    new_r={k:r for k,r in new_r.items() if k not in replacements}
    if retry: return _receipt(scope,batches[-1],'RETRY')
    if not additions and not new_r:
        if not batches: _fail('SOURCE_BINDING_INVALID')
        return _receipt(scope,batches[-1],'NOOP',rd)
    if v>=MAX_BATCHES: _fail('LIMIT_EXCEEDED')
    entries.update(additions);replacements.update(new_r)
    introduced.update({k:v+1 for k in (*additions,*new_r)})
    project_claims(scope,tuple(entries.values()),known_through=current.max_sequence,
        effective_at='9999-12-31T23:59:59.999999Z',replacements=tuple(replacements.values()))
    b=_batch(scope,v+1,batches[-1]['batch_digest'] if batches else None,intent,additions,new_r)
    nodes,edges=_plan(scope,batches+[b],entries,replacements,introduced)
    # Controlled writer: recheck the complete prior head immediately before stage.
    rows=_rows(db,'MATCH (n:CFClaimBatch {project_id:$project,actor_id:$actor}) RETURN n.batch_digest AS digest',_params(scope))
    if sorted(r['digest'] for r in rows)!=sorted(p['batch_digest'] for p in batches): _fail('STALE_VERSION')
    _write(db,scope,nodes,edges,old_nodes,old_edges,fail_after)
    return _receipt(scope,b,'NEW')


@_public
def capture_claim_view(db,archive,*,scope: Scope,expected_head: str) -> ClaimLedgerView:
    _scope(scope);_clean(db)
    view=capture_view(db,archive,scope=scope,expected_head=expected_head)
    batches,*_= _history(db,archive,scope)
    return ClaimLedgerView(scope,len(batches),view)


@_public
def read_claims(db,archive,*,view: ClaimLedgerView,effective_at: str,
                target: VerificationTarget | None=None) -> ClaimRead:
    if type(view) is not ClaimLedgerView: _fail()
    ClaimLedgerView.__post_init__(view);_target(target);_time(effective_at)
    if target is not None and target.scope!=view.scope: _fail('SCOPE_MISMATCH')
    _current(db,archive,view.scope)
    batches,entries,replacements,introduced,_,_=_history(db,archive,view.scope)
    if view.version>len(batches): _fail('STALE_VERSION')
    eligible={s.episode.event_key for s in read_episodes(db,archive,view=view.episode_view)}
    es=tuple(e for k,e in entries.items() if introduced[k]<=view.version)
    rs=tuple(r for k,r in replacements.items() if introduced[k]<=view.version)
    if any(e.event_key not in eligible for e in es) or any(r.evidence.event_key not in eligible for r in rs): _fail('STALE_VIEW')
    preview=project_claims(view.scope,es,known_through=view.episode_view.max_sequence,
        effective_at=effective_at,target=target,replacements=rs)
    return ClaimRead(view,preview,None)


@_public
def project_current_claims(db,archive,*,view: ClaimLedgerView,effective_at: str,
                           target: VerificationTarget,cue: str,goal: str,
                           capture_policy: CapturePolicy) -> ClaimRead:
    if type(view) is not ClaimLedgerView: _fail()
    ClaimLedgerView.__post_init__(view);_target(target);_text(cue);_text(goal)
    if target is None or type(capture_policy) is not CapturePolicy: _fail()
    if target.scope!=view.scope or capture_policy.scope!=view.scope: _fail('SCOPE_MISMATCH')
    current=_current(db,archive,view.scope)
    batches,*_=_history(db,archive,view.scope)
    if view.episode_view!=current or view.version!=len(batches): _fail('STALE_VIEW')
    historical=read_claims(db,archive,view=view,effective_at=effective_at,target=target)
    verification=verify_from_store(db,archive,view=current,target=target,cue=cue,goal=goal,capture_policy=capture_policy)
    if type(verification) is not StoredVerification or verification.view!=current or verification.decision.target!=target:
        _fail('SOURCE_BINDING_INVALID')
    return ClaimRead(view,historical.preview,verification)


__all__ = ['ClaimStoreError','ClaimStoreErrorCode','ClaimAdmission','ReplacementAdmission',
    'ClaimBatchRequest','ClaimBatchDisposition','ClaimBatchReceipt','ClaimLedgerView','ClaimRead',
    'commit_claims','capture_claim_view','read_claims','project_current_claims']
