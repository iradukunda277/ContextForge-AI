"""Point-in-time foundation admission under a single controlled writer.

Use a fresh or known-clean connection. A report expires after any graph write,
restart, uncertain transaction outcome or archive change. Callers own scope
authorization and must prevent mutation between audit and use. No migration,
repair, transaction retry, report persistence or cognitive writes occur here.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
import io
import re

from src.evidence_archive import ArchiveError, EvidenceArchive, read_archived_source, reconcile_archive
from src.snapshot_membership import (
    ImportValidationError, LegacySnapshotError,
    get_snapshot, snapshot_nodes, snapshot_relationships,
)


class GateInputError(ValueError):
    """Invalid caller input, rejected before store access."""


class GateReason(str, Enum):
    INVALID_INPUT = "INVALID_INPUT"
    NO_SNAPSHOT = "NO_SNAPSHOT"
    LEGACY_SCHEMA = "LEGACY_SCHEMA"
    SNAPSHOT_INTEGRITY = "SNAPSHOT_INTEGRITY"
    HEAD_MISMATCH = "HEAD_MISMATCH"
    SOURCE_UNARCHIVED = "SOURCE_UNARCHIVED"
    SOURCE_MISSING = "SOURCE_MISSING"
    SOURCE_CORRUPT = "SOURCE_CORRUPT"
    SOURCE_UNREADABLE = "SOURCE_UNREADABLE"
    SOURCE_INVALID = "SOURCE_INVALID"
    RECONCILIATION_FAILED = "RECONCILIATION_FAILED"
    UNEXPECTED_ARCHIVE_ENTRY = "UNEXPECTED_ARCHIVE_ENTRY"
    STORE_UNAVAILABLE = "STORE_UNAVAILABLE"


class GateWarning(str, Enum):
    ORPHAN_OBJECT = "ORPHAN_OBJECT"
    STALE_STAGING = "STALE_STAGING"


class ExactOutcome(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class GateReport:
    project_id: str
    expected_head: str
    observed_head: str | None
    checked_snapshots: tuple[str, ...]
    checked_source_refs: int
    reasons: tuple[GateReason, ...]
    warnings: tuple[GateWarning, ...]

    @property
    def ready(self) -> bool:
        return not self.reasons


def _text(value):
    if not isinstance(value, str) or not value or value != value.strip() or "\x1f" in value:
        raise GateInputError("expected a nonempty strict identity string")
    try:
        if len(value.encode("utf-8", errors="strict")) > 256:
            raise GateInputError("identity exceeds 256 UTF-8 bytes")
    except UnicodeError as exc:
        raise GateInputError("identity must be strict UTF-8") from exc


def _request(value):
    if not isinstance(value, tuple) or len(value) != 3:
        raise GateInputError("request must be (project, solution, configuration)")
    project, solution, config = value
    _text(project)
    _text(solution)
    if not isinstance(config, tuple):
        raise GateInputError("configuration must be a sorted tuple of unique pairs")
    components = []
    for pair in config:
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise GateInputError("configuration entries must be (component, version)")
        _text(pair[0])
        _text(pair[1])
        components.append(pair[0])
    if components != sorted(set(components)):
        raise GateInputError("configuration must be sorted with unique components")


def classify_exact_outcome(request, observations) -> ExactOutcome:
    """Classify exact scoped fixture outcomes; this does not verify evidence.

    Request: (project, solution, sorted tuple of (component, version) pairs).
    Each observation adds outcome (PASS/FAIL) and a strict evidence_verified
    bool. Callers must derive that bool from admitted archived evidence.
    Empty configuration means unknown. Never authorizes command execution.
    """
    _request(request)
    if not isinstance(observations, (list, tuple)):
        raise GateInputError("observations must be a list or tuple of records")
    exact = []
    for row in observations:
        if not isinstance(row, tuple) or len(row) != 5:
            raise GateInputError("observation must contain five typed fields")
        _request(row[:3])
        _text(row[3])
        if row[3] not in (ExactOutcome.PASS, ExactOutcome.FAIL) or type(row[4]) is not bool:
            raise GateInputError("observation requires PASS/FAIL and a boolean verification flag")
        if row[:3] == request:
            exact.append(row)
    if not request[2] or not exact or any(not row[4] for row in exact):
        return ExactOutcome.UNKNOWN
    outcomes = {row[3] for row in exact}
    return ExactOutcome(next(iter(outcomes))) if len(outcomes) == 1 else ExactOutcome.UNKNOWN


_SNAPSHOTS = """MATCH (s:CFExtractionSnapshot {project_id:$project})
RETURN s.snapshot_id AS snapshot_id, s.snap_schema AS schema"""

_RECONCILIATION_REASONS = {
    "missing": GateReason.SOURCE_MISSING,
    "corrupted": GateReason.SOURCE_CORRUPT,
    "unreadable": GateReason.SOURCE_UNREADABLE,
    "invalid_metadata": GateReason.SOURCE_INVALID,
    "unarchived": GateReason.SOURCE_UNARCHIVED,
    "unexpected": GateReason.UNEXPECTED_ARCHIVE_ENTRY,
}
_ARCHIVE_REASONS = {
    "UNARCHIVED": GateReason.SOURCE_UNARCHIVED,
    "MISSING": GateReason.SOURCE_MISSING,
    "HASH_MISMATCH": GateReason.SOURCE_CORRUPT,
    "UNREADABLE": GateReason.SOURCE_UNREADABLE,
    "INVALID_REFERENCE": GateReason.SOURCE_INVALID,
    "NOT_FOUND": GateReason.SOURCE_INVALID,
}
_LOCATOR = re.compile(r"L([0-9]+)(?:-L([0-9]+))?(?::.*)?")


def _line_count(raw):
    count = 0
    for line in io.BytesIO(raw):
        body = line[:-2] if line.endswith(b"\r\n") else line[:-1] if line.endswith(b"\n") else line
        if b"\r" in body:
            raise ValueError("unsupported bare CR")
        body.decode("utf-8", errors="strict")
        count += 1
    return count


def _valid_locator(locator, count):
    match = _LOCATOR.fullmatch(locator)
    if match is None:
        return False
    start = int(match[1])
    end = int(match[2]) if match[2] is not None else start
    return 1 <= start <= end <= count


def _check_sources(db, archive, project, sources, reasons, successful):
    # Cache only within this audit. A failed read is also memoized, never retried
    # on a possibly unusable connection. No bytes escape in the report.
    recovered = {}
    for revision, digest, locator in sorted(sources):
        if revision not in recovered:
            try:
                raw = read_archived_source(db, archive, project_id=project, revision_id=revision)
                recovered[revision] = (raw, None)
            except ArchiveError as exc:
                recovered[revision] = (None, _ARCHIVE_REASONS.get(exc.code, GateReason.STORE_UNAVAILABLE))
            except Exception:
                reasons.add(GateReason.STORE_UNAVAILABLE)
                return  # do not retry an operationally failed connection
        raw, failure = recovered[revision]
        if failure is not None:
            reasons.add(failure)
            if failure == GateReason.STORE_UNAVAILABLE:
                return
            continue
        if hashlib.sha256(raw).hexdigest() != digest:
            reasons.add(GateReason.SOURCE_CORRUPT)
            continue
        try:
            if not _valid_locator(locator, _line_count(raw)):
                raise ValueError("invalid archived range")
        except (ValueError, TypeError):
            reasons.add(GateReason.SOURCE_INVALID)
            continue
        successful.add((revision, digest, locator))


def audit_foundation(db, archive, *, project_id, expected_head) -> GateReport:
    """Read and validate one complete project; never commit caller state.

    Operational errors become sanitized NOT_READY reasons. Invalid arguments
    raise GateInputError before accessing the connection or filesystem.
    """
    _text(project_id)
    _text(expected_head)
    if not isinstance(archive, EvidenceArchive):
        raise GateInputError("archive must be an EvidenceArchive")
    reasons, warnings, checked, refs = set(), set(), [], set()
    observed = None

    def report():
        return GateReport(project_id, expected_head, observed, tuple(checked), len(refs),
                          tuple(sorted(reasons, key=lambda x: x.value)),
                          tuple(sorted(warnings, key=lambda x: x.value)))

    try:
        if not db.autocommit or db._transaction_open():
            reasons.add(GateReason.STORE_UNAVAILABLE)
            return report()
        rows = [dict(r) for r in db.execute(_SNAPSHOTS, {"project": project_id}).fetchall()]
        if not rows:
            reasons.add(GateReason.NO_SNAPSHOT)
            return report()
        if any(type(r["schema"]) is not int or r["schema"] != 1 for r in rows):
            reasons.add(GateReason.LEGACY_SCHEMA)
            return report()
        ids = [r["snapshot_id"] for r in rows]
        try:
            for sid in ids:
                _text(sid)
            if len(set(ids)) != len(ids):
                raise GateInputError("duplicate snapshot")
        except GateInputError:
            reasons.add(GateReason.SNAPSHOT_INTEGRITY)
            return report()
        snapshots = sorted((get_snapshot(db, project_id, sid) for sid in ids), key=lambda s: s.sequence)
        sources = set()
        for snapshot in snapshots:
            nodes = snapshot_nodes(db, project_id, snapshot.snapshot_id)
            links = snapshot_relationships(db, project_id, snapshot.snapshot_id)
            checked.append(snapshot.snapshot_id)
            sources.update((r["source_revision_id"], r["sha256"], r["source_location"]) for r in (*nodes, *links))
        heads = [s.snapshot_id for s in snapshots if s.current]
        if len(heads) != 1:
            reasons.add(GateReason.SNAPSHOT_INTEGRITY)
            return report()
        observed = heads[0]
        if observed != expected_head:
            reasons.add(GateReason.HEAD_MISMATCH)
        reconciliation = reconcile_archive(db, archive, project_id=project_id)
        if reconciliation.query_error is not None:
            reasons.add(GateReason.RECONCILIATION_FAILED)
            return report()
        for field, reason in _RECONCILIATION_REASONS.items():
            if getattr(reconciliation, field):
                reasons.add(reason)
        if reconciliation.unreferenced:
            warnings.add(GateWarning.ORPHAN_OBJECT)
        if reconciliation.stale_staging:
            warnings.add(GateWarning.STALE_STAGING)
        _check_sources(db, archive, project_id, sources, reasons, refs)
    except LegacySnapshotError:
        reasons.add(GateReason.LEGACY_SCHEMA)
    except ImportValidationError:
        reasons.add(GateReason.SNAPSHOT_INTEGRITY)
    except Exception:
        reasons.add(GateReason.STORE_UNAVAILABLE)
    return report()
