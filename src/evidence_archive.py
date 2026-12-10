"""Content-addressable immutable evidence archive (CF-004R-ARCH).

Every imported source file is preserved byte-for-byte in a SHA-256
content-addressable object store, isolated per project, so the exact original
bytes stay recoverable even after the live source is modified or deleted.

Storage contract (§7): blobs live at
``<root>/v1/<project_digest>/sha256/<prefix2>/<sha256>`` where
``project_digest = sha256(project_id)`` and ``prefix2`` is the first two hex
characters of the blob digest. Raw project ids are never directory names.
Publication is atomic and never overwrites: a staging file is hard-linked
into place; an existing valid object is reused, a corrupted one is rejected
and left untouched.

This module never imports from ``src.relate_adapter`` (no circular imports);
the adapter injects archival capture into its single observation loop via
the sink protocol (``write(raw_line)``), then seals and publishes the staged
bytes through :meth:`EvidenceArchive.publish`.
"""

from __future__ import annotations

import hashlib
import os
import re
import tempfile

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


class ArchiveError(Exception):
    """Typed archive failure carrying a stable machine-readable ``.code``.

    Codes: NOT_FOUND, UNARCHIVED, MISSING, HASH_MISMATCH, INVALID_REFERENCE,
    UNREADABLE, STAGING_FAILURE, PUBLISH_FAILURE, PREFLIGHT_FAILURE,
    GRAPH_COMMIT_FAILURE.
    """

    def __init__(self, message: str, code: str) -> None:
        super().__init__(message)
        self.code = code


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_REFERENCE = re.compile(
    r"^v1/([0-9a-f]{64})/sha256/([0-9a-f]{2})/([0-9a-f]{64})$"
)


def _key(*parts: str) -> str:
    """Stable project-scoped key, identical to the adapter's ``_key``."""

    material = "\x1f".join(parts).encode("utf-8")
    return hashlib.sha256(material).hexdigest()


def _hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class ArchivedObject:
    """One published blob: identity, size, canonical reference, and path."""

    digest: str
    size: int
    reference: str
    path: Path


class StagedCapture:
    """One staging file capturing the exact raw bytes of one source read.

    The observation loop calls :meth:`write` per physical line; :meth:`seal`
    flushes and fsyncs the staged bytes and closes the handle.
    :meth:`discard` removes the staging file on any failure path. A capture is
    single-use: it is sealed once by :meth:`EvidenceArchive.publish` (or
    discarded), never written to after sealing, and never reopened for
    archival capture.
    """

    def __init__(self, path: Path, handle, *, sync_root=None, ownership=None) -> None:
        self.path = path
        self._sync_root = sync_root
        self._ownership = ownership
        self._handle = handle
        self._sealed = False
        self._discarded = False
        self.size = 0
        self._digest = hashlib.sha256()

    def write(self, raw: bytes) -> None:
        if self._sealed or self._discarded:
            raise ArchiveError(
                "staging capture is no longer open for writing",
                "STAGING_FAILURE",
            )
        try:
            written = self._handle.write(raw)
            if written != len(raw):
                raise OSError("incomplete staging write")
        except OSError as exc:
            raise ArchiveError(f"staging write failed: {exc}", "STAGING_FAILURE") from exc
        self._digest.update(raw)
        self.size += len(raw)

    def seal(self) -> None:
        """Flush and fsync the staged bytes, then close the handle.

        Idempotent. The adapter's single observation loop feeds raw bytes via
        :meth:`write`; ``EvidenceArchive.publish`` seals the capture and
        derives the content digest from the sealed file, so no digest is
        supplied here. Raises ``STAGING_FAILURE`` if the capture was discarded
        or the flush/fsync fails.
        """

        if self._discarded:
            raise ArchiveError(
                "staging capture was discarded before sealing",
                "STAGING_FAILURE",
            )
        if self._sealed:
            return
        try:
            self._handle.flush()
            os.fsync(self._handle.fileno())
            self._handle.close()
        except OSError as exc:
            raise ArchiveError(f"staging flush/fsync/close failed: {exc}", "STAGING_FAILURE") from exc
        self._sealed = True

    def verify(self, expected_digest=None):
        self.seal()
        try:
            digest = _hash_file(self.path)
            size = self.path.stat().st_size
        except OSError as exc:
            raise ArchiveError(f"staging verification failed: {exc}", "STAGING_FAILURE") from exc
        if digest != self._digest.hexdigest() or size != self.size or (
            expected_digest is not None and digest != expected_digest
        ):
            raise ArchiveError("staged bytes differ from observation", "STAGING_FAILURE")
        return digest, size

    def discard(self) -> None:
        """Remove owned staging, reporting failure; safe to retry."""

        if self._discarded:
            return
        try:
            self._handle.close()
            self.path.unlink(missing_ok=True)
            if self._sync_root is not None:
                _sync_directories(self.path.parent, self._sync_root)
        except OSError as exc:
            raise ArchiveError(f"staging cleanup failed: {exc}", "STAGING_FAILURE") from exc
        self._discarded = True


def _sync_directories(directory: Path, root: Path) -> None:
    """Sync directory entries through root on POSIX.

    Windows has no portable directory fsync; file fsync and closed handles
    are provided, without a power-loss durability guarantee.
    """
    if os.name == "nt":
        return
    if directory != root and root not in directory.parents:
        raise ArchiveError("directory sync path escapes root", "INVALID_REFERENCE")
    current = directory
    while True:
        try:
            fd = os.open(current, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError as exc:
            raise ArchiveError(f"directory synchronization failed: {exc}", "PUBLISH_FAILURE") from exc
        if current == root:
            break
        current = current.parent



class EvidenceArchive:
    """Content-addressable immutable archive rooted at a directory.

    All operations are project-scoped: a project id is hashed into a digest
    namespace and every canonical reference embeds that digest, so cross-
    project reads are structurally rejected. Publication is atomic and never
    overwrites — a valid existing object is reused, a corrupted one is
    rejected with ``HASH_MISMATCH`` and left untouched. The archive never
    reads or rewrites the live source; it only stores the bytes captured
    during the single import observation pass.
    """

    def __init__(self, root) -> None:
        self.root = Path(root).resolve()

    # -- identity and references -------------------------------------------

    def project_digest(self, project_id: str) -> str:
        """Namespace digest for a project id (§7)."""

        if not isinstance(project_id, str) or not project_id.strip():
            raise ArchiveError(
                "project_id must be a non-empty string", "INVALID_REFERENCE"
            )
        return hashlib.sha256(project_id.strip().encode("utf-8")).hexdigest()

    def reference_for(self, project_id: str, digest: str) -> str:
        """Canonical reference for a blob digest within a project (§7)."""

        if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
            raise ArchiveError(
                f"invalid SHA-256 digest: {digest!r}", "INVALID_REFERENCE"
            )
        project = self.project_digest(project_id)
        return f"v1/{project}/sha256/{digest[:2]}/{digest}"

    def path_for(self, project_id: str, digest: str) -> Path:
        """Filesystem path of the blob for a project + digest."""

        return self._path_from_reference(self.reference_for(project_id, digest))

    def object_path(self, reference: str, *, project_id: str) -> Path:
        """Validate a reference belongs to the project and return its path.

        Performs no I/O on the blob itself; used by recovery and
        reconciliation to locate an object before reading it.
        """

        self._validate_reference(project_id, reference)
        return self._path_from_reference(reference)

    def _path_from_reference(self, reference: str) -> Path:
        """Resolve a canonical reference to a path contained under root."""

        match = _REFERENCE.fullmatch(reference)
        if match is None:
            raise ArchiveError(
                f"invalid archive reference: {reference!r}",
                "INVALID_REFERENCE",
            )
        _project, prefix, digest = match.groups()
        if prefix != digest[:2]:
            raise ArchiveError(
                "archive reference prefix does not match digest",
                "INVALID_REFERENCE",
            )
        path = self.root / "v1" / _project / "sha256" / prefix / digest
        return self._assert_within_root(path)

    def _assert_within_root(self, path: Path) -> Path:
        """Reject any path that resolves outside the archive root.

        Defends against obvious symlink escapes (§7). Resolution is
        non-strict so not-yet-created publication paths are permitted.
        """

        try:
            current = path
            while current != self.root:
                if current.is_symlink():
                    raise ArchiveError("symlink inside archive namespace", "INVALID_REFERENCE")
                if current.parent == current:
                    raise ArchiveError("path outside archive namespace", "INVALID_REFERENCE")
                current = current.parent
            resolved = path.resolve()
            root_resolved = self.root.resolve()
            if resolved != path.absolute():
                raise ArchiveError("archive path redirects through a link or junction", "INVALID_REFERENCE")
        except (OSError, RuntimeError) as exc:
            raise ArchiveError(f"cannot resolve archive path: {exc}", "INVALID_REFERENCE") from exc
        try:
            resolved.relative_to(root_resolved)
        except ValueError as exc:
            raise ArchiveError(
                f"archive path escapes the archive root: {path}",
                "INVALID_REFERENCE",
            ) from exc
        return path

    def _validate_reference(self, project_id: str, reference: str) -> str:
        """Validate that ``reference`` belongs to ``project_id``; return it."""

        if not isinstance(reference, str):
            raise ArchiveError(
                f"archive reference must be a string: {reference!r}",
                "INVALID_REFERENCE",
            )
        match = _REFERENCE.fullmatch(reference)
        if match is None:
            raise ArchiveError(
                f"invalid archive reference: {reference!r}",
                "INVALID_REFERENCE",
            )
        embedded_project, _prefix, _digest = match.groups()
        if embedded_project != self.project_digest(project_id):
            raise ArchiveError(
                "archive reference does not belong to this project",
                "INVALID_REFERENCE",
            )
        return reference

    # -- capture and publication (§9A, §9C) ---------------------------------

    def begin_capture(self, *, project_id: str) -> StagedCapture:
        """Create a unique staging file for one source's raw bytes (§9A.1).

        Staging files live under ``<root>/v1/<project_digest>/.staging`` and are removed once the
        capture is published or discarded. Temporary directories may remain.
        """

        staging_dir = self._assert_within_root(self.root / "v1" / self.project_digest(project_id) / ".staging")
        try:
            staging_dir.mkdir(parents=True, exist_ok=True)
            handle_fd, temp_path = tempfile.mkstemp(
                prefix="capture-", suffix=".tmp", dir=str(staging_dir)
            )
        except OSError as exc:
            raise ArchiveError(
                f"cannot create staging file under {staging_dir}: {exc}",
                "STAGING_FAILURE",
            ) from exc
        try:
            handle = os.fdopen(handle_fd, "wb")
        except OSError as exc:
            try:
                os.close(handle_fd)
                Path(temp_path).unlink(missing_ok=True)
            except OSError as cleanup_error:
                exc.add_note(f"staging allocation cleanup failed: {cleanup_error}")
            raise ArchiveError(f"cannot open staging handle: {exc}", "STAGING_FAILURE") from exc
        path = Path(temp_path)
        return StagedCapture(
            path, handle, sync_root=self.root,
            ownership=(self.root, self.project_digest(project_id), path),
        )

    def publish(self, capture: StagedCapture, *, project_id: str) -> ArchivedObject:
        """Publish and remove owned staging; preserve primary error on cleanup failure."""
        # Validate before entering the cleanup boundary: foreign captures must
        # remain untouched, including their open handles and staging names.
        project = self.project_digest(project_id)
        if (not isinstance(capture, StagedCapture)
                or capture._ownership != (self.root, project, capture.path)
                or capture.path.parent != self.root / "v1" / project / ".staging"):
            raise ArchiveError(
                "capture does not belong to this archive root and project",
                "INVALID_REFERENCE",
            )
        self._assert_within_root(capture.path)
        try:
            obj = self._publish(capture, project_id=project_id)
        except BaseException as primary:
            try:
                capture.discard()
            except Exception as cleanup_error:
                primary.add_note(f"staging cleanup failed: {cleanup_error}")
            raise
        capture.discard()
        return obj

    def _publish(
        self, capture: StagedCapture, *, project_id: str
    ) -> ArchivedObject:
        """Atomically publish a sealed capture into the object store (§9C).

        Seals the staging file (flush + fsync + close on Windows before
        linking), derives the content digest from the sealed bytes, verifies
        the byte size, then hard-links staging into the canonical final path.
        An existing valid object is reused; a corrupted existing object is
        rejected with ``HASH_MISMATCH`` and never overwritten or deleted.
        ``os.replace`` is never used as an overwrite fallback.
        """

        if capture._discarded:
            raise ArchiveError(
                "capture was discarded before publication", "PUBLISH_FAILURE"
            )
        digest, actual_size = capture.verify()

        reference = self.reference_for(project_id, digest)
        final_path = self._path_from_reference(reference)
        directory = final_path.parent

        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ArchiveError(
                f"cannot create object directory {directory}: {exc}",
                "PUBLISH_FAILURE",
            ) from exc

        try:
            try:
                os.link(capture.path, final_path)
            except FileExistsError:
                pass
            self._verify_existing_object(final_path, digest, actual_size)
            _sync_directories(directory, self.root)
        except OSError as exc:
            raise ArchiveError(
                f"cannot hard-link publish object to {final_path}: {exc}",
                "PUBLISH_FAILURE",
            ) from exc

        return ArchivedObject(
            digest=digest,
            size=actual_size,
            reference=reference,
            path=final_path,
        )

    def _verify_existing_object(
        self, path: Path, expected_digest: str, expected_size: int
    ) -> None:
        """Confirm an existing blob is intact; reject corruption, never fix."""

        if not path.is_file():
            raise ArchiveError("archive object is not a regular file", "UNREADABLE")
        try:
            actual_size = path.stat().st_size
        except OSError as exc:
            raise ArchiveError(
                f"existing object is unreadable: {path}: {exc}",
                "HASH_MISMATCH",
            ) from exc
        if actual_size != expected_size:
            raise ArchiveError(
                f"existing object size mismatch for {path.name}: "
                f"expected {expected_size}, found {actual_size}",
                "HASH_MISMATCH",
            )
        try:
            actual_digest = _hash_file(path)
        except OSError as exc:
            raise ArchiveError(f"object verification failed: {exc}", "UNREADABLE") from exc
        if actual_digest != expected_digest:
            raise ArchiveError(
                f"existing object is corrupted: {path.name} "
                f"expected {expected_digest}, found {actual_digest}",
                "HASH_MISMATCH",
            )

    # -- retrieval ----------------------------------------------------------

    def read_object(self, reference: str, *, project_id: str) -> ArchivedObject:
        """Retrieve a published object's metadata after integrity verification.

        Raises INVALID_REFERENCE for malformed or cross-project references,
        NOT_FOUND when the blob is absent, UNREADABLE for non-regular or
        unreadable files, and HASH_MISMATCH when the bytes are corrupted.
        """

        self._validate_reference(project_id, reference)
        path = self._path_from_reference(reference)
        if not path.exists():
            raise ArchiveError(
                f"archived object not found: {reference}", "NOT_FOUND"
            )
        if not path.is_file():
            raise ArchiveError(
                f"archived object is not a regular file: {reference}",
                "UNREADABLE",
            )
        try:
            size = path.stat().st_size
        except OSError as exc:
            raise ArchiveError(
                f"archived object is unreadable: {reference}: {exc}",
                "UNREADABLE",
            ) from exc
        expected_digest = _REFERENCE.fullmatch(reference).group(3)
        try:
            actual_digest = _hash_file(path)
        except OSError as exc:
            raise ArchiveError(
                f"archived object is unreadable: {reference}: {exc}",
                "UNREADABLE",
            ) from exc
        if actual_digest != expected_digest:
            raise ArchiveError(
                f"archived object is corrupted: {reference} "
                f"expected {expected_digest}, found {actual_digest}",
                "HASH_MISMATCH",
            )
        return ArchivedObject(
            digest=expected_digest,
            size=size,
            reference=reference,
            path=path,
        )

    def read_bytes(self, reference: str, *, project_id: str) -> bytes:
        """Retrieve the exact original bytes of a published object."""

        obj = self.read_object(reference, project_id=project_id)
        try:
            with obj.path.open("rb") as handle:
                data = handle.read()
                if _hash_bytes(data) != obj.digest or len(data) != obj.size:
                    raise ArchiveError("archived bytes changed during retrieval", "HASH_MISMATCH")
                return data
        except OSError as exc:
            raise ArchiveError(
                f"archived bytes are unreadable: {reference}: {exc}",
                "UNREADABLE",
            ) from exc


# ---------------------------------------------------------------------------
# Recovery (§9E) and read-only reconciliation (§10)
# ---------------------------------------------------------------------------
#
# These module-level functions live here (rather than in relate_adapter) so
# the archive module stays self-contained: relate_adapter imports ArchiveError
# from this module, so importing anything back would create a circular import.

_RECOVERY_REVISION_QUERY = """
MATCH (s:CFSourceRevision {project_id: $project_id, revision_id: $revision_id})
RETURN s.revision_id AS revision_id,
       s.sha256 AS sha256,
       s.archive_ref AS archive_ref,
       s.archive_size AS archive_size
"""

_RECONCILE_REVISIONS_QUERY = """
MATCH (s:CFSourceRevision {project_id: $project_id})
RETURN s.revision_id AS revision_id,
       s.sha256 AS sha256,
       s.archive_ref AS archive_ref,
       s.archive_size AS archive_size
"""

# Report buckets, in the deterministic order used for sorting and repr.
_REPORT_LISTS = (
    "verified",
    "missing",
    "corrupted",
    "unreadable",
    "invalid_metadata",
    "unarchived",
    "unreferenced",
    "stale_staging",
    "unexpected",
)


@dataclass
class ReconciliationReport:
    """Deterministic read-only reconciliation outcome (§10).

    Every list is project-scoped and sorted lexicographically so the report is
    reproducible across runs. ``query_error`` is populated when the graph
    metadata query fails; in that case objects are deliberately NOT classified
    as unreferenced — the report surfaces the failure instead of guessing.
    """

    project_id: str
    verified: list = field(default_factory=list)
    missing: list = field(default_factory=list)
    corrupted: list = field(default_factory=list)
    unreadable: list = field(default_factory=list)
    invalid_metadata: list = field(default_factory=list)
    unarchived: list = field(default_factory=list)
    unreferenced: list = field(default_factory=list)
    stale_staging: list = field(default_factory=list)
    unexpected: list = field(default_factory=list)
    query_error: Optional[str] = None

    @property
    def intact(self) -> bool:
        """True when no data-integrity problem was found.

        Legacy un-archived revisions are explicitly permitted (§8) and never
        affect this flag. Orphaned blobs, stale staging files and unexpected
        entries are reported for cleanliness but do not imply data loss.
        """

        return self.query_error is None and not (
            self.missing
            or self.corrupted
            or self.unreadable
            or self.invalid_metadata
        )


def _cell(row, key):
    """Read one column from a Relate result row, tolerating a missing key."""

    getter = getattr(row, "get", None)
    if getter is not None:
        return getter(key)
    try:
        return row[key]
    except (KeyError, IndexError, TypeError):
        return None


def _rel_path(root: Path, path: Path) -> str:
    """POSIX-style path of ``path`` relative to the archive root."""

    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _is_hex_prefix(name: str) -> bool:
    return len(name) == 2 and all(c in "0123456789abcdef" for c in name)


def read_archived_source(db, archive, *, project_id, revision_id) -> bytes:
    """Recover the exact original bytes of one archived source revision (§9E).

    Uses a fixed parameterized query scoped by both ``project_id`` and
    ``revision_id`` and requires exactly one matching revision. Validates the
    stored archive metadata, derives the canonical expected reference from the
    recorded digest, reads the archived bytes and independently verifies their
    size and SHA-256. Returns only the exact verified bytes; the live source is
    never consulted or substituted.
    """

    project_id = project_id.strip()
    rows = db.execute(
        _RECOVERY_REVISION_QUERY,
        {"project_id": project_id, "revision_id": revision_id},
    ).fetchall()

    if len(rows) != 1:
        raise ArchiveError(
            f"expected exactly one source revision {revision_id!r} in project "
            f"{project_id!r}; matched {len(rows)}",
            "NOT_FOUND",
        )

    row = rows[0]
    ref = _cell(row, "archive_ref")
    size = _cell(row, "archive_size")
    sha256 = _cell(row, "sha256")

    if ref is None and size is None:
        raise ArchiveError(
            f"source revision {revision_id!r} is not archived (legacy)",
            "UNARCHIVED",
        )
    if ((ref is None) != (size is None) or not isinstance(ref, str)
            or type(size) is not int or size < 0):
        raise ArchiveError(
            f"source revision {revision_id!r} carries inconsistent archive "
            f"metadata (archive_ref={ref!r}, archive_size={size!r})",
            "INVALID_REFERENCE",
        )

    # Validate the stored reference is canonical and belongs to this project,
    # then confirm it matches the reference derived from the recorded digest.
    path = archive.object_path(ref, project_id=project_id)
    expected_ref = archive.reference_for(project_id, sha256)
    if ref != expected_ref:
        raise ArchiveError(
            f"stored archive_ref {ref!r} does not match the canonical "
            f"reference {expected_ref!r} for revision {revision_id!r}",
            "INVALID_REFERENCE",
        )

    if not path.exists():
        raise ArchiveError(f"archived object is missing: {ref}", "MISSING")
    if not path.is_file():
        raise ArchiveError(
            f"archived object is not a regular file: {ref}", "UNREADABLE"
        )
    try:
        with path.open("rb") as handle:
            data = handle.read()
    except OSError as exc:
        raise ArchiveError(
            f"archived bytes are unreadable: {ref}: {exc}", "UNREADABLE"
        ) from exc

    if len(data) != size:
        raise ArchiveError(
            f"archived size mismatch for revision {revision_id!r}: "
            f"expected {size}, recovered {len(data)}",
            "HASH_MISMATCH",
        )
    if _hash_bytes(data) != sha256:
        raise ArchiveError(
            f"archived digest mismatch for revision {revision_id!r}: "
            f"expected {sha256}",
            "HASH_MISMATCH",
        )
    return data


def _classify_revision_row(row, archive, project_id, referenced, report):
    """Classify one CFSourceRevision row into the report buckets."""

    revision_id = _cell(row, "revision_id")
    ref = _cell(row, "archive_ref")
    size = _cell(row, "archive_size")
    sha256 = _cell(row, "sha256")

    if ref is None and size is None:
        report.unarchived.append(revision_id)
        return
    if ((ref is None) != (size is None) or not isinstance(ref, str)
            or type(size) is not int or size < 0):
        report.invalid_metadata.append(revision_id)
        return

    try:
        path = archive.object_path(ref, project_id=project_id)
        expected_ref = archive.reference_for(project_id, sha256)
    except ArchiveError:
        report.invalid_metadata.append(revision_id)
        return
    if ref != expected_ref:
        report.invalid_metadata.append(revision_id)
        return

    referenced[ref] = revision_id

    if not path.exists():
        report.missing.append(revision_id)
        return
    if not path.is_file():
        report.unreadable.append(revision_id)
        return
    try:
        data = path.read_bytes()
    except OSError:
        report.unreadable.append(revision_id)
        return

    embedded = _REFERENCE.fullmatch(ref).group(3)
    if _hash_bytes(data) != embedded:
        report.corrupted.append(revision_id)
    elif len(data) != size:
        report.invalid_metadata.append(revision_id)
    else:
        report.verified.append(revision_id)


def _scan_archive_filesystem(archive, project_id, referenced, report):
    """Scan this project's namespace for blobs and stray staging entries.

    Read-only: never creates, modifies or removes anything. Blobs already
    referenced by a revision are skipped (they were classified above); any
    other well-formed blob in the project namespace is reported as
    unreferenced.
    """

    root = archive.root
    project_ns = root / "v1" / archive.project_digest(project_id)
    try:
        archive._assert_within_root(project_ns)
    except ArchiveError:
        report.unexpected.append(_rel_path(root, project_ns))
        return
    staging_dir = project_ns / ".staging"
    try:
        archive._assert_within_root(staging_dir)
    except ArchiveError:
        report.unexpected.append(_rel_path(root, staging_dir))
        staging_dir = None
    if staging_dir is not None and staging_dir.is_dir():
        for entry in staging_dir.iterdir():
            report.stale_staging.append(_rel_path(root, entry))

    if not project_ns.is_dir():
        return
    for entry in project_ns.iterdir():
        if entry.name in ("sha256", ".staging"):
            continue
        report.unexpected.append(_rel_path(root, entry))

    sha_dir = project_ns / "sha256"
    try:
        archive._assert_within_root(sha_dir)
    except ArchiveError:
        report.unexpected.append(_rel_path(root, sha_dir))
        return
    if sha_dir.is_symlink():
        report.unexpected.append(_rel_path(root, sha_dir))
        return
    if not sha_dir.is_dir():
        return
    for prefix_dir in sha_dir.iterdir():
        try:
            archive._assert_within_root(prefix_dir)
        except ArchiveError:
            report.unexpected.append(_rel_path(root, prefix_dir))
            continue
        if prefix_dir.is_symlink() or not prefix_dir.is_dir() or not _is_hex_prefix(prefix_dir.name):
            report.unexpected.append(_rel_path(root, prefix_dir))
            continue
        for blob in prefix_dir.iterdir():
            if blob.is_symlink() or not blob.is_file() or not _SHA256.fullmatch(blob.name) or blob.name[:2] != prefix_dir.name:
                report.unexpected.append(_rel_path(root, blob))
                continue
            reference = (
                f"v1/{archive.project_digest(project_id)}"
                f"/sha256/{prefix_dir.name}/{blob.name}"
            )
            if reference not in referenced:
                report.unreferenced.append(reference)


def reconcile_archive(db, archive, *, project_id):
    """Produce a deterministic read-only reconciliation report (§10).

    Cross-references the project's CFSourceRevision metadata against the
    archive filesystem and classifies every revision and blob into:
    verified, missing, corrupted, unreadable, invalid_metadata,
    legacy_unarchived (reported under ``unarchived``), unreferenced,
    stale_staging and unexpected. Performs no mutation. If the graph
    metadata query fails, the failure is reported via ``query_error`` and
    objects are NOT classified as unreferenced.
    """

    project_id = project_id.strip()
    report = ReconciliationReport(project_id=project_id)

    try:
        rows = db.execute(
            _RECONCILE_REVISIONS_QUERY, {"project_id": project_id}
        ).fetchall()
    except Exception as exc:  # graph backend failure — report, don't guess
        report.query_error = f"graph metadata query failed: {exc}"
        return report

    referenced = {}
    for row in rows:
        _classify_revision_row(row, archive, project_id, referenced, report)

    _scan_archive_filesystem(archive, project_id, referenced, report)

    for name in _REPORT_LISTS:
        getattr(report, name).sort()
    return report
