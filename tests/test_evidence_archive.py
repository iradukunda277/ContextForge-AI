"""CF-004R-ARCH acceptance tests for the immutable evidence archive.

Phase 1 (RED): the archive interface did not exist yet, so these tests
failed before any production implementation was written. Phase 3 extends
them into the full acceptance-test oracle for the §13 scenarios.
"""

import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import relate

from src.evidence_archive import (
    ArchiveError,
    EvidenceArchive,
    StagedCapture,
    read_archived_source,
    reconcile_archive,
)
from src.relate_adapter import ImportValidationError, import_graph


class _DatabaseSentinel:
    """Stands in for a database and fails on any attribute access or
    assignment, proving an invalid batch never reaches the database."""

    def __getattr__(self, name):
        raise AssertionError(f"unexpected database attribute access: {name}")

    def __setattr__(self, name, value):
        raise AssertionError(f"unexpected database attribute assignment: {name}")


class ArchiveBackedImportTest(unittest.TestCase):
    """Isolated source dir, archive dir and Relate database per test."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source_root = self.root / "source"
        self.archive_root = self.root / "archive"
        self.source_root.mkdir()
        self.archive_root.mkdir()
        self.db_path = self.root / "demo.rl"

    def connect(self, **kwargs):
        db = relate.connect(str(self.db_path), **kwargs)
        self.addCleanup(db.close)
        return db

    def payload(self):
        return {
            "nodes": [
                {
                    "id": "n1",
                    "label": "four.txt",
                    "source_file": "four.txt",
                    "source_location": "L1",
                }
            ],
            "links": [],
        }

    def two_source_payload(self):
        return {
            "nodes": [
                {
                    "id": "a",
                    "label": "a.txt",
                    "source_file": "a.txt",
                    "source_location": "L1",
                },
                {
                    "id": "b",
                    "label": "b.txt",
                    "source_file": "b.txt",
                    "source_location": "L1",
                },
            ],
            "links": [],
        }

    def revision_ids(self, db, project_id="demo"):
        rows = db.execute(
            "MATCH (s:CFSourceRevision {project_id: $project_id}) "
            "RETURN s.revision_id AS revision_id ORDER BY revision_id",
            {"project_id": project_id},
        ).fetchall()
        return [row["revision_id"] for row in rows]

    def blob_paths(self):
        return sorted(
            path
            for path in (self.archive_root / "v1").rglob("*")
            if path.is_file()
        )

    def staging_files(self):
        staging = self.archive_root / "staging"
        if not staging.exists():
            return []
        return sorted(path for path in staging.rglob("*") if path.is_file())

    def revision_metadata(self, db, source_file, project_id="demo"):
        rows = db.execute(
            "MATCH (s:CFSourceRevision {project_id: $project_id, "
            "source_file: $source_file}) "
            "RETURN s.revision_id AS revision_id, s.archive_ref AS archive_ref, "
            "s.archive_size AS archive_size",
            {"project_id": project_id, "source_file": source_file},
        ).fetchall()
        self.assertEqual(len(rows), 1, f"expected one revision for {source_file!r}")
        return rows[0]

    def revision_rows(self, db, source_file, project_id="demo"):
        return db.execute(
            "MATCH (s:CFSourceRevision {project_id: $project_id, "
            "source_file: $source_file}) "
            "RETURN s.revision_id AS revision_id, s.archive_ref AS archive_ref, "
            "s.archive_size AS archive_size",
            {"project_id": project_id, "source_file": source_file},
        ).fetchall()

    def link_payload(self, bad_locator=None):
        links = [
            {
                "id": "e1",
                "source": "n1",
                "target": "n2",
                "source_location": "L1",
                "target_location": "L2",
            }
        ]
        if bad_locator is not None:
            links.append(
                {
                    "id": "e2",
                    "source": "n1",
                    "target": "n2",
                    "source_location": "L1",
                    "target_location": bad_locator,
                }
            )
        return {
            "nodes": [
                {
                    "id": "n1",
                    "label": "four.txt",
                    "source_file": "four.txt",
                    "source_location": "L1",
                },
                {
                    "id": "n2",
                    "label": "four.txt",
                    "source_file": "four.txt",
                    "source_location": "L2",
                },
            ],
            "links": links,
        }

    def test_utf8_lf_and_crlf_bytes_preserved_exactly(self):
        # Scenario 1 — UTF-8 multi-byte text with LF and CRLF line endings
        # must round-trip byte-for-byte through the archive.
        lf = "café\nnaïve 中文\n".encode("utf-8")
        crlf = "alpha\r\nbeta\r\n".encode("utf-8")
        (self.source_root / "lf.txt").write_bytes(lf)
        (self.source_root / "crlf.txt").write_bytes(crlf)

        db = self.connect()
        archive = EvidenceArchive(self.archive_root)
        import_graph(
            db,
            {
                "nodes": [
                    {
                        "id": "a",
                        "label": "lf.txt",
                        "source_file": "lf.txt",
                        "source_location": "L1",
                    },
                    {
                        "id": "b",
                        "label": "crlf.txt",
                        "source_file": "crlf.txt",
                        "source_location": "L1",
                    },
                ],
                "links": [],
            },
            project_id="demo",
            snapshot_id="s1",
            source_root=self.source_root,
            archive=archive,
        )

        for name, expected in (("lf.txt", lf), ("crlf.txt", crlf)):
            meta = self.revision_metadata(db, name)
            self.assertEqual(meta["archive_size"], len(expected))
            recovered = read_archived_source(
                db, archive, project_id="demo", revision_id=meta["revision_id"]
            )
            self.assertEqual(recovered, expected)

        self.assertEqual(len(self.blob_paths()), 2)

    def test_distinct_paths_identical_content_share_blob_and_revisions(self):
        # Scenario 4 — identical content under two paths must share one
        # blob while keeping two distinct, individually addressable
        # source-revision identities.
        content = b"shared\ncontent\n"
        (self.source_root / "a.txt").write_bytes(content)
        (self.source_root / "b.txt").write_bytes(content)

        db = self.connect()
        archive = EvidenceArchive(self.archive_root)
        import_graph(
            db,
            self.two_source_payload(),
            project_id="demo",
            snapshot_id="s1",
            source_root=self.source_root,
            archive=archive,
        )

        self.assertEqual(len(self.blob_paths()), 1)
        meta_a = self.revision_metadata(db, "a.txt")
        meta_b = self.revision_metadata(db, "b.txt")
        self.assertNotEqual(meta_a["revision_id"], meta_b["revision_id"])
        self.assertEqual(meta_a["archive_ref"], meta_b["archive_ref"])

        digest = hashlib.sha256(content).hexdigest()
        self.assertEqual(
            meta_a["archive_ref"], archive.reference_for("demo", digest)
        )
        for meta in (meta_a, meta_b):
            self.assertEqual(
                read_archived_source(
                    db, archive, project_id="demo",
                    revision_id=meta["revision_id"],
                ),
                content,
            )

    def test_identical_content_separate_projects_isolated(self):
        # Scenario 5 — identical content imported into two projects must
        # remain isolated: separate namespaces, no cross-project reads.
        content = b"shared\ncontent\n"
        (self.source_root / "a.txt").write_bytes(content)
        (self.source_root / "b.txt").write_bytes(content)

        db = self.connect()
        archive = EvidenceArchive(self.archive_root)
        for project_id in ("demo", "other"):
            import_graph(
                db,
                self.two_source_payload(),
                project_id=project_id,
                snapshot_id="s1",
                source_root=self.source_root,
                archive=archive,
            )

        digest_demo = archive.project_digest("demo")
        digest_other = archive.project_digest("other")
        self.assertNotEqual(digest_demo, digest_other)

        blobs = self.blob_paths()
        self.assertEqual(len(blobs), 2)
        digest_dirs = {path.relative_to(self.archive_root / "v1").parts[0]
                       for path in blobs}
        self.assertEqual(digest_dirs, {digest_demo, digest_other})

        meta_demo = self.revision_metadata(db, "a.txt", project_id="demo")
        meta_other = self.revision_metadata(db, "a.txt", project_id="other")
        self.assertNotEqual(meta_demo["archive_ref"], meta_other["archive_ref"])
        self.assertIn(digest_demo, meta_demo["archive_ref"])
        self.assertIn(digest_other, meta_other["archive_ref"])

        # Each project recovers its own copy.
        for project_id, meta in (("demo", meta_demo), ("other", meta_other)):
            self.assertEqual(
                read_archived_source(
                    db, archive, project_id=project_id,
                    revision_id=meta["revision_id"],
                ),
                content,
            )

        # A demo reference must never resolve inside the other project.
        with self.assertRaises(ArchiveError) as ctx:
            archive.object_path(meta_demo["archive_ref"], project_id="other")
        self.assertEqual(ctx.exception.code, "INVALID_REFERENCE")

    def test_modified_content_new_blob_preserves_previous(self):
        # Scenario 6 — modifying a source produces a new revision and a
        # new blob; the previous blob and revision stay intact.
        first = b"version one\nlines\n"
        second = b"version two\nlines\n"
        (self.source_root / "four.txt").write_bytes(first)

        db = self.connect()
        archive = EvidenceArchive(self.archive_root)
        import_graph(
            db,
            self.payload(),
            project_id="demo",
            snapshot_id="s1",
            source_root=self.source_root,
            archive=archive,
        )
        meta_first = self.revision_metadata(db, "four.txt")

        (self.source_root / "four.txt").write_bytes(second)
        import_graph(
            db,
            self.payload(),
            project_id="demo",
            snapshot_id="s2",
            source_root=self.source_root,
            archive=archive,
        )
        # The re-import adds a second revision for this path; the first
        # revision must remain individually addressable.
        rows = self.revision_rows(db, "four.txt")
        self.assertEqual(len(rows), 2)
        meta_second = next(
            row for row in rows
            if row["revision_id"] != meta_first["revision_id"]
        )

        self.assertNotEqual(
            meta_first["revision_id"], meta_second["revision_id"]
        )
        self.assertNotEqual(
            meta_first["archive_ref"], meta_second["archive_ref"]
        )

        blobs = self.blob_paths()
        self.assertEqual(len(blobs), 2)
        self.assertEqual(
            {path.read_bytes() for path in blobs}, {first, second}
        )

        # Both revisions still recover their own original bytes.
        self.assertEqual(
            read_archived_source(
                db, archive, project_id="demo",
                revision_id=meta_first["revision_id"],
            ),
            first,
        )
        self.assertEqual(
            read_archived_source(
                db, archive, project_id="demo",
                revision_id=meta_second["revision_id"],
            ),
            second,
        )

    def test_original_bytes_recoverable_after_source_modification_and_deletion(self):
        original = "alpha\nbeta\ngamma\n".encode("utf-8")
        (self.source_root / "four.txt").write_bytes(original)

        db = self.connect()
        archive = EvidenceArchive(self.archive_root)
        import_graph(
            db,
            self.payload(),
            project_id="demo",
            snapshot_id="s1",
            source_root=self.source_root,
            archive=archive,
        )
        revision_id = self.revision_ids(db)[0]
        db.close()

        # Modify the live source; the archive must still hold the original.
        (self.source_root / "four.txt").write_bytes(b"tampered\n")
        with relate.connect(str(self.db_path), read_only=True) as reopened:
            self.assertEqual(
                read_archived_source(
                    reopened, archive, project_id="demo", revision_id=revision_id
                ),
                original,
            )

        # Delete the live source; the archive must still hold the original.
        (self.source_root / "four.txt").unlink()
        with relate.connect(str(self.db_path), read_only=True) as reopened:
            self.assertEqual(
                read_archived_source(
                    reopened, archive, project_id="demo", revision_id=revision_id
                ),
                original,
            )

    def test_identical_content_reuses_one_blob(self):
        content = b"one\nTwo\n"
        (self.source_root / "a.txt").write_bytes(content)
        (self.source_root / "b.txt").write_bytes(content)

        db = self.connect()
        archive = EvidenceArchive(self.archive_root)
        import_graph(
            db,
            self.two_source_payload(),
            project_id="demo",
            snapshot_id="s1",
            source_root=self.source_root,
            archive=archive,
        )

        self.assertEqual(len(self.blob_paths()), 1)
        self.assertEqual(len(self.revision_ids(db)), 2)

    def test_corrupted_existing_object_rejected_without_overwrite(self):
        content = b"alpha\nbeta\n"
        (self.source_root / "four.txt").write_bytes(content)

        db = self.connect()
        archive = EvidenceArchive(self.archive_root)
        import_graph(
            db,
            self.payload(),
            project_id="demo",
            snapshot_id="s1",
            source_root=self.source_root,
            archive=archive,
        )
        db.close()

        blobs = self.blob_paths()
        self.assertEqual(len(blobs), 1)
        blob = blobs[0]
        tampered = bytearray(blob.read_bytes())
        tampered[0] ^= 0xFF
        blob.write_bytes(bytes(tampered))

        db = self.connect()
        with self.assertRaises(ArchiveError) as ctx:
            import_graph(
                db,
                self.payload(),
                project_id="demo",
                snapshot_id="s2",
                source_root=self.source_root,
                archive=EvidenceArchive(self.archive_root),
            )
        self.assertEqual(ctx.exception.code, "HASH_MISMATCH")
        db.close()

        # The corrupted object must not have been overwritten or deleted.
        self.assertEqual(blob.read_bytes(), bytes(tampered))

    def test_live_source_modified_between_capture_and_publication(self):
        # Scenario 7 — each source is opened exactly once per import, and a
        # live-file change after capture but before publication must not
        # affect the archived bytes: publication links the sealed staging
        # copy, never the live source.
        content = b"original\nbytes\n"
        (self.source_root / "four.txt").write_bytes(content)

        db = self.connect()
        archive = EvidenceArchive(self.archive_root)

        real_open = Path.open
        opened = []

        def counting_open(path, *args, **kwargs):
            mode = args[0] if args else kwargs.get("mode", "r")
            if mode in ("r", "rb", None) and (
                path == self.source_root
                or self.source_root in path.parents
            ):
                opened.append(path.name)
            return real_open(path, *args, **kwargs)

        real_publish = EvidenceArchive.publish

        def publish_after_live_modification(self_, capture, *, project_id):
            # The capture is already sealed here; change the live source
            # now, before publication, to prove publication uses the
            # staging copy instead of reopening the live file.
            (self.source_root / "four.txt").write_bytes(
                b"tampered\nbetween capture and publish\n"
            )
            return real_publish(self_, capture, project_id=project_id)

        with mock.patch.object(Path, "open", new=counting_open):
            with mock.patch.object(
                EvidenceArchive, "publish", new=publish_after_live_modification
            ):
                import_graph(
                    db,
                    self.payload(),
                    project_id="demo",
                    snapshot_id="s1",
                    source_root=self.source_root,
                    archive=archive,
                )

        self.assertEqual(opened.count("four.txt"), 1)
        # The live file really did change during the import.
        self.assertNotEqual(
            (self.source_root / "four.txt").read_bytes(), content
        )

        meta = self.revision_metadata(db, "four.txt")
        db.close()
        with relate.connect(str(self.db_path), read_only=True) as reopened:
            self.assertEqual(
                read_archived_source(
                    reopened, archive, project_id="demo",
                    revision_id=meta["revision_id"],
                ),
                content,
            )

    def test_invalid_late_locator_publishes_nothing_and_queries_nothing(self):
        # Scenario 8 — a locator that only fails late in the payload must
        # reject the whole batch before any publication or database work.
        (self.source_root / "four.txt").write_bytes(b"alpha\nbeta\n")

        db = self.connect()
        archive = EvidenceArchive(self.archive_root)

        with mock.patch.object(db, "execute", wraps=db.execute) as spy:
            with self.assertRaises(ImportValidationError):
                import_graph(
                    db,
                    self.link_payload(bad_locator="L99999"),
                    project_id="demo",
                    snapshot_id="s1",
                    source_root=self.source_root,
                    archive=archive,
                )
            spy.assert_not_called()

        self.assertEqual(self.blob_paths(), [])
        self.assertEqual(self.staging_files(), [])
        rows = db.execute(
            "MATCH (s:CFSourceRevision) RETURN s.revision_id AS revision_id"
        ).fetchall()
        self.assertEqual(rows, [])

    def test_invalid_expected_or_declared_hashes_reject_entire_batch(self):
        # Scenario 9 — a bad expected hash, a bad declared hash, or a
        # malformed hash rejects the entire batch with no side effects.
        content = b"alpha\nbeta\n"
        (self.source_root / "four.txt").write_bytes(content)
        bad = "0" * 64

        cases = [
            ("mismatched expected hash", {"four.txt": bad}, None),
            ("mismatched declared hash", None, bad),
            ("malformed expected hash", {"four.txt": "not-a-hash"}, None),
            ("malformed declared hash", None, "zz" * 32),
        ]

        db = self.connect()
        archive = EvidenceArchive(self.archive_root)
        for label, expected_hashes, declared in cases:
            with self.subTest(label):
                payload = self.payload()
                if declared is not None:
                    payload["nodes"][0]["source_sha256"] = declared
                with mock.patch.object(db, "execute", wraps=db.execute) as spy:
                    with self.assertRaises(ImportValidationError):
                        import_graph(
                            db,
                            payload,
                            project_id="demo",
                            snapshot_id="s1",
                            source_root=self.source_root,
                            expected_hashes=expected_hashes,
                            archive=archive,
                        )
                    spy.assert_not_called()

        self.assertEqual(self.blob_paths(), [])
        self.assertEqual(self.staging_files(), [])

    def test_source_open_and_read_failures_publish_nothing(self):
        # Scenario 10 — injected source open and read failures must abort
        # the batch with a typed error, no publication, no staging residue.
        (self.source_root / "boom.txt").write_bytes(b"alpha\nbeta\n")
        payload = {
            "nodes": [
                {
                    "id": "n1",
                    "label": "boom.txt",
                    "source_file": "boom.txt",
                    "source_location": "L1",
                }
            ],
            "links": [],
        }

        db = self.connect()
        archive = EvidenceArchive(self.archive_root)
        real_open = Path.open

        def failing_open(path, *args, **kwargs):
            if path.name == "boom.txt":
                raise OSError(13, "simulated open failure")
            return real_open(path, *args, **kwargs)

        with self.subTest("source open failure"):
            with mock.patch.object(Path, "open", new=failing_open):
                with mock.patch.object(db, "execute", wraps=db.execute) as spy:
                    with self.assertRaises(ImportValidationError):
                        import_graph(
                            db,
                            payload,
                            project_id="demo",
                            snapshot_id="s1",
                            source_root=self.source_root,
                            archive=archive,
                        )
                    spy.assert_not_called()

        class ReadFailingStream:
            """Handle wrapper whose iteration raises OSError mid-read."""

            def __init__(self, handle):
                self._handle = handle

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                self._handle.close()
                return False

            def __iter__(self):
                raise OSError("simulated read failure")

        def failing_read_open(path, *args, **kwargs):
            handle = real_open(path, *args, **kwargs)
            if path.name == "boom.txt":
                return ReadFailingStream(handle)
            return handle

        with self.subTest("source read failure"):
            with mock.patch.object(Path, "open", new=failing_read_open):
                with mock.patch.object(db, "execute", wraps=db.execute) as spy:
                    with self.assertRaises(ImportValidationError):
                        import_graph(
                            db,
                            payload,
                            project_id="demo",
                            snapshot_id="s1",
                            source_root=self.source_root,
                            archive=archive,
                        )
                    spy.assert_not_called()

        self.assertEqual(self.blob_paths(), [])
        self.assertEqual(self.staging_files(), [])

    def test_staging_write_and_fsync_failures_abort_cleanly(self):
        # Scenario 11 — injected staging write and flush/fsync failures
        # must abort with typed errors and leave no residue.
        (self.source_root / "four.txt").write_bytes(b"alpha\nbeta\n")

        db = self.connect()
        archive = EvidenceArchive(self.archive_root)

        with self.subTest("staging write failure"):
            with mock.patch.object(
                StagedCapture,
                "write",
                side_effect=OSError("simulated staging write failure"),
            ):
                with mock.patch.object(db, "execute", wraps=db.execute) as spy:
                    with self.assertRaises(ImportValidationError):
                        import_graph(
                            db,
                            self.payload(),
                            project_id="demo",
                            snapshot_id="s1",
                            source_root=self.source_root,
                            archive=archive,
                        )
                    spy.assert_not_called()
            self.assertEqual(self.blob_paths(), [])
            self.assertEqual(self.staging_files(), [])

        with self.subTest("staging fsync failure"):
            def failing_fsync(fd):
                raise OSError(28, "simulated fsync failure")

            with mock.patch.object(os, "fsync", new=failing_fsync):
                with self.assertRaises(ArchiveError) as ctx:
                    import_graph(
                        db,
                        self.payload(),
                        project_id="demo",
                        snapshot_id="s1",
                        source_root=self.source_root,
                        archive=archive,
                    )
            self.assertEqual(ctx.exception.code, "STAGING_FAILURE")
            self.assertEqual(self.blob_paths(), [])
            self.assertEqual(self.staging_files(), [])
            rows = db.execute(
                "MATCH (s:CFSourceRevision) RETURN s.revision_id AS revision_id"
            ).fetchall()
            self.assertEqual(rows, [])

    def test_publication_failure_reports_typed_error_without_graph_writes(
        self,
    ):
        # Scenario 12 — an injected publication failure surfaces as a
        # typed PUBLISH_FAILURE error with no blobs and no graph writes.
        (self.source_root / "four.txt").write_bytes(b"alpha\nbeta\n")

        db = self.connect()
        archive = EvidenceArchive(self.archive_root)

        def failing_link(src, dst, *args, **kwargs):
            raise OSError(13, "simulated publication failure")

        with mock.patch.object(os, "link", new=failing_link):
            with self.assertRaises(ArchiveError) as ctx:
                import_graph(
                    db,
                    self.payload(),
                    project_id="demo",
                    snapshot_id="s1",
                    source_root=self.source_root,
                    archive=archive,
                )

        self.assertEqual(ctx.exception.code, "PUBLISH_FAILURE")
        self.assertEqual(self.blob_paths(), [])
        self.assertEqual(self.staging_files(), [])
        rows = db.execute(
            "MATCH (s:CFSourceRevision) RETURN s.revision_id AS revision_id"
        ).fetchall()
        self.assertEqual(rows, [])

    def test_second_blob_failure_preserves_first_and_blocks_commit(self):
        # Scenario 23 — failing to publish the second blob must prevent
        # the graph commit while preserving the first published object.
        first = b"aaa\ncontent\n"
        second = b"bbb\ncontent\n"
        (self.source_root / "a.txt").write_bytes(first)
        (self.source_root / "b.txt").write_bytes(second)

        db = self.connect()
        archive = EvidenceArchive(self.archive_root)
        real_link = os.link
        calls = {"count": 0}

        def flaky_link(src, dst, *args, **kwargs):
            calls["count"] += 1
            if calls["count"] == 2:
                raise OSError(13, "simulated second publication failure")
            return real_link(src, dst, *args, **kwargs)

        with mock.patch.object(os, "link", new=flaky_link):
            with self.assertRaises(ArchiveError) as ctx:
                import_graph(
                    db,
                    self.two_source_payload(),
                    project_id="demo",
                    snapshot_id="s1",
                    source_root=self.source_root,
                    archive=archive,
                )

        self.assertEqual(ctx.exception.code, "PUBLISH_FAILURE")
        blobs = self.blob_paths()
        self.assertEqual(len(blobs), 1)
        self.assertIn(blobs[0].read_bytes(), (first, second))
        self.assertEqual(self.staging_files(), [])
        rows = db.execute(
            "MATCH (s:CFSourceRevision) RETURN s.revision_id AS revision_id"
        ).fetchall()
        self.assertEqual(rows, [])

    def test_caller_transaction_rejected_by_preflight(self):
        # Scenario 24 — archive-backed mode must reject a preexisting
        # caller transaction (or disabled autocommit) and never commit,
        # roll back, or mutate the caller's work.
        (self.source_root / "four.txt").write_bytes(b"alpha\nbeta\n")

        db = self.connect()
        archive = EvidenceArchive(self.archive_root)

        # Case 1: autocommit disabled without an open transaction.
        db.autocommit = False
        with self.assertRaises(ArchiveError) as ctx:
            import_graph(
                db,
                self.payload(),
                project_id="demo",
                snapshot_id="s1",
                source_root=self.source_root,
                archive=archive,
            )
        self.assertEqual(ctx.exception.code, "PREFLIGHT_FAILURE")
        self.assertFalse(db.autocommit)
        db.autocommit = True

        # Case 2: a real caller transaction is open.
        db.autocommit = False
        db.execute(
            "CREATE (n:ProbeNode {id: $id}) SET n.value = $value",
            {"id": "p1", "value": 1},
        )
        self.assertTrue(db._transaction_open())

        with mock.patch.object(db, "execute", wraps=db.execute) as spy:
            with self.assertRaises(ArchiveError) as ctx:
                import_graph(
                    db,
                    self.payload(),
                    project_id="demo",
                    snapshot_id="s1",
                    source_root=self.source_root,
                    archive=archive,
                )
            self.assertEqual(ctx.exception.code, "PREFLIGHT_FAILURE")
            # The caller's transaction stays open and untouched.
            self.assertTrue(db._transaction_open())
            self.assertFalse(db.autocommit)

        db.rollback()
        db.close()

        # The failed import must not have committed the caller's write,
        # published any blob, or written graph state.
        with relate.connect(str(self.db_path), read_only=True) as reopened:
            rows = reopened.execute(
                "MATCH (n:ProbeNode) RETURN n.id AS id"
            ).fetchall()
            self.assertEqual(rows, [])
            revs = reopened.execute(
                "MATCH (s:CFSourceRevision) RETURN s.revision_id AS revision_id"
            ).fetchall()
            self.assertEqual(revs, [])
        self.assertEqual(self.blob_paths(), [])

    def test_missing_archived_object_returns_typed_error(self):
        # Scenario 14 — a missing archived blob must surface as a typed
        # MISSING error when recovering the source.
        content = b"alpha\nbeta\n"
        (self.source_root / "four.txt").write_bytes(content)

        db = self.connect()
        archive = EvidenceArchive(self.archive_root)
        import_graph(
            db,
            self.payload(),
            project_id="demo",
            snapshot_id="s1",
            source_root=self.source_root,
            archive=archive,
        )
        meta = self.revision_metadata(db, "four.txt")
        db.close()

        # Delete the blob from disk; the archive reference still exists in
        # the database but the object is gone.
        blobs = self.blob_paths()
        self.assertEqual(len(blobs), 1)
        blobs[0].unlink()

        with relate.connect(str(self.db_path), read_only=True) as reopened:
            with self.assertRaises(ArchiveError) as ctx:
                read_archived_source(
                    reopened, archive, project_id="demo",
                    revision_id=meta["revision_id"],
                )
            self.assertEqual(ctx.exception.code, "MISSING")

    def test_same_length_tampered_bytes_fail_hash_verification(self):
        # Scenario 15 — tampering with archived bytes while preserving
        # the file size must fail SHA-256 verification during recovery.
        content = b"original\ncontent\n"
        (self.source_root / "four.txt").write_bytes(content)

        db = self.connect()
        archive = EvidenceArchive(self.archive_root)
        import_graph(
            db,
            self.payload(),
            project_id="demo",
            snapshot_id="s1",
            source_root=self.source_root,
            archive=archive,
        )
        meta = self.revision_metadata(db, "four.txt")
        db.close()

        # Tamper with the blob bytes but keep the same length.
        blobs = self.blob_paths()
        self.assertEqual(len(blobs), 1)
        blob = blobs[0]
        original_size = blob.stat().st_size
        tampered = bytearray(blob.read_bytes())
        tampered[0] ^= 0xFF
        blob.write_bytes(bytes(tampered))
        self.assertEqual(blob.stat().st_size, original_size)

        with relate.connect(str(self.db_path), read_only=True) as reopened:
            with self.assertRaises(ArchiveError) as ctx:
                read_archived_source(
                    reopened, archive, project_id="demo",
                    revision_id=meta["revision_id"],
                )
            self.assertEqual(ctx.exception.code, "HASH_MISMATCH")

    def test_invalid_digest_foreign_reference_traversal_rejected(self):
        # Scenario 16 — invalid digests, foreign project references, and
        # path traversal attempts must be rejected with INVALID_REFERENCE.
        content = b"alpha\nbeta\n"
        (self.source_root / "four.txt").write_bytes(content)

        db = self.connect()
        archive = EvidenceArchive(self.archive_root)
        import_graph(
            db,
            self.payload(),
            project_id="demo",
            snapshot_id="s1",
            source_root=self.source_root,
            archive=archive,
        )
        db.close()

        with relate.connect(str(self.db_path), read_only=True) as reopened:
            # Case 1: malformed reference (invalid digest format).
            with self.subTest("malformed reference"):
                with self.assertRaises(ArchiveError) as ctx:
                    archive.read_object(
                        "v1/abc123/sha256/zz/def456", project_id="demo"
                    )
                self.assertEqual(ctx.exception.code, "INVALID_REFERENCE")

            # Case 2: reference from a different project (foreign digest).
            with self.subTest("foreign project reference"):
                foreign_digest = archive.project_digest("other-project")
                local_digest = hashlib.sha256(content).hexdigest()
                foreign_ref = f"v1/{foreign_digest}/sha256/{local_digest[:2]}/{local_digest}"
                with self.assertRaises(ArchiveError) as ctx:
                    archive.read_object(foreign_ref, project_id="demo")
                self.assertEqual(ctx.exception.code, "INVALID_REFERENCE")

            # Case 3: path traversal attempt.
            with self.subTest("path traversal"):
                local_digest = hashlib.sha256(content).hexdigest()
                traversal_ref = f"v1/{archive.project_digest('demo')}/sha256/{local_digest[:2]}/{local_digest}/../../escape"
                with self.assertRaises(ArchiveError) as ctx:
                    archive.read_object(traversal_ref, project_id="demo")
                self.assertEqual(ctx.exception.code, "INVALID_REFERENCE")

    def test_legacy_revision_unarchived_then_backfilled_by_reimport(self):
        # Scenario 17 — a legacy import (no archive) records revisions with
        # no archive metadata; recovery must report a typed UNARCHIVED error,
        # and a byte-identical archive reimport must backfill the metadata.
        content = b"legacy source bytes\n"
        (self.source_root / "four.txt").write_bytes(content)

        db = self.connect()
        archive = EvidenceArchive(self.archive_root)

        import_graph(
            db,
            self.payload(),
            project_id="demo",
            snapshot_id="s1",
            source_root=self.source_root,
        )
        legacy = self.revision_rows(db, "four.txt")
        self.assertEqual(len(legacy), 1)
        self.assertIsNone(legacy[0].get("archive_ref"))
        self.assertIsNone(legacy[0].get("archive_size"))
        revision_id = legacy[0]["revision_id"]

        with self.assertRaises(ArchiveError) as ctx:
            read_archived_source(
                db, archive, project_id="demo", revision_id=revision_id
            )
        self.assertEqual(ctx.exception.code, "UNARCHIVED")

        # Byte-identical reimport with the archive backfills the same revision.
        import_graph(
            db,
            self.payload(),
            project_id="demo",
            snapshot_id="s2",
            source_root=self.source_root,
            archive=archive,
        )
        backfilled = self.revision_metadata(db, "four.txt")
        self.assertIsNotNone(backfilled["archive_ref"])
        self.assertEqual(backfilled["archive_size"], len(content))

        recovered = read_archived_source(
            db, archive, project_id="demo", revision_id=revision_id
        )
        self.assertEqual(recovered, content)

    def test_graph_commit_failure_rolls_back_and_preserves_published_blobs(
        self,
    ):
        # Scenario 18 — a fault injected into the graph commit must roll
        # back all graph writes, report a typed GRAPH_COMMIT_FAILURE, and
        # leave the already-published blob on disk as an orphan.
        content = b"commit failure content\n"
        (self.source_root / "four.txt").write_bytes(content)

        db = self.connect()
        archive = EvidenceArchive(self.archive_root)
        with self.assertRaises(ArchiveError) as ctx:
            import_graph(
                db,
                self.payload(),
                project_id="demo",
                snapshot_id="s1",
                source_root=self.source_root,
                archive=archive,
                fail_after=1,
            )
        self.assertEqual(ctx.exception.code, "GRAPH_COMMIT_FAILURE")

        # The blob was published before the transaction and survives rollback.
        blobs = self.blob_paths()
        self.assertEqual(len(blobs), 1)
        self.assertEqual(
            hashlib.sha256(blobs[0].read_bytes()).hexdigest(),
            hashlib.sha256(content).hexdigest(),
        )
        # Staging files owned by the import are cleaned up.
        self.assertEqual(self.staging_files(), [])

        # No graph state was committed.
        self.assertEqual(self.revision_ids(db), [])
        snapshots = db.execute(
            "MATCH (s:CFExtractionSnapshot {project_id: $project_id}) "
            "RETURN s.snapshot_id AS snapshot_id",
            {"project_id": "demo"},
        ).fetchall()
        self.assertEqual(snapshots, [])

    def test_all_blobs_published_before_first_graph_write(self):
        # Scenario 19 — the ARCH v1 pipeline must publish every distinct
        # blob before issuing the first graph write of the commit
        # transaction, so the graph never references an unpublished object.
        (self.source_root / "four.txt").write_bytes(b"alpha bytes\n")
        (self.source_root / "other.txt").write_bytes(b"beta bytes\n")
        payload = {
            "nodes": [
                {
                    "id": "n1",
                    "label": "four.txt",
                    "source_file": "four.txt",
                    "source_location": "L1",
                },
                {
                    "id": "n2",
                    "label": "other.txt",
                    "source_file": "other.txt",
                    "source_location": "L1",
                },
            ],
            "links": [],
        }

        db = self.connect()
        archive = EvidenceArchive(self.archive_root)

        events = []
        real_publish = archive.publish
        real_execute = db.execute

        def tracking_publish(capture, *, project_id):
            events.append("publish")
            return real_publish(capture, project_id=project_id)

        def tracking_execute(query, params):
            events.append("write" if " SET " in query else "read")
            return real_execute(query, params)

        with mock.patch.object(
            archive, "publish", tracking_publish
        ), mock.patch.object(db, "execute", tracking_execute):
            import_graph(
                db,
                payload,
                project_id="demo",
                snapshot_id="s1",
                source_root=self.source_root,
                archive=archive,
            )

        # Both distinct blobs were published, and no publication happened
        # after the first graph write.
        self.assertEqual(events.count("publish"), 2)
        first_write = events.index("write")
        self.assertNotIn("publish", events[first_write:])
        self.assertEqual(len(self.blob_paths()), 2)

    def test_fresh_process_read_only_reopen_recovers_exact_bytes(self):
        # Scenario 20 — recovery must work from a fresh read-only session
        # (process restart simulation): the exact original bytes come back
        # without consulting the live source or mutating the archive.
        content = "evidence 中文字符\r\ncafé\r\n".encode("utf-8")
        (self.source_root / "four.txt").write_bytes(content)

        db = self.connect()
        archive = EvidenceArchive(self.archive_root)
        import_graph(
            db,
            self.payload(),
            project_id="demo",
            snapshot_id="s1",
            source_root=self.source_root,
            archive=archive,
        )
        revision_id = self.revision_ids(db)[0]
        db.close()

        with relate.connect(str(self.db_path), read_only=True) as reopened:
            recovered = read_archived_source(
                reopened, archive, project_id="demo", revision_id=revision_id
            )
        self.assertEqual(recovered, content)

        # The read-only session did not mutate the archive.
        self.assertEqual(self.staging_files(), [])
        blobs = self.blob_paths()
        self.assertEqual(len(blobs), 1)
        self.assertEqual(
            hashlib.sha256(blobs[0].read_bytes()).hexdigest(),
            hashlib.sha256(content).hexdigest(),
        )

    def test_termination_after_publication_reconciliation_finds_orphans(self):
        # Scenario 21 — a process that terminates after publication but
        # before the graph commit leaves orphan blobs; reconciliation must
        # surface them as unreferenced while the graph stays empty, and
        # must not delete or repair them.
        first = b"orphan first\n"
        second = b"orphan second\n"
        (self.source_root / "a.txt").write_bytes(first)
        (self.source_root / "b.txt").write_bytes(second)

        db = self.connect()
        archive = EvidenceArchive(self.archive_root)
        with self.assertRaises(ArchiveError) as ctx:
            import_graph(
                db,
                self.two_source_payload(),
                project_id="demo",
                snapshot_id="s1",
                source_root=self.source_root,
                archive=archive,
                fail_after=1,
            )
        self.assertEqual(ctx.exception.code, "GRAPH_COMMIT_FAILURE")

        # Both blobs were published before the commit transaction started;
        # the graph rolled back to an empty state and staging was cleaned.
        self.assertEqual(len(self.blob_paths()), 2)
        self.assertEqual(self.revision_ids(db), [])
        self.assertEqual(self.staging_files(), [])

        expected = sorted(
            archive.reference_for("demo", hashlib.sha256(data).hexdigest())
            for data in (first, second)
        )
        report = reconcile_archive(db, archive, project_id="demo")
        self.assertIsNone(report.query_error)
        self.assertEqual(report.unreferenced, expected)
        self.assertEqual(report.verified, [])
        self.assertEqual(report.missing, [])
        self.assertEqual(report.corrupted, [])
        self.assertEqual(report.unarchived, [])
        self.assertEqual(report.stale_staging, [])
        self.assertEqual(report.unexpected, [])
        # Orphans are a cleanliness finding, not a data-integrity failure.
        self.assertTrue(report.intact)

        # Reconciliation is read-only: the orphans are still there.
        self.assertEqual(len(self.blob_paths()), 2)

    def test_reconciliation_distinguishes_all_conditions_without_mutation(self):
        # Scenario 22 — reconciliation must classify valid, missing,
        # corrupted, legacy, orphan, stale-staging, invalid-metadata and
        # unexpected conditions into their own buckets, and must not mutate
        # the archive while doing so.
        contents = {
            "good.txt": b"good bytes\n",
            "gone.txt": b"gone bytes\n",
            "bad.txt": b"bad bytes\n",
            "weird.txt": b"weird bytes\n",
            "legacy.txt": b"legacy bytes\n",
        }
        for name, content in contents.items():
            (self.source_root / name).write_bytes(content)

        db = self.connect()
        archive = EvidenceArchive(self.archive_root)

        # Legacy import first: legacy.txt stays without archive metadata.
        import_graph(
            db,
            {
                "nodes": [
                    {
                        "id": "legacy-node",
                        "label": "legacy.txt",
                        "source_file": "legacy.txt",
                        "source_location": "L1",
                    }
                ],
                "links": [],
            },
            project_id="demo",
            snapshot_id="legacy-snap",
            source_root=self.source_root,
        )

        archived_payload = {
            "nodes": [
                {
                    "id": f"n{index}",
                    "label": name,
                    "source_file": name,
                    "source_location": "L1",
                }
                for index, name in enumerate(
                    ("good.txt", "gone.txt", "bad.txt", "weird.txt"), start=1
                )
            ],
            "links": [],
        }
        import_graph(
            db,
            archived_payload,
            project_id="demo",
            snapshot_id="s1",
            source_root=self.source_root,
            archive=archive,
        )

        # missing: the archived object for gone.txt is deleted.
        gone_ref = self.revision_metadata(db, "gone.txt")["archive_ref"]
        archive.object_path(gone_ref, project_id="demo").unlink()

        # corrupted: bad.txt's blob is tampered with, same length.
        bad_ref = self.revision_metadata(db, "bad.txt")["archive_ref"]
        bad_path = archive.object_path(bad_ref, project_id="demo")
        bad_path.write_bytes(bytes(b ^ 0xFF for b in contents["bad.txt"]))

        # invalid_metadata: weird.txt's recorded size is corrupted.
        db.execute(
            "MATCH (s:CFSourceRevision {project_id: $project_id, "
            "source_file: $source_file}) "
            "SET s.archive_size = $size",
            {"project_id": "demo", "source_file": "weird.txt", "size": 999999},
        )

        # orphan: a blob no revision references.
        capture = archive.begin_capture()
        capture.write(b"orphan bytes\n")
        capture.seal()
        published_orphan = archive.publish(capture, project_id="demo")

        # stale staging and unexpected root entries.
        staging = self.archive_root / "staging"
        staging.mkdir(exist_ok=True)
        (staging / "leftover.tmp").write_bytes(b"stale\n")
        (self.archive_root / "notes.txt").write_bytes(b"stray\n")

        def archive_fingerprint():
            return {
                path.relative_to(self.archive_root).as_posix(): hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
                for path in sorted(self.archive_root.rglob("*"))
                if path.is_file()
            }

        before = archive_fingerprint()
        report = reconcile_archive(db, archive, project_id="demo")
        self.assertEqual(archive_fingerprint(), before)

        self.assertIsNone(report.query_error)
        self.assertEqual(
            report.verified,
            [self.revision_metadata(db, "good.txt")["revision_id"]],
        )
        self.assertEqual(
            report.missing,
            [self.revision_metadata(db, "gone.txt")["revision_id"]],
        )
        self.assertEqual(
            report.corrupted,
            [self.revision_metadata(db, "bad.txt")["revision_id"]],
        )
        self.assertEqual(
            report.invalid_metadata,
            [self.revision_metadata(db, "weird.txt")["revision_id"]],
        )
        self.assertEqual(
            report.unarchived,
            [self.revision_metadata(db, "legacy.txt")["revision_id"]],
        )
        self.assertEqual(report.unreferenced, [published_orphan.reference])
        self.assertEqual(report.stale_staging, ["staging/leftover.tmp"])
        self.assertEqual(report.unexpected, ["notes.txt"])
        self.assertEqual(report.unreadable, [])
        # Data-integrity problems (missing, corrupted, invalid metadata)
        # make the project non-intact even though the archive was not
        # mutated by the report itself.
        self.assertFalse(report.intact)

        # Staging leftovers and unexpected entries were neither removed
        # nor repaired by reconciliation.
        self.assertEqual(
            [path.name for path in self.staging_files()], ["leftover.tmp"]
        )
        self.assertTrue((self.archive_root / "notes.txt").is_file())

    def test_conflicting_or_inconsistent_archive_metadata_rejected(self):
        # Scenario 25 — preexisting archive metadata that conflicts with,
        # is malformed relative to, or is inconsistent within itself must
        # be rejected by preflight: no publication, no graph mutation, no
        # silent overwrite. A byte-identical reimport with canonical
        # metadata still succeeds (control case).
        content = "conflict source bytes\n".encode("utf-8")
        (self.source_root / "four.txt").write_bytes(content)

        db = self.connect()
        archive = EvidenceArchive(self.archive_root)
        import_graph(
            db,
            self.payload(),
            project_id="demo",
            snapshot_id="s1",
            source_root=self.source_root,
            archive=archive,
        )

        revision_id = self.revision_ids(db)[0]
        canonical_ref = archive.reference_for(
            "demo", hashlib.sha256(content).hexdigest()
        )
        canonical_size = len(content)
        self.assertEqual(len(self.blob_paths()), 1)

        def tamper(ref, size):
            db.execute(
                "MATCH (s:CFSourceRevision {project_id: $project_id}) "
                "SET s.archive_ref = $ref, s.archive_size = $size",
                {"project_id": "demo", "ref": ref, "size": size},
            )

        def reimport(snapshot_id):
            return import_graph(
                db,
                self.payload(),
                project_id="demo",
                snapshot_id=snapshot_id,
                source_root=self.source_root,
                archive=archive,
            )

        def assert_rejected(expected_ref, expected_size):
            # The stored (tampered) metadata must survive the rejection
            # untouched: preflight never overwrites existing metadata.
            meta = self.revision_metadata(db, "four.txt")
            self.assertEqual(meta["revision_id"], revision_id)
            self.assertEqual(meta["archive_ref"], expected_ref)
            self.assertEqual(meta["archive_size"], expected_size)
            self.assertEqual(len(self.blob_paths()), 1)
            self.assertEqual(self.staging_files(), [])
            self.assertEqual(self.revision_ids(db), [revision_id])

        # Case 1 — conflicting size: the existing metadata differs from
        # what a byte-identical reimport would write.
        tamper(canonical_ref, canonical_size + 1)
        with self.assertRaises(ArchiveError) as ctx:
            reimport("s2")
        self.assertEqual(ctx.exception.code, "PREFLIGHT_FAILURE")
        assert_rejected(canonical_ref, canonical_size + 1)

        # Case 2 — malformed reference: a stored reference can never match
        # the canonical reference derived from the recorded digest.
        tamper("v1/../../etc/passwd", canonical_size)
        with self.assertRaises(ArchiveError) as ctx:
            reimport("s3")
        self.assertEqual(ctx.exception.code, "PREFLIGHT_FAILURE")
        assert_rejected("v1/../../etc/passwd", canonical_size)

        # Case 3 — inconsistent metadata: archive_ref is set while
        # archive_size is NULL.
        tamper(canonical_ref, None)
        with self.assertRaises(ArchiveError) as ctx:
            reimport("s4")
        self.assertEqual(ctx.exception.code, "PREFLIGHT_FAILURE")
        meta = self.revision_metadata(db, "four.txt")
        self.assertEqual(meta["revision_id"], revision_id)
        self.assertEqual(meta["archive_ref"], canonical_ref)
        self.assertIsNone(meta.get("archive_size"))
        self.assertEqual(len(self.blob_paths()), 1)
        self.assertEqual(self.staging_files(), [])

        # Control — canonical, consistent metadata: the byte-identical
        # reimport succeeds, reuses the single existing blob and changes
        # nothing on disk.
        tamper(canonical_ref, canonical_size)
        reimport("s5")
        self.assertEqual(len(self.blob_paths()), 1)
        self.assertEqual(self.staging_files(), [])
        meta = self.revision_metadata(db, "four.txt")
        self.assertEqual(meta["archive_ref"], canonical_ref)
        self.assertEqual(meta["archive_size"], canonical_size)


if __name__ == "__main__":
    unittest.main(verbosity=2)