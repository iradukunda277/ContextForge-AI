"""Small, dependency-free controls for inspecting Graphify exports."""

from __future__ import annotations

import argparse
import json

from pathlib import Path
from typing import Any, Mapping

from .relate_adapter import PreparedImport, load_export, prepare_import


def structural_signature(payload: Mapping[str, Any]) -> tuple[set[tuple[Any, ...]], set[tuple[Any, ...]]]:
    """Return the provenance-relevant graph shape, excluding volatile metadata."""

    nodes = {
        (
            node.get("id"),
            node.get("label"),
            node.get("source_file"),
            node.get("source_location"),
        )
        for node in payload.get("nodes", [])
    }
    links = {
        (
            link.get("source"),
            link.get("target"),
            link.get("relation"),
            link.get("confidence"),
            link.get("source_file"),
            link.get("source_location"),
        )
        for link in payload.get("links", [])
    }
    return nodes, links


def inspect_export(
    export_path: Path,
    *,
    source_root: Path,
    project_id: str,
    snapshot_id: str,
) -> tuple[PreparedImport, dict[str, Any]]:
    payload = load_export(export_path)
    prepared = prepare_import(
        payload,
        project_id=project_id,
        snapshot_id=snapshot_id,
        source_root=source_root,
    )
    nodes, links = structural_signature(payload)
    return prepared, {
        "nodes": len(nodes),
        "links": len(links),
        "source_files": sorted({node.source.source_file for node in prepared.nodes}
                                | {link.source.source_file for link in prepared.links}),
        "source_sha256": sorted({node.source.sha256 for node in prepared.nodes}
                                 | {link.source.sha256 for link in prepared.links}),
        "endpoints_validated": True,
    }


def compare_exports(left: Path, right: Path) -> dict[str, Any]:
    left_payload = load_export(left)
    right_payload = load_export(right)
    left_signature = structural_signature(left_payload)
    right_signature = structural_signature(right_payload)
    return {
        "equal": left_signature == right_signature,
        "nodes_only_left": sorted(left_signature[0] - right_signature[0]),
        "nodes_only_right": sorted(right_signature[0] - left_signature[0]),
        "links_only_left": sorted(left_signature[1] - right_signature[1]),
        "links_only_right": sorted(right_signature[1] - left_signature[1]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect")
    inspect_parser.add_argument("export", type=Path)
    inspect_parser.add_argument("source_root", type=Path)
    inspect_parser.add_argument("project_id")
    inspect_parser.add_argument("snapshot_id")

    compare_parser = subparsers.add_parser("compare")
    compare_parser.add_argument("left", type=Path)
    compare_parser.add_argument("right", type=Path)

    args = parser.parse_args()
    if args.command == "inspect":
        _, report = inspect_export(
            args.export,
            source_root=args.source_root,
            project_id=args.project_id,
            snapshot_id=args.snapshot_id,
        )
    else:
        report = compare_exports(args.left, args.right)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
