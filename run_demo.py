"""Launch the local explorer; see README.md for setup and persistent-data paths."""

from __future__ import annotations

import argparse
import sys
import threading
import webbrowser

from pathlib import Path

from demo.server import DemoWorker, serve
from demo.service import DemoService


DEFAULT_DATA_DIR = Path.home() / ".cf-demo-3d"


def _inside_git_checkout(path: Path) -> bool:
    current = path.resolve()
    for directory in (current, *current.parents):
        marker = directory / ".git"
        if marker.is_file() or ((marker / "HEAD").is_file() and (marker / "objects").is_dir()):
            return True
    return False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Serve the ContextForge 3D Cognitive Memory Explorer.")
    parser.add_argument("--host", default="127.0.0.1",
                        help="interface to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765,
                        help="port to bind (default: 8765)")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR),
                        help=("directory holding the Relate store and the evidence "
                              f"archive (default: {DEFAULT_DATA_DIR})"))
    parser.add_argument("--no-seed", action="store_true",
                        help="do not import the synthetic snapshot on start")
    parser.add_argument("--open", action="store_true",
                        help="open the explorer in the default browser")
    parser.add_argument("--verbose", action="store_true",
                        help="log every HTTP request")
    return parser


def main(argv=None) -> int:
    options = build_parser().parse_args(argv)
    data_dir = Path(options.data_dir)
    if _inside_git_checkout(data_dir):
        print("The data directory must not sit inside a Git checkout: the "
              "immutable evidence archive refuses to live there.\n"
              f"  requested: {data_dir}\n"
              f"  try:       --data-dir {DEFAULT_DATA_DIR}", file=sys.stderr)
        return 2
    service = DemoService(data_dir)

    ready = threading.Event()
    server = serve(service, options.host, options.port, verbose=options.verbose,
                   ready=ready)
    ready.wait(timeout=5)
    worker = server.worker

    if not options.no_seed and not worker.call(service.is_seeded):
        print("Seeding the synthetic demonstration store...")
        report = worker.call(service.seed)
        print(f"  snapshot {report['snapshot_id']}: "
              f"{report.get('nodes', 0)} nodes, {report.get('links', 0)} relations")

    url = f"http://{options.host}:{options.port}/"
    print(f"CF-DEMO #21 — 3D Cognitive Memory Explorer")
    print(f"  serving  {url}")
    print(f"  store    {service.paths.db_path}")
    print(f"  archive  {service.paths.archive_root}")
    print("  press Ctrl+C to stop")
    if options.open:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        server.shutdown()
        server.server_close()
        worker.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
