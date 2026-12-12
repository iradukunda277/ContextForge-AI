# ContextForge AI — Cognitive Memory Explorer

Issue [#21](https://github.com/iradukunda277/ContextForge-AI/issues/21). The explorer retains the approved Qwen black interface and connects its graph, inspector, memory creation, recall, verification and activity views to the Python memory stack.

## Launch

Requires Python **3.11.9** and the pinned dependency in `requirements.txt` (`relate-db==1.5.0`). No Neo4j/Bolt server, API key, npm build or network connection is required to run the application. This repository uses the embedded **Relate** database; the connection indicator deliberately says Relate.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_demo.py --open
```

On Linux:

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_demo.py
```

Open **http://127.0.0.1:8765/**. A different port can be selected with `--port`.

The default data directory is `~/.cf-demo-3d`, containing `memory.rl`, `archive/` and `sources/`. It must be outside any Git checkout because the accepted evidence archive enforces that boundary. Pass `--data-dir PATH` to use another dedicated store. Restart with the same path to recover stored memories. Existing stores are reused rather than overwritten.

On first launch the server imports the sanitized deterministic demonstration documents in `demo/content.py` through the accepted importer and appends their events through the accepted episode store. This is **demonstration content persisted in a genuine database**, not production research data. The UI labels it accordingly. `--no-seed` leaves an empty store empty; reads never silently seed it. The standalone frontend fixture, fake hashes, fixed recall responses and invented activity from the prototype are gone.

The stdlib server is intended for a trusted local machine, defaults to loopback, and has no user authentication or public deployment configuration.

## API mapping

All eight frontend adapter methods are in `web/app.js`; every method makes an HTTP request. `/api/state` remains as a compatibility alias for `/api/graph`.

| Frontend method | HTTP endpoint | Genuine backend operation |
| --- | --- | --- |
| `loadGraph()` | `GET /api/graph` | `DemoService.state()` reads persisted entities, source revisions, observations, episodes, contexts and relationships from Relate; accepted verification decisions determine outcome colors. |
| `getMemory(id)` | `GET /api/memory?id=…` | `get_memory()` returns the actual record and connected stored relationships in the configured scope; absent records return 404. |
| `createMemory(data)` | `POST /api/memory` | `create_memory()` calls `capture_view()` and `append_episode()` with `USER_REPORTED` origin. Body: `text`, optional `task_id` and `source_entity_id`. A selected source entity binds real evidence rather than inventing arbitrary graph edges. |
| `recall(cue, goal)` | `POST /api/recall` | `recall_from_store()` supplies seeds, recalled episodes, bounded traversal steps, witnesses and gaps. Retrieval paths and evidence bindings are labelled separately. |
| `verifyEvidence(solutionId)` | `POST /api/verify` | `verify_from_store()` uses an explicit capture policy and archived source bytes for a registered solution/test/configuration target. The UI never infers verification from a user-selected type. |
| `getActivity()` | `GET /api/activity` | Persisted episode entries plus actual service operations. Entries say `ledger` or `session`; operational events are not claimed to survive restart. |
| `getProjects()` | `GET /api/projects` | Lists the configured project only when its snapshot exists in the store. No fabricated project names or cross-project switching. |
| `getSnapshots()` | `GET /api/snapshots` | Reads actual extraction-snapshot metadata. Historical entries are listed but disabled because a historical graph-view API is not implemented. |

`GET /api/health` reports server/store availability. `POST /api/seed` explicitly imports the demo into an empty configured store and is idempotent. Relate connections stay on a dedicated worker thread; HTTP handlers do not share the thread-affine native connection directly.

## Interface and limits

- Orbit, zoom, pan, node selection, Focus, Fit, Reset Camera, labels, link visibility, category/record filters, search, node size, glow, link distance, charge, rotation, physics and animation speed operate on the actual graph. Ctrl/Cmd K focuses search; F fits; P presents; Esc closes panels or exits presentation.
- The inspector shows persisted hashes and provenance. User text and backend strings are rendered as text or escaped before HTML interpolation. A memory is not promoted to a verified success merely because it was stored.
- Working-memory controls, persistent semantic memory and consolidation remain disabled in this explorer. Accepted backend checkpoint storage and pure replay contracts do not imply those UI workflows are integrated.
- The graph remains inspectable with the native record selector if WebGL is unavailable. Reduced motion is respected. The memory dialog traps focus and restores it when closed.
- Writes require same-origin JSON; unrecognized hosts, cross-site requests, malformed/duplicate-key/non-finite JSON, invalid Unicode and oversized bodies are rejected. Static paths cannot leave `web/`; security headers restrict scripts, fonts and connections to local assets.
- Vendored runtime assets: Three.js 0.149.0, 3d-force-graph 1.73.0, Inter 5.2.5 and JetBrains Mono 5.2.5. Versions and SHA-256 checksums are in `web/vendor/manifest.json`; licenses are alongside the files. There are no CDN or `latest` runtime dependencies.
- The standalone graph bundle also includes Three.js and emits a non-fatal multiple-instances warning alongside the custom-node Three.js runtime. Rendering and interaction passed browser checks; no warning is hidden.

## Verification

Run all Python tests (including the real database/API, request-security and fresh-process persistence checks):

```sh
python -m unittest discover -s tests -v
python -m pip check
```

Run just the demo tests:

```sh
python -m unittest discover -s tests -p 'test_demo*.py' -v
```

The browser regression uses a **disposable store** and appends a labelled validation memory. Start a separate server with a temporary data directory, then run:

```sh
cd tests/browser
npm ci --ignore-scripts
cd ../..
node tests/browser/check.mjs http://127.0.0.1:8776/
```

On Windows it uses installed Microsoft Edge. On Linux install the matching Chromium build with `npx --yes --package playwright@1.66.0 playwright install chromium`, or set `CF_BROWSER_CHANNEL` to an installed supported browser channel. The test package and lockfile pin `playwright-core` to 1.66.0.

Browser screenshots and the machine-readable report are generated in ignored `output/playwright/`. A selection of sanitized screenshots and the reviewed report are in `docs/screenshots/`. Actual validation results are recorded in [the integration report](docs/frontend-integration.md).

## Review screenshots

![Approved layout connected to Relate](docs/screenshots/qwen-1600.png)
![Real associative recall](docs/screenshots/qwen-recall-1600.png)
![Memory creation](docs/screenshots/qwen-new-memory-1600.png)
![Mobile controls](docs/screenshots/qwen-mobile-390.png)
