# Frontend integration verification

Related issue: #21. This implementation preserves the supplied complete Qwen HTML as its visual reference and the existing Python service, dedicated Relate worker, accepted episode/RTAR/verification interfaces and sanitized seed content.

The demo branch incorporates accepted main `96c2ab5` without modifying `src/`. Existing uncommitted demo work was backed up before editing. Conversation exports, browser profiles, database files and evidence archives are excluded from publication.

## Actual local results

- Windows, Python 3.11.9, relate-db 1.5.0.
- Existing demo tests: **18/18 passed** before the new security tests.
- New API/security/persistence tests: **3/3 passed**. They exercise real HTTP requests, independently hash archived bytes, reject cross-origin/invalid JSON/oversized requests (including delivery of the size-limit JSON error on Windows) and recover the same unverified memory in a fresh Python process.
- Browser: **10 workflow groups passed** in Microsoft Edge, including all eight adapter routes, real canvas selection/camera movement, a rendered-pixel change from the Node Size control, source verification, 3 recalled episodes and 6 labelled routes, safe literal HTML/script handling, reload, presentation, reduced motion, 390px mobile layout, and offline recovery.
- Browser report: **zero page errors and zero external requests**. The report retains the non-fatal duplicate-Three.js warning rather than suppressing it.
- An actual HTTP server restart recovered the validation memory from the same `.rl` store with `USER_REPORTED` origin and no verification verdict.
- `python -m pip check`: **no broken requirements**.
- `npm audit --omit=dev --audit-level=high`: **0 advisories** for the locked browser-test package. This result is not a vulnerability scan of the vendored runtime bundles.
- Full Python regression: **451 tests collected** (430 accepted backend tests plus 21 demo tests). Final completion and exact-head CI results are recorded in the implementation pull request associated with issue #21.

## Scope and limitations

The API is a local demonstration service, not an authenticated public backend. The persisted dataset is explicitly labelled demonstration content. Project selection is restricted to the configured scope, historical graph views are disabled, and unintegrated memory workflows stay disabled. Ledger activity persists; session operations do not. No claim is made that pure semantic or replay contracts provide persistent semantic memory or consolidation.

See the root README for API mappings, dependency versions, launch and test commands, and screenshots. Independent engineering acceptance is requested; this branch is not merged.
