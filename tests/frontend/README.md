# Frontend regression tests

Browser tests for the 3D agent room (`/agents`) and the other pages. No dependencies: `room.test.mjs` starts a
headless Edge (or Chrome) with a temporary profile, drives it over the DevTools protocol with node's built-in
WebSocket (`cdp.mjs`), and kills it at the end.

Start the app first, then from the repo root:

```
node tests/frontend/room.test.mjs
```

- `LEXCREW_URL` sets the app's address (default `http://localhost:8000`).
- `LEXCREW_BROWSER` sets the browser executable (default: Edge in `Program Files (x86)`, then Edge, then Chrome).
- Words after the command run only the tests whose name contains one of them: `node tests/frontend/room.test.mjs pixel log`.
- `LEXCREW_RUN_COMPLETED`, `LEXCREW_RUN_CANCELLED`, `LEXCREW_RUN_AWAITING_REVIEW` choose the recorded runs to replay.
  Otherwise the suite uses `7e8b5775f621`, `309e7ca30b61` and `82b4fbea8f5c` when they exist, or the newest recorded
  run with that status. A test whose run does not exist prints `SKIP`.

The tests only read recorded runs (`data/agents/runs`); they never start a run. The page's run list is replaced by a
fixed copy so runs started meanwhile do not take the room over. Each test prints `PASS`, `FAIL` (with the reason) or
`SKIP`; the exit code is 1 when any test failed. A full run takes about two minutes (headless Edge draws with software
WebGL). The page exposes the read-only hook `window.__lexcrew` (end of `static/lexcrew/agents.js`) for these tests.

The finding ids in the test names (F-01, L-02, ...) are those of `docs/FRONTEND_READ_ONLY_AUDIT.md`.
