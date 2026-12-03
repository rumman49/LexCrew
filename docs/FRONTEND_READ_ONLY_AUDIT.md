# LexCrew frontend read-only audit

Date: 2026-12-03. Scope: the 3D agent room (`/agents`), its right-side panel, the chat page's link to it, and the backend event flow that feeds them. No fix was made.

**Status of this document:** all five investigations are complete (disappearing agent, event synchronization, graphics quality, layout and responsiveness, runtime and performance). The counts in section A do not include the runtime findings R-01 to R-14 in section E, three of which repeat earlier findings.

The screenshot mentioned in the request was not received. Findings are based on the code, 175 stored run files, two live runs, and headless Edge screenshots.

---

## A. Executive summary

The agent that "disappears every run" is a frontend bug in `static/lexcrew/agents.js`: while an agent is working, its figure is given a `NaN` position and is not drawn. It is hidden, not removed, and it returns when the agent finishes. All 11 agents are present in the backend registry, the roster API, the frontend tables and the scene.

The event transport (SSE with sequence numbers) is sound. Two live runs matched the stored events exactly, with no gaps and no duplicates, and resume worked. The synchronization problems are in how the room chooses which run to follow and in how a run's end is handled.

The visualization is not rendered at low resolution. Its poor look comes from exposure (no tone mapping, too much fill light), name tags that sit on the desk behind them, and a 15 fps idle cap.

| Count | |
|---|---|
| Confirmed bugs | 31 |
| Suspected bugs | 9 |
| Critical | 1 (F-01) |
| High | 8 (F-02 to F-07, L-01, L-02) |
| Medium | 17 (F-08 to F-17, L-03 to L-09) |
| Low | 5 confirmed (F-18 to F-21, L-10) and most of the 9 suspected (S-01 to S-09) |

These counts may rise when the runtime investigation is added.

---

## B. Disappearing-agent investigation

### Roster at each stage

| Stage | Agents present | Lost |
|---|---|---|
| Expected roster, `registry.py:72-101` (`DEFAULT_AGENTS`) | supervisor, legislation_research, rules_research, case_law_research, legal_analysis, opposing_counsel, citation_checker, compliance, scribe, explainer, human_review (11) | none |
| Backend roster, `GET /api/agents/roster` (`agents_routes.py:64-71`) | the same 11, all `enabled: true`, no filter | none |
| Execution plan and run events (175 run files) | no unknown ids | `rules_research` is skipped in every run; `human_review` never emits an event; `explainer` is skipped in most (see F-09) |
| Frontend state, `agents.js:12-33` (`COLORS`, `NAMES`, `ANGLES`) | the 11 plus `user` (12); ids match the backend | none |
| Roster merge, `agents.js:993-1002` | loops over the frontend's own `NAMES`; `enabled` is ignored | none |
| Rendered scene, `build()` `agents.js:391-441` | 12 groups | **the body of whichever agent is working** (F-01) |
| Right panel, `buildRoster()` `agents.js:619-638` | 12 rows | 4 to 5 rows are below the fold (F-05) |
| Resets (`clearStage`, `settleUnreached`, reconnect) | status is reset; no agent is dropped | none |

### Exact agent missing

Not one fixed agent. It is the agent that is currently working: LexScan (legislation research) while retrieving, then Insight (legal analysis), Counterpoint (opposing counsel), CiteProof (citation checker, briefly), Scribe, and Outline (explainer) when a simple-language answer is requested. Each one's figure vanishes for the time it works and leaves an empty chair. The desk, chair, plinth, name tag and sparks stay.

### Root cause (established)

One field, `person.phase`, is used for two things:

- `agents.js:440` sets `phase: Math.random() * 7`, a number used as the offset of the bobbing animation.
- `agents.js:460-461` (`fresh()`, run at startup and in `clearStage()`) overwrites it with `""`.
- `agents.js:557, 565, 570-574` set it to `"generating"`, `"retrieving"` or `"verifying"` while the agent works.
- `agents.js:894` computes `Math.sin(t * (busy ? 6 : 1.6) + person.phase)`. With a non-empty string the `+` is string concatenation, the result is `NaN`, and `person.body.position.y` becomes `NaN`. Line 895 does the same to `head.rotation.y`.
- An object with a `NaN` transform is not drawn. The body group holds the coat, head, arms and legs.
- `agents.js:575` sets `phase` back to `""` when the status is no longer `working`, and the figure returns.

### Evidence

- `Math.sin(30 + 'generating')` is `NaN`; `Math.sin(8 + '')` is 0.989 (checked with node).
- A headless Edge screenshot of a live run at 1440x900, taken while the Scribe was writing, shows the Scribe's tag, desk, monitor, chair and sparks but no figure. The same desk has its figure in idle and finished-run screenshots: `C:\Users\Admin\AppData\Local\Temp\claude\s\933979567472\scratchpad\a1\idle_1440.png` (a live run despite the name), `crop_idle_1440_760.png`, `idle_1920.png`.
- The code path was re-read by the lead (`agents.js:440, 461, 557-575, 894-895`).

### Reproduction

1. Open `http://localhost:8000/agents`.
2. Ask any question that is not served from the answer cache.
3. Watch the desk of the agent whose row says "Retrieving", "Generating" or "Verifying". Its figure is absent until it completes.

It happens in every run, and a refresh during the working period shows the same thing (the replayed status is again `working`).

### What was ruled out

- No agent mesh is removed or disposed. `scene.remove` is used only for handoff orbs (`agents.js:700, 923`); the only `visible = false` is on sparks (`agents.js:426, 905`).
- No agent is off-camera. All 12 desks and tags are inside the view at 1440x900, 1920x1080, 1366x768 and narrow layouts across the full camera sway (computed from `agents.js:888` and checked in screenshots).
- No duplicate ids and no shared desk positions. The supervisor is at the centre and 11 desks sit on a ring of radius 7.2.
- Skipped agents are intentionally dimmed, not hidden (`lexcrew.html:59`, `agents.js:904`).

### Things that also make an agent look missing

- The right panel hides its last rows (F-05).
- A name tag covers the figure at the desk behind it (F-06).
- Three desks never become active in a normal run (F-09).

### Confidence

High for the mechanism and that it happens every run. Medium that this is exactly what the user's screenshot shows, because the screenshot was not available.

---

## C. Synchronization findings

### Event flow

1. **Emit.** `RunContext.emit` (`backend/app/agents/llm.py:50`) calls `events.emit` (`events.py:142`), which assigns `seq = len(run.events) + 1` under a lock and appends the event to memory and to `data/agents/runs/<run_id>.jsonl`. `llm.py:61` swallows any exception from emit.
2. **Run end.** `close_out` (`events.py:180`) emits `skipped` for agents whose last status is idle, queued or waiting.
3. **SSE.** `agents_routes.py:134` starts from `Last-Event-ID`, otherwise `?after`. It polls every 0.2 s, sends `agent` frames with `id: seq`, one `sync` frame after replayed history, and `end` when the run is finished and drained.
4. **Chat.** `routes.py:276` (`_forward`) re-reads the same events as `run`, `token`, `reset`, `agent`, `status` and `final` frames. `static/index.html:384-398` uses `run`, `status`, `token`, `reset`, `final` and `error`; it has no handler for `agent` frames.
5. **Room.** `applyEvent` (`agents.js:527`) sets `person.status = ev.status`, with early returns for `handoff`, `run_queued`, `answer_token` and `model_token`. Duplicates are dropped with `ev.seq <= state.lastSeq` (`agents.js:719`).
6. **Which run the room shows.** `?run=` in the URL, otherwise the newest queued, running or awaiting-review run in the list (`agents.js:1046-1049`), otherwise a 1.5 s poll (`followNewRuns`, `agents.js:1021`) plus a BroadcastChannel message from the chat. A new run replaces the old one through `clearStage()` (`agents.js:691`).

### What was verified as working

- Sequence numbers are contiguous in all 175 run files.
- Live run `7e8b5775f621` (49 events): the SSE stream, the jsonl file and `GET /runs/{id}?after=0` were identical. Resume with `?after=6` and with `Last-Event-ID: 6` both returned 7 to 49. When both are sent, the header wins.
- Live run `309e7ca30b61` (cancelled at seq 21): ended with `run_cancelled` and `end`; stream and file matched.
- Every handoff target is an id the room knows, and the frontend handles every status the backend emits.
- No defect was found in duplicate handling, double streams, or timers surviving `clearStage`.

### Agent activity in 175 runs

| Agent | What it does in real runs |
|---|---|
| supervisor | active in every run |
| legislation_research | active; skipped in 13 |
| rules_research | skipped in 175 of 175 |
| case_law_research | skipped in 152 |
| legal_analysis | active; sometimes failed or skipped |
| opposing_counsel | active; skipped in 80 |
| citation_checker | active; sometimes skipped |
| compliance | active; sometimes skipped |
| scribe | active; sometimes skipped |
| explainer | skipped in 141; started in 9 |
| human_review | no event in any run |

Run endings: 122 completed, 20 declined, 13 awaiting review, 7 failed, 1 cancelled, 10 with no end event (the process died mid-run).

### Defects

Listed in section F: F-02, F-03, F-04, F-08, F-09, F-10, F-11, F-12, F-13, F-21, S-01, S-02, S-03.

---

## D. Visual findings

### D.1 Rendering configuration (`static/lexcrew/agents.js`)

| Setting | low | balanced (default) | high |
|---|---|---|---|
| Pixel ratio cap (`:843`) | 1 | 1.5 | 2 |
| fps while a run is active or the user drags (`:873`) | 20 | 30 | 60 |
| fps when idle (`:873`) | 15 | 15 | 15 |
| Spot-light shadow (`:844`) | off | on | on |
| Floor mirror (`:935`) | off | on, half resolution, no MSAA | same |

The same in every preset: antialiasing on, soft shadow maps, a 2048 shadow map, no tone mapping (`:44-46`); Hemisphere light 1.3, Directional 0.35, Spot 2.6, wall Spot 1.8, plus an environment map (`:55-75, 179-192`); MeshStandard materials; procedural canvas textures only (marble 1024, concrete 512, screens 256); labels are 512x150 canvas sprites (`:293-328`); camera fov 42, near 0.1, far 100; fog from 30 to 62 (`:51-52`).

### D.2 Why the graphics look poor

| Candidate cause | Verdict | Evidence |
|---|---|---|
| Low-resolution rendering | No | The drawing buffer is CSS size times pixel ratio (`:881`) with MSAA on. |
| Incorrect device pixel ratio | Partly | On a 200% display the default renders at 1.5x and is upscaled. The ratio is set only at start and on the Graphics button (`:843, 951, 1012`), so browser zoom or moving to another monitor keeps a stale ratio (F-15). |
| Poor source assets | Partly | Only the label text (F-17). There are no image assets. |
| Low-quality materials | No | Standard PBR materials, generous geometry. |
| Incorrect lighting | Yes, the main cause | F-07. |
| Insufficient shadow quality | Partly | The shadow map is fine, but fill light exceeds the key light, so shadows are nearly invisible. The low preset has none. |
| Canvas scaling | Partly | Only the stale-ratio case above. |
| Screenshot scaling or compression | No evidence | The live canvas shows the same defects. |
| Performance-driven reduction | Yes | The 15 fps idle cap in every preset (F-14) and the default's 30 fps and 1.5x caps. |

Headless Edge uses software rendering, so it says nothing reliable about GPU quality or frame rate. It was used only for layout and exposure. Screenshot: `C:\Users\Admin\AppData\Local\Temp\claude\s\933979567472\scratchpad\a3\agents_1920.png`.

### D.3 Scene, labels and panel

Findings F-05, F-06, F-07, F-14 to F-20 and S-04 to S-06 in section F.

### D.3a Layout, scrolling and responsiveness

Method: headless Edge 158 with software WebGL, driven over its DevTools port, giving screenshots and measured element sizes. Scroll, resize, pixel-ratio change, a no-WebGL override and a blocked `/api/*` were tested. Screenshots are in `C:\Users\Admin\AppData\Local\Temp\claude\s\933979567472\scratchpad\a4\`.

| Viewport | `/agents` | `/` (chat) |
|---|---|---|
| 1920x1080 | 8 of 12 roster cards visible; log 528 px | OK |
| 1440x900 | 6 of 12 visible; log 409 px | OK |
| 1280x800 | 5 to 6 of 12 visible, next card cut mid-row; toolbar on 2 rows; runs dropdown truncated | OK |
| 768x1024 | stacked; 3 of 12 visible; log 71 px | OK |
| 390x844 | toolbar takes 230 px of the 523 px scene; 2 of 12 visible; log 26 px | OK; composer 168 px tall; model picker hidden |
| 360x800 | toolbar 252 px; log 15 px | same |
| 1280x800 at 150% zoom | stacked layout; log 12 px; composer below the fold | not tested |
| 844x390 landscape | log 12 px; composer off-screen | not tested |

No page has horizontal overflow (`/`, `/agents`, `/lawyer`, `/coverage`, `/settings` at 1440x900 and 390x844). Long answers and unbroken words wrap correctly in the chat at 360 px.

Error and empty states: `/lawyer` shows "Cannot reach the server."; `/coverage` shows "The statistics could not be loaded."; the chat shows "Could not get an answer: Failed to fetch"; `/settings` shows an error per tab. `/agents` shows nothing (L-07).

Findings L-01 to L-10 and S-07 to S-09 in section F.

Not tested, with the expectation from the code:

- Scrolling during a real stream in a real browser: L-01 applies to every event.
- Refresh during execution on `/agents`: `?run=` is kept (`agents.js:975, 1046-1048`), so the run should reopen live. A `?run=` replay was seen being replaced when another run started (`:1030`).
- Navigating away and back: drawing stops while hidden (`:868`) and restarts (`:940`); the stream stays open.
- Live drag-resize and full screen: the ResizeObserver should handle both.
- Real browser zoom (emulated only by viewport and pixel ratio), Firefox, Safari, touch devices, and a real GPU.

There is no browser-testing infrastructure in the repo, so these need a manual check.

### D.4 Recommendations for better graphics (no new library, same scene)

In order of visual gain for GPU cost:

1. Fix exposure: set ACES or AgX tone mapping at exposure about 0.9 to 1.0, cut the Hemisphere light to about 0.5 and the environment to about 0.4, and narrow the spot penumbra. Free.
2. Fix labels: DOM labels positioned the way the speech bubbles already are (`:927-933`), or a 1024x300 sprite with no glow blur and anisotropy; lower and shrink the tags.
3. Fix the idle cap: stop the sway and render on demand when idle, or keep the preset's frame rate while swaying.
4. Re-apply the pixel ratio on resize and on a device-pixel-ratio change.
5. Scale fog with camera distance.
6. Update the shadow map at about 10 Hz or only while something is working. This saves GPU for Ollama.
7. Mirror: turn it off in balanced, or give it 4 samples and update it every second frame.
8. Let "high" use a pixel ratio of 2 at 30 fps, not 60. Sharpness helps more than frame rate here.

---

## E. Performance findings

Known so far:

- Each handoff creates 5 geometries and 5 materials that are never disposed (F-18).
- Toggling shadows recompiles shaders and the 2048 shadow map stays allocated (S-06).
- The shadow map and the mirror are re-rendered every frame.
- The scene is built once; there is no rebuild leak.

### Runtime investigation (added after the first version of this report)

Method: curl on 32 URLs; headless Edge with software WebGL driven over its DevTools port, with counters for draw calls, GL buffers, animation frames, EventSource and long tasks.

**Console.** No page threw a JavaScript exception or logged an error, in idle, live, replay and forced context-loss runs. `/settings` asks for a `favicon.ico` that does not exist (404, cosmetic). `/lawyer` shows only Chromium's password-field hint.

**Requests.** 30 of 32 URLs returned 200. `/favicon.ico` and `/api/access/status` return 404 (the second has a caller defined at `common.js:235` that nothing calls). `/api/documents/stats` took 1.78 s; `/api/agents/validate`, `/gpu` and `/models` 2.3 s each (button-triggered). Static assets load in under 40 ms; `three.module.js` is 1.37 MB unminified with no compression; `main.py:80-86` sends `Cache-Control: no-cache` and ETag revalidation works.

**Checked and fine.** One animation loop, paused when the tab is hidden and restarted once. EventSource is closed on every run switch. No listeners are added repeatedly. The log is cleared per run. JS heap 15 to 40 MB with no trend over 2 minutes. One exception cannot stop the render loop.

**Defects (R-series).**

- **R-01, high, confirmed.** Run-list polls stack: `agents.js:1034` polls every 1.5 s with no in-flight guard, also while the tab is hidden (82 requests in 120 s). When the server stalled, 14 or more overlapped and the room did not discover a new run for up to 19 s. The cause of the stall itself is suspected, not established. Correction: skip a poll while one is in flight or the tab is hidden.
- **R-02, high, confirmed.** Same as F-03, seen live: after "Replay last run" on a still-running run, Counterpoint stayed working with sparks spinning indefinitely.
- **R-03, medium, confirmed.** "Replay last run" during a live run (`agents.js:955-959`) closes the live stream and replays the partial log; the room never re-attaches. Correction: open active runs live.
- **R-04, medium.** Same as F-11.
- **R-05, medium, confirmed by measurement.** Same as F-18: `createBuffer` went from 3187 to 3339 in 16 s of a live run while `deleteBuffer` stayed at 37.
- **R-06, medium, confirmed.** About 2,190 draw calls per frame on "balanced" (roughly 790 meshes through the main, mirror and shadow passes), and the idle scene still renders at 15 fps, so the GPU never rests.
- **R-07, low to medium, confirmed.** In replay, token events (41% of stored events) each take the 250 ms minimum gap (`agents.js:754`) with nothing shown; the largest run spends about 39 s on invisible steps.
- **R-08, low to medium, confirmed.** Startup blocks the main thread for 455 to 1,600 ms under software rendering (canvas textures, buffer uploads, shader compile), after a wait of up to 1.5 s for fonts.
- **R-09, low to medium.** The Google Fonts stylesheet (`lexcrew.html:8-10`) is external and render-blocking; offline, the room may stall until that request fails (suspected).
- **R-10, low, confirmed.** `showResult` (`agents.js:774-780`) refetches the whole run (126 KB for the largest) up to 7 times when there is no result.
- **R-11, low, confirmed.** On WebGL context loss three.js recovers by itself, but `agents.js:942` tells the user to reload and there is no restored handler.
- **R-12, low, confirmed.** `JSON.parse` without `try` at `agents.js:718` and `index.html:411`.
- **R-13, low, suspected.** With a missing run, the stream is re-opened every 2 s without limit (`agents.js:733-737`).
- **R-14, low, confirmed.** Per-frame allocations and layout reads in the render loop (`agents.js:921-933`); about 1% of main-thread time.

Frame rate, GPU use, VRAM and memory over a long session cannot be measured headlessly. To measure them in a real browser: DevTools, Rendering, "Frame Rendering Stats"; Task Manager's GPU tab or `nvidia-smi -l 1` while Ollama generates; heap snapshots before and after 20 runs.

---

## F. Prioritized repair plan

Each entry: severity, description, evidence, affected files, root cause, proposed correction, regression test, risk, dependencies.

### Critical

**F-01. The working agent's figure is not drawn.** Confirmed.
- Evidence and root cause: section B.
- Files: `static/lexcrew/agents.js:440, 461, 894, 895`.
- Correction: give the animation offset its own field (for example `bobPhase`) at `:440`, `:894`, `:895`, and keep `phase` for the status text. This also restores the per-agent random offset that `fresh()` wipes.
- Regression test: with a `working` status and a non-empty `phase`, the body position and head rotation are finite numbers.
- Risk: very low. Dependencies: none. Fix first.

### High

**F-02. A run held for human review pins the room.** Confirmed in code and data.
- Description: after any answer goes to human review, the room stays on that run and no longer follows new chat questions. At page load it reopens the newest held run (currently `82b4fbea8f5c`).
- Files: `agents.js:604, 822, 1026, 1040, 1047`.
- Root cause: `awaiting_review` counts as active, and `run_awaiting_review` never marks the run finished, so the room believes it is still watching a live run.
- Correction: treat `awaiting_review` as not live for following; pick only queued or running runs at startup.
- Regression test: with a held run open, a new run announced by the poll or the BroadcastChannel is opened.
- Risk: low. Dependencies: none.

**F-03. A cancelled, crashed or killed run leaves the active agent "working" forever.** Confirmed.
- Evidence: in `309e7ca30b61` opposing_counsel ends `working`; in `1ef570612e85` legal_analysis does; 12 agents across the 10 run files with no end event.
- Files: `backend/app/agents/events.py:180-186`, `agents.js:674-680`.
- Root cause: `close_out` and `settleUnreached` close out idle, queued and waiting agents but not working ones.
- Correction: close out `working` agents as failed in `close_out`, and on terminal events in the frontend.
- Regression test: after `run_cancelled` or `run_failed`, no agent has status `working`.
- Risk: low. Dependencies: do together with F-08.

**F-04. Two server processes listen on port 8000, and a run read from disk is cached as failed.** Confirmed.
- Evidence: PIDs 14208 and 41812, both `main.py`, started 11 seconds apart. The serving process reports run `82e1c10f189a` as failed with 9 events in 40 of 40 requests; its file has 92 events ending in `run_completed`. That another process executed that run is suspected, not proven.
- Files: `backend/app/agents/events.py:99-126` (`get_run`).
- Root cause: a run not in memory is loaded from its file once, cached permanently, and marked failed at once if it has no end event.
- Correction: operational, run one server. In code, re-read the file when it has grown and apply the 30-minute staleness rule before marking a run failed.
- Regression test: `get_run` on a file that grows returns the new events and the final status.
- Risk: medium (it touches run state). Dependencies: none. Stopping the extra process needs no code change.

**F-05. The right panel hides the last agents.** Confirmed in screenshots.
- Description: 12 rows need about 535 px, but the list is capped at 34% of the height. At 900 px about 6.5 rows show; at 1080 px about 8; under 860 px width about 3. RiskShield, Scribe, Outline and Lawyer Review are always below the fold, and the scrollbar track is transparent.
- Files: `static/lexcrew.html:49`.
- Correction: raise or remove the `max-height`, or use a compact two-column grid.
- Regression test: at 1280x800 all 12 rows are visible or the scrollbar is clearly shown.
- Risk: low. Dependencies: check against the layout findings when they arrive.

**F-06. Name tags sit on the desk behind them.** Confirmed in screenshots.
- Description: LEXSCAN covers RuleTrace's desk, RULETRACE covers CaseTrace's, OUTLINE covers the Scribe's figure, LAWYER REVIEW covers Outline's plinth, NEXUS covers Counterpoint and CiteProof. It reads as labels attached to the wrong agent.
- Files: `agents.js:293-328, 422`.
- Root cause: tags at height 3.05 and width 3.5, seen at a 33 degree tilt, project onto the station behind.
- Correction: lower and shrink the tags (about y 2.5, width 2.4) or offset them outward; or move to DOM labels.
- Regression test: visual check at 1440x900 and 1920x1080.
- Risk: low. Dependencies: do with F-17.

**F-07. Overexposed scene.** Confirmed in the screenshot and by estimate.
- Description: desk tops, plinths, heads and floor are flat clipped white; shadows are nearly invisible.
- Files: `agents.js:44-46, 55-75, 179-192`.
- Root cause: no tone mapping, and fill plus environment light exceed the key light; an upward-facing white surface receives about twice its albedo.
- Correction: recommendation 1 in D.4.
- Regression test: visual comparison on the real GPU.
- Risk: low to medium (the look changes everywhere, so it needs the user's eye). Dependencies: none.

### Medium

**F-08. A run's end is silent and the badge stays "Live".** Confirmed in code. The `end` handler (`agents.js:729`) shows no failure text, does not read the summary status, and never calls `setMode`. Correction: on `end`, show the summary status and set the mode to finished. Test: after `end`, the badge is not "Live". Risk: low. Do with F-03.

**F-09. Three desks never become active in a normal run.** Confirmed in 175 runs. `rules_research` needs `wants_rules` and no exact reference (`research.py:109`); `human_review` is set only by a `human_review_required` event on `compliance` (`agents.js:582-590`); `explainer` runs only for simple-language answers. They sit idle and are marked "Skipped" at the end. This is intended behaviour presented badly. Correction: show "not needed for this question" as its own state from the start of the run. Test: a run without rules research shows that desk as not needed, not idle. Risk: low.

**F-10. An orb flies to the Explainer's desk even when it is skipped.** Confirmed: 110 handoffs, 9 starts. `orchestrator.py:395` emits the handoff unconditionally. Correction: emit it only when the Explainer will run. Test: no handoff to `explainer` in a run where it is skipped. Risk: low. Backend change.

**F-11. A slow replay can overwrite a newer live run.** Confirmed in code. `openReplay` (`agents.js:741-760`) does not check the run id after its `await`. Correction: return if `state.runId !== runId` after the fetch. Test: open a replay, then a live run before the fetch resolves; the live run's stage is untouched. Risk: low.

**F-12. A second concurrent run is never followed.** Confirmed in code. It is added to `announced` (`agents.js:1028`) while the first is watched, so it is not opened when the first ends. Correction: when a run finishes, open the newest active run. Risk: low. Depends on F-02 (same follow logic).

**F-13. An answer served from the cache leaves the room on the previous run.** Confirmed in code. `routes.py:356-364` emits no events and the chat sends no broadcast (`index.html:393`). Correction: broadcast `{run_id, cached: true}` so the room can label or replay it. Risk: low.

**F-14. The room judders at 15 fps when idle.** Confirmed in code. The idle cap is `Math.min(q.fps, 15)` in every preset (`agents.js:873`) while the camera sways continuously (`:887`); wheel zoom also counts as idle. Correction: recommendation 3 in D.4. Risk: low; rendering on demand when idle also lowers GPU use.

**F-15. The pixel ratio is stale after browser zoom or a monitor change.** Confirmed in code. The ResizeObserver (`agents.js:941`) calls only `setSize`. Correction: re-apply the ratio on resize and on a `matchMedia` resolution change. Risk: low.

**F-16. Fog greys out the agents in narrow windows.** Confirmed by computation. Camera distance grows by 1.35/aspect (`agents.js:888`) while fog stays at 30 to 62. Fog on the agents is 0 at 16:9 and 16:10, up to 0.27 at 1024x768, up to 0.44 on a 390x844 phone, and complete in a 1080x1920 portrait window. Correction: scale fog with camera distance. Risk: low.

**F-17. Label text is blurred.** Confirmed. A 512-texel label is drawn 187 to 346 px wide and passes through mipmaps with a glow blur on the name; role text ends up about 7 to 18 px high. Zoomed in on a high-DPI display it is magnified up to 2x. Files: `agents.js:293-328`. Correction: recommendation 2 in D.4. Do with F-06.

### Low

**F-18. Handoff orbs leak GPU resources.** Confirmed in code. 5 geometries and 5 materials per handoff are never disposed (`agents.js:478-479, 700, 923`). Correction: share one geometry and dispose materials on removal.

**F-19. Sub-pixel details shimmer.** Confirmed. Eye outline 0.006 units (`agents.js:359`), desk seams 0.008 (`computers.js:215`), 1 px grid and link lines. Correction: thicken or remove them.

**F-20. The floor mirror reads as grey smudges.** Confirmed in the screenshot. Half resolution, no MSAA, strength 0.38 (`agents.js:199, 225`). Correction: recommendation 7 in D.4.

**F-21. The chat and the room name agents differently.** Confirmed. Chat status lines use registry names ("Legislation Research"); the room uses aliases ("LexScan"). Correction: show both, or one set everywhere.

### Layout findings

**L-01. The conversation log pulls the reader to the bottom on every event.** High, confirmed. `agents.js:523` sets `scrollTop = scrollHeight` unconditionally; after scrolling to the top, one event later the log was back at the bottom. Correction: follow only when the reader is within about 80 px of the bottom, and add a "jump to latest" control. Test: scroll up, append an event, the position is unchanged. Risk: low.

**L-02. On narrow or short windows the log collapses and the composer is lost.** High, confirmed. `lexcrew.html:69` splits the page 62% / 38% under 860 px while the headings, roster and form have fixed sizes. It triggers on phones and on a 1280 px laptop at 150% zoom. Correction: under 860 px make roster and log tabs (or collapse the roster), give the panel `overflow: hidden` and the log a minimum height. Screenshots: `agents_390x844.png`, `agents_zoom150_1280x800.png`, `agents_landscape_844x390.png`. Risk: medium (layout rework). Do with F-05.

**L-03. The toolbar's 11 controls wrap over the scene.** Medium, confirmed. 2 rows at 1280 px, 3 at 768, 6 at 390 (`lexcrew.html:24, 77-89`). Correction: collapse secondary controls into a menu below about 1100 px.

**L-04. Speech bubbles render under the toolbar.** Medium, confirmed. Bubbles have z-index 2 and the toolbar 3 (`lexcrew.html:19, 24`); `agents.js:933` clamps the top to a fixed 48 px. Correction: clamp to the toolbar's measured bottom. Depends on L-03.

**L-05. The no-WebGL fallback cards overlap the toolbar.** Medium, confirmed. `lexcrew.html:68`. At 1280 px the second toolbar row is covered; at 390 px the whole toolbar and the status pill are. The "cannot draw 3D" message (`agents.js:48`) is overwritten by the next status. Screenshots: `agents_nogl_1280x800.png`, `agents_nogl_390x844.png`. Correction: put the toolbar in normal flow in the fallback and hide the empty heading.

**L-06. The answer card scrolls inside the scrolling log.** Medium, confirmed. `lexcrew.html:61` (`max-height: 260px; overflow-y: auto`) traps the mouse wheel. The answer is also shown as raw markdown cut at 1400 characters (`agents.js:783`). Correction: expand and collapse, not an inner scroll.

**L-07. `/agents` shows no error when the server is unreachable.** Medium, confirmed. `agents.js:819, 992, 1032` swallow failures; with `/api/*` blocked the page says "Waiting for a question…" with an empty run list. Screenshot: `apifail_agents.png`. Correction: show "Cannot reach the server".

**L-08. `/coverage`: the navigation collides with the logo between 861 and 1100 px, and "Settings" is listed twice.** Medium, confirmed. `coverage.html:49-50`, `style.css:26, 177`. Screenshot: `coverage_1000x800.png`.

**L-09. `/lawyer` on phones: tapping a ticket opens the detail 2040 px down with no scroll to it.** Medium, confirmed. `style.css:209`, `lawyer.html:154`. Screenshot: `lawyer_click_390x844.png`. Correction: scroll the detail into view in the narrow layout.

**L-10. Small items.** Low, confirmed. Page links disappear under 860 px on `/settings` (`agents.html:52`) and `/lawyer`; the model picker is hidden in the mobile chat (`style.css:216`); the recorded-runs dropdown truncates the question at 230 px (`lexcrew.html:66`) and shows the time without a date (`agents.js:815`); log lines have no timestamps.

The layout investigation also confirmed F-05 (roster clipping) and F-15 (stale pixel ratio: changing the device pixel ratio from 1 to 2 left the drawing buffer at 1080x900) by measurement.

### Suspected (not reproduced)

- **S-07.** The chat jumps to the top of the answer when the stream ends (`index.html:358`, `scrollIntoView({block: "start"})`) after following the bottom during streaming. Medium.
- **S-08.** Refreshing the chat page during a run loses the answer: `index.html:475` always opens a fresh chat, the bot message is stored only on finish (`:353`), and nothing resumes the run. Medium.
- **S-09.** `lexcrew.html` does not load `style.css`, so default heading margins apply and cost about 13 px of panel height. Low.

- **S-01.** `openAny` (`agents.js:823-827`) decides live or replay from the cached run list; a running run missing from the list would be replayed partially and declared finished. Correction: decide from `GET /runs/{id}`.
- **S-02.** Events can arrive before the roster is built: the form handler (`agents.js:962`) is installed before the awaited fonts and roster fetch (`:984-992`), and such events are dropped at `:533` while `lastSeq` advances. Correction: bind after build, or buffer.
- **S-03.** Latent, 0 occurrences: `orchestrator.py:375` emits `verification_completed` with status `working` and no closing event, so the citation checker could be re-marked working. Correction: emit it as completed.
- **S-04.** Camera near plane of 0.1 wastes depth precision; screens sit 1 to 1.5 mm in front of their frames, so shimmer is possible at distance. Correction: raise near to 1.
- **S-05.** Labels are drawn after a 1.5 s font wait (`agents.js:983-985`); if the web font arrives later they stay in the fallback font.
- **S-06.** Toggling shadows recompiles shaders (a hitch) and keeps the shadow map allocated.

### Proposed repair sequence

1. F-01 (the disappearing figure). One small change, no dependencies.
2. F-04, operational part: stop the second server process.
3. F-03 and F-08 together (run endings), then F-04's code part.
4. F-02, F-12, F-11, F-13, S-01, S-02 (which run the room follows).
5. F-05, L-01, L-02, F-06, F-17 (panel, log scrolling, narrow layout, labels), then L-03 to L-07.
6. F-07, F-14, F-15, F-16 (exposure, frame cap, pixel ratio, fog); these need the user's eye on the real GPU.
7. F-09, F-10, F-21, then the low and remaining suspected items.

Existing tests to keep passing: `backend.tests.test_agent_events` and `backend.tests.test_shared_execution`. The frontend has no test suite, so the frontend regression tests above would be new, or manual checks.

---

## G. Preservation confirmation

- **Source code, CSS, JavaScript, assets:** not modified by this audit. The investigators wrote only to the session scratchpad.
- **Dependencies:** none installed or upgraded. Screenshots used the Edge already on the machine.
- **Backend logic, event schemas, agent definitions:** not changed.
- **Databases and indexes:** not rebuilt or reindexed.
- **This file** is the only file the audit created in the repository.

Exceptions and things that could not be verified:

- **One commit exists from before the audit.** Commit `e1b5301` was made at the user's request ("first git commit all and push") before the audit instructions arrived. The push was refused by GitHub (no write access for the signed-in account), so nothing was pushed. No commit was made during the audit.
- **Two runs were added to run history.** The sync investigation started two live runs (`7e8b5775f621`, completed, and `309e7ca30b61`, cancelled), under client id `audit-a2`. The API has no field to mark a run as a test, so they are in production history, with their files in `data/agents/runs/`. The completed run may also have added an answer-cache entry and chat rows in MySQL; this was not checked.
- **Other changes are appearing in the working tree.** During the audit, `backend/app/api/routes.py`, `backend/app/rag/hybrid_retriever.py`, `jurisdiction.py`, `law_mapping_service.py`, `agent.py`, `backend/app/agents/answer_style.py`, `orchestrator.py` and a new `tmp_diag/fetch.py` were modified by something else working in this repository. They are not part of this audit and were left untouched. Because of them, "the working tree is unchanged apart from this file" cannot be confirmed.
