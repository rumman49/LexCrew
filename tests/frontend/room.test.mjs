// Frontend regression suite for the 3D agent room (/agents) and the other pages. No dependencies: it starts a headless
// Edge itself, drives it over the DevTools protocol (./cdp.mjs) and kills it at the end.
//   node tests/frontend/room.test.mjs            (the app must be running; LEXCREW_URL overrides http://localhost:8000)
//   node tests/frontend/room.test.mjs pixel log  (only the tests whose name contains one of the words)
// The tests read recorded runs only; they never start a run. Finding ids (F-01, L-02, ...) are those of
// docs/FRONTEND_READ_ONLY_AUDIT.md.
import { launch, sleep } from "./cdp.mjs";

const BASE = (process.env.LEXCREW_URL || "http://localhost:8000").replace(/\/$/, "");
const LIVE = new Set(["queued", "running"]);
const IDS = ["user", "supervisor", "legislation_research", "rules_research", "case_law_research", "legal_analysis", "opposing_counsel",
             "citation_checker", "compliance", "scribe", "explainer", "human_review"];

// ------------------------------------------------------------------ recorded runs used by the tests

async function getJson(path) {
  const response = await fetch(BASE + path);
  if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
  return response.json();
}
async function runStatus(runId) {
  const response = await fetch(`${BASE}/api/agents/runs/${runId}?after=1000000000`);
  return response.ok ? (await response.json()).status : null;
}
let listed = null;
// a recorded run with this status: the preferred id (or LEXCREW_RUN_<STATUS>) when it exists, otherwise the newest one listed
async function pickRun(status, preferred, avoid = []) {
  const wanted = process.env[`LEXCREW_RUN_${status.toUpperCase()}`] || preferred;
  if (wanted && !avoid.includes(wanted) && await runStatus(wanted) === status) return wanted;
  listed = listed || await getJson("/api/agents/runs?limit=200");
  const found = listed.find(r => r.status === status && r.events > 5 && !avoid.includes(r.run_id));
  return found ? found.run_id : null;
}

// The page polls /api/agents/runs every 1.5 s and opens any run that starts. Other runs started on this server while the
// tests run must not take the room over, so the page is given a fixed list, without the runs that are still going.
let snapshot = [];
async function freezeRuns(page, extra = () => [], hidden = []) {
  await page.route("*/api/agents/runs?limit=*", url => /\/api\/agents\/runs\?limit=/.test(url),
    () => [...extra(), ...snapshot.filter(r => !LIVE.has(r.status) && !hidden.includes(r.run_id))]);
}

// ------------------------------------------------------------------ page helpers

const READY = "!!(window.__lexcrew && window.__lexcrew.state.built)";
// a recorded run has been shown to its end: a replay has played every event, or a held or live run has ended
const SHOWN = `(() => { const s = __lexcrew.state;
  if (s.mode === "replay") return !s.replay.length && /^Replay finished/.test(document.getElementById("state").textContent);
  return s.mode === "held" || s.mode === "finished"; })()`;

async function room(browser, query = "", { width = 1440, height = 900, scale = 1, extraRuns, hidden } = {}) {
  const page = await browser.newPage({ width, height, scale });
  await freezeRuns(page, extraRuns, hidden);
  await page.goto(`${BASE}/agents${query}`, { waitFor: READY });
  return page;
}
const inject = (page, events) => page.call(list => {
  for (const ev of list) window.__lexcrew.applyEvent({ timestamp: Date.now() / 1000, data: {}, ...ev }, true);
  return true;
}, events);
const text = (page, id) => page.eval(`document.getElementById(${JSON.stringify(id)}).textContent`);

class Failure extends Error {}
function check(ok, message) { if (!ok) throw new Failure(message); }

// ------------------------------------------------------------------ the tests

const runs = {};
const tests = [];
const test = (name, fn) => tests.push({ name, fn });

test("a. F-01 every figure stays drawn while working; 12 stations at distinct places", async browser => {
  const page = await room(browser);
  const ids = await page.eval("Object.keys(__lexcrew.people)");
  check(IDS.every(id => ids.includes(id)) && ids.length === 12, `people has ${ids.length} ids: ${ids.join(", ")}`);
  const places = await page.eval(`(() => { const c = __lexcrew.camera, out = {};
    for (const [id, p] of Object.entries(__lexcrew.people)) {
      const v = p.group.position.clone(); const n = v.clone().project(c);
      out[id] = { x: v.x, z: v.z, inView: Math.abs(n.x) <= 1 && Math.abs(n.y) <= 1 && n.z < 1 };
    } return out; })()`);
  for (let i = 0; i < IDS.length; i++) for (let k = i + 1; k < IDS.length; k++) {
    const a = places[IDS[i]], b = places[IDS[k]];
    check(Math.hypot(a.x - b.x, a.z - b.z) > 1, `${IDS[i]} and ${IDS[k]} share a place`);
  }
  const outside = IDS.filter(id => !places[id].inView);
  check(!outside.length, `stations outside the camera view: ${outside.join(", ")}`);
  let seq = 0;
  const variants = [
    { event_type: "started", status: "working", task_summary: "started" },
    { event_type: "model_started", status: "working", task_summary: "model", data: { attempt: 1 } },
    { event_type: "retrieval_completed", status: "working", task_summary: "retrieved", evidence_count: 3 },
    { event_type: "verification_completed", status: "working", task_summary: "verified" },
  ];
  for (const variant of variants) {
    await inject(page, IDS.map(agent_id => ({ seq: ++seq, run_id: "test-f01", agent_id, ...variant })));
    await page.frames(6);
    const bad = await page.eval(`Object.values(__lexcrew.people).filter(p => !(Number.isFinite(p.body.position.y)
      && Number.isFinite(p.head.rotation.y) && p.body.visible && p.group.visible && p.status === "working")).map(p => p.id)`);
    check(!bad.length, `after ${variant.event_type}: not drawn or not working: ${bad.join(", ")}`);
  }
  // the phase text that used to break the animation is really set (otherwise the check above proves nothing)
  const phases = await page.eval(`Object.values(__lexcrew.people).filter(p => p.id !== "user").map(p => p.phase)`);
  check(phases.every(p => typeof p === "string" && p), `phase text not set on every agent: ${JSON.stringify(phases)}`);
  // and the figures really move (the bobbing animation runs)
  const y1 = await page.eval("__lexcrew.people.scribe.body.position.y");
  await page.frames(8);
  const y2 = await page.eval("__lexcrew.people.scribe.body.position.y");
  check(y1 !== y2, "the working Scribe does not move");
  return page;
});

for (const [status, label] of [["cancelled", /cancel/i], ["awaiting_review", /review|lawyer/i], ["completed", /complet/i]]) {
  test(`b. F-03/F-08 terminal state of a ${status} run`, async browser => {
    const id = runs[status];
    if (!id) return "SKIP: no recorded run with this status";
    const page = await room(browser, `?run=${id}`);
    await page.waitFor(SHOWN, 120000);
    await sleep(400);
    const seen = await page.eval(`({ working: Object.values(__lexcrew.people).filter(p => p.status === "working").map(p => p.id),
      mode: document.getElementById("mode").textContent, modeKey: document.getElementById("mode").dataset.mode,
      result: document.getElementById("mode").dataset.result, state: document.getElementById("state").textContent,
      runId: __lexcrew.state.runId, sparks: Object.values(__lexcrew.people).filter(p => p.sparks.visible).map(p => p.id) })`);
    check(seen.runId === id, `the room switched to run ${seen.runId}`);
    check(!seen.working.length, `still working at the end: ${seen.working.join(", ")}`);
    check(!seen.sparks.length, `sparks still spinning: ${seen.sparks.join(", ")}`);
    check(seen.mode.trim().toLowerCase() !== "live" && seen.modeKey !== "live", `badge still "${seen.mode}"`);
    check(seen.result === status, `badge result "${seen.result}", the server says "${status}"`);
    check(label.test(seen.mode + " " + seen.state), `status text does not say ${status}: "${seen.mode}" / "${seen.state}"`);
    return page;
  });
}

test("c. F-02 a run held for review does not pin the room (BroadcastChannel)", async browser => {
  if (!runs.awaiting_review || !runs.completed) return "SKIP: needs a held and a completed run";
  const page = await room(browser, `?run=${runs.awaiting_review}`);
  await page.waitFor(`__lexcrew.state.mode === "held"`, 120000);
  await page.call(id => { new BroadcastChannel("lexcrew-runs").postMessage({ run_id: id }); return true; }, runs.completed);
  await page.waitFor(`__lexcrew.state.runId === ${JSON.stringify(runs.completed)} && __lexcrew.state.mode === "replay"`, 8000)
    .catch(async () => { throw new Failure(`the room stayed on ${await page.eval("__lexcrew.state.runId")} (${await page.eval("__lexcrew.state.mode")})`); });
  return page;
});

test("c2. F-02/F-12 a run held for review does not pin the room (run-list poll)", async browser => {
  if (!runs.awaiting_review || !runs.completed2) return "SKIP: needs a held and a second completed run";
  let announce = false;      // the second run is listed as running only once the held run is on screen
  const page = await room(browser, `?run=${runs.awaiting_review}`, {
    extraRuns: () => announce ? [{ run_id: runs.completed2, question: "test", status: "running", started: Date.now() / 1000, ended: null, events: 1, kind: "production" }] : [],
    hidden: [runs.completed2],                // a run already listed at page load is not new
  });
  await page.waitFor(`__lexcrew.state.mode === "held"`, 120000);
  announce = true;
  await page.waitFor(`__lexcrew.state.runId === ${JSON.stringify(runs.completed2)}`, 8000)
    .catch(async () => { throw new Failure(`the poll did not open the new run; still on ${await page.eval("__lexcrew.state.runId")}`); });
  return page;
});

test("d. F-11 a slow replay does not overwrite the run opened after it", async browser => {
  const slow = runs.cancelled || runs.completed2, fast = runs.completed;
  if (!slow || !fast) return "SKIP: needs two recorded runs";
  const page = await browser.newPage();
  await freezeRuns(page);
  await page.route(`*/api/agents/runs/${slow}?after=0*`, url => url.includes(`/runs/${slow}?after=0`), async url => {
    await sleep(2500);                       // the first run's events arrive long after the second run was opened
    return (await fetch(url)).json();
  });
  await page.goto(`${BASE}/agents`, { waitFor: READY });
  const [slowQ, fastQ] = await Promise.all([slow, fast].map(async id => (await getJson(`/api/agents/runs/${id}?after=1000000000`)).question));
  await page.call((a, b) => { const c = new BroadcastChannel("lexcrew-runs"); c.postMessage({ run_id: a }); c.postMessage({ run_id: b }); return true; }, slow, fast);
  await sleep(4000);                         // the slow answer has come back meanwhile
  const seen = await page.eval(`({ runId: __lexcrew.state.runId, mode: __lexcrew.state.mode, url: location.search,
    lines: [...document.querySelectorAll("#log .line")].map(l => l.textContent) })`);
  check(seen.runId === fast, `the room shows ${seen.runId}, not the run opened last (${fast})`);
  check(seen.url.includes(fast), `the address shows ${seen.url}`);
  check(seen.lines.length > 0, "the second run shows no events");
  check(seen.lines.some(l => l.includes(fastQ.slice(0, 40))), "the second run's question is not in the log");
  check(!seen.lines.some(l => l.includes(slowQ.slice(0, 40))), "a line of the first (slow) run was written after the switch");
  const total = (await getJson(`/api/agents/runs/${fast}?after=0`)).events.length;
  const lastSeq = await page.eval("__lexcrew.state.lastSeq");
  check(lastSeq <= total, `lastSeq ${lastSeq} is beyond the second run's ${total} events`);
  return page;
});

test("e. F-13 an answer from the cache is labelled as cached (BroadcastChannel and URL)", async browser => {
  if (!runs.completed) return "SKIP: needs a completed run";
  const page = await room(browser);
  await page.call(id => { new BroadcastChannel("lexcrew-runs").postMessage({ run_id: id, cached: true }); return true; }, runs.completed);
  await page.waitFor(`__lexcrew.state.runId === ${JSON.stringify(runs.completed)} && __lexcrew.state.mode === "replay"`, 8000);
  const viaChannel = await text(page, "mode");
  check(/cache/i.test(viaChannel), `badge after the broadcast: "${viaChannel}"`);
  check(/cache/i.test(await text(page, "state")), `status line does not mention the cache: "${await text(page, "state")}"`);
  await page.goto(`${BASE}/agents?run=${runs.completed}&cached=1`, { waitFor: READY });
  await page.waitFor(`__lexcrew.state.mode === "replay"`, 8000);
  const viaUrl = await text(page, "mode");
  check(/cache/i.test(viaUrl), `badge with ?cached=1: "${viaUrl}"`);
  return page;
});

const LAYOUT = `(() => {
  const r = el => el.getBoundingClientRect(), roster = document.getElementById("roster"), box = r(roster);
  const rows = [...roster.querySelectorAll(".agent")].map(r);
  const input = r(document.getElementById("box")), send = r(document.getElementById("send")), log = document.getElementById("log");
  const css = getComputedStyle(roster);
  return { rows: rows.length, allRowsShown: rows.every(b => b.top >= box.top - 1 && b.bottom <= box.bottom + 1),
    scrolls: roster.scrollHeight > roster.clientHeight + 1 && /auto|scroll/.test(css.overflowY),
    thumb: css.scrollbarColor, logHeight: log.clientHeight,
    inputIn: input.top >= 0 && input.left >= 0 && input.bottom <= innerHeight && input.right <= innerWidth && input.height > 0,
    sendIn: send.bottom <= innerHeight && send.right <= innerWidth,
    scrollWidth: document.documentElement.scrollWidth, innerWidth, innerHeight };
})()`;

test("f. F-05/L-02 the panel fits: roster, log and question box at every size", async browser => {
  if (!runs.completed) return "SKIP: needs a completed run";
  const page = await room(browser, `?run=${runs.completed}`);
  await page.waitFor(SHOWN, 120000);       // a full log
  const problems = [];
  const sizes = [[1920, 1080, 1, "roster"], [1440, 900, 1, "roster"], [1280, 800, 1, "roster"], [768, 1024, 1], [390, 844, 3], [360, 800, 3],
                 [1280, 800, 1.5], [853, 533, 1.5, "", "1280x800 zoomed to 150%"], [844, 390, 3, "", "phone on its side"]];
  for (const [w, h, scale, roster, note] of sizes) {
    await page.viewport(w, h, scale);
    await sleep(300);
    await page.frames(3);
    const m = await page.eval(LAYOUT);
    const at = `${w}x${h}@${scale}${note ? ` (${note})` : ""}`;
    if (m.rows !== 12) problems.push(`${at}: ${m.rows} roster rows`);
    if (roster && !m.allRowsShown && !(m.scrolls && m.thumb && !/transparent/.test(m.thumb) && m.thumb !== "auto"))
      problems.push(`${at}: roster rows cut off without a visible scrollbar (scrollbar-color ${m.thumb})`);
    if (!m.inputIn || !m.sendIn) problems.push(`${at}: question box not fully on screen`);
    if (m.logHeight < 100) problems.push(`${at}: log only ${m.logHeight}px high`);
    if (m.scrollWidth > m.innerWidth) problems.push(`${at}: horizontal overflow ${m.scrollWidth} > ${m.innerWidth}`);
  }
  check(!problems.length, problems.join("; "));
  return page;
});

test("g. F-15 the pixel ratio follows the device pixel ratio and the preset", async browser => {
  const page = await room(browser);
  const measure = () => page.eval(`({ ratio: __lexcrew.renderer.getPixelRatio(), width: document.getElementById("scene").width,
    css: document.getElementById("scene").clientWidth, dpr: devicePixelRatio, quality: __lexcrew.quality() })`);
  const caps = { low: 1, balanced: 1.5, high: 2 };
  const problems = [], notes = [];
  const expect = async (w, h, scale, label) => {
    // a probe of our own: did the browser report the change of resolution to the page at all?
    await page.eval(`window.__probe = false; matchMedia("(resolution: " + devicePixelRatio + "dppx)")
      .addEventListener("change", () => { window.__probe = true; }, { once: true }); true`);
    await page.viewport(w, h, scale);
    await sleep(250);
    await page.frames(6);
    const m = await measure(), told = await page.eval("window.__probe");
    const want = Math.min(scale, caps[m.quality]);
    const wrong = [];
    if (m.ratio !== want) wrong.push(`ratio ${m.ratio}, want ${want} (dpr ${m.dpr}, ${m.quality})`);
    if (Math.abs(m.width - Math.round(m.css * want)) > 1) wrong.push(`canvas ${m.width}px for ${m.css}px css at ${want}`);
    if (!wrong.length) return;
    // A change of the device pixel ratio alone (a window moved to another monitor) reaches a page only through a
    // media-query change event. Headless Chromium's emulation sends none, so a stale ratio there is not the app's fault.
    if (!told && m.css === (await page.eval("window.__lastCss || 0"))) notes.push(`${label}: ${wrong.join(", ")} (the browser sent no resolution change event)`);
    else problems.push(`${label}: ${wrong.join(", ")}`);
  };
  const setCss = () => page.eval(`window.__lastCss = document.getElementById("scene").clientWidth`);
  // browser zoom: the CSS size shrinks as the device pixel ratio grows (a 1440x900 window at 100%, 150%, 200%)
  await expect(1440, 900, 1, "zoom 100%");
  await expect(960, 600, 1.5, "zoom 150%");
  await expect(720, 450, 2, "zoom 200%");
  await expect(1440, 900, 1, "zoom back to 100%");
  // the device pixel ratio alone (another monitor), as the audit measured it
  await setCss();
  await expect(1440, 900, 2, "dpr 1 -> 2, same size");
  await setCss();
  await expect(1440, 900, 1, "dpr 2 -> 1, same size");
  await page.viewport(1440, 900, 2);
  const start = await page.eval("__lexcrew.quality()");
  for (let i = 0; i < 3 && await page.eval("__lexcrew.quality()") !== "high"; i++) await page.eval(`document.getElementById("quality").click()`);
  await expect(1440, 900, 2, "high preset at dpr 2");
  for (let i = 0; i < 3 && await page.eval("__lexcrew.quality()") !== start; i++) await page.eval(`document.getElementById("quality").click()`);
  check(!problems.length, problems.join("; "));
  if (!notes.length) return page;
  await page.close();
  return `NOTE ${notes.join("; ")}`;
});

test("h. F-18/R-05 handoff flights leave no GPU geometry or texture behind", async browser => {
  if (!runs.completed) return "SKIP: needs a completed run";
  const page = await room(browser, `?run=${runs.completed}`);
  await page.waitFor(SHOWN, 120000);       // flights are drawn only for events after the sync point; a replay is synced
  const handoffs = n => Array.from({ length: n }, (_, i) => {
    const from = IDS[1 + (i % 11)], to = IDS[1 + ((i + 3) % 11)];
    return { seq: 10000 + i, agent_id: from, event_type: "handoff", status: "completed", task_summary: `test handoff ${i}`, data: { to } };
  });
  await inject(page, handoffs(2));           // warm-up: the shared orb shapes are uploaded once
  await sleep(1600);
  await page.frames(4);
  const count = () => page.eval(`({ geometries: __lexcrew.renderer.info.memory.geometries, textures: __lexcrew.renderer.info.memory.textures,
    children: __lexcrew.scene.children.length })`);
  const before = await count();
  await inject(page, handoffs(20));
  await page.frames(4);
  const during = await count();
  check(during.children > before.children, "no flight was added to the scene (the test would prove nothing)");
  await sleep(1600);
  await page.frames(4);
  const after = await count();
  check(after.geometries <= before.geometries, `geometries ${before.geometries} -> ${after.geometries}`);
  check(after.textures <= before.textures, `textures ${before.textures} -> ${after.textures}`);
  check(after.children === before.children, `scene children ${before.children} -> ${after.children}: flights not removed`);
  return page;
});

test("i. L-01 the log follows only a reader who is at the bottom", async browser => {
  if (!runs.completed) return "SKIP: needs a completed run";
  const page = await room(browser, `?run=${runs.completed}`);
  await page.waitFor(SHOWN, 120000);
  const size = await page.eval(`(() => { const l = document.getElementById("log"); return [l.scrollHeight, l.clientHeight]; })()`);
  check(size[0] > size[1] + 200, `the log does not scroll (${size[0]} / ${size[1]}): the test needs a longer run`);
  let seq = 20000;
  const one = () => inject(page, [{ seq: ++seq, agent_id: "compliance", event_type: "completed", status: "completed", task_summary: `test line ${seq}` }]);
  await page.eval(`document.getElementById("log").scrollTop = 0`);
  await one();
  await page.frames(2);
  const top = await page.eval(`document.getElementById("log").scrollTop`);
  check(top < 5, `a reader at the top was pulled to ${top}`);
  await page.eval(`(l => l.scrollTop = l.scrollHeight)(document.getElementById("log"))`);
  await page.frames(2);
  await one();
  await page.frames(2);
  const gap = await page.eval(`(l => l.scrollHeight - l.scrollTop - l.clientHeight)(document.getElementById("log"))`);
  check(gap < 5, `a reader at the bottom was left ${gap}px above the new line`);
  return page;
});

test("k. L-04 speech bubbles stay below the toolbar and inside the view", async browser => {
  if (!runs.completed) return "SKIP: needs a completed run";
  const problems = [];
  for (const [w, h] of [[1440, 900], [768, 1024], [390, 844]]) {
    const page = await room(browser, `?run=${runs.completed}`, { width: w, height: h });
    await page.waitFor(`__lexcrew.state.mode === "replay" && __lexcrew.state.replay.length > 0`, 30000);
    let samples = 0;
    const worst = {};
    for (let i = 0; i < 150; i++) {
      const found = await page.eval(`(() => { const bar = document.querySelector(".top").getBoundingClientRect(), view = document.getElementById("view").getBoundingClientRect();
        return [...document.querySelectorAll(".bubble")].filter(n => n.style.top).map(n => { const b = n.getBoundingClientRect();     // positioned ones only
          return { who: n.querySelector("b").textContent, under: Math.round(bar.bottom - b.top), out: Math.round(Math.max(view.left - b.left, b.right - view.right)),
                   size: Math.round(b.width) + "x" + Math.round(b.height) }; }); })()`);
      samples += found.length;
      for (const f of found) for (const key of ["under", "out"]) if (f[key] > 0 && (!worst[key] || f[key] > worst[key][key])) worst[key] = f;
      if (await page.eval(`!__lexcrew.state.replay.length`)) break;
      await sleep(200);
    }
    if (!samples) problems.push(`${w}x${h}: no bubble was seen (the test proves nothing)`);
    if (worst.under) problems.push(`${w}x${h}: ${worst.under.who}'s bubble (${worst.under.size}) reaches ${worst.under.under}px under the toolbar`);
    if (worst.out) problems.push(`${w}x${h}: ${worst.out.who}'s bubble sticks out of the view by ${worst.out.out}px`);
    await page.close();
  }
  check(!problems.length, problems.join("; "));
});

test("j. console: no exception or console error on /agents, /, /lawyer, /coverage, /settings", async browser => {
  const problems = [], notes = [];
  for (const path of ["/agents", "/", "/lawyer", "/coverage", "/settings"]) {
    const page = await browser.newPage();
    await page.goto(BASE + path);
    await sleep(path === "/agents" ? 5000 : 3000);
    await page.frames(3).catch(() => {});
    for (const e of page.errors) {
      const known = path === "/settings" && /favicon\.ico/.test(e.url || "") && /404/.test(e.text);
      (known ? notes : problems).push(`${path} [${e.kind}] ${e.text}${e.url ? " " + e.url : ""}`);
    }
    await page.close();
  }
  check(!problems.length, problems.join(" | "));
  return notes.length ? `known: ${notes.join(" | ")}` : undefined;
});

// ------------------------------------------------------------------ runner

const only = process.argv.slice(2).map(s => s.toLowerCase());
const chosen = tests.filter(t => !only.length || only.some(w => t.name.toLowerCase().includes(w)));
let browser = null, failed = 0;
const stop = async code => { if (browser) await browser.close(); browser = null; process.exit(code); };
process.on("SIGINT", () => stop(130));
try {
  await getJson("/api/agents/roster");
  snapshot = await getJson("/api/agents/runs?limit=30");
  runs.completed = await pickRun("completed", "7e8b5775f621");
  runs.completed2 = await pickRun("completed", null, [runs.completed]);
  runs.cancelled = await pickRun("cancelled", "309e7ca30b61");
  runs.awaiting_review = await pickRun("awaiting_review", "82b4fbea8f5c");
  console.log(`LexCrew at ${BASE}; runs: ${JSON.stringify(runs)}`);
  browser = await launch();
  for (const t of chosen) {
    const started = Date.now();
    let page = null;
    try {
      const out = await t.fn(browser);
      if (out && typeof out === "object") page = out;
      const note = typeof out === "string" ? ` (${out})` : "";
      console.log(`${note.startsWith(" (SKIP") ? "SKIP" : "PASS"}  ${t.name}${note}  [${((Date.now() - started) / 1000).toFixed(1)} s]`);
    } catch (error) {
      failed += 1;
      console.log(`FAIL  ${t.name}\n      ${error instanceof Failure ? error.message : error.stack || error}`);
    }
    if (page) await page.close();
  }
} catch (error) {
  failed += 1;
  console.log(`FAIL  setup: ${error.message} (is the app running at ${BASE}?)`);
}
console.log(failed ? `${failed} test(s) failed` : "all tests passed");
await stop(failed ? 1 : 0);
