// A tiny Chrome DevTools Protocol client for the frontend tests: launches a headless Edge (or Chrome) and drives it
// over node's built-in WebSocket. No dependencies. The browser it starts is always killed by close().
import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";

const CANDIDATES = [
  process.env.LEXCREW_BROWSER,
  "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
  "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe",
  "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
  "/usr/bin/microsoft-edge", "/usr/bin/google-chrome", "/usr/bin/chromium",
].filter(Boolean);

const sleep = ms => new Promise(done => setTimeout(done, ms));
const idle = ms => new Promise(done => setTimeout(done, ms).unref());   // a timeout that does not keep node running

function freePort() {
  return new Promise((resolve, reject) => {
    const server = createServer();
    server.unref();
    server.on("error", reject);
    server.listen(0, "127.0.0.1", () => { const { port } = server.address(); server.close(() => resolve(port)); });
  });
}

export async function launch({ width = 1440, height = 900 } = {}) {
  const exe = CANDIDATES.find(p => existsSync(p));
  if (!exe) throw new Error("no Edge or Chrome found; set LEXCREW_BROWSER");
  const port = await freePort();
  const profile = mkdtempSync(join(tmpdir(), "lexcrew-frontend-"));
  const child = spawn(exe, [
    "--headless=new", `--remote-debugging-port=${port}`, "--enable-unsafe-swiftshader", `--user-data-dir=${profile}`,
    "--no-first-run", "--no-default-browser-check", "--disable-extensions", "--disable-background-timer-throttling",
    "--disable-renderer-backgrounding", "--disable-backgrounding-occluded-windows", `--window-size=${width},${height}`, "about:blank",
  ], { stdio: "ignore" });
  let wsUrl = null;
  for (let i = 0; i < 100 && !wsUrl; i++) {
    try { wsUrl = (await (await fetch(`http://127.0.0.1:${port}/json/version`)).json()).webSocketDebuggerUrl; }
    catch { await sleep(100); }
  }
  if (!wsUrl) { child.kill(); throw new Error("the browser did not open its DevTools port"); }
  const browser = new Browser(new WebSocket(wsUrl), child, profile);
  await browser.ready;
  return browser;
}

class Browser {
  constructor(ws, child, profile) {
    this.ws = ws; this.child = child; this.profile = profile; this.id = 0; this.pending = new Map(); this.sessions = new Map();
    this.ready = new Promise((resolve, reject) => { ws.onopen = resolve; ws.onerror = reject; });
    ws.onmessage = msg => {
      const data = JSON.parse(typeof msg.data === "string" ? msg.data : msg.data.toString());
      if (data.id != null && this.pending.has(data.id)) {
        const { resolve, reject } = this.pending.get(data.id);
        this.pending.delete(data.id);
        if (data.error) reject(new Error(`${data.error.message} ${data.error.data || ""}`)); else resolve(data.result);
      } else if (data.method) {
        const page = this.sessions.get(data.sessionId);
        if (page) page._event(data.method, data.params);
      }
    };
  }
  send(method, params = {}, sessionId) {
    const id = ++this.id;
    this.ws.send(JSON.stringify({ id, method, params, ...(sessionId ? { sessionId } : {}) }));
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      setTimeout(() => { if (this.pending.delete(id)) reject(new Error(`CDP timeout: ${method}`)); }, 60000).unref();
    });
  }
  async newPage({ width = 1440, height = 900, scale = 1, mobile = false } = {}) {
    const { targetId } = await this.send("Target.createTarget", { url: "about:blank" });
    const { sessionId } = await this.send("Target.attachToTarget", { targetId, flatten: true });
    const page = new Page(this, sessionId, targetId);
    this.sessions.set(sessionId, page);
    await page.send("Page.enable");
    await page.send("Runtime.enable");
    await page.send("Log.enable");
    await page.send("Emulation.setFocusEmulationEnabled", { enabled: true });
    await page.viewport(width, height, scale, mobile);
    return page;
  }
  async close() {
    try { await this.send("Browser.close"); } catch { /* already gone */ }
    try { this.ws.close(); } catch { /* ignore */ }
    for (let i = 0; i < 30 && this.child.exitCode == null; i++) await sleep(100);
    if (this.child.exitCode == null) {
      try { this.child.kill("SIGKILL"); } catch { /* ignore */ }
      if (process.platform === "win32") spawn("taskkill", ["/PID", String(this.child.pid), "/T", "/F"], { stdio: "ignore" });
      await sleep(500);
    }
    // the browser's helper processes let go of the profile a moment after the main process exits
    for (let i = 0; i < 40; i++) {
      try { rmSync(this.profile, { recursive: true, force: true, maxRetries: 3 }); if (!existsSync(this.profile)) break; } catch { /* still locked */ }
      await sleep(250);
    }
  }
}

class Page {
  constructor(browser, sessionId, targetId) {
    this.browser = browser; this.sessionId = sessionId; this.targetId = targetId;
    this.errors = []; this.listeners = []; this.routes = [];
  }
  send(method, params) { return this.browser.send(method, params, this.sessionId); }
  on(method, fn) { this.listeners.push([method, fn]); }
  _event(method, params) {
    if (method === "Runtime.exceptionThrown") {
      const d = params.exceptionDetails;
      this.errors.push({ kind: "exception", text: (d.exception && d.exception.description) || d.text, url: d.url });
    } else if (method === "Runtime.consoleAPICalled" && params.type === "error") {
      this.errors.push({ kind: "console", text: params.args.map(a => a.value ?? a.description ?? "").join(" ") });
    } else if (method === "Log.entryAdded" && params.entry.level === "error") {
      this.errors.push({ kind: "log", text: params.entry.text, url: params.entry.url || "" });
    } else if (method === "Fetch.requestPaused") {
      this._route(params);
    }
    for (const [m, fn] of this.listeners) if (m === method) fn(params);
  }
  // Answers requests whose URL matches both the CDP `pattern` and `test(url)` with the JSON that `respond(url)` returns
  // (it may wait first, to make a response slow); every other paused request goes on unchanged. Routes accumulate.
  async route(pattern, test, respond) {
    this.routes.push({ pattern, test, respond });
    await this.send("Fetch.enable", { patterns: this.routes.map(r => ({ urlPattern: r.pattern, requestStage: "Request" })) });
  }
  async _route(params) {
    const hit = [...this.routes].reverse().find(r => r.test(params.request.url));   // the newest route wins
    try {
      if (!hit) { await this.send("Fetch.continueRequest", { requestId: params.requestId }); return; }
      const body = Buffer.from(JSON.stringify(await hit.respond(params.request.url))).toString("base64");
      await this.send("Fetch.fulfillRequest", { requestId: params.requestId, responseCode: 200, body,
        responseHeaders: [{ name: "Content-Type", value: "application/json" }] });
    } catch { /* the page went away */ }
  }
  async viewport(width, height, scale = 1, mobile = false) {
    await this.send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: scale, mobile });
  }
  async goto(url, { waitFor = null, timeout = 30000 } = {}) {
    const loaded = new Promise(resolve => {
      const fn = () => resolve();
      this.listeners.push(["Page.loadEventFired", fn]);
    });
    await this.send("Page.navigate", { url });
    await Promise.race([loaded, idle(timeout)]);
    this.listeners = this.listeners.filter(([m]) => m !== "Page.loadEventFired");
    if (waitFor) await this.waitFor(waitFor, timeout);
  }
  async eval(expression) {
    const r = await this.send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true, userGesture: true });
    if (r.exceptionDetails) throw new Error("in page: " + ((r.exceptionDetails.exception && r.exceptionDetails.exception.description) || r.exceptionDetails.text));
    return r.result.value;
  }
  // Calls a function in the page with JSON arguments: page.call((a, b) => a + b, 1, 2).
  call(fn, ...args) { return this.eval(`(${fn})(...${JSON.stringify(args)})`); }
  async waitFor(expression, timeout = 30000, every = 150) {
    const until = Date.now() + timeout;
    let last;
    while (Date.now() < until) {
      try { last = await this.eval(expression); if (last) return last; } catch (e) { last = e.message; }
      await sleep(every);
    }
    throw new Error(`timed out waiting for: ${expression} (last: ${JSON.stringify(last)})`);
  }
  frames(n = 2) { return this.eval(`new Promise(done => { let k = ${n}; const step = () => --k <= 0 ? done(true) : requestAnimationFrame(step); requestAnimationFrame(step); })`); }
  async screenshot(path) {
    const { data } = await this.send("Page.captureScreenshot", { format: "png" });
    writeFileSync(path, Buffer.from(data, "base64"));
  }
  async close() { try { await this.browser.send("Target.closeTarget", { targetId: this.targetId }); } catch { /* ignore */ } this.browser.sessions.delete(this.sessionId); }
}

export { sleep };
