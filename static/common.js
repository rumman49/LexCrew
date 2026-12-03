// Shared by both pages. Everything from the server or the person is added as TEXT, never as HTML.
"use strict";

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

// This browser's own random id, shared by the chat and the 3D room (same origin). The server lists a remote browser only
// the runs started under its id, so the room can follow a question asked in the chat through a tunnel as well.
let clientIdValue = "";
function clientId() {
  if (clientIdValue) return clientIdValue;
  try { clientIdValue = localStorage.getItem("lexcrew-client") || ""; } catch { /* private window */ }
  if (!clientIdValue) {
    clientIdValue = Array.from(crypto.getRandomValues(new Uint8Array(16)), b => b.toString(16).padStart(2, "0")).join("");
    try { localStorage.setItem("lexcrew-client", clientIdValue); } catch { /* kept for this page only */ }
  }
  return clientIdValue;
}

// Agent names on screen. Tickets made earlier still hold the old names, so they are shown with the new ones.
// Only text the system wrote is passed through here: never a person's words or the law's words.
const AGENT_NAMES = {
  "Jallad": "Nexus", "Legal Researcher": "LexScan", "Case Researcher": "CaseTrace", "Legal Analysis": "Insight",
  "Opposing Counsel": "Counterpoint", "Citation Checker": "CiteProof", "Compliance": "RiskShield",
  "Explainer": "Outline", "Answer Writer": "Scribe", "Human Lawyer": "Lawyer Review",
};
const agentName = name => AGENT_NAMES[name] || name;
const inNewNames = text => String(text).replace(/\b(Jallad|Opposing Counsel|Citation Checker|Legal Researcher)\b/g, agentName);

function trailBox(trail) {
  const box = el("div", "box");
  box.append(el("h3", "", "What the agents did"));
  const list = el("ul", "trail");
  for (const step of trail || []) {
    const item = el("li");
    item.append(el("b", "", agentName(step.agent)), el("span", "", step.text));
    list.append(item);
  }
  box.append(list);
  return box;
}

function helpBox(lines) {
  const box = el("div", "box help");
  for (const line of lines) box.append(el("p", "", line));
  return box;
}

function folded(title, children) {
  const details = el("details", "box");
  details.append(el("summary", "", title), ...children);
  return details;
}

// The checked answer. `view` is the same data the terminal prints.
function answerBlocks(view, warnings, fallback) {
  const out = [];
  for (const warning of warnings || []) out.push(el("p", "note", inNewNames(warning)));
  if (!view) {
    out.push(el("p", "", fallback || "No answer."));
    return out;
  }
  if (!view.points.length) out.push(el("p", "", "No point survived the checks."));
  view.points.forEach((point, index) => {
    const box = el("div", "box point");
    box.append(el("span", "tag", point.summary ? `Point ${index + 1}` : `Point ${index + 1} · the law's own words`));
    if (point.summary) box.append(el("p", "summary", point.summary));
    box.append(el("blockquote", "", point.quote));
    const heading = point.summary || !point.heading ? "" : ` · ${point.heading}`;
    box.append(el("p", "source", `${point.source}${heading} · PDF page ${point.page}`));
    if (!point.summary) box.append(el("p", "note", "A plain summary failed the check, so it is not shown. Read the whole section."));
    for (const note of point.notes) box.append(el("p", "note", inNewNames(note)));
    out.push(box);
  });
  for (const figure of view.figures) {
    const box = el("div", "box");
    box.append(el("h3", "", `Counterpoint: no point above gives the ${figure.asked}. The law says`));
    for (const found of figure.found) box.append(el("blockquote", "", found.text), el("p", "source", found.source));
    out.push(box);
  }
  if (view.conditions.length) {
    const inside = [];
    for (const entry of view.conditions) {
      inside.push(el("p", "source", entry.source));
      for (const text of entry.texts) inside.push(el("blockquote", "", text));
      if (entry.more) inside.push(el("p", "source", `and ${entry.more} more in the same section`));
    }
    out.push(folded("Counterpoint: conditions and exceptions not mentioned above", inside));
  }
  if (view.set_aside.length) {
    const inside = [];
    for (const item of view.set_aside) {
      inside.push(el("blockquote", "", item.text), el("p", "source", item.source), el("p", "note", `Objection: ${item.why}.`));
    }
    out.push(folded(`Counterpoint set aside ${view.set_aside.length}`, inside));
  }
  if (view.may_not_answer) out.push(el("p", "note", "These sources may not answer all of your question."));
  const rejected = Object.entries(view.rejected);
  if (rejected.length) {
    out.push(el("p", "fine", "CiteProof rejected: " + rejected.map(([why, count]) => `${count} × ${why}`).join("; ")));
  }
  out.push(el("p", "fine", "Draft from a test system. Not checked: whether the law or judgment is still good."));
  return out;
}

const isWritten = written => Boolean(written && written.version === 2);

// The citations: each source's name and its exact words. No page numbers.
let written_has_quotes = false;
function citationsBox(citations) {
  const details = el("details", "cites");
  details.open = !written_has_quotes;        // open unless each point already shows its own source and words
  details.append(el("summary", "", `View citations (${citations.length})`));
  for (const source of citations) {
    const entry = el("div", "cite-entry");
    entry.append(el("p", "cite-name", source.name));
    for (const quote of source.quotes) entry.append(el("blockquote", "", quote));
    details.append(entry);
  }
  return details;
}

// One fixed shape for every answer. data-type marks what the typing animation reveals.
function writtenBlock(written) {
  const wrap = el("div", "answer");
  const part = (tag, text) => {
    const node = el(tag, "", text);
    node.dataset.type = "";
    return node;
  };
  wrap.append(part("h2", "Short answer"), part("p", written.short));
  if (written.short_quote) wrap.append(el("blockquote", "", written.short_quote));
  if (written.short_source) wrap.append(el("p", "source", `Source: ${written.short_source}`));
  if (written.points.length) {
    wrap.append(part("h2", "Details"));
    const list = el("ol");
    for (const point of written.points) {
      const item = part("li");
      if (point.title) item.append(el("strong", "", point.title));
      item.append(el("span", "", point.text));
      if (point.quote) item.append(el("blockquote", "", point.quote));          // the exact words it rests on
      if (point.source) item.append(el("p", "source", `Source: ${point.source}`));
      list.append(item);
    }
    wrap.append(list);
  }
  wrap.append(part("h2", "Important"));
  const cautions = el("ul");
  for (const note of written.important) cautions.append(part("li", note));
  wrap.append(cautions);
  written_has_quotes = written.points.some(point => point.quote);
  if (written.citations.length) wrap.append(citationsBox(written.citations));
  return wrap;
}

// Reveal an answer word by word. A click on it shows the rest at once.
function typeOut(root, scroller) {
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
  const blocks = Array.from(root.querySelectorAll("[data-type]"));
  const queue = blocks.map(block => {
    const walker = document.createTreeWalker(block, NodeFilter.SHOW_TEXT, {
      acceptNode: node => node.parentElement.closest("details:not([open]) > :not(summary)")
        ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT,
    });
    const texts = [];
    while (walker.nextNode()) texts.push([walker.currentNode, walker.currentNode.data.match(/\s*\S+\s*/g) || []]);
    for (const [node] of texts) node.data = "";
    block.hidden = true;
    return { block, texts };
  });
  let b = 0, t = 0, w = 0, timer = null;
  const nearEnd = () => scroller && scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 120;
  const step = () => {
    const follow = nearEnd();
    const current = queue[b];
    if (!current) return stop();
    current.block.hidden = false;
    const entry = current.texts[t];
    if (!entry) { b += 1; t = 0; w = 0; return; }
    if (w >= entry[1].length) { t += 1; w = 0; return; }
    entry[0].data += entry[1][w];
    w += 1;
    if (follow) scroller.scrollTop = scroller.scrollHeight;
  };
  const stop = () => { clearInterval(timer); root.removeEventListener("click", skip); };
  const skip = () => {
    while (queue[b]) step();
    stop();
  };
  root.addEventListener("click", skip);
  timer = setInterval(step, 28);
}

// What the person sees: the answer and nothing about how it was made.
// The law and judgments the search found, in their own words. No model wrote any of it.
function sourcesBox(sources, open) {
  const details = el("details", "box sources");
  details.open = Boolean(open);
  const count = sources.laws.length + sources.cases.length;
  details.append(el("summary", "", `Sources found in the library (${count})`));
  details.append(el("p", "fine", "The exact words of the law and of Supreme Court judgments that the search found. "
    + "This is not an answer and not legal advice."));
  const group = (title, items) => {
    if (!items.length) return;
    details.append(el("h3", "", title));
    for (const item of items) {
      const entry = el("div", "cite-entry");
      entry.append(el("p", "cite-name", item.name));
      if (item.heading) entry.append(el("p", "source", item.heading));
      if (item.note) entry.append(el("p", "note", item.note));
      entry.append(el("blockquote", "", item.text));
      details.append(entry);
    }
  };
  group("Law", sources.laws);
  group("Supreme Court judgments", sources.cases);
  return details;
}
const hasSources = data => Boolean(data && data.sources && (data.sources.laws.length || data.sources.cases.length));

function personAnswer(data) {
  return isWritten(data.written) ? writtenBlock(data.written) : el("p", "", data.text || "No answer.");
}

// The login's second token. The server wants it back on every change (approve, reject, remove, save).
// It lives in this variable only: never in localStorage, so it is gone when the page is closed.
let csrfToken = null;

// Ask the server whether a password is set and whether this browser is logged in; remember the token.
async function accessStatus() {
  const response = await fetch("/api/access/status");
  if (!response.ok) throw new Error(`request failed (${response.status})`);
  const status = await response.json();
  csrfToken = status.csrf || null;
  return status;
}

// `quiet` marks a call the page made by itself while nobody was using it, so it does not keep a login alive.
// A refused call throws an Error with .status (the number) and .detail (the server's plain reason, if any).
async function call(url, body, quiet) {
  const headers = {};
  if (quiet) headers["X-Idle"] = "1";
  const options = { headers };
  if (body !== undefined) {
    Object.assign(headers, { "Content-Type": "application/json", "X-Nyaya": "1" });
    if (csrfToken) headers["X-CSRF-Token"] = csrfToken;
    Object.assign(options, { method: "POST", body: JSON.stringify(body) });
  }
  const response = await fetch(url, options);
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    const error = new Error(`request failed (${response.status})`);
    error.status = response.status;
    error.detail = typeof data.detail === "string" ? data.detail : "";
    throw error;
  }
  return response.json();
}

// Turns the model's run-on text into structure: paragraphs, bullet lists, "Note:" boxes, **bold**, and [E1, E2] / [Source 1]
// tags as small chips. Everything is added as text nodes, never as HTML.
function formatAnswer(text) {
  const wrap = el("div", "answer fmt");
  const TAG = /^\[(?:Source\s*)?E?\d+(?:\s*[,;]\s*E?\d+)*\]$/i;
  const inline = (parent, raw) => {
    for (const piece of String(raw).split(/(\[[^\]\n]{1,40}\])/)) {
      if (!piece) continue;
      if (TAG.test(piece)) {
        // internal evidence ids (E1, E2) are never shown: the reader sees the source number used in "View citations"
        const nums = piece.slice(1, -1).replace(/Source\s*/gi, "").replace(/E/gi, "");
        const chip = el("sup", "ref", nums);
        chip.title = "Source " + nums;
        parent.append(chip); continue;
      }
      piece.split(/\*\*(.+?)\*\*/).forEach((part, i) => { if (part) parent.append(i % 2 ? el("strong", "", part) : document.createTextNode(part)); });
    }
  };
  const flush = list => { if (list.length) { const ul = el("ul"); for (const li of list) ul.append(li); wrap.append(ul); list.length = 0; } };
  const src = String(text || "").replace(/\r/g, "").trim();
  const list = [];
  for (const block of src.split(/\n{2,}/)) {
    const lines = block.split("\n").flatMap(line => line.split(/(?<=[.\]:;)])\s+[-•]\s+(?=[A-Z*])/));
    for (let line of lines) {
      line = line.trim().replace(/^>\s*/, "");
      if (!line) continue;
      const head = /^#{1,4}\s*(.+?)\s*#*$/.exec(line);
      if (head) { flush(list); wrap.append(el("h2", "", head[1].replace(/\*\*/g, ""))); continue; }
      const bullet = /^([-•*]|\d+[.)])\s+/.test(line);
      line = line.replace(/^([-•*]|\d+[.)])\s+/, "");
      const note = /^(note|important|caution|warning)\s*:\s*/i.exec(line);
      if (note) {
        flush(list);
        const box = el("p", "note-box");
        box.dataset.type = "";
        box.append(el("strong", "", note[1][0].toUpperCase() + note[1].slice(1).toLowerCase() + ": "));
        inline(box, line.slice(note[0].length));
        wrap.append(box);
      } else if (bullet) {
        const li = el("li");
        li.dataset.type = "";
        inline(li, line);
        list.push(li);
      } else {
        flush(list);
        const p = el("p");
        p.dataset.type = "";
        inline(p, line);
        wrap.append(p);
      }
    }
    flush(list);
  }
  if (!wrap.childNodes.length) wrap.append(el("p", "", "No answer."));
  return wrap;
}
