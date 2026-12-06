/**
 * Frontend regression harness for the paper-bundle download buttons.
 *
 * Runs the REAL <script> block out of static/dashboard.html inside a minimal
 * DOM stub, then reproduces the exact WebKit/Safari failure mode that broke
 * Bundle 01 Demo:
 *
 *   1. Bundle 01 (core matrices) Demo readiness resolves and renders "ready".
 *   2. A sibling track's readiness request is STILL IN FLIGHT (the demo
 *      readiness endpoints take seconds server-side, so this is the normal
 *      state when a user clicks as soon as Bundle 01 turns ready).
 *   3. The user clicks "Download Demo Bundle".
 *
 * The stub models WebKit's actual behavior: any top-level navigation
 * (location.href/assign/replace, or a same-frame window.open) cancels every
 * in-flight fetch() on the page, which surfaced as
 * "Failed to load readiness: Load failed".
 *
 * The test asserts the download performs NO navigation, cancels nothing, and
 * still saves the ZIP -- and that the pending readiness request completes
 * normally.
 *
 * Usage: node tests/js/dashboard_download_no_navigation.mjs <repo-root>
 * Prints "PASS"/"FAIL: ..." lines and exits non-zero on any failure.
 */
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

const repoRoot = process.argv[2] || path.resolve(import.meta.dirname, "..", "..");
const html = fs.readFileSync(path.join(repoRoot, "static", "dashboard.html"), "utf8");
const source = /<script>([\s\S]*)<\/script>/.exec(html)[1];

/* ---------------- minimal auto-vivifying DOM ---------------- */

const registry = new Map();
const stripTags = (s) => String(s).replace(/<[^>]*>/g, " ").replace(/\s+/g, " ").trim();

function makeEl(tagName, id) {
  const el = {
    tagName: (tagName || "div").toUpperCase(),
    id: id || "",
    _html: "",
    _text: "",
    attributes: {},
    dataset: {},
    style: { setProperty() {}, removeProperty() {} },
    hidden: false,
    disabled: false,
    value: "",
    checked: false,
    files: null,
    options: [],
    children: [],
    tabIndex: 0,
    className: "",
    listeners: {},
    classList: {
      _s: new Set(),
      add(...c) { c.forEach((x) => this._s.add(x)); },
      remove(...c) { c.forEach((x) => this._s.delete(x)); },
      contains(c) { return this._s.has(c); },
      toggle(c, on) { if (on === undefined ? this._s.has(c) : !on) this._s.delete(c); else this._s.add(c); },
    },
    addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); },
    removeEventListener() {},
    setAttribute(k, v) { this.attributes[k] = String(v); },
    getAttribute(k) { return k in this.attributes ? this.attributes[k] : null; },
    removeAttribute(k) { delete this.attributes[k]; },
    appendChild(child) { this.children.push(child); return child; },
    removeChild(child) { this.children = this.children.filter((c) => c !== child); },
    remove() {},
    focus() {},
    blur() {},
    scrollIntoView() {},
    closest() { return null; },
    querySelector() { return null; },
    querySelectorAll() { return []; },
    insertAdjacentHTML(_pos, h) { this.innerHTML = this._html + h; },
    click() { (this.listeners.click || []).forEach((fn) => fn({ preventDefault() {}, target: this })); },
    get innerHTML() { return this._html; },
    set innerHTML(h) {
      this._html = String(h);
      this._text = stripTags(h);
      // Register every id the fragment declares so getElementById finds the
      // freshly rendered controls, exactly like a real innerHTML parse.
      for (const m of String(h).matchAll(/<(\w+)[^>]*\sid="([^"]+)"/g)) {
        const child = makeEl(m[1], m[2]);
        const labelMatch = new RegExp(`<${m[1]}[^>]*\\sid="${m[2]}"[^>]*>([^<]*)`).exec(h);
        child._text = labelMatch ? labelMatch[1].trim() : "";
        registry.set(m[2], child);
        this.children.push(child);
      }
    },
    get textContent() { return this._text; },
    set textContent(t) { this._text = String(t); this._html = String(t); },
  };
  if (id) registry.set(id, el);
  return el;
}

const savedDownloads = [];
const navigations = [];
const inFlight = new Set();

function cancelInFlight(why) {
  for (const req of [...inFlight]) req.cancel(why);
}

const locationStub = {
  _href: "http://localhost/",
  get href() { return this._href; },
  set href(v) { navigations.push({ kind: "location.href", url: v }); cancelInFlight("location.href"); this._href = v; },
  assign(v) { navigations.push({ kind: "location.assign", url: v }); cancelInFlight("location.assign"); },
  replace(v) { navigations.push({ kind: "location.replace", url: v }); cancelInFlight("location.replace"); },
  reload() { navigations.push({ kind: "location.reload", url: this._href }); cancelInFlight("location.reload"); },
  origin: "http://localhost",
  pathname: "/",
  search: "",
};

const documentStub = {
  documentElement: makeEl("html"),
  body: makeEl("body"),
  title: "",
  getElementById(id) {
    if (!registry.has(id)) registry.set(id, makeEl("div", id));
    return registry.get(id);
  },
  createElement(tag) { return makeEl(tag); },
  createTextNode(t) { return { textContent: t }; },
  querySelector() { return null; },
  querySelectorAll() { return []; },
  addEventListener() {},
  removeEventListener() {},
};

/* ---------------- controlled fetch ---------------- */

let routes = {};
// The dashboard's boot code (loadRuns/loadArchivedRuns/version) fires as soon
// as the script is evaluated. Those requests are irrelevant here, so during
// boot every fetch simply never settles -- the boot chains stop at their first
// await and no boot request pollutes the in-flight accounting below.
let bootPhase = true;

function jsonResponse(body, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    headers: { get: () => null },
    json: async () => body,
    blob: async () => ({ __kind: "json-blob" }),
  };
}

function zipResponse(filename, bytes) {
  return {
    ok: true,
    status: 200,
    headers: { get: (h) => (h.toLowerCase() === "content-disposition" ? `attachment; filename="${filename}"` : null) },
    json: async () => { throw new Error("not JSON"); },
    blob: async () => ({ __kind: "zip", size: bytes }),
  };
}

function fetchStub(url) {
  if (bootPhase) return new Promise(() => {});
  const route = Object.keys(routes).find((k) => String(url).includes(k));
  const handler = route ? routes[route] : null;
  let cancel;
  const p = new Promise((resolve, reject) => {
    const req = {
      url: String(url),
      cancel(why) {
        inFlight.delete(req);
        // WebKit surfaces a cancelled request as a bare TypeError "Load failed".
        const err = new TypeError("Load failed");
        err.__cancelledBy = why;
        reject(err);
      },
    };
    cancel = req.cancel;
    inFlight.add(req);
    const settle = (value) => { if (inFlight.has(req)) { inFlight.delete(req); resolve(value); } };
    if (!handler) { settle(jsonResponse({ detail: "unrouted" }, 404)); return; }
    handler(settle, String(url));
  });
  p.__cancel = cancel;
  return p;
}

/* ---------------- run the real dashboard script ---------------- */

const ctx = {
  console,
  document: documentStub,
  location: locationStub,
  navigator: { userAgent: "harness" },
  fetch: fetchStub,
  setTimeout,
  clearTimeout,
  setInterval: () => 0,
  clearInterval,
  queueMicrotask,
  URL: { createObjectURL: () => "blob:stub", revokeObjectURL: () => {} },
  URLSearchParams,
  Blob: class { constructor(parts) { this.parts = parts; } },
  FormData: class { append() {} },
  getComputedStyle: () => ({ getPropertyValue: () => "" }),
  requestAnimationFrame: (fn) => setTimeout(fn, 0),
  __harness: {},
};
ctx.window = ctx;
ctx.self = ctx;
ctx.globalThis = ctx;
ctx.window.confirm = () => true;
ctx.window.alert = () => {};
ctx.window.open = (url, target) => {
  // Only a same-frame open navigates the dashboard; "_blank" does not.
  if (!target || target === "_self") { navigations.push({ kind: "window.open", url }); cancelInFlight("window.open"); }
  return { focus() {} };
};
ctx.window.matchMedia = () => ({ matches: false, addEventListener() {}, addListener() {} });
ctx.window.location = locationStub;

// Anchor clicks with a download attribute are how a file is saved WITHOUT
// navigating; record them so the test can prove the ZIP was actually saved.
const realCreate = documentStub.createElement;
documentStub.createElement = (tag) => {
  const el = realCreate(tag);
  if (String(tag).toLowerCase() === "a") {
    el.click = () => {
      if (el.download) savedDownloads.push({ filename: el.download, href: el.href });
      else { navigations.push({ kind: "anchor-click-no-download", url: el.href }); cancelInFlight("anchor navigation"); }
    };
  }
  return el;
};

// Driver appended to the script so it shares the script's lexical scope
// (state / renderDeliverableCard are const/function declarations there).
const driver = `
__harness.run = async (steps) => {
  state.runId = "RUN";
  state.studyId = null;
  return steps({ state, renderDeliverableCard, refreshDeliverableCard });
};
`;

vm.createContext(ctx);
vm.runInContext(source + driver, ctx, { filename: "dashboard.html<script>" });
await new Promise((r) => setTimeout(r, 10));
bootPhase = false;

/* ---------------- the scenario ---------------- */

const READY_BODY = {
  readiness: "ready", paper_eligible: false, demo_eligible: true, stale: false,
  bundle_filename: "DEMO_ONLY_01_core_matrices_seed2099.zip", run_id: "RUN",
  full_config_hash: "abc", matrix_bundle_id: "bid", analysis_implementation_version: 1,
  source_snapshot: "deadbeefcafe", required_inputs: ["core matrices"],
  completed_components: ["core matrices"], missing_components: [], blocking_reasons: [],
};

let releaseSlowReadiness = null;
routes = {
  "core-matrices/demo-readiness": (settle) => settle(jsonResponse(READY_BODY)),
  // A sibling CARD (a different bundle type) a real user always has
  // pending at click time -- refreshAllDeliverableCards() fetches all
  // four bundle types concurrently via Promise.all.
  "robustness/demo-readiness": (settle) => { releaseSlowReadiness = () => settle(jsonResponse({ ...READY_BODY, readiness: "incomplete" })); },
  "core-matrices/demo-download": (settle) => setTimeout(() => settle(zipResponse("DEMO_ONLY_01_core_matrices_seed2099.zip", 818103)), 20),
};

const failures = [];
const check = (name, cond, detail) => {
  if (cond) console.log(`PASS ${name}`);
  else { failures.push(name); console.log(`FAIL: ${name}${detail ? ` -- ${detail}` : ""}`); }
};

await ctx.__harness.run(async ({ renderDeliverableCard }) => {
  await renderDeliverableCard("core_matrices", "demo");
  const badge = documentStub.getElementById("deliverable-status-core_matrices");
  check("bundle 01 demo renders ready before download", badge.textContent === "Ready", `badge=${badge.textContent}`);

  // Sibling CARD's readiness left deliberately in flight, as in the real
  // dashboard (refreshAllDeliverableCards fetches every card concurrently).
  const pendingSibling = renderDeliverableCard("robustness", "demo");
  await new Promise((r) => setTimeout(r, 5));
  check("sibling readiness request is in flight at click time", inFlight.size === 1, `inFlight=${inFlight.size}`);

  const btn = documentStub.getElementById("deliverable-download-core_matrices");
  check("download button exists and is enabled", !!btn && !btn.disabled);
  await Promise.all((btn.listeners.click || []).map((fn) => fn({ preventDefault() {} })));

  check("download performed no navigation", navigations.length === 0, JSON.stringify(navigations));
  check("ZIP was saved via a download anchor", savedDownloads.length === 1 && /\.zip$/.test(savedDownloads[0].filename),
        JSON.stringify(savedDownloads));

  releaseSlowReadiness();
  await pendingSibling;
  const sibling = documentStub.getElementById("deliverable-body-robustness");
  check("in-flight sibling readiness was not aborted by the download",
        !sibling.textContent.includes("Failed to load status"), sibling.textContent.slice(0, 160));
  check("bundle 01 demo is still ready after download",
        documentStub.getElementById("deliverable-status-core_matrices").textContent === "Ready");

  // Repeated downloads must keep working and stay non-navigating.
  await Promise.all((btn.listeners.click || []).map((fn) => fn({ preventDefault() {} })));
  await Promise.all((btn.listeners.click || []).map((fn) => fn({ preventDefault() {} })));
  check("repeated downloads still navigate nowhere", navigations.length === 0, JSON.stringify(navigations));
  check("repeated downloads each save a ZIP", savedDownloads.length === 3, `saved=${savedDownloads.length}`);
});

/* A genuine readiness failure must still be reported -- with the endpoint and
   HTTP status, never a bare "Load failed". */
routes = { "core-matrices/demo-readiness": (settle) => settle(jsonResponse({ detail: "boom" }, 503)) };
await ctx.__harness.run(async ({ renderDeliverableCard }) => {
  await renderDeliverableCard("core_matrices", "demo");
  const text = documentStub.getElementById("deliverable-body-core_matrices").textContent;
  check("genuine readiness failure is still surfaced", text.includes("Failed to load status"), text.slice(0, 200));
  check("readiness error names the endpoint", text.includes("core-matrices/demo-readiness"), text.slice(0, 200));
  check("readiness error names the HTTP status", text.includes("HTTP 503"), text.slice(0, 200));
});

/* Out-of-order response guard: an earlier, slow-to-resolve readiness fetch
   for a card must never overwrite a LATER request's correct render, even
   if the slow one settles after the fast one (e.g. Generate All's own
   post-completion refresh racing an earlier, still-in-flight tab-load
   refresh of the same card). */
{
  let releaseSlow = null;
  routes = {
    "main-results/demo-readiness": (settle) => {
      if (!releaseSlow) { releaseSlow = () => settle(jsonResponse({ ...READY_BODY, readiness: "incomplete", completed_components: ["x"] })); }
      else settle(jsonResponse(READY_BODY));
    },
  };
  await ctx.__harness.run(async ({ renderDeliverableCard }) => {
    const slow = renderDeliverableCard("main_results", "demo");
    await new Promise((r) => setTimeout(r, 5));
    const fast = renderDeliverableCard("main_results", "demo");
    await fast;
    releaseSlow();
    await slow;
    const text = documentStub.getElementById("deliverable-body-main_results").textContent;
    check("stale (earlier-issued, later-resolving) response never overwrites the newer render",
          text.includes("Ready"), text.slice(0, 160));
  });
}

console.log(failures.length ? `\n${failures.length} check(s) failed` : "\nall checks passed");
process.exit(failures.length ? 1 : 0);
