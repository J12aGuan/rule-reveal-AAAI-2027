/**
 * Frontend regression harness for the three simplified data-upload sections
 * (Upload a Matrix Bundle / Deployed Algorithms / LLM Case Study).
 *
 * Runs the REAL <script> block out of static/dashboard.html inside a minimal
 * DOM stub and drives the actual handlers, proving that the presentation-only
 * simplification did not weaken behavior:
 *
 *   1. the three matrix count cards are computed from the ACTIVE bundle's
 *      /agents response (they follow the response when it changes, and show
 *      em dashes when no bundle is active);
 *   2. none of the removed verbose Agent-data panels are painted;
 *   3. upload still stages + validates, a failure is still visible as a
 *      concise actionable message, and Publish stays disabled while invalid;
 *   4. publishing still requires an explicit confirmation and posts confirm;
 *   5. Demo and External deletion are independent per population, pin the
 *      dataset id shown, require confirmation, and never touch another
 *      population or the sibling track;
 *   6. an empty slot renders a disabled "No data to delete" button that
 *      issues no request.
 *
 * Usage: node tests/js/dashboard_upload_sections.mjs <repo-root>
 * Prints "PASS"/"FAIL: ..." lines and exits non-zero on any failure.
 */
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

const repoRoot = process.argv[2] || path.resolve(import.meta.dirname, "..", "..");
const html = fs.readFileSync(path.join(repoRoot, "static", "dashboard.html"), "utf8");
const source = /<script>([\s\S]*)<\/script>/.exec(html)[1];

/* ---------------- minimal auto-vivifying DOM ----------------
   Unlike the download harness's stub, this one parses tag attributes, so
   `disabled` and `data-dataset-id` on freshly rendered controls behave the
   way the real DOM makes them behave (the delete controls depend on both). */

const registry = new Map();
const stripTags = (s) => String(s).replace(/<[^>]*>/g, " ").replace(/\s+/g, " ").trim();

function parseAttributes(raw) {
  const attrs = {};
  for (const m of String(raw).matchAll(/([\w:-]+)(?:="([^"]*)")?/g)) {
    if (!m[1]) continue;
    attrs[m[1]] = m[2] === undefined ? "" : m[2];
  }
  return attrs;
}

function camel(name) {
  return name.replace(/-([a-z])/g, (_, c) => c.toUpperCase());
}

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
      // Register every id the fragment declares, with its attributes, so
      // getElementById finds the freshly rendered controls exactly like a
      // real innerHTML parse would.
      for (const m of String(h).matchAll(/<(\w+)([^>]*)>([^<]*)/g)) {
        const attrs = parseAttributes(m[2]);
        if (!attrs.id) continue;
        const child = makeEl(m[1], attrs.id);
        child.attributes = attrs;
        child.disabled = "disabled" in attrs;
        child.className = attrs.class || "";
        for (const [k, v] of Object.entries(attrs)) {
          if (k.startsWith("data-")) child.dataset[camel(k.slice(5))] = v;
        }
        child._text = (m[3] || "").trim();
        child._html = child._text;
        registry.set(attrs.id, child);
        this.children.push(child);
      }
    },
    get textContent() { return this._text; },
    set textContent(t) { this._text = String(t); this._html = String(t); },
  };
  if (id) registry.set(id, el);
  return el;
}

const navigations = [];
const savedDownloads = [];

const locationStub = {
  _href: "http://localhost/",
  get href() { return this._href; },
  set href(v) { navigations.push({ kind: "location.href", url: v }); this._href = v; },
  assign(v) { navigations.push({ kind: "location.assign", url: v }); },
  replace(v) { navigations.push({ kind: "location.replace", url: v }); },
  reload() { navigations.push({ kind: "location.reload" }); },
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
let requests = [];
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

function fetchStub(url, options) {
  if (bootPhase) return new Promise(() => {});
  const record = { url: String(url), method: (options && options.method) || "GET", body: options && options.body };
  requests.push(record);
  const route = Object.keys(routes).find((k) => String(url).includes(k));
  const handler = route ? routes[route] : null;
  if (!handler) return Promise.resolve(jsonResponse({ detail: `unrouted ${url}` }, 404));
  return Promise.resolve(handler(record));
}

/* ---------------- run the real dashboard script ---------------- */

let confirmAnswer = true;
const confirmMessages = [];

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
  FormData: class { append(k, v) { (this.entries ||= []).push([k, v]); } },
  getComputedStyle: () => ({ getPropertyValue: () => "" }),
  requestAnimationFrame: (fn) => setTimeout(fn, 0),
  __harness: {},
};
ctx.window = ctx;
ctx.self = ctx;
ctx.globalThis = ctx;
ctx.window.confirm = (message) => { confirmMessages.push(String(message)); return confirmAnswer; };
ctx.window.alert = () => {};
ctx.window.open = (url, target) => {
  if (!target || target === "_self") navigations.push({ kind: "window.open", url });
  return { focus() {} };
};
ctx.window.matchMedia = () => ({ matches: false, addEventListener() {}, addListener() {} });
ctx.window.location = locationStub;

const realCreate = documentStub.createElement;
documentStub.createElement = (tag) => {
  const el = realCreate(tag);
  if (String(tag).toLowerCase() === "a") {
    el.click = () => {
      if (el.download) savedDownloads.push({ filename: el.download, href: el.href });
      else navigations.push({ kind: "anchor-click-no-download", url: el.href });
    };
  }
  return el;
};

// Driver appended to the script so it shares the script's lexical scope.
const driver = `
__harness.run = async (steps) => {
  state.runId = "RUN";
  state.studyId = null;
  return steps({ state, renderAgentData, renderAgentDataSlots, renderAgentCountCardsHtml });
};
`;

vm.createContext(ctx);
vm.runInContext(source + driver, ctx, { filename: "dashboard.html<script>" });
await new Promise((r) => setTimeout(r, 10));
bootPhase = false;

/* ---------------- helpers ---------------- */

const failures = [];
const check = (name, cond, detail) => {
  if (cond) console.log(`PASS ${name}`);
  else { failures.push(name); console.log(`FAIL: ${name}${detail ? ` -- ${detail}` : ""}`); }
};
const byId = (id) => documentStub.getElementById(id);
const clickAndWait = async (id) => {
  const btn = byId(id);
  await Promise.all((btn.listeners.click || []).map((fn) => fn({ preventDefault() {} })));
  await new Promise((r) => setTimeout(r, 0));
  return btn;
};

const AGENTS_BODY = (over = {}) => ({
  matrices_available: true,
  matrix_status: "valid_external",
  data_source: "external",
  data_source_by_split: { reference: "external", calibration: "external", test: "external" },
  matrix_availability: [],
  has_agent_registry: true,
  has_heldout_predictions: false,
  legacy_held_out_agent_ids: [],
  num_reference_agents: 18,
  num_calibration_agents: 13,
  num_test_agents: 8,
  reference_agents: [{ agent_id: "a1", agent_family: "f", current_prior: 0.5 }],
  ...over,
});

const slotsBody = (demo, external) => ({
  tracks: {
    demo: demo ? { present: true, dataset_id: demo } : { present: false },
    external: external ? { present: true, dataset_id: external } : { present: false },
  },
});

/* ---------------- 1. matrix counts come from the active bundle ------------- */

routes = { "/agents": () => jsonResponse(AGENTS_BODY()) };
await ctx.__harness.run(async ({ renderAgentData }) => {
  await renderAgentData("RUN");
  const text = byId("agent-data-content").textContent;
  check("matrix count cards render the active bundle's three counts",
        /Reference agents 18/.test(text) && /Calibration agents 13/.test(text) && /Test agents 8/.test(text), text);

  // Same page, a different active bundle -> the cards must follow the API.
  routes = { "/agents": () => jsonResponse(AGENTS_BODY({ num_reference_agents: 7, num_calibration_agents: 5, num_test_agents: 3 })) };
  await renderAgentData("RUN");
  const updated = byId("agent-data-content").textContent;
  check("counts are not hardcoded -- they follow the /agents response",
        /Reference agents 7/.test(updated) && /Calibration agents 5/.test(updated) && /Test agents 3/.test(updated), updated);

  // No active bundle -> em dashes, consistently, never a fake zero.
  routes = { "/agents": () => jsonResponse(AGENTS_BODY({ matrices_available: false, num_reference_agents: 0, num_calibration_agents: null, num_test_agents: null })) };
  await renderAgentData("RUN");
  const empty = byId("agent-data-content").textContent;
  check("no active bundle renders em dashes for all three counts",
        (empty.match(/—/g) || []).length === 3, empty);
});

/* ---------------- 2. no verbose Agent-data panels remain ------------------- */

routes = { "/agents": () => jsonResponse(AGENTS_BODY({ data_source: "demo_synthetic", matrix_status: "valid_demo" })) };
await ctx.__harness.run(async ({ renderAgentData }) => {
  await renderAgentData("RUN");
  const text = byId("agent-data-content").textContent;
  const forbidden = [
    "Current published-data status", "Per-split provenance", "Matrix availability",
    "Agent registry", "Demo / synthetic core agent data", "Published Demo",
    "DEMO / SYNTHETIC", "Validation status", "Final-paper eligibility",
  ];
  const found = forbidden.filter((f) => text.includes(f));
  check("removed Agent-data panels are not rendered", found.length === 0, `still rendered: ${found.join(", ")}`);
});

/* ---------------- 3. upload still validates; failure stays visible --------- */

const INVALID_STAGE = {
  staging_id: "STAGE-BAD", valid: false, data_source: "external", final_paper_eligible: false,
  bundle_errors: ["missing required file: agent_registry.csv"],
  files: [{ path: "reference/actions.csv", status: "missing", details: "not found" }],
};
const VALID_STAGE = {
  staging_id: "STAGE-OK", valid: true, data_source: "external", final_paper_eligible: true,
  bundle_errors: [], files: [{ path: "reference/actions.csv", status: "provenance_verified" }],
};

for (const [kind, fileInputId, stageBtnId, panelId, stageRoute] of [
  ["matrix bundle", "matrix-upload-file", "matrix-upload-stage-btn", "matrix-upload-staged-panel", "matrix-upload/stage"],
  ["deployed algorithms", "deployed-algorithm-upload-file", "deployed-algorithm-upload-stage-btn", "deployed-algorithm-upload-staged-panel", "deployed-algorithm-upload/stage"],
  ["LLM case study", "llm-upload-file", "llm-upload-stage-btn", "llm-upload-staged-panel", "llm-case-study-upload/stage"],
]) {
  byId(fileInputId).files = [{ name: "bundle.zip" }];

  routes = { [stageRoute]: () => jsonResponse(INVALID_STAGE) };
  await ctx.__harness.run(async () => {
    requests = [];
    await clickAndWait(stageBtnId);
    check(`${kind}: upload posts to the stage/validate endpoint`,
          requests.some((r) => r.url.includes(stageRoute) && r.method === "POST"),
          JSON.stringify(requests.map((r) => r.url)));
    const panelText = byId(panelId).textContent;
    check(`${kind}: a validation failure is still visible`,
          panelText.includes("Validation failed") && panelText.includes("agent_registry.csv"), panelText);
    check(`${kind}: the failure message stays concise (one line, no JSON dump)`,
          !panelText.includes("staging_id") && panelText.length < 220, panelText);
    check(`${kind}: Publish is disabled while the bundle is invalid`,
          byId(`${panelId === "matrix-upload-staged-panel" ? "matrix" : panelId.replace("-upload-staged-panel", "")}-upload-publish-btn`).disabled === true);
  });

  routes = { [stageRoute]: () => jsonResponse(VALID_STAGE) };
  await ctx.__harness.run(async () => {
    await clickAndWait(stageBtnId);
    const panelText = byId(panelId).textContent;
    check(`${kind}: a passing validation is reported`, panelText.includes("Validation passed"), panelText);
    const publishId = `${panelId === "matrix-upload-staged-panel" ? "matrix" : panelId.replace("-upload-staged-panel", "")}-upload-publish-btn`;
    check(`${kind}: Publish is enabled once validation passed`, byId(publishId).disabled === false);
  });
}

/* ---------------- 4. publishing still confirms and posts confirm ----------- */

routes = {
  "matrix-upload/stage": () => jsonResponse(VALID_STAGE),
  "matrix-upload/publish": () => jsonResponse({ backed_up_to: null, track: "external" }),
  "/agents": () => jsonResponse(AGENTS_BODY()),
  "agent-data/core/slots": () => jsonResponse(slotsBody("core-demo-id", "core-external-id")),
  "readiness": () => jsonResponse({ readiness: "blocked", bundle_filename: "b.zip", required_inputs: [], completed_components: [], missing_components: [], blocking_reasons: [] }),
};
await ctx.__harness.run(async () => {
  byId("matrix-upload-file").files = [{ name: "bundle.zip" }];
  await clickAndWait("matrix-upload-stage-btn");

  confirmAnswer = false;
  requests = [];
  await clickAndWait("matrix-upload-publish-btn");
  check("declining the publish confirmation publishes nothing",
        !requests.some((r) => r.url.includes("matrix-upload/publish")), JSON.stringify(requests.map((r) => r.url)));

  confirmAnswer = true;
  requests = [];
  await clickAndWait("matrix-upload-publish-btn");
  await new Promise((r) => setTimeout(r, 5));
  const publish = requests.find((r) => r.url.includes("matrix-upload/publish"));
  check("confirming publishes with an explicit confirm flag",
        !!publish && JSON.parse(publish.body).confirm === true, publish && publish.body);
  check("publishing refreshes the counts from the newly active bundle",
        byId("agent-data-content").textContent.includes("Reference agents 18"),
        byId("agent-data-content").textContent);
});

/* ---------------- 5/6. independent Demo / External deletion ---------------- */

const DELETED = new Set();
function slotRoutes() {
  return {
    "agent-data/core/slots": () => jsonResponse(slotsBody(DELETED.has("core:demo") ? null : "core-demo-id", DELETED.has("core:external") ? null : "core-external-id")),
    "agent-data/deployed_algorithm/slots": () => jsonResponse(slotsBody(DELETED.has("deployed_algorithm:demo") ? null : "da-demo-id", null)),
    "agent-data/llm_case_study/slots": () => jsonResponse(slotsBody(DELETED.has("llm_case_study:demo") ? null : "llm-demo-id", DELETED.has("llm_case_study:external") ? null : "llm-external-id")),
    "agent-data/core/delete": (r) => { DELETED.add(`core:${JSON.parse(r.body).track}`); return jsonResponse({ deleted: true }); },
    "agent-data/deployed_algorithm/delete": (r) => { DELETED.add(`deployed_algorithm:${JSON.parse(r.body).track}`); return jsonResponse({ deleted: true }); },
    "agent-data/llm_case_study/delete": (r) => { DELETED.add(`llm_case_study:${JSON.parse(r.body).track}`); return jsonResponse({ deleted: true }); },
    "/agents": () => jsonResponse(AGENTS_BODY()),
    "readiness": () => jsonResponse({ readiness: "blocked", bundle_filename: "b.zip", required_inputs: [], completed_components: [], missing_components: [], blocking_reasons: [] }),
  };
}

routes = slotRoutes();
await ctx.__harness.run(async ({ renderAgentDataSlots }) => {
  for (const population of ["core", "deployed_algorithm", "llm_case_study"]) {
    await renderAgentDataSlots(population);
    const text = byId(`${population}-slots-panel`).textContent;
    check(`${population}: Demo and External cards both render`, text.includes("Demo") && text.includes("External"), text);
  }

  check("a published slot shows its dataset id",
        byId("core-slots-panel").textContent.includes("core-demo-id"), byId("core-slots-panel").textContent);
  check("an empty slot renders a disabled 'No data to delete' button",
        byId("delete-deployed_algorithm-external-btn").disabled === true &&
        byId("deployed_algorithm-slots-panel").textContent.includes("No data to delete"));

  // Declining the confirmation must delete nothing.
  confirmAnswer = false;
  requests = [];
  await clickAndWait("delete-core-demo-btn");
  check("declining the delete confirmation deletes nothing",
        !requests.some((r) => r.url.includes("/delete")), JSON.stringify(requests.map((r) => r.url)));

  // Deleting the Demo track of one population touches only that slot.
  confirmAnswer = true;
  requests = [];
  await clickAndWait("delete-deployed_algorithm-demo-btn");
  await new Promise((r) => setTimeout(r, 5));
  const del = requests.find((r) => r.url.includes("/delete"));
  check("delete targets only the clicked population",
        !!del && del.url.includes("agent-data/deployed_algorithm/delete"), del && del.url);
  check("delete pins the track, the shown dataset id, and an explicit confirm",
        !!del && JSON.parse(del.body).track === "demo" && JSON.parse(del.body).expected_dataset_id === "da-demo-id" && JSON.parse(del.body).confirm === true,
        del && del.body);
  check("deleting one population never posts a delete for another",
        requests.filter((r) => r.url.includes("/delete")).length === 1,
        JSON.stringify(requests.filter((r) => r.url.includes("/delete")).map((r) => r.url)));

  // The other track / other populations survive.
  await renderAgentDataSlots("llm_case_study");
  check("another population's tracks are unaffected",
        byId("llm_case_study-slots-panel").textContent.includes("llm-demo-id") &&
        byId("llm_case_study-slots-panel").textContent.includes("llm-external-id"),
        byId("llm_case_study-slots-panel").textContent);

  requests = [];
  await clickAndWait("delete-core-external-btn");
  await new Promise((r) => setTimeout(r, 5));
  await renderAgentDataSlots("core");
  const coreText = byId("core-slots-panel").textContent;
  check("deleting External leaves the sibling Demo dataset published",
        coreText.includes("core-demo-id") && !coreText.includes("core-external-id"), coreText);
  check("the emptied External slot falls back to the disabled button",
        byId("delete-core-external-btn").disabled === true, coreText);
});

/* ---------------- nothing here navigates the page ------------------------- */

check("no upload/delete interaction navigated the dashboard", navigations.length === 0, JSON.stringify(navigations));

console.log(failures.length ? `\n${failures.length} check(s) failed` : "\nall checks passed");
process.exit(failures.length ? 1 : 0);
