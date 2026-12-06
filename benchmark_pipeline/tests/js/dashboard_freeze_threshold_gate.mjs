/**
 * Frontend regression harness for the "Freeze Primary Threshold" button.
 *
 * Reproduces the exact reported Demo Main Results calibration --
 *   Demo Core dataset, subset / matched_deployment, budget 8,
 *   rulereveal_direct, action / graded, tolerance 0.05,
 *   threshold 0.500, accepted 11 of 13, accepted-calibration MAE 0.008,
 *   minimum accepted 10, status "threshold_found"
 * -- by running the REAL <script> from static/dashboard.html in a DOM stub
 * and driving loadCalibration() against stubbed API responses.
 *
 * Asserts:
 *   1. An eligible, not-yet-frozen Demo calibration leaves Freeze ENABLED
 *      with no gate reason, and clicking it POSTs the confirmed 0.05 freeze.
 *   2. Demo/synthetic source data does not gate the button.
 *   3. When a threshold IS already frozen, the button is disabled AND the
 *      exact reason is rendered beside it (not tooltip-only), and the
 *      "Frozen threshold ID" row shows the real id -- never the stale
 *      "not yet frozen" that made the disabled button look like a bug.
 *   4. The previous result's frozen id never leaks into the next result.
 *
 * Usage: node tests/js/dashboard_freeze_threshold_gate.mjs <repo-root>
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
    id: id || "", _html: "", _text: "", attributes: {}, dataset: {},
    style: { setProperty() {}, removeProperty() {} },
    hidden: false, disabled: false, title: "", value: "", checked: false,
    files: null, options: [], children: [], tabIndex: 0, className: "", listeners: {},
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
    appendChild(c) { this.children.push(c); return c; },
    removeChild(c) { this.children = this.children.filter((x) => x !== c); },
    prepend(c) { this.children.unshift(c); },
    remove() {}, focus() {}, blur() {}, scrollIntoView() {}, closest() { return null; },
    querySelector() { return null; },
    querySelectorAll() { return []; },
    insertAdjacentHTML(_p, h) { this.innerHTML = this._html + h; },
    click() { (this.listeners.click || []).forEach((fn) => fn({ preventDefault() {}, target: this })); },
    get innerHTML() { return this._html; },
    set innerHTML(h) {
      this._html = String(h);
      this._text = stripTags(h);
      for (const m of String(h).matchAll(/<(\w+)[^>]*\sid="([^"]+)"/g)) {
        const child = makeEl(m[1], m[2]);
        const lm = new RegExp(`<${m[1]}[^>]*\\sid="${m[2]}"[^>]*>([^<]*)`).exec(h);
        child._text = lm ? lm[1].trim() : "";
        if (/\shidden(\s|>)/.test(new RegExp(`<${m[1]}[^>]*\\sid="${m[2]}"[^>]*>`).exec(h)?.[0] || "")) child.hidden = true;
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

const documentStub = {
  documentElement: makeEl("html"),
  body: makeEl("body"),
  getElementById(id) {
    if (!registry.has(id)) registry.set(id, makeEl("div", id));
    return registry.get(id);
  },
  createElement(tag) { return makeEl(tag); },
  createTextNode(t) { return { textContent: t }; },
  querySelector() { return null; },
  querySelectorAll() { return []; },
  addEventListener() {}, removeEventListener() {},
};

/* ---------------- controlled fetch ---------------- */

let routes = {};
let bootPhase = true;
const requests = [];

const jsonResponse = (body, status = 200) => ({
  ok: status >= 200 && status < 300, status,
  headers: { get: () => null },
  json: async () => body,
  blob: async () => ({}),
});

function fetchStub(url, options) {
  if (bootPhase) return new Promise(() => {});
  requests.push({ url: String(url), method: (options && options.method) || "GET", body: options && options.body });
  const key = Object.keys(routes).find((k) => String(url).includes(k));
  if (!key) return Promise.resolve(jsonResponse({ detail: `unrouted ${url}` }, 404));
  return Promise.resolve(routes[key](String(url), options));
}

/* ---------------- run the real dashboard script ---------------- */

const ctx = {
  console, document: documentStub,
  location: { href: "http://localhost/", assign() {}, replace() {}, origin: "http://localhost", pathname: "/", search: "" },
  navigator: { userAgent: "harness" },
  fetch: fetchStub, setTimeout, clearTimeout, setInterval: () => 0, clearInterval, queueMicrotask,
  URL: { createObjectURL: () => "blob:stub", revokeObjectURL: () => {} },
  URLSearchParams,
  Blob: class { constructor(p) { this.parts = p; } },
  FormData: class { append() {} },
  getComputedStyle: () => ({ getPropertyValue: () => "" }),
  requestAnimationFrame: (fn) => setTimeout(fn, 0),
  __harness: {},
};
ctx.window = ctx; ctx.self = ctx; ctx.globalThis = ctx;
ctx.window.confirm = () => true;
ctx.window.alert = () => {};
ctx.window.open = () => ({ focus() {} });
ctx.window.matchMedia = () => ({ matches: false, addEventListener() {}, addListener() {} });
ctx.window.location = ctx.location;

const driver = `
__harness.run = async (fn) => fn({ state, loadCalibration, loadFrozenThreshold });
`;

vm.createContext(ctx);
vm.runInContext(source + driver, ctx, { filename: "dashboard.html<script>" });
await new Promise((r) => setTimeout(r, 10));
bootPhase = false;

/* ---------------- the reported Demo Main Results calibration ---------------- */

const RESULT_ID = "seed_2099_cfg_8f11d6007bac/subset/matched_deployment/action/graded/inputs_33672fe71519";
const CALIB_ID = "ba09fa365285f38bc1730f4a5a5109b76cf404ba77042bc9466bd72360641795";
const FROZEN_ID = "b910dd654f94e641662d5fc4f0e795ca46b19ca104e7da88ef815f596cad5bdd";

const CALIBRATION = {
  status: "computed",
  calibration_analysis_id: CALIB_ID,
  method: "rulereveal_direct",
  num_calibration_agents: 13,
  // Demo Core dataset -- demo/synthetic must NOT gate freezing.
  matrix_data_source: "demo_synthetic",
  source_data_status: null,
  suggested_threshold: {
    status: "threshold_found", threshold: 0.5,
    selection_rule: "largest_coverage_subject_to_calibration_mae",
    maximum_calibration_mae: 0.05, minimum_accepted_count: 10,
    calibration_coverage: 0.8461538461538461,
    calibration_accepted_mae: 0.008059232424242418,
    num_accepted: 11, num_abstained: 2,
  },
  predictions: [], novelty_scores: [], risk_coverage: [],
};

const FROZEN_PAYLOAD = {
  frozen_threshold_id: FROZEN_ID, status: "frozen", threshold: 0.5,
  rule_status: "confirmed_primary", calibration_coverage: 0.8461538461538461,
  calibration_accepted_mae: 0.008059232424242418, minimum_accepted_count: 10,
  maximum_calibration_mae: 0.05, budget: 8, method: "rulereveal_direct",
  domain: "subset", deployment_condition: "matched_deployment",
  distance_type: "action", distance_mode: "graded",
  menu_run_id: "seed_2099_cfg_8f11d6007bac", result_id: RESULT_ID,
  calibration_analysis_id: CALIB_ID, source_data_status: null,
};

const failures = [];
const check = (name, cond, detail) => {
  if (cond) console.log(`PASS ${name}`);
  else { failures.push(name); console.log(`FAIL: ${name}${detail ? ` -- ${detail}` : ""}`); }
};

// getElementById auto-vivifies, so the "Frozen threshold ID" value must be
// read from what loadCalibration ACTUALLY rendered -- otherwise a build that
// never gives the cell an id (and therefore can never correct it) would
// still appear to pass.
function frozenIdRow() {
  const contentHtml = documentStub.getElementById("calibration-content").innerHTML;
  const m = /<tr><td>Frozen threshold ID<\/td><td[^>]*>([^<]*)</.exec(contentHtml);
  const declaresCell = /id="calibration-frozen-threshold-id-cell"/.test(contentHtml);
  return {
    declaresCell,
    // The live cell only exists if the render declared it; otherwise the
    // rendered-once value is all the user will ever see.
    value: declaresCell
      ? documentStub.getElementById("calibration-frozen-threshold-id-cell").textContent
      : (m ? m[1].trim() : null),
  };
}

const gate = () => {
  const row = frozenIdRow();
  return {
    disabled: documentStub.getElementById("freeze-threshold-btn").disabled,
    title: documentStub.getElementById("freeze-threshold-btn").title,
    reason: documentStub.getElementById("freeze-gate-reason").textContent,
    reasonHidden: documentStub.getElementById("freeze-gate-reason").hidden,
    idCell: row.value,
    idCellIsUpdatable: row.declaresCell,
  };
};

let frozen = false;

function installRoutes() {
  routes = {
    "/calibration/sensitivity": () => jsonResponse({ rows: [], minimum_accepted_count: 10, primary_tolerance: 0.05, calibration_analysis_id: CALIB_ID }),
    [`/calibration/${CALIB_ID}/threshold`]: () =>
      jsonResponse(frozen ? { status: "frozen", active: FROZEN_PAYLOAD, all: [FROZEN_PAYLOAD] } : { status: "not_frozen", historical: [] }),
    "/calibration/freeze-threshold": (_u, opts) => {
      const body = JSON.parse(opts.body);
      if (body.maximum_calibration_mae !== 0.05 || body.confirm !== true) return jsonResponse({ detail: "rejected" }, 400);
      frozen = true;
      return jsonResponse(FROZEN_PAYLOAD);
    },
    "/calibration?": () => jsonResponse(CALIBRATION),
  };
}
installRoutes();

await ctx.__harness.run(async ({ state, loadCalibration }) => {
  state.resultConfig = {
    domain: "subset", deployment_condition: "matched_deployment", budget_max: 8,
    distance_type: "action", mode: "graded",
  };

  /* --- 1. eligible + not yet frozen --------------------------------- */
  await loadCalibration(RESULT_ID, "rulereveal_direct");
  let g = gate();
  check("eligible, unfrozen Demo calibration leaves Freeze ENABLED", g.disabled === false, JSON.stringify(g));
  check("no gate reason is shown when nothing gates the freeze", g.reason === "" && g.reasonHidden === true, JSON.stringify(g));
  check("Frozen threshold ID reads 'not yet frozen' when truly unfrozen", g.idCell === "not yet frozen", g.idCell);
  const content = documentStub.getElementById("calibration-content").textContent;
  check("panel shows the reported eligible calibration", content.includes("Eligible threshold found (not yet frozen)"), content.slice(0, 120));

  /* --- 2. clicking Freeze issues the confirmed 0.05 freeze ---------- */
  requests.length = 0;
  const btn = documentStub.getElementById("freeze-threshold-btn");
  await Promise.all((btn.listeners.click || []).map((fn) => fn({ preventDefault() {} })));
  await new Promise((r) => setTimeout(r, 20));
  const freezeReq = requests.find((r) => r.url.includes("freeze-threshold") && r.method === "POST");
  check("clicking Freeze POSTs a freeze request", !!freezeReq, JSON.stringify(requests.map((r) => r.method + " " + r.url)));
  const sent = freezeReq ? JSON.parse(freezeReq.body) : {};
  check("freeze binds the exact calibration analysis and confirmed tolerance",
        sent.calibration_analysis_id === CALIB_ID && sent.maximum_calibration_mae === 0.05
        && sent.method === "rulereveal_direct" && sent.confirm === true, JSON.stringify(sent));
  check("freeze targets this result's own endpoint", freezeReq && freezeReq.url.includes(RESULT_ID), freezeReq && freezeReq.url);

  /* --- 3. after freezing: disabled WITH a visible reason ------------ */
  g = gate();
  check("after a successful freeze the button is disabled", g.disabled === true, JSON.stringify(g));
  check("the gate reason is rendered BESIDE the button, not tooltip-only",
        g.reason.includes("Already frozen and active") && g.reasonHidden === false, JSON.stringify(g));
  check("the gate reason names the frozen_threshold_id",
        g.reason.includes(FROZEN_ID.slice(0, 12)), g.reason);
  check("the Frozen threshold ID row is addressable so it can be corrected after loading",
        g.idCellIsUpdatable === true, "the rendered row has no id -- it can never be updated");
  check("Frozen threshold ID row shows the real id, never a stale 'not yet frozen'",
        g.idCell === FROZEN_ID, g.idCell);

  /* --- 4. a FRESH load of the already-frozen result ----------------- */
  // This is the exact reported reproduction: the panel used to render
  // "not yet frozen" from an unloaded state while disabling the button.
  await loadCalibration(RESULT_ID, "rulereveal_direct");
  g = gate();
  check("fresh load of an already-frozen result still disables Freeze", g.disabled === true, JSON.stringify(g));
  check("fresh load never contradicts itself with 'not yet frozen'",
        g.idCellIsUpdatable === true && g.idCell === FROZEN_ID, JSON.stringify(g));
  check("fresh load shows the gate reason beside the button",
        g.reason.includes("Already frozen and active") && g.reasonHidden === false, JSON.stringify(g));

  /* --- 5. no cross-result leakage ----------------------------------- */
  frozen = false;
  await loadCalibration(RESULT_ID, "rulereveal_direct");
  g = gate();
  check("navigating to an unfrozen result re-enables Freeze and clears the reason",
        g.disabled === false && g.reason === "" && g.idCell === "not yet frozen", JSON.stringify(g));
});

console.log(failures.length ? `\n${failures.length} check(s) failed` : "\nall checks passed");
process.exit(failures.length ? 1 : 0);
