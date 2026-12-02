// Live NCM-S1 in the browser. The real 25M-parameter from-scratch model, exported to ONNX, runs on the
// viewer's device with ONNX Runtime Web (WASM). Nothing is precomputed and no server is called: the page
// renders the decision context exactly as training did, tokenises it with the GPT-2 BPE, runs the model's
// coarse-to-fine decode, and reads each field's option-letter logits. Every number you see is a real
// forward pass of the trained model.

import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.wasm.min.mjs";
import { encode } from "https://esm.sh/gpt-tokenizer@2.9.0/encoding/r50k_base";

// The int8-quantised NCM-S1 graph lives on the Hugging Face model repo (CORS-enabled, built for big files).
const MODEL_URL = "https://huggingface.co/j-raghavan/s1-ncm/resolve/main/web/ncm-s1-int8.onnx?v=2";
const PREFIX_LEN = 256;
const PAD_ID = 50257;                 // GPT-2 <|pad|>, the prefix pad the generator masks
const LETTER_ID = {};                 // A..Z -> single GPT-2 token id (A=32 ... Z=57)
"ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("").forEach((L, i) => (LETTER_ID[L] = 32 + i));

ort.env.wasm.numThreads = 1;          // GitHub Pages cannot send COOP/COEP, so no SharedArrayBuffer threads
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";

// ---------------------------------------------------------------------------
// The three decision families, transcribed field for field from ncm/forms.py. Option order matters: it is
// the order the training renderer assigned letters A, B, C, ... to.
// ---------------------------------------------------------------------------
const FAMILIES = {
  deploy_gate: {
    label: "Deploy gate",
    blurb: "A CI/CD release gate. Set the build state and watch the model fill the whole form at once.",
    controls: [
      { key: "tests", label: "Tests", type: "select", options: ["passed", "failed", "flaky"], value: "passed" },
      { key: "security_scan", label: "Security scan", type: "select", options: ["clean", "low", "high", "critical"], value: "clean" },
      { key: "coverage_pct", label: "Coverage %", type: "range", min: 55, max: 98, step: 1, value: 85 },
      { key: "approvals", label: "Approvals", type: "range", min: 0, max: 3, step: 1, value: 2 },
      { key: "change_size", label: "Change size", type: "select", options: ["small", "medium", "large"], value: "medium" },
    ],
    fields: [
      { name: "gate", instructions: "Decide the deploy gate for this change.",
        options: [["ship", "All gates pass, deploy"], ["hold", "Block until issues are fixed"], ["rollback", "Revert, the change is unsafe"]] },
      { name: "severity", instructions: "Rate the overall risk of shipping now.",
        options: [["0", "none"], ["1", "low"], ["2", "elevated"], ["3", "severe"]] },
      { name: "blocker", instructions: "Which gate is the primary blocker?",
        options: [["tests", "Test results"], ["security", "Security scan"], ["coverage", "Code coverage"], ["approvals", "Missing approvals"], ["none", "Nothing is blocking"]] },
      { name: "needs_review", instructions: "Does this change require a human review before merge?",
        options: [["true", "A human must review it"], ["false", "It can proceed without review"]] },
    ],
    // Consistency is read from the MODEL's own answers: a 'ship' gate with a blocker named is a contradiction.
    consistent: (a) => !(a.gate === "ship" && a.blocker !== "none"),
    inconsistentMsg: "ship with a blocker named",
  },
  invoice_approval: {
    label: "Invoice approval",
    blurb: "An accounts-payable decision. This is the hardest family, where coarse-to-fine wins most.",
    controls: [
      { key: "amount_usd", label: "Amount (USD)", type: "range", min: 50, max: 50000, step: 50, value: 5000 },
      { key: "remaining_budget_usd", label: "Remaining budget (USD)", type: "range", min: 1000, max: 40000, step: 500, value: 20000 },
      { key: "vendor_status", label: "Vendor status", type: "select", options: ["approved", "new", "flagged"], value: "approved" },
      { key: "purchase_order", label: "Purchase order on file", type: "toggle", value: true },
      { key: "possible_duplicate", label: "Possible duplicate", type: "toggle", value: false },
    ],
    fields: [
      { name: "decision", instructions: "Decide how to handle this invoice.",
        options: [["approve", "Pay it"], ["escalate", "Send for manager approval"], ["reject", "Do not pay"]] },
      { name: "over_budget", instructions: "Does the amount exceed the remaining budget?",
        options: [["true", "It is over budget"], ["false", "It is within budget"]] },
      { name: "amount_tier", instructions: "Place the amount on the spend tier.",
        options: [["0", "petty"], ["1", "standard"], ["2", "large"], ["3", "major"]] },
      { name: "reason", instructions: "What is the main reason for the decision?",
        options: [["duplicate", "Looks like a duplicate"], ["vendor", "Vendor status"], ["over_budget", "Exceeds budget"], ["no_po", "Missing purchase order"], ["none", "Nothing of concern"]] },
    ],
    consistent: (a) => (a.decision === "approve") === (a.reason === "none"),
    inconsistentMsg: "approve/reject disagrees with the stated reason",
  },
  sla_triage: {
    label: "SLA triage",
    blurb: "A support-ticket triage. Priority and routing have to agree with each other.",
    controls: [
      { key: "plan", label: "Plan", type: "select", options: ["free", "standard", "premium", "enterprise"], value: "standard" },
      { key: "impact", label: "Impact", type: "select", options: ["one_user", "team", "org", "all_customers"], value: "team" },
      { key: "has_workaround", label: "Has workaround", type: "toggle", value: true },
      { key: "hours_open", label: "Hours open", type: "range", min: 0, max: 48, step: 1, value: 6 },
    ],
    fields: [
      { name: "priority", instructions: "Assign a support priority.",
        options: [["p1", "Critical, page oncall"], ["p2", "High"], ["p3", "Normal"], ["p4", "Low"]] },
      { name: "impact_level", instructions: "Rate the customer impact.",
        options: [["0", "single user"], ["1", "team"], ["2", "organisation"], ["3", "all customers"]] },
      { name: "breach_risk", instructions: "Is this at risk of breaching its SLA?",
        options: [["true", "At risk of breach"], ["false", "Within SLA"]] },
      { name: "route", instructions: "Where should this be routed?",
        options: [["oncall", "Oncall engineer"], ["support", "Support team"], ["queue", "Backlog queue"]] },
    ],
    consistent: (a) => ((a.priority === "p1") === (a.route === "oncall")) && ((a.priority === "p4") === (a.route === "queue")),
    inconsistentMsg: "priority and routing disagree",
  },
};

// ---------------------------------------------------------------------------
// Context rendering, byte-for-byte what ncm/decisions.render_form + ncm/s1_tokenize build.
// ---------------------------------------------------------------------------
function pyVal(v) {
  if (typeof v === "boolean") return v ? "true" : "false";
  if (typeof v === "number") return String(v);
  return JSON.stringify(v);                 // string: quoted, same as python json.dumps for ASCII
}
function pyJSON(state, order) {
  // python json.dumps(state) default separators: ", " between items, ": " after keys, insertion order.
  return "{" + order.map((k) => JSON.stringify(k) + ": " + pyVal(state[k])).join(", ") + "}";
}
function fieldBlock(field, index) {
  const letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
  const lines = [`(${index}) ${field.instructions}`];
  field.options.forEach((o, k) => lines.push(` ${letters[k]}) ${o[1]}`));
  return lines.join("\n");
}
function renderContext(famKey, st) {
  const fam = FAMILIES[famKey];
  const stateText = pyJSON(st, Object.keys(st));   // serialise in the state's own key order
  const blocks = fam.fields.map((f, i) => fieldBlock(f, i + 1)).join("\n\n");
  return `State:\n${stateText}\n\n${blocks}\nAnswers:`;
}
function toPrefixIds(text) {
  let ids = encode(text);
  if (ids.length > PREFIX_LEN) ids = ids.slice(ids.length - PREFIX_LEN);   // keep the decision-relevant tail
  else ids = ids.concat(new Array(PREFIX_LEN - ids.length).fill(PAD_ID));
  return ids;
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------
let session = null;

async function fetchModelWithProgress(url, onProgress) {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`model fetch failed: HTTP ${resp.status}`);
  const total = Number(resp.headers.get("content-length")) || 0;
  const reader = resp.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    if (total) onProgress(received / total);
  }
  const buf = new Uint8Array(received);
  let off = 0;
  for (const c of chunks) { buf.set(c, off); off += c.length; }
  return buf.buffer;
}

async function loadModel(statusEl, barEl) {
  statusEl.textContent = "Downloading the model (about 55 MB, cached after the first visit)";
  const bytes = await fetchModelWithProgress(MODEL_URL, (p) => {
    barEl.style.width = `${Math.round(p * 100)}%`;
  });
  statusEl.textContent = "Starting the inference runtime";
  session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
  statusEl.textContent = "Model loaded, running on your device";
}

function softmax(xs) {
  const m = Math.max(...xs);
  const ex = xs.map((x) => Math.exp(x - m));
  const z = ex.reduce((a, b) => a + b, 0);
  return ex.map((x) => x / z);
}

async function infer(famKey, st) {
  const fam = FAMILIES[famKey];
  const ids = toPrefixIds(renderContext(famKey, st));
  const input = new ort.Tensor("int64", BigInt64Array.from(ids, (v) => BigInt(v)), [1, PREFIX_LEN]);
  const t0 = performance.now();
  const out = await session.run({ prefix_ids: input });
  const ms = performance.now() - t0;
  const logits = out.logits;
  const V = logits.dims[2];
  const data = logits.data;
  const answers = {};
  const rows = fam.fields.map((field, j) => {
    const base = j * V;
    const vals = field.options.map((_, k) => data[base + LETTER_ID["ABCDEFGHIJKLMNOPQRSTUVWXYZ"[k]]]);
    const probs = softmax(vals);
    let best = 0;
    for (let k = 1; k < probs.length; k++) if (probs[k] > probs[best]) best = k;
    answers[field.name] = field.options[best][0];
    return { name: field.name, key: field.options[best][0], text: field.options[best][1], conf: probs[best] };
  });
  return { rows, answers, ms };
}

// ---------------------------------------------------------------------------
// UI. `state` is the single source of truth: the controls and the free-text editor both write to it,
// and the model reads whatever it holds. Editing the text box lets you type any state directly.
// ---------------------------------------------------------------------------
let activeFamily = "deploy_gate";
let state = {};
let controlEls = [];
let running = false, queued = false;

function initState() {
  state = {};
  for (const c of FAMILIES[activeFamily].controls) state[c.key] = c.value;
}

function buildControls() {
  const panel = document.getElementById("controls");
  panel.innerHTML = "";
  controlEls = [];
  for (const c of FAMILIES[activeFamily].controls) {
    const wrap = document.createElement("div");
    wrap.className = "control";
    const label = document.createElement("label");
    label.textContent = c.label;
    wrap.appendChild(label);

    if (c.type === "select") {
      const sel = document.createElement("select");
      for (const o of c.options) {
        const opt = document.createElement("option");
        opt.value = o; opt.textContent = o; sel.appendChild(opt);
      }
      sel.value = String(state[c.key]);
      sel.addEventListener("change", () => { state[c.key] = sel.value; afterControlEdit(); });
      wrap.appendChild(sel);
      controlEls.push({ key: c.key, set: (v) => { sel.value = String(v); } });
    } else if (c.type === "toggle") {
      const btn = document.createElement("button");
      btn.className = "toggle";
      const paint = () => { btn.textContent = state[c.key] ? "true" : "false"; btn.dataset.on = !!state[c.key]; };
      paint();
      btn.addEventListener("click", () => { state[c.key] = !state[c.key]; paint(); afterControlEdit(); });
      wrap.appendChild(btn);
      controlEls.push({ key: c.key, set: () => paint() });
    } else if (c.type === "range") {
      const row = document.createElement("div");
      row.className = "range-row";
      const rng = document.createElement("input");
      rng.type = "range"; rng.min = c.min; rng.max = c.max; rng.step = c.step; rng.value = String(state[c.key]);
      const out = document.createElement("span");
      out.className = "range-val"; out.textContent = String(state[c.key]);
      rng.addEventListener("input", () => { state[c.key] = Number(rng.value); out.textContent = rng.value; afterControlEdit(); });
      row.appendChild(rng); row.appendChild(out);
      wrap.appendChild(row);
      controlEls.push({ key: c.key, set: (v) => { rng.value = String(v); out.textContent = String(v); } });
    }
    panel.appendChild(wrap);
  }
}

function syncControlsFromState() {
  for (const ce of controlEls) if (ce.key in state) ce.set(state[ce.key]);
}

function renderStateEditor() {
  const ta = document.getElementById("stateEditor");
  if (document.activeElement === ta) return;        // don't overwrite while the user is typing
  ta.value = JSON.stringify(state, null, 2);
  ta.dataset.invalid = "false";
  document.getElementById("stateError").textContent = "";
}

function onEditorInput() {
  const ta = document.getElementById("stateEditor");
  const err = document.getElementById("stateError");
  let parsed;
  try { parsed = JSON.parse(ta.value); }
  catch { ta.dataset.invalid = "true"; err.textContent = "invalid JSON"; return; }
  if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
    ta.dataset.invalid = "true"; err.textContent = "the state must be a JSON object"; return;
  }
  ta.dataset.invalid = "false"; err.textContent = "";
  state = parsed;
  syncControlsFromState();
  scheduleRun();
}

function afterControlEdit() { renderStateEditor(); scheduleRun(); }

function buildTabs() {
  const tabs = document.getElementById("tabs");
  tabs.innerHTML = "";
  for (const key of Object.keys(FAMILIES)) {
    const b = document.createElement("button");
    b.className = "tab"; b.textContent = FAMILIES[key].label; b.dataset.active = key === activeFamily;
    b.addEventListener("click", () => {
      activeFamily = key;
      document.querySelectorAll(".tab").forEach((t) => (t.dataset.active = t.textContent === FAMILIES[key].label));
      document.getElementById("blurb").textContent = FAMILIES[key].blurb;
      initState(); buildControls(); renderStateEditor(); scheduleRun();
    });
    tabs.appendChild(b);
  }
}

function renderAnswers(result) {
  const fam = FAMILIES[activeFamily];
  const panel = document.getElementById("answers");
  panel.innerHTML = "";
  for (const r of result.rows) {
    const row = document.createElement("div");
    row.className = "answer";
    row.innerHTML = `
      <div class="field-name">${r.name}</div>
      <div class="decision"><span class="key">${r.key}</span> <span class="text">${r.text}</span></div>
      <div class="confbar"><div class="conffill" style="width:${(r.conf * 100).toFixed(0)}%"></div></div>
      <div class="confnum">${(r.conf * 100).toFixed(1)}%</div>`;
    panel.appendChild(row);
  }
  const ok = fam.consistent(result.answers);
  const badge = document.getElementById("consistency");
  badge.textContent = ok ? "internally consistent" : `contradiction: ${fam.inconsistentMsg}`;
  badge.dataset.ok = ok;
  document.getElementById("latency").textContent = `whole form decided in ${result.ms.toFixed(0)} ms on your device`;
}

async function run() {
  if (!session) return;
  running = true;
  try {
    document.getElementById("promptView").textContent = renderContext(activeFamily, state);
    const result = await infer(activeFamily, state);
    renderAnswers(result);
  } catch (e) {
    document.getElementById("latency").textContent = `inference error: ${e.message}`;
  }
  running = false;
  if (queued) { queued = false; run(); }
}

let debounceTimer = null;
function scheduleRun() {
  if (running) { queued = true; return; }
  clearTimeout(debounceTimer);
  debounceTimer = setTimeout(run, 120);
}

async function main() {
  initState();
  buildTabs();
  buildControls();
  renderStateEditor();
  document.getElementById("blurb").textContent = FAMILIES[activeFamily].blurb;
  document.getElementById("stateEditor").addEventListener("input", onEditorInput);
  document.getElementById("stateEditor").addEventListener("blur", renderStateEditor);
  try {
    await loadModel(document.getElementById("status"), document.getElementById("progress"));
    document.getElementById("loader").dataset.done = "true";
    scheduleRun();
  } catch (e) {
    document.getElementById("status").textContent = `could not load the model: ${e.message}`;
  }
}

main();
