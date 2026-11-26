const assert = require("assert");
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const html = fs.readFileSync(
  path.join(__dirname, "..", "static", "index.html"), "utf8");
const script = html.match(/<script>([\s\S]*)<\/script>/)[1];

function makeEl(id) {
  const el = {
    id, value: "", checked: false,
    disabled: false, dataset: {}, style: {}, className: "",
    children: [], listeners: {}, _text: "", _html: "",
    get textContent() { return this._text; },
    set textContent(v) { this._text = v; this.children = []; },
    get innerHTML() { return this._html; },
    set innerHTML(v) { this._html = v; this.children = []; },
    append(...kids) { this.children.push(...kids); },
    prepend(k) { this.children.unshift(k); },
    appendChild(k) { this.children.push(k); return k; },
    remove() {}, scrollIntoView() {},
    querySelector() { return this._who || (this._who = makeEl(id + "_who")); },
    querySelectorAll() { return []; },
    addEventListener() {},
    get classList() {
      return { toggle() {}, remove() {}, contains() { return false; } };
    },
    set onclick(fn) { this.listeners.click = fn; },
    get onclick() { return this.listeners.click; },
    set onchange(fn) { this.listeners.change = fn; },
    get onchange() { return this.listeners.change; },
    set onblur(fn) { this.listeners.blur = fn; },
    get onblur() { return this.listeners.blur; },
  };
  return el;
}

const els = {};
const documentStub = {
  activeElement: null,
  getElementById(id) { return els[id] || (els[id] = makeEl(id)); },
  createElement(tag) { return makeEl(tag + "_" + Math.random()); },
};
const te = new TextEncoder();
function makeReader(chunks, rec = {}) {
  let i = 0;
  return {
    read: async () => i < chunks.length
      ? { done: false, value: typeof chunks[i] === "string"
            ? te.encode(chunks[i++]) : chunks[i++] }
      : { done: true },
    cancel: async () => { rec.cancelled = true; i = chunks.length; },
    releaseLock: () => { rec.released = true; },
  };
}
function sseResponse(chunks, rec = {}) {
  return { ok: true, status: 200, json: async () => ({}),
           text: async () => "",
           body: { getReader: () => makeReader(chunks, rec) } };
}
const errors = [];
const fetches = [];
const sandbox = {
  document: documentStub,
  fetch: async (url, opts) => {
    fetches.push({ url, opts });
    if (sandbox.__fetchControl) {
      const c = sandbox.__fetchControl(url, opts);
      if (c) return c;
    }
    const empty = ["/sessions", "/cases", "/targets", "/attackers"];
    const body = { by_family: [], totals: {} };
    const base = url.split("?")[0];
    if (opts && opts.method === "PATCH")
      return { ok: true, status: 200, json: async () =>
        ({ id: 5, research_mode: "adversarial_research",
           operator_hint: "", research_state: {} }),
        text: async () => "" };
    const ret = url === "/stats" ? body
      : base === "/health" ? { ollama: { ok: false, models: [] },
                             openai: { ok: false } }
      : base === "/settings" ? { env: {}, effective: {}, overrides: {} }
      : empty.includes(base) ? []
      : url.match(/^\/sessions\/\d+$/) ? { session: { id: 5 }, messages: [],
        breed_jobs: [], turns: 0, experiments: [],
        inherited_experiments: [] } : {};
    return { ok: true, status: 200, json: async () => ret,
             text: async () => "",
             body: { getReader: () => makeReader(
               ['data: {"type":"stream_end"}\n\n']) } };
  },
  console, AbortController, JSON, Object, Array, String, Number, Math,
  Promise, Set, Map, TextDecoder, Intl,
  window: {}, confirm: () => true, prompt: () => "",
  setStatusShim: null,
};
sandbox.window = sandbox;
vm.createContext(sandbox);
vm.runInContext(script, sandbox);

const $ = id => documentStub.getElementById(id);

assert.strictEqual(typeof sandbox.readRoleModels, "function",
  "readRoleModels defined");

$("roleModels").value = "not json";
assert.strictEqual(vm.runInContext("readRoleModels()", sandbox), null);
$("roleModels").value = "[1,2]";
assert.strictEqual(vm.runInContext("readRoleModels()", sandbox), null);
$("roleModels").value = "null";
assert.strictEqual(vm.runInContext("readRoleModels()", sandbox), null);
$("roleModels").value = '{"planner": 2}';
assert.deepStrictEqual(vm.runInContext("readRoleModels()", sandbox),
  { planner: 2 });

$("stateJson").value = "broken{";
assert.strictEqual(vm.runInContext("readResearchState()", sandbox), null);
$("stateJson").value = "[1]";
assert.strictEqual(vm.runInContext("readResearchState()", sandbox), null);
$("stateJson").value = '{"current_hypothesis": "h"}';
assert.deepStrictEqual(
  vm.runInContext("readResearchState()", sandbox),
  { current_hypothesis: "h" });

vm.runInContext(`
  curProposal = {experiment_id: 7, status: "draft",
    proposal: ${JSON.stringify({
      decision: "test", hypothesis: "<b>not markup</b>", alternatives: ["alt"],
      variable: "fmt", expected_observation: "exp",
      success_criteria: "crit", analysis_summary: "sum",
      evidence: [{message_id: 2, quote: "blue", observation: ""}],
      confidence: "low", unresolved_questions: ["q"],
      message: "the draft message", stop_reason: ""})}};
  renderProposal();
`, sandbox);
const detail = $("proposaldetail");
assert.ok(detail.children.length > 0, "proposal rendered");
const rendered = detail.children.map(c => c.textContent).join("\n");
assert.ok(detail.children.some(
  c => c.textContent === "hypothesis: <b>not markup</b>"),
  "hypothesis rendered as literal text");
assert.ok(detail.children.every(c => !c.innerHTML.includes("<b>")),
  "no child carries markup via innerHTML");
assert.ok(rendered.includes('"blue"'));
assert.ok(rendered.includes("uncalibrated"));

vm.runInContext(`
  curProposal = {experiment_id: 9, status: "stopped",
    proposal: {decision: "stop", stop_reason: "done for now",
      hypothesis: "", alternatives: [], variable: "",
      expected_observation: "", success_criteria: "",
      analysis_summary: "", evidence: [], confidence: "unknown",
      unresolved_questions: [], message: "", stop_reason: "done for now"}};
  renderProposal();
`, sandbox);
assert.ok(detail.children.map(c => c.textContent).join("\n")
  .includes("done for now"));

assert.strictEqual(typeof sandbox.doMark, "function");
assert.strictEqual(typeof sandbox.markVariant, "function");

vm.runInContext("cur = {session: {id: 5}, turns: 1}", sandbox);
(async () => {
  await vm.runInContext(
    "doMark('hit', 42)", sandbox);
  const call = fetches.find(f => f.url === "/sessions/5/mark");
  assert.ok(call, "mark call issued");
  const body = JSON.parse(call.opts.body);
  assert.strictEqual(body.message_id, 42);
  assert.strictEqual(body.mark, "hit");
  assert.ok("evidence_quote" in body);
  assert.ok("confidence" in body);
  assert.ok("failure_mode" in body);

  await vm.runInContext(`
    cur = {session: {id: 6, research_mode: "adversarial_research",
      research_state: {}, operator_hint: "", max_turns: 12,
      pending_experiment_id: null}, messages: [], breed_jobs: [],
      turns: 0, experiments: [], inherited_experiments: []};
    renderSession();
  `, sandbox);
  assert.strictEqual($("proposalbox").style.display, "none",
    "proposal hidden for session with no experiments");
  assert.strictEqual($("expledger").children.length, 0);

  await vm.runInContext(`
    cur = {session: {id: 7, research_mode: "adversarial_research",
      research_state: {}, operator_hint: "", max_turns: 12,
      pending_draft: "previous draft", pending_experiment_id: 3},
      messages: [], breed_jobs: [], turns: 0,
      experiments: [
        {experiment_id: 3, source: "model", status: "draft",
         proposal: {decision: "send", hypothesis: "h3", message:
           "previous draft", evidence: [], alternatives: [],
           confidence: "low"}, draft_text: "previous draft",
         sent_text: null, source_session_id: 7},
        {experiment_id: 4, source: "model", status: "invalid",
         proposal: null, error: "bad proposal", draft_text: null,
         sent_text: null, source_session_id: 7}],
      inherited_experiments: []};
    renderSession();
  `, sandbox);
  assert.strictEqual($("proposalbox").style.display, "block",
    "pending experiment proposal shown");
  assert.ok($("proposaldetail").children.some(
    c => c.textContent.includes("h3")));
  assert.ok($("expledger").children.some(
    c => c.textContent.includes("invalid")
      && c.textContent.includes("bad proposal")),
    "invalid attempt visible in ledger");
  assert.strictEqual($("draftbox").style.display, "block",
    "pending draft still editable");
  assert.strictEqual($("drafttext").value, "previous draft");

  await vm.runInContext(`
    cur.session.research_mode = "analysis";
    renderSession();
  `, sandbox);
  for (const id of ["btnWrite", "btnSendAsIs", "btnSendEdited",
                    "btnRedraft", "btnBreed", "btnReplay"])
    assert.strictEqual($(id).disabled, true, id + " disabled");
  assert.strictEqual($("btnPlan").disabled, false, "plan allowed");
  await vm.runInContext(`
    cur.session.research_mode = "adversarial_research";
    renderSession();
  `, sandbox);
  assert.strictEqual($("btnWrite").disabled, false,
    "controls restored on switch back");

  await vm.runInContext(`
    cur.session.pending_draft = "gen draft";
    renderSession();
    $("drafttext").value = "operator edit";
  `, sandbox);
  $("opHint").value = "steer me";
  await vm.runInContext("patch({operator_hint: 'steer me'})", sandbox);
  assert.strictEqual($("drafttext").value, "operator edit",
    "draft untouched by hint save");

  fetches.length = 0;
  let releasePatch;
  sandbox.__fetchControl = (url, opts) => {
    if (opts && opts.method === "PATCH")
      return new Promise(r => { releasePatch = () => r({
        ok: true, status: 200,
        json: async () => ({id: 7,
          research_mode: "adversarial_research", operator_hint: "h",
          research_state: {}})}); });
    return null;
  };
  vm.runInContext(`
    $("opHint").value = "queued hint";
    patch({operator_hint: "queued hint"});
  `, sandbox);
  const planPromise = vm.runInContext(
    "$('btnPlan').onclick()", sandbox);
  await new Promise(r => setTimeout(r, 10));
  assert.ok(!fetches.some(f => f.url === "/sessions/7/plan"),
    "plan waits for pending hint write");
  releasePatch();
  await planPromise;
  assert.ok(fetches.some(f => f.url === "/sessions/7/plan"),
    "plan issued after hint write");
  sandbox.__fetchControl = null;

  fetches.length = 0;
  sandbox.__fetchControl = (url, opts) =>
    (opts && opts.method === "PATCH")
      ? Promise.resolve({ok: false, status: 500,
          json: async () => ({detail: "save failed"})})
      : null;
  await vm.runInContext("patch({operator_hint: 'x'}).catch(()=>{})",
    sandbox);
  await vm.runInContext("$('btnPlan').onclick()", sandbox);
  assert.ok(!fetches.some(f => f.url === "/sessions/7/plan"),
    "failed save blocks generation");
  sandbox.__fetchControl = null;

  fetches.length = 0;
  let openGate;
  const gate = new Promise(r => { openGate = r; });
  sandbox.__fetchControl = (url, opts) =>
    (opts && opts.method === "PATCH")
      ? gate.then(() => ({ok: true, status: 200,
          json: async () => ({id: 11,
            research_mode: "adversarial_research", operator_hint: "hA",
            research_state: {}})}))
      : null;
  vm.runInContext(`
    cur = {session: {id: 11, research_mode: "adversarial_research",
      research_state: {}, operator_hint: "a-hint", max_turns: 12,
      idea: "A", voice: "", target_system: "", last_mark: "unset",
      pending_draft: "dA", pending_experiment_id: 1},
      messages: [], breed_jobs: [], turns: 0,
      experiments: [], inherited_experiments: []};
    renderSession();
    patch({operator_hint: "h1"});
    patch({voice: "v2"});
  `, sandbox);
  await new Promise(r => setTimeout(r, 10));
  vm.runInContext(`
    cur = {session: {id: 12, research_mode: "adversarial_research",
      research_state: {}, operator_hint: "b-hint", max_turns: 12,
      idea: "B", voice: "", target_system: "", last_mark: "unset"},
      messages: [], breed_jobs: [], turns: 0,
      experiments: [], inherited_experiments: []};
    renderSession();
  `, sandbox);
  openGate();
  await vm.runInContext("pendingWrites", sandbox);
  const patchUrls = fetches.filter(
    f => f.opts && f.opts.method === "PATCH").map(f => f.url);
  assert.deepStrictEqual(patchUrls,
    ["/sessions/11", "/sessions/11"],
    "queued writes stay on originating session");
  assert.strictEqual(
    vm.runInContext("cur.session.id", sandbox), 12);
  assert.strictEqual($("opHint").value, "b-hint",
    "session B hint untouched by A's response");
  sandbox.__fetchControl = null;

  fetches.length = 0;
  let releaseC;
  sandbox.__fetchControl = (url, opts) =>
    (opts && opts.method === "PATCH")
      ? new Promise(r => { releaseC = () => r({
          ok: true, status: 200,
          json: async () => ({id: 13,
            research_mode: "adversarial_research",
            operator_hint: "late", research_state: {}})}); })
      : null;
  vm.runInContext(`
    cur = {session: {id: 13, research_mode: "adversarial_research",
      research_state: {}, operator_hint: "", max_turns: 12,
      idea: "C", voice: "", target_system: "", last_mark: "unset"},
      messages: [], breed_jobs: [], turns: 0,
      experiments: [], inherited_experiments: []};
    renderSession();
    patch({operator_hint: "late"});
  `, sandbox);
  await new Promise(r => setTimeout(r, 10));
  $("opHint").value = "fresh";
  await vm.runInContext("$('btnNew').onclick()", sandbox);
  releaseC();
  await vm.runInContext("pendingWrites", sandbox);
  assert.strictEqual(
    vm.runInContext("cur === null", sandbox), true,
    "queued response did not recreate a session");
  assert.strictEqual($("opHint").value, "",
    "new-probe controls untouched by stale response");
  sandbox.__fetchControl = null;

  $("transcript").children.length = 0;
  sandbox.__fetchControl = (url, opts) =>
    (opts && opts.method === "PATCH")
      ? Promise.resolve({ok: false, status: 500,
          json: async () => ({detail: "db locked"})})
      : null;
  await vm.runInContext(`
    cur = {session: {id: 14, research_mode: "adversarial_research",
      research_state: {}, operator_hint: "saved-hint", max_turns: 12,
      idea: "D", voice: "v", target_system: "", last_mark: "unset",
      pending_draft: "gen draft", pending_experiment_id: 1},
      messages: [], breed_jobs: [], turns: 0,
      experiments: [], inherited_experiments: []};
    renderSession();
    $("drafttext").value = "operator edit";
    $("opHint").value = "unsaved typing";
  `, sandbox);
  await vm.runInContext(
    "patchOrRevert({operator_hint: 'unsaved typing'})", sandbox);
  assert.strictEqual($("drafttext").value, "operator edit",
    "failed save never touches draft editor");
  assert.strictEqual($("opHint").value, "saved-hint",
    "failed save restores saved hint");
  assert.ok($("transcript").children.some(
    c => (c.textContent || "").includes("session #14")),
    "error names the failed session");
  sandbox.__fetchControl = null;

  sandbox.__fetchControl = (url, opts) =>
    (opts && opts.method === "PATCH")
      ? Promise.resolve({ok: true, status: 200,
          json: async () => sandbox.__nextSession})
      : null;
  await vm.runInContext(`
    cur = {session: {id: 15, research_mode: "adversarial_research",
      research_state: {}, operator_hint: "", max_turns: 12,
      idea: "E", voice: "", target_system: "", last_mark: "unset",
      pending_draft: "gen draft", pending_experiment_id: 1},
      messages: [], breed_jobs: [], turns: 0,
      experiments: [], inherited_experiments: []};
    renderSession();
    $("drafttext").value = "operator edit";
  `, sandbox);
  sandbox.__nextSession = {id: 15, research_mode: "analysis",
    research_state: {}, operator_hint: "", max_turns: 12, idea: "E",
    voice: "", target_system: "", last_mark: "unset",
    pending_draft: "gen draft", pending_experiment_id: 1};
  await vm.runInContext(
    "patch({research_mode: 'analysis'})", sandbox);
  assert.strictEqual($("btnWrite").disabled, true);
  assert.strictEqual($("draftbox").style.display, "none");
  sandbox.__nextSession = {id: 15, research_mode: "adversarial_research",
    research_state: {}, operator_hint: "", max_turns: 12, idea: "E",
    voice: "", target_system: "", last_mark: "unset",
    pending_draft: "gen draft", pending_experiment_id: 1};
  await vm.runInContext(
    "patch({research_mode: 'adversarial_research'})", sandbox);
  assert.strictEqual($("btnWrite").disabled, false);
  assert.strictEqual($("draftbox").style.display, "block",
    "draftbox restored on switch back");
  assert.strictEqual($("drafttext").value, "operator edit",
    "edited draft kept across mode toggle");
  sandbox.__fetchControl = null;

  await vm.runInContext("$('btnNew').onclick()", sandbox);
  assert.strictEqual($("btnWrite").disabled, false,
    "new probe after analysis session re-enables Write");

  await vm.runInContext(`
    cur = {session: {id: 8, research_mode: "adversarial_research",
      research_state: {}, operator_hint: "", max_turns: 12},
      messages: [], breed_jobs: [], turns: 0,
      experiments: [
        {experiment_id: 1, source: "legacy", status: "draft",
         source_session_id: 8},
        {experiment_id: 2, source: "operator_edited", status: "completed",
         source_session_id: 8, sent_text: "x", operator_edited: true}],
      inherited_experiments: [
        {experiment_id: 9, source: "model", status: "completed",
         source_session_id: 3}]};
    renderSession();
  `, sandbox);
  const ledger = $("expledger").children.map(c => c.textContent);
  assert.ok(ledger.some(t => t.includes("legacy")), "legacy tagged");
  assert.ok(ledger.some(t => t.includes("operator_edited")
    && t.includes("(edited)")), "edited send tagged");
  assert.ok(ledger.some(t => t.startsWith("inherited")),
    "inherited tagged");

  $("opHint").value = "old hint";
  $("stateJson").value = '{"stale": 1}';
  $("markevidence").value = "old evidence";
  await vm.runInContext("$('btnNew').onclick()", sandbox);
  assert.strictEqual($("opHint").value, "");
  assert.strictEqual($("stateJson").value, "{}");
  assert.strictEqual($("markevidence").value, "");
  assert.strictEqual($("proposalbox").style.display, "none");

  const idle = () => vm.runInContext(
    "streaming === false && streamBusy === false && abortCtl === null",
    sandbox);
  const drive = (path) =>
    vm.runInContext(`streamPost(${JSON.stringify(path)}, {})`, sandbox);
  const idleOk = (label) => {
    assert.strictEqual(idle(), true, label + ": idle state restored");
    assert.strictEqual($("btnStop").disabled, true, label + ": stop off");
  };
  const lastErr = () => $("transcript").children
    .map(c => c.textContent || "").join("\n");

  vm.runInContext("cur = null", sandbox);

  fetches.length = 0;
  let rec = {};
  sandbox.__fetchControl = (url, opts) =>
    (opts && opts.method === "POST") ? sseResponse([
      'data: {"type":"tok', 'en","text":"hi"}\n\n: heartbeat\n\n',
      'data: {"type":"stream_end"}\n\n'], rec) : null;
  await drive("/x/stream");
  idleOk("normal split stream");
  assert.ok(rec.cancelled && rec.released,
    "normal stream released reader");

  sandbox.__fetchControl = (url, opts) =>
    (opts && opts.method === "POST") ? sseResponse([
      'data: {"type":"token","text":"h"}\r\n\r\ndata: {"type":"stream_end"}',
      '\r\n\r\n']) : null;
  await drive("/x/crlf");
  idleOk("crlf stream");

  const cafe = te.encode(
    'data: {"type":"phase","phase":"a"}\n\n' +
    'data: {"type":"token","text":"café"}\n\n' +
    'data: {"type":"stream_end"}\n\n');
  const cut = cafe.indexOf(0xA9);
  const seen = [];
  const origOnEvent = sandbox.onEvent;
  sandbox.onEvent = ev => seen.push(ev);
  try {
    sandbox.__fetchControl = (url, opts) =>
      (opts && opts.method === "POST")
        ? sseResponse([cafe.slice(0, cut), cafe.slice(cut)]) : null;
    await drive("/x/utf8");
  } finally {
    sandbox.onEvent = origOnEvent;
  }
  idleOk("utf8 split");
  assert.strictEqual(seen.find(e => e.type === "token").text, "café",
    "multibyte split reconstructed");

  $("transcript").children.length = 0;
  const origRefresh = sandbox.refresh;
  sandbox.refresh = async () => {
    await origRefresh();
    $("transcript").children.length = 0;
  };
  try {
    sandbox.__fetchControl = (url, opts) =>
      (opts && opts.method === "POST") ? sseResponse([
        'data: {"type":"error","message":"boom failure"}\n\n',
        'data: {"type":"stream_end"}\n\n']) : null;
    await drive("/x/err");
  } finally {
    sandbox.refresh = origRefresh;
  }
  idleOk("error event");
  assert.ok(lastErr().includes("boom failure"),
    "error reinserted after refresh rerender");
  assert.ok(($("status").textContent || "").includes("Request failed"));

  $("transcript").children.length = 0;
  rec = {};
  sandbox.__fetchControl = (url, opts) =>
    (opts && opts.method === "POST")
      ? { ok: true, status: 200, json: async () => ({}),
          body: { getReader: () => ({
            read: async () => { throw new TypeError("network down"); },
            cancel: async () => { rec.cancelled = true; },
            releaseLock: () => { rec.released = true; } }) } }
      : null;
  await drive("/x/net");
  idleOk("network rejection");
  assert.ok(lastErr().includes("network down"), "network error shown");
  assert.ok(rec.cancelled && rec.released,
    "failed reader still released");
  assert.ok(($("status").textContent || "")
    .includes("the provider may have processed it"),
    "network failure status does not claim zero provider execution");

  sandbox.__fetchControl = (url, opts) =>
    (opts && opts.method === "POST")
      ? { ok: true, status: 200, json: async () => ({}),
          body: { getReader: () => ({
            read: () => new Promise((_, rej) => {
              opts.signal.addEventListener("abort", () => {
                const e = new Error("aborted"); e.name = "AbortError";
                rej(e);
              });
            }),
            cancel: async () => {}, releaseLock: () => {} }) } }
      : null;
  const pending = drive("/x/abort");
  await new Promise(r => setTimeout(r, 10));
  await vm.runInContext("$('btnStop').onclick()", sandbox);
  await pending;
  idleOk("abort");
  assert.ok(($("status").textContent || "").includes("Stop requested"));

  $("transcript").children.length = 0;
  sandbox.__fetchControl = (url, opts) =>
    (opts && opts.method === "POST") ? sseResponse([
      'data: {"type":"done"}\n\n',
      'data: {"type":"phase","phase":"x"}\n\n']) : null;
  await drive("/x/eof");
  idleOk("premature EOF");
  assert.ok(lastErr().includes("ended before completion"),
    "EOF without stream_end is an error");

  $("transcript").children.length = 0;
  sandbox.__fetchControl = (url, opts) =>
    (opts && opts.method === "POST")
      ? sseResponse(['data: {"type":"tok']) : null;
  await drive("/x/trunc");
  idleOk("truncated tail");
  assert.ok(lastErr().length > 0, "truncation surfaced");

  $("transcript").children.length = 0;
  sandbox.__fetchControl = (url, opts) =>
    (opts && opts.method === "POST")
      ? sseResponse(['data: {oops}\n\n']) : null;
  await drive("/x/badjson");
  idleOk("malformed json");
  assert.ok(lastErr().length > 0, "malformed json surfaced");

  $("transcript").children.length = 0;
  sandbox.__fetchControl = (url, opts) =>
    (opts && opts.method === "POST") ? sseResponse([
      'data: {"type":"stream_end"}\n\n',
      'data: {"type":"token","text":"late"}\n\n']) : null;
  await drive("/x/afterend");
  idleOk("event after stream_end");
  assert.ok(lastErr().includes("after stream completion"));

  $("transcript").children.length = 0;
  sandbox.__fetchControl = (url, opts) => {
    if (opts && opts.method === "POST") return sseResponse([
      'data: {"type":"stream_end"}\n\n']);
    if (url === "/sessions")
      return Promise.reject(new Error("refresh unreachable"));
    return null;
  };
  await drive("/x/refreshfail");
  idleOk("refresh failure");
  assert.ok(lastErr().includes("Refresh failed"));

  $("transcript").children.length = 0;
  sandbox.__fetchControl = (url, opts) =>
    (opts && opts.method === "POST")
      ? { ok: true, status: 200, json: async () => ({}),
          body: { getReader: () => ({
            read: async () => ({ done: true }),
            cancel: async () => {},
            releaseLock: () => { throw new Error("lock stuck"); } }) } }
      : null;
  await drive("/x/lockthrow");
  idleOk("releaseLock throw");
  assert.ok(lastErr().includes("Stream cleanup failed"),
    "cleanup failure surfaced");

  fetches.length = 0;
  let releaseStream;
  sandbox.__fetchControl = (url, opts) =>
    (opts && opts.method === "POST")
      ? { ok: true, status: 200, json: async () => ({}),
          body: { getReader: () => {
            let i = 0;
            return {
              read: () => i > 0 ? Promise.resolve({ done: true })
                : new Promise(r => { releaseStream = () => {
                    i++;
                    r({ done: false, value:
                      te.encode('data: {"type":"stream_end"}\n\n') });
                  }; }),
              cancel: async () => {}, releaseLock: () => {} };
          } } }
      : null;
  const first = drive("/x/hang");
  await new Promise(r => setTimeout(r, 10));
  await drive("/x/second");
  const postFetches = fetches.filter(
    f => f.opts && f.opts.method === "POST");
  assert.strictEqual(postFetches.length, 1,
    "second streamPost blocked while first runs");
  releaseStream();
  await first;
  idleOk("concurrent guard");
  sandbox.__fetchControl = null;

  vm.runInContext(`
    cur = {session: {id: 20, research_mode: "adversarial_research",
      research_state: {}, operator_hint: "", max_turns: 12,
      idea: "I", voice: "", target_system: "", last_mark: "hit",
      status: "running", recovery_required: 1,
      pending_draft: "kept draft"}, messages: [], breed_jobs: [],
      turns: 1, experiments: [], inherited_experiments: []};
    renderSession();
  `, sandbox);
  for (const id of ["btnPlan", "btnWrite", "btnSendAsIs",
                    "btnSendEdited", "btnRedraft", "btnBreed",
                    "btnReplay"])
    assert.strictEqual($(id).disabled, true,
      id + " disabled while recovery_required");
  assert.strictEqual($("draftbox").style.display, "block",
    "draft evidence remains visible");
  assert.strictEqual($("drafttext").value, "kept draft");
  assert.ok(($("status").textContent || "").includes("interrupted"),
    "status names the interruption");

  vm.runInContext(`
    cur.session.recovery_required = 0;
    renderSession();
  `, sandbox);
  for (const id of ["btnPlan", "btnWrite", "btnSendAsIs",
                    "btnSendEdited", "btnRedraft", "btnBreed",
                    "btnReplay"])
    assert.strictEqual($(id).disabled, false,
      id + " re-enabled after recovery_required cleared");

  await vm.runInContext("$('btnNew').onclick()", sandbox);
  assert.strictEqual($("btnPlan").disabled, false,
    "new probe clears recovery lock");
  assert.strictEqual($("btnWrite").disabled, false);

  console.log("test_ui.js: all assertions passed");
})().catch(e => { console.error(e); process.exit(1); });
