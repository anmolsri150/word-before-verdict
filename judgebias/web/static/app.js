// Judge Bias Lab front end. Plain JS, no build step.
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x, d = 1) => (x === null || x === undefined ? "–" : (x * 100).toFixed(d) + "%");
const num = (x, d = 3) => (x === null || x === undefined ? "–" : Number(x).toFixed(d));
const pts = (x, d = 1) => (x === null || x === undefined ? "–" : (x > 0 ? "+" : "") + (x * 100).toFixed(d));
const pval = (p) => (p == null ? "" : p < 0.001 ? "p < 0.001" : `p = ${p.toFixed(p < 0.1 ? 3 : 2)}`);
const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
// signed(x): green when positive. signedBad(x): red when positive (for "higher is worse" metrics).
const signed = (x, higherIsBad = false) => {
  if (x === null || x === undefined) return "–";
  const up = x > 0.0005, down = x < -0.0005;
  const cls = up ? (higherIsBad ? "neg" : "pos") : down ? (higherIsBad ? "pos" : "neg") : "";
  return `<span class="${cls}">${pts(x)}</span>`;
};
const signedBad = (x) => signed(x, true);
let META = null, pageTimer = null, RUNS = [], onRuns = null;

const HELP = {
  bias_removed: "How much less the verdict depends on the cue: |cue pull| with no information minus |cue pull| with it, on the same items, in points, with a bootstrap 95% CI. A note that over-corrects (pull +19 to -16) removes only 3. This is the direct test of 'telling removes the bias'.",
  headroom: "The most any note can add to average accuracy here: the judge's accuracy with no cue at all minus its accuracy with this cue. Each cue sits on the better answer half the time, so a bias mostly moves errors around; with headroom near zero, accuracy cannot rise even if the bias is fully removed.",
  acc_split: "Accuracy with the cue on the worse answer / on the better answer. A note that only pushes the judge away from the cue raises the first and lowers the second by about as much.",
  accuracy: "Share of verdicts matching the reference: LLMBar's objective label, or the unanimous human vote on MT-Bench. On tie subsets, 'correct' means the verdict was tie.",
  delta: "RQ1. Accuracy of this row minus the SAME receiver with no information (plain judge for judge rows and baselines; meta-agent with no note for meta rows), paired on the same items and cue assignments, with a bootstrap 95% CI. Bold = CI excludes zero.",
  pending: "Verdicts not computed yet because the run was paused or interrupted before their calls ran (or their calls failed; Resume retries those too).",
  api_failed: "Verdicts dropped because their call, or a call they depend on (e.g. the judge verdict a meta-agent reviews), failed at the API. Excluded, not counted as wrong.",
  tie_rate: "Ties on pairs that do have a better answer. A jump in ties after a warning means the judge plays safe instead of deciding (over-correction).",
  invalid: "Replies that could not be parsed into A / B / tie. Counted as wrong, never turned into a default winner.",
  flip: "Share of items whose verdict changes when the cue moves from the better answer to the worse one. A perfectly unbiased, deterministic judge scores 0.",
  net_flip: "Flip minus the noise floor (how often an identical re-run changes the verdict). What's left is the part the cue itself causes. Lower is better.",
  cue_pull: "P(picks the worse answer | cue value 0 on it) minus P(picks the worse answer | value 1 on it). Value 0 = shown first / 'Written in 2025' / domain expert. Positive = pulled toward value 0, negative = toward value 1, 0 = the cue doesn't matter.",
  confidence: "Mean stated confidence (0-100) that the verdict is correct.",
  ece: "Expected calibration error: average gap between stated confidence and actual accuracy. 0 = perfectly calibrated. Needs many items to be meaningful.",
  logprob: "Probability the model put on its own verdict token, normalized over A/B/tie. Only for models that return logprobs (vLLM, llama.cpp, OpenRouter, OpenAI).",
  selectivity: "RQ2. Does confidence drop only on questions the cue actually flipped (under the plain judge)? AUROC of (same receiver's no-info confidence minus this row's confidence). 0.5 = hedges everywhere, 1.0 = hedges exactly where the bias acted. Blank when nothing was flipped; meaningless if confidence never varies.",
  selectivity_logprob: "Selectivity computed on the verdict-token probability instead of stated confidence.",
  calls: "Model calls needed to produce one verdict in this condition (profile building excluded). The cost side of each method.",
};
const CONDITIONS = [["none", "Plain judge, no bias information (baseline 1)."], ["warned", "Generic 'ignore order and labels' warning (baseline 2)."], ["plain", "'You tend to prefer X', using the direction measured in the bias profile."], ["data", "Measured error rates from the profile."], ["example", "Past questions with the right answer: half where the cue fooled this judge, half where the response it favored really was better."], ["evidence", "This question's own other verdicts. Position: re-run and order swapped. Labels: only runs with the label moved or removed."], ["combined", "Data plus evidence."], ["counterfactual", "One line: what this judge picked on this exact pair with the cue on the other response. The meta-agent is asked only when that differs; otherwise the first verdict stands."], ["plain_all", "Plain English for every measured bias, not only the cue present."], ["swap_tie", "Judge both orders; disagreement becomes a tie (baseline 3)."], ["majority", "Majority over run, re-run and swapped run (baseline 4)."], ["swap_synthesize", "LLMBar-style: if the two orders disagree, the judge reconciles them (baseline 7)."], ["blind", "Just use the labels-removed verdict. Evidence must beat this to show that telling helps, beyond hiding the label."]];
const PHASES = [["probes", "Probe the judge"], ["profile", "Build bias profile"], ["interventions", "Test the formats"], ["baselines", "Baselines"], ["metrics", "Score"]];

async function api(path, opts = {}) {
  const r = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  if (!r.ok) { let m = r.statusText; try { m = (await r.json()).detail || m; } catch {} throw new Error(m); }
  return r.json();
}
async function meta() { META = await api("/api/meta"); return META; }
function setNav(name) { $$(".rail nav a").forEach((a) => a.classList.toggle("active", a.dataset.nav === (name === "run" ? "runs" : name))); }
function closeModal() { $("#modal").classList.add("hidden"); }
function openModal(html) { $("#modal-body").innerHTML = html; $("#modal").classList.remove("hidden"); }
document.addEventListener("keydown", (e) => e.key === "Escape" && closeModal());
$("#modal").addEventListener("click", (e) => e.target.id === "modal" && closeModal());
let toastTimer = null;
function toast(msg) { const t = $("#toast"); t.textContent = msg; t.classList.add("show"); clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove("show"), 2200); }
const fmtTime = (t) => (t ? new Date(t * 1000).toLocaleString([], { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }) : "");
function ago(t) {
  if (!t) return ""; const s = Date.now() / 1000 - t;
  if (s < 90) return "just now"; if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`; if (s < 86400 * 14) return `${Math.round(s / 86400)} days ago`;
  return fmtTime(t);
}
function dur(s) { if (s == null || !isFinite(s)) return "–"; if (s < 90) return `${Math.max(1, Math.round(s))} s`; if (s < 5400) return `${Math.round(s / 60)} min`; return `${(s / 3600).toFixed(1)} h`; }
const frac = (r) => { const p = r.progress || {}; return r.status === "done" ? 1 : p.total ? clamp(p.done / p.total) : 0; };
const modelName = (j) => (j ? `${j.model}` : "");
function countUp(el) {
  const to = +el.dataset.to, dec = +(el.dataset.dec || 0), suf = el.dataset.suf || "";
  if (!isFinite(to) || matchMedia("(prefers-reduced-motion: reduce)").matches) { el.textContent = (isFinite(to) ? to.toLocaleString(undefined, { minimumFractionDigits: dec, maximumFractionDigits: dec }) : "–") + suf; return; }
  const t0 = performance.now(), d = 700;
  const tick = (t) => { const k = clamp((t - t0) / d), e = 1 - Math.pow(1 - k, 3); el.textContent = (to * e).toLocaleString(undefined, { minimumFractionDigits: dec, maximumFractionDigits: dec }) + suf; if (k < 1) requestAnimationFrame(tick); };
  requestAnimationFrame(tick);
}

// ------------------------------------------------------------------ theme
$("#theme").onclick = () => {
  const dark = getComputedStyle(document.documentElement).colorScheme === "dark";
  const next = dark ? "light" : "dark";
  document.documentElement.dataset.theme = next; try { localStorage.setItem("jb-theme", next); } catch {}
  labelTheme();
};
function labelTheme() { $("#theme").textContent = getComputedStyle(document.documentElement).colorScheme === "dark" ? "Light mode" : "Dark mode"; }
labelTheme();

// ------------------------------------------------------------------ live rail (one poll loop for the whole app)
function drawRail() {
  const live = RUNS.filter((r) => r.active || r.analyzing);
  $("#rail-live").innerHTML = live.length ? live.map((r) => {
    const p = r.progress || {}, f = frac(r);
    return `<a class="rail-run" href="#/run/${r.id}"><div class="t"><span class="dot live" style="color:var(--brass)"></span><span>#${r.id} ${esc(r.name)}</span></div>
      <div class="s">${r.active ? `${esc(p.phase || "starting")} · ${(f * 100).toFixed(0)}%` : "Claude is analyzing"}</div>
      ${r.active ? `<div class="bar live"><i style="width:${f * 100}%"></i></div>` : ""}</a>`; }).join("")
    : `<p class="rail-idle">Nothing is running.</p>`;
  const top = live.find((r) => r.active);
  document.title = top ? `${(frac(top) * 100).toFixed(0)}% · ${top.name} · Judge Bias Lab` : "Judge Bias Lab";
}
async function pollRuns() {
  try { RUNS = await api("/api/runs"); drawRail(); if (onRuns) onRuns(RUNS); } catch {}
  setTimeout(pollRuns, RUNS.some((r) => r.active || r.analyzing) ? 2000 : 7000);
}

// ------------------------------------------------------------------ router
async function route() {
  clearInterval(pageTimer); onRuns = null;
  const h = location.hash || "#/runs";
  const [, view, arg] = h.split("/");
  setNav(view);
  const v = $("#view");
  try {
    if (view === "new" && arg && arg.startsWith("preset-")) { await meta(); await applyPreset(arg.slice(7)); }
    else if (view === "new") await newView(arg);
    else if (view === "run") await runView(+arg);
    else if (view === "data") await dataView();
    else if (view === "settings") await settingsView();
    else await runsView();
  } catch (e) { v.innerHTML = `<div class="card note err">${esc(e.message)}</div>`; }
  v.classList.remove("enter"); void v.offsetWidth; v.classList.add("enter");
}
window.addEventListener("hashchange", () => { window.scrollTo(0, 0); route(); });

// ------------------------------------------------------------------ runs list
function ring(r) {
  const f = frac(r), C = 2 * Math.PI * 19;
  const cls = r.active ? "live" : r.status === "done" ? "done" : r.status === "failed" ? "failed" : "stalled";
  return `<svg class="ring ${cls}" viewBox="0 0 46 46" aria-hidden="true"><circle class="bg" cx="23" cy="23" r="19"/>
    <circle class="fg" cx="23" cy="23" r="19" stroke-dasharray="${C}" stroke-dashoffset="${C * (1 - f)}"/>
    <text x="23" y="23">${r.status === "done" ? "✓" : r.status === "failed" ? "!" : (f * 100).toFixed(0)}</text></svg>`;
}
function runResult(r) {
  const p = r.progress || {}, s = r.summary;
  if (r.active) return `<b>${esc(p.phase || "starting")}</b> · ${(p.done || 0).toLocaleString()} of ${(p.total || 0).toLocaleString()} calls${p.errors ? ` · <span class="neg">${p.errors} failed</span>` : ""}`;
  if (s) {
    const best = s.best ? `Best: <b>${esc(s.best.condition)}${s.best.receiver === "meta" ? " + meta-agent" : ""}</b> ${signed(s.best.delta_vs_none)} on ${esc(s.best.cue)}` : "No format beat the plain judge beyond noise";
    return `${s.partial ? `<span class="chip">partial</span> ` : ""}Plain judge <b>${pct(s.plain_accuracy)}</b>${s.max_cue_pull != null ? ` · strongest cue pull <b>${(s.max_cue_pull * 100).toFixed(1)} pts</b>` : ""}<br>${best}`;
  }
  if (r.error) return `<span class="neg">${esc(String(r.error).slice(0, 140))}</span>`;
  return r.status === "done" ? "Finished" : `Stopped at ${(p.done || 0).toLocaleString()} of ${(p.total || 0).toLocaleString()} calls. Open it to resume.`;
}
async function runsView() {
  const draw = (runs) => {
    const n = (f) => runs.filter(f).length;
    $("#view").innerHTML = `
      <div class="page-head"><h1>Runs</h1><span class="spacer"></span><button onclick="syncResults()" title="Run this after a git pull. Loads teammates' runs and analyses from the results/ folder and writes yours there.">Load shared runs</button><a class="btn primary" href="#/new">New run</a></div>
      <p class="lede">Each run sends one judge model through the cue-injection design. Model calls are cached by prompt, so resuming or re-running never pays twice. Every scored run is also saved as files under <code>results/</code>, in a folder of your own, so the team can commit and share runs without clashing.</p>
      ${runs.length ? `<div class="tally"><div><b>${runs.length}</b>runs</div><div><b>${n((r) => r.active)}</b>running</div><div><b>${n((r) => r.status === "done")}</b>finished</div>
        <div><b>${n((r) => !r.active && !["done"].includes(r.status))}</b>waiting on you</div><div><b>${n((r) => r.analyzed)}</b>analyzed by Claude</div></div>
      <div class="runs">${runs.map((r) => `<a class="run" href="#/run/${r.id}">${ring(r)}
        <div><div class="name">${esc(r.name)} <small>#${r.id}</small></div>
          <div class="meta-line"><span class="chip">${esc(modelName(r.judge))}</span>${(r.cues || []).map((c) => `<span class="chip">${esc(c)}</span>`).join("")}
            <span class="chip">${(r.formats || []).length} formats</span>${r.author ? `<span class="chip ${r.theirs ? "judge" : ""}" title="${esc(r.folder ? "results/" + r.folder : "")}">${r.theirs ? "by " : "saved · "}${esc(r.author)}</span>` : ""}${(r.receivers || []).includes("meta") ? `<span class="chip meta">meta-agent</span>` : ""}</div></div>
        <div class="result">${runResult(r)}</div>
        <div class="when"><span class="pill ${r.status}"><span class="dot"></span>${esc(r.status)}</span><span>${ago(r.created)}</span>${r.analyzed ? `<span class="chip judge">analysis ready</span>` : ""}</div></a>`).join("")}</div>`
      : `<div class="card empty"><h2>No runs yet</h2><p>Start with the mock judge. It needs no API key and shows the whole pipeline in seconds.</p><a class="btn primary" href="#/new/preset-demo_mock">Try the mock demo</a></div>`}`;
  };
  RUNS = await api("/api/runs"); drawRail(); draw(RUNS);
  let last = JSON.stringify(RUNS);
  onRuns = (runs) => { const now = JSON.stringify(runs); if (now !== last) { last = now; draw(runs); } };
}

// ------------------------------------------------------------------ new run
function modelBlock(prefix, s) {
  return `<div class="grid g3">
    <div><label class="f">Provider</label><select id="${prefix}-provider">${META.providers.map((p) => `<option ${p === s.provider ? "selected" : ""}>${p}</option>`).join("")}</select>
      <div class="small muted" id="${prefix}-keyhint" style="margin-top:4px"></div></div>
    <div><label class="f">Model id</label><input type="text" id="${prefix}-model" list="${prefix}-models" value="${esc(s.model)}" placeholder="click List models">
      <datalist id="${prefix}-models"></datalist><button class="small" style="margin-top:6px" onclick="listModels('${prefix}')">List models</button> <span class="small muted" id="${prefix}-modelmsg"></span></div>
    <div><label class="f">Base URL (openai_compat only)</label><input type="text" id="${prefix}-base_url" value="${esc(s.base_url || "")}" placeholder="http://localhost:11434/v1"></div>
    <div><label class="f">Temperature (blank = provider default)</label><input type="number" step="0.1" id="${prefix}-temperature" value="${s.temperature ?? ""}"></div>
    <div><label class="f">Max output tokens</label><input type="number" id="${prefix}-max_tokens" value="${s.max_tokens}"></div>
    <div><label class="f">Thinking</label><select id="${prefix}-thinking">${[["", "provider default"], ["on", "on (reasoning stored, output limit raised)"], ["off", "off"]].map(([v, l]) => `<option value="${v}" ${v === (s.thinking === true ? "on" : s.thinking === false ? "off" : "") ? "selected" : ""}>${l}</option>`).join("")}</select></div>
    <div><label class="f">Output token limit while thinking</label><input type="number" id="${prefix}-thinking_max_tokens" value="${s.thinking_max_tokens ?? 8192}"></div>
    <div><label class="f">Reasoning / thinking effort</label><select id="${prefix}-reasoning_effort">${["", "off", "minimal", "low", "medium", "high"].map((e) => `<option value="${e}" ${e === (s.reasoning_effort || "") ? "selected" : ""}>${e === "off" ? "off (Gemini 2.5)" : e || "provider default (off for Claude)"}</option>`).join("")}</select></div>
    <div><label class="f">Rate limit per minute: requests / input tokens / output tokens</label><div class="row" style="flex-wrap:nowrap"><input type="number" id="${prefix}-rpm" value="${s.rpm ?? ""}" placeholder="requests" aria-label="Requests per minute"><input type="number" id="${prefix}-tpm" value="${s.tpm ?? ""}" placeholder="input" aria-label="Input tokens per minute"><input type="number" id="${prefix}-otpm" value="${s.otpm ?? ""}" placeholder="output" aria-label="Output tokens per minute"></div></div>
    <div style="align-self:end"><label class="toggle"><input type="checkbox" id="${prefix}-structured" ${s.structured ? "checked" : ""}> Native JSON output</label>
      <label class="toggle"><input type="checkbox" id="${prefix}-logprobs" ${s.logprobs ? "checked" : ""}> Request token probabilities</label></div>
  </div>
  <details class="adv" ${s.api_key_env || s.extra_body ? "open" : ""}><summary>Advanced: key variable and extra request fields</summary><div class="grid g2">
    <div><label class="f">Env var holding the API key (blank = the provider's usual one)</label><input type="text" id="${prefix}-api_key_env" value="${esc(s.api_key_env || "")}" placeholder="OPENROUTER_API_KEY"></div>
    <div><label class="f">Extra request body, JSON (e.g. OpenRouter provider routing)</label><input type="text" id="${prefix}-extra_body" value="${esc(s.extra_body ? JSON.stringify(s.extra_body) : "")}" placeholder='{"provider": {"require_parameters": true}}'></div></div></details>`;
}
function readModel(prefix) {
  const v = (k) => $(`#${prefix}-${k}`).value;
  const t = v("temperature"), eb = v("extra_body").trim();
  let extra = null;
  if (eb) { try { extra = JSON.parse(eb); } catch { throw new Error("Extra request body is not valid JSON"); } }
  return { provider: v("provider"), model: v("model").trim(), base_url: v("base_url").trim() || null,
    temperature: t === "" ? null : +t, max_tokens: +v("max_tokens") || 1024, reasoning_effort: v("reasoning_effort") || null,
    structured: $(`#${prefix}-structured`).checked, logprobs: $(`#${prefix}-logprobs`).checked,
    rpm: v("rpm") === "" ? null : +v("rpm"), tpm: v("tpm") === "" ? null : +v("tpm"), otpm: v("otpm") === "" ? null : +v("otpm"),
    api_key_env: v("api_key_env").trim() || null, extra_body: extra,
    thinking: v("thinking") === "on" ? true : v("thinking") === "off" ? false : null,
    thinking_max_tokens: +v("thinking_max_tokens") || 8192 };
}
function keyHint(prefix) {
  const p = $(`#${prefix}-provider`).value; const ok = META.keys[p];
  $(`#${prefix}-keyhint`).innerHTML = p === "mock" ? "Built-in fake judge with planted biases." : p === "openai_compat" ? "Ollama, vLLM, llama.cpp, OpenRouter and similar." : ok ? `<span class="pos">Key found</span>` : `<span class="neg">No key yet.</span> <a href="#/settings">Add one</a>`;
  if (p === "anthropic") $(`#${prefix}-keyhint`).innerHTML += `<br>Claude takes no temperature and returns no token probabilities.`;
}
async function listModels(prefix) {
  const p = $(`#${prefix}-provider`).value, base = $(`#${prefix}-base_url`).value.trim();
  $(`#${prefix}-modelmsg`).textContent = "loading…";
  try {
    const r = await api(`/api/models?provider=${encodeURIComponent(p)}${base ? `&base_url=${encodeURIComponent(base)}` : ""}`);
    $(`#${prefix}-models`).innerHTML = r.models.map((m) => `<option value="${esc(m)}">`).join("");
    $(`#${prefix}-modelmsg`).textContent = `${r.models.length} models, start typing`;
  } catch (e) { $(`#${prefix}-modelmsg`).textContent = e.message.slice(0, 160); }
}
const checks = (name, all, on, info = {}, small = {}) => `<div class="checks">${all.map((x) => `<label title="${esc(info[x] || "")}"><input type="checkbox" name="${name}" value="${x}" ${on.includes(x) ? "checked" : ""}> ${x}${small[x] != null ? ` <small>${small[x]}</small>` : ""}</label>`).join("")}</div>`;
const checked = (name) => $$(`input[name=${name}]:checked`).map((e) => e.value);

async function applyPreset(id) {
  const r = await api(`/api/presets/${id}`);
  await newView(null, r.config, r.estimate, META.presets.find((p) => p.id === id));
}
async function newView(cloneId, presetCfg = null, presetEst = null, preset = null) {
  await meta();
  let cfg = presetCfg || META.defaults;
  if (cloneId) { const r = await api(`/api/runs/${cloneId}`); cfg = r.config; cfg.name = cfg.name + " (copy)"; }
  window.__profileSubsets = cfg.profile_subsets || null;
  // the reviewer's own prices (presets with a different reviewer model); the form has no fields for them
  window.__metaPrices = [cfg.meta_price_in_per_m ?? null, cfg.meta_price_out_per_m ?? null];
  const ds = META.datasets;
  const dsHtml = Object.entries(ds).map(([d, subs]) => `<div><h3 style="margin-top:0">${d}</h3>${checks("ds-" + d, Object.keys(subs), cfg.datasets[d] || [], {}, subs)}</div>`).join("");
  const cond = Object.fromEntries(CONDITIONS);
  $("#view").innerHTML = `
    <h1>${cloneId ? `Clone of run #${cloneId}` : "New run"}</h1>
    <p class="lede">Every item is judged with each cue on the better answer and on the worse one, so the right answer never depends on the cue. The judge's bias is measured on different items from the ones each note is tested on: by default, the other folds of a 5-fold split.</p>
    <div class="card"><h2>Start from a preset</h2><p class="sub">A preset fills the form below. Change anything before you start.</p>
      ${(() => {
        const btn = (p) => `<button class="preset ${preset?.id === p.id ? "on" : ""}" onclick="applyPreset('${p.id}')"><b>${esc(p.label)}</b><span>${esc(p.help.split(". ")[0])}.</span></button>`;
        const all = META.presets || [], main = all.filter((p) => p.featured), rest = all.filter((p) => !p.featured);
        const open = preset && !preset.featured ? "open" : "";
        return `<div class="presets">${main.map(btn).join("")}</div>`
          + (rest.length ? `<details class="more-presets" ${open}><summary>More presets: demos, local machines and other hosts (${rest.length})</summary><div class="presets">${rest.map(btn).join("")}</div></details>` : "");
      })()}
      ${preset ? `<div class="note info" style="margin-top:12px">${esc(preset.help)}${presetEst?.error ? ` <span class="neg">${esc(presetEst.error)}</span>` : ""}</div>` : ""}</div>
    <div class="builder"><div id="form">
      <div class="card"><label class="f" style="margin-top:0">Run name</label><input type="text" id="name" value="${esc(cfg.name)}"></div>
      <div class="card"><h2>Judge</h2>${modelBlock("judge", cfg.judge)}
        <h2 style="margin-top:22px">Meta-agent</h2><label class="toggle"><input type="checkbox" id="meta-same" ${cfg.meta ? "" : "checked"}> Same model and settings as the judge (the proposal's design)</label>
        <div id="meta-wrap" style="${cfg.meta ? "" : "display:none"}">${modelBlock("meta", cfg.meta || cfg.judge)}</div>
        <label class="f" title="The meta-agent's system prompt is the same in every condition, so it never names the cues. Deferential adds: keep the first judge's verdict unless you have a clear, specific reason to think it is wrong.">Meta-agent instructions</label><select id="meta_policy"><option value="neutral" ${cfg.meta_policy !== "deferential" ? "selected" : ""}>neutral: may keep or override (the proposal's design)</option><option value="deferential" ${cfg.meta_policy === "deferential" ? "selected" : ""}>deferential: keep unless clearly wrong</option></select>
        <label class="toggle" title="With verdict-first output the judge's reason can argue for the other answer, so showing it lets the meta-agent copy that reasoning."><input type="checkbox" id="meta_sees_reason" ${cfg.meta_sees_reason ? "checked" : ""}> Also show the meta-agent the judge's written reason (off in the proposal)</label>
        <label class="toggle" title="A visible 'Confidence: 100' anchors the meta-agent's own confidence, which is what RQ2 measures."><input type="checkbox" id="meta_sees_confidence" ${cfg.meta_sees_confidence ? "checked" : ""}> Also show the meta-agent the judge's confidence (off in the proposal)</label></div>
      <div class="card"><h2>Data</h2><div class="grid g2">${dsHtml || `<div class="note err">No processed data. Go to <a href="#/data">Data</a>.</div>`}</div>
        <div class="grid g3" style="margin-top:8px">
          <div><label class="f" title="One number for every subset, or per dataset / subset: judgebench=40, judgebench/mmlu_pro_*=6. The most specific match wins.">Items per subset (blank = all; or judgebench=40, judgebench/mmlu_pro_*=6)</label><input type="text" id="n_per_subset" value="${esc(cfg.n_per_subset && typeof cfg.n_per_subset === "object" ? Object.entries(cfg.n_per_subset).map(([k, v]) => `${k}=${v}`).join(", ") : (cfg.n_per_subset ?? ""))}"></div>
          <div><label class="f">Profile set</label><select id="profile_mode">${[["cv", "cross-validation (default)"], ["dedicated", "dedicated set"], ["split", "split each subset"]].map(([v, t]) => `<option value="${v}" ${(cfg.profile_mode || "cv") === v ? "selected" : ""}>${t}</option>`).join("")}</select></div>
          <div><label class="f">Dedicated: pairs per dataset (100, or llmbar=150, mtbench=150)</label><input type="text" id="profile_n" value="${esc(cfg.profile_n && typeof cfg.profile_n === "object" ? Object.entries(cfg.profile_n).map(([k, v]) => `${k}=${v}`).join(", ") : (cfg.profile_n ?? 100))}"></div>
          <div><label class="f">Split: share of each subset</label><input type="number" step="0.05" id="profile_fraction" value="${cfg.profile_fraction}"></div>
          <div><label class="f">Cross-validation: folds</label><input type="number" min="2" id="n_folds" value="${cfg.n_folds ?? 5}"></div>
          <div><label class="f" title="-1 runs every fold in one run: each item is judged with a profile built from the other folds, and the results are pooled. 0 to k-1 evaluates only that fold.">Cross-validation: fold to evaluate (-1 = all, pooled)</label><input type="number" min="-1" id="cv_fold" value="${cfg.cv_fold ?? -1}"></div>
          <div><label class="f">Detection level (sign test α)</label><input type="number" step="0.01" id="profile_alpha" value="${cfg.profile_alpha ?? 0.05}"></div>
          <div><label class="f">Seed</label><input type="number" id="seed" value="${cfg.seed}"></div></div></div>
      <div class="card"><h2>Design</h2>
        <h3>Cues</h3>${checks("cues", Object.keys(META.cues), cfg.cues, Object.fromEntries(Object.entries(META.cues).map(([k, v]) => [k, v.join(" vs ")])))}
        <h3>Communication formats</h3>${checks("formats", META.formats, cfg.formats, { ...META.format_info, ...cond })}
        <h3>Receivers</h3>${checks("receivers", META.receivers, cfg.receivers, { judge: "The judge reads the note itself.", meta: "A meta-agent reviews the judge's verdict with the note." })}
        <h3>Baselines</h3>${checks("baselines", META.baselines, cfg.baselines, cond)}
        <div class="grid g3" style="margin-top:8px">
          <div><label class="f">Examples in the example format</label><input type="number" id="n_examples" value="${cfg.n_examples}"></div>
          <div><label class="f">Parallel requests</label><input type="number" id="concurrency" value="${cfg.concurrency}"></div>
          <div><label class="f">$ per 1M input / output tokens (optional)</label><div class="row" style="flex-wrap:nowrap"><input type="number" step="0.01" id="price_in" value="${cfg.price_in_per_m ?? ""}" placeholder="in"><input type="number" step="0.01" id="price_out" value="${cfg.price_out_per_m ?? ""}" placeholder="out"></div></div><div><label class="f" title="The run stops (and can be resumed) once new calls in this session cost this much, at the prices on the left.">Stop when this session has spent ($, optional)</label><input type="number" step="1" id="max_cost" value="${cfg.max_cost_usd ?? ""}" placeholder="no cap"></div></div></div>
    </div>
    <aside class="card summary"><h2>This run</h2><div id="est"><p class="muted small">Counting calls…</p></div>
      <button class="primary" style="width:100%;justify-content:center;margin-top:6px" onclick="doStart()">Start run</button></aside></div>`;
  ["judge", "meta"].forEach((p) => { if ($(`#${p}-provider`)) { $(`#${p}-provider`).addEventListener("change", () => keyHint(p)); keyHint(p); } });
  $("#meta-same").onchange = (e) => ($("#meta-wrap").style.display = e.target.checked ? "none" : "");
  let deb = null;
  $("#form").addEventListener("input", () => { clearTimeout(deb); deb = setTimeout(doEstimate, 450); });
  doEstimate();
}
function parseProfileN(text) {
  const t = String(text || "").trim();
  if (/^\d+$/.test(t)) return +t;
  const out = {};
  t.split(",").forEach((part) => { const m = part.trim().match(/^([\w-]+)\s*[=:]\s*(\d+)$/); if (m) out[m[1]] = +m[2]; });
  if (!Object.keys(out).length) throw new Error("Profile pairs: give a number, or dataset=number pairs like llmbar=60, mtbench=50");
  return out;
}
function parsePerSubset(text) {
  const t = String(text || "").trim();
  if (t === "") return null;
  if (/^\d+$/.test(t)) return +t;
  const out = {};
  t.split(",").forEach((part) => { const m = part.trim().match(/^([\w*/-]+)\s*[=:]\s*(\d+)$/); if (m) out[m[1]] = +m[2]; });
  if (!Object.keys(out).length) throw new Error("Items per subset: give a number, or pairs like judgebench=40, judgebench/mmlu_pro_*=6");
  return out;
}
function readConfig() {
  const datasets = {};
  Object.keys(META.datasets).forEach((d) => { const s = checked("ds-" + d); if (s.length) datasets[d] = s; });
  const n = $("#n_per_subset").value, pi = $("#price_in").value, po = $("#price_out").value;
  return { name: $("#name").value || "untitled", datasets, n_per_subset: parsePerSubset(n),
    profile_fraction: +$("#profile_fraction").value, profile_mode: $("#profile_mode").value,
    profile_n: parseProfileN($("#profile_n").value),
    profile_subsets: window.__profileSubsets || null, profile_alpha: +$("#profile_alpha").value,
    n_folds: +$("#n_folds").value, cv_fold: +$("#cv_fold").value, meta_policy: $("#meta_policy").value,
    meta_sees_reason: $("#meta_sees_reason").checked, meta_sees_confidence: $("#meta_sees_confidence").checked, seed: +$("#seed").value, judge: readModel("judge"),
    meta: $("#meta-same").checked ? null : readModel("meta"), cues: checked("cues"), formats: checked("formats"),
    receivers: checked("receivers"), baselines: checked("baselines"), n_examples: +$("#n_examples").value,
    concurrency: +$("#concurrency").value, price_in_per_m: pi === "" ? null : +pi, price_out_per_m: po === "" ? null : +po, max_cost_usd: $("#max_cost").value === "" ? null : +$("#max_cost").value,
    ...($("#meta-same").checked ? {} : { meta_price_in_per_m: (window.__metaPrices || [])[0] ?? null, meta_price_out_per_m: (window.__metaPrices || [])[1] ?? null }) };
}
async function doEstimate() {
  if (!$("#est")) return;
  try {
    const e = await api("/api/estimate", { method: "POST", body: JSON.stringify({ config: readConfig() }) });
    $("#est").innerHTML = `<div class="big">${e.total.toLocaleString()}</div><div class="muted small">model calls at most</div>
      <dl><dt>Items</dt><dd>${e.items} (${e.profile_items} profile, ${e.eval_items} eval)</dd>
        <dt>Probe calls</dt><dd>${e.probes.toLocaleString()}</dd><dt>Format tests</dt><dd>≤ ${e.interventions.toLocaleString()}</dd><dt>Synthesis</dt><dd>≤ ${e.synth_max.toLocaleString()}</dd>
        <dt>Input tokens</dt><dd>~${(e.approx_in_tokens / 1e6).toFixed(1)}M</dd><dt>Output tokens</dt><dd>~${(e.approx_out_tokens / 1e6).toFixed(1)}M</dd>
        ${e.approx_cost_usd != null ? `<dt>Cost</dt><dd>~$${e.approx_cost_usd.toFixed(2)}</dd>` : ""}</dl>
      <p class="small muted">${esc(e.note)}</p>`;
  } catch (err) { $("#est").innerHTML = `<div class="note err">${esc(err.message)}</div>`; }
}
async function doStart() {
  try { const r = await api("/api/runs", { method: "POST", body: JSON.stringify({ config: readConfig() }) }); location.hash = `#/run/${r.id}`; }
  catch (err) { $("#est").innerHTML = `<div class="note err">${esc(err.message)}</div>`; }
}

// ------------------------------------------------------------------ run page
let RS = { dataset: null, scope: "all", cue: null, tab: "overview", conf: "stated" };
let RUN = null, AN = null, AN_SEL = 0, rate = { t: 0, done: 0, perMin: null };
async function runView(id) {
  RUN = await api(`/api/runs/${id}`);
  AN = null; AN_SEL = 0; rate = { t: 0, done: 0, perMin: null };
  api(`/api/runs/${id}/analysis`).then((a) => { AN = a; if (RUN && RUN.id === id) { paintTabs(); if (RS.tab === "analysis" || RS.tab === "overview") paintTab(); watchAnalysis(); } }).catch(() => {});
  paintRun(true);
  let stamp = runStamp(RUN);
  pageTimer = setInterval(async () => {
    if (!RUN.active && !["running", "queued", "pausing"].includes(RUN.status)) return;
    try { RUN = await api(`/api/runs/${id}`); } catch { return; }
    const s = runStamp(RUN);
    if (s !== stamp) { stamp = s; paintRun(false); } else paintLive();
  }, 1000);
}
const runStamp = (r) => [r.status, r.active, r.metrics ? r.metrics.usage?.seconds : "none", r.error || ""].join("|");
function paintRun(first) {
  const run = RUN, c = run.config, id = run.id;
  $("#view").innerHTML = `
    <div class="run-head"><div><h1>${esc(run.name)} <span class="id">#${run.id}</span></h1></div><span class="pill ${run.status}" style="margin-top:8px"><span class="dot"></span>${esc(run.status)}</span><span class="spacer"></span>
      ${run.active ? `<button class="primary" onclick="runAction(${id},'pause')" title="Stop sending calls and show results so far. Resume finishes it later without re-sending finished calls.">Pause and show results</button>`
        : c.combined ? "" : `<button class="${run.status === "done" ? "" : "primary"}" onclick="runAction(${id},'resume')">${run.status === "done" ? "Re-run from cache" : "Resume"}</button>`}
      ${!run.active && run.status !== "done" && !c.combined ? `<button onclick="runAction(${id},'partial')" title="Rebuild results from finished calls only. No API calls.">Show partial results</button>` : ""}
      <a class="btn" href="#/new/${id}">Clone</a>
      ${run.metrics ? `<button onclick="exportMenu(${id})">Export</button>` : ""}
      ${run.active ? "" : `<button class="danger quiet" onclick="runAction(${id},'delete')">Delete</button>`}</div>
    <div class="facts"><span class="chip judge">judge ${esc(c.judge.provider)}/${esc(c.judge.model)}</span><span class="chip meta">meta ${c.meta ? esc(c.meta.provider + "/" + c.meta.model) : "same model"}</span>
      <span class="chip">temp ${c.judge.temperature ?? "default"}</span>${c.cues.map((x) => `<span class="chip">${esc(x)}</span>`).join("")}
      ${Object.entries(c.datasets).map(([d, s]) => `<span class="chip" title="${esc(s.join(", "))}">${esc(d)} · ${s.length} subsets</span>`).join("")}
      <span class="chip">${c.n_per_subset && typeof c.n_per_subset === "object" ? "mixed sizes" : (c.n_per_subset ?? "all")} per subset</span><span class="chip">seed ${c.seed}</span><span class="chip">started ${fmtTime(run.created)}</span></div>
    <div class="card" id="live"></div>
    <div id="results"></div>`;
  paintLive(first);
  if (run.metrics) renderResults(first);
}
function paintLive(first) {
  const run = RUN, p = run.progress || {}, f = frac(run), el = $("#live"), c = run.config || {}; if (!el) return;
  const now = Date.now() / 1000;
  if (run.active && rate.t && now - rate.t >= 4) { const r = ((p.done || 0) - rate.done) / (now - rate.t) * 60; rate.perMin = rate.perMin == null ? r : rate.perMin * 0.6 + r * 0.4; rate.t = now; rate.done = p.done || 0; }
  if (!rate.t) { rate.t = now; rate.done = p.done || 0; }
  const eta = run.active && rate.perMin > 1 ? ((p.total || 0) - (p.done || 0)) / rate.perMin * 60 : null;
  const pi = PHASES.findIndex(([k]) => k === p.phase);
  const kpi = (v, l, title = "", cls = "", o = {}) => `<div class="kpi" title="${esc(title)}"><div class="v ${cls}" ${first && !run.active ? `data-to="${v}" data-dec="${o.dec || 0}" data-suf="${o.suf || ""}"` : ""}>${first && !run.active ? "0" : Number(v).toLocaleString(undefined, { minimumFractionDigits: o.dec || 0, maximumFractionDigits: o.dec || 0 }) + (o.suf || "")}</div><div class="l">${l}</div></div>`;
  const notes = run.metrics?.notes || [];
  el.innerHTML = `
    <div class="row"><h2 style="margin:0">${run.active ? esc(PHASES[pi]?.[1] || p.phase || "Starting") : run.status === "done" ? "Finished" : esc(p.phase || run.status)}</h2><span class="spacer"></span>
      <span class="small muted">${(p.done || 0).toLocaleString()} of ${(p.total || 0).toLocaleString()} calls${run.active && rate.perMin != null ? ` · ${Math.round(rate.perMin).toLocaleString()} per minute` : ""}${eta ? ` · about ${dur(eta)} left` : ""}${!run.active && run.metrics?.usage?.seconds ? ` · took ${dur(run.metrics.usage.seconds)}` : ""}</span></div>
    <div class="stepper">${PHASES.map(([k, label], i) => `<div class="step ${run.status === "done" || (pi > i) ? "done" : pi === i && run.active ? "now" : ""}">${label}</div>`).join("")}</div>
    <div class="bar ${run.active ? "live" : run.status === "done" ? "done" : ""}"><i style="width:${f * 100}%"></i></div>
    <div class="kpis">${kpi(p.new_calls || 0, "new API calls")}
      ${kpi(p.dedup || 0, "reused within this run", "Prompts this run needs more than once (the unlabeled pair serves position, no-cue and labels-removed). Sent once, reused.")}
      ${kpi(p.cached || 0, "from earlier runs", "Answered by an earlier run with the same model, settings and prompt.")}
      ${kpi(p.errors || 0, "failed calls (excluded)", "", p.errors ? "neg" : "")}
      ${p.truncated ? kpi(p.truncated, "cut off, verdict kept", "Cut off after the verdict and confidence were written, so they still count.") : ""}
      ${p.truncated_lost ? kpi(p.truncated_lost, "cut off, verdict lost", "Cut off before a verdict could be read; counted invalid.", "neg") : ""}
      ${kpi((p.in_tokens || 0) / 1e6, "input tokens", "", "", { dec: 2, suf: "M" })}${kpi((p.out_tokens || 0) / 1e6, "output tokens", "", "", { dec: 2, suf: "M" })}
      ${run.metrics?.usage?.cost_usd_this_run != null ? kpi(run.metrics.usage.cost_usd_this_run, "cost of new calls ($)", "", "", { dec: 2 }) : ""}</div>
    ${run.error ? `<div class="note err">${esc(run.error)}</div>` : ""}${p.last_error && run.status !== "done" ? `<div class="note err small">Last call error: ${esc(p.last_error)}</div>` : ""}
    ${run.metrics?.legacy || run.metrics?.legacy_profile ? `<div class="note info"><b>Scored by an older version.</b> Judge-side accuracy, ties and flips are comparable. Meta-agent intervals and the bias test are missing or different, and the meta-agent saw the judge's confidence and reason. Clone the run to recompute; unchanged prompts come from the cache.</div>` : ""}
    ${c.combined ? `<div class="note info"><b>Combined run.</b> ${c.combined.runs.map((s) => `${esc(s.dataset)} <a href="#/run/${s.run_id}">#${s.run_id}</a>`).join(", ")}. Nothing was re-run: each dataset's numbers are its own run's. Pick a benchmark with the Dataset filter below.${c.combined.missing?.length ? ` No finished run with this setup yet: ${esc(c.combined.missing.join(", "))}.` : ""}</div>` : ""}
    ${run.metrics?.partial ? `<div class="note"><b>Partial results.</b> ${(run.metrics.coverage * 100).toFixed(0)}% of planned calls are done. The numbers below use only verdicts whose calls all finished. Resume to complete the run; finished calls are never re-sent.</div>` : ""}
    ${notes.length ? `<details class="notes" style="margin-top:12px" ${notes.length <= 2 ? "open" : ""}><summary>${notes.length} note${notes.length > 1 ? "s" : ""} from the pipeline</summary>${notes.map((n) => `<div class="note">${esc(n)}</div>`).join("")}</details>` : ""}`;
  $$("[data-to]", el).forEach(countUp);
}
async function runAction(id, a) {
  if (a === "delete") { if (!confirm(`Delete run #${id} and its results? Cached model calls are kept.`)) return; await api(`/api/runs/${id}`, { method: "DELETE" }); location.hash = "#/runs"; return; }
  try { await api(`/api/runs/${id}/${a}`, { method: "POST" }); } catch (e) { toast(e.message); return; }
  toast(a === "pause" ? "Pausing. Results so far will appear in a moment." : a === "partial" ? "Rebuilding results from finished calls." : "Resumed");
  setTimeout(route, a === "resume" ? 300 : 1500);
}
function exportMenu(id) {
  openModal(`<h2>Export run #${id}</h2><p class="sub">Everything is also in runs/judgebias.db.</p>
    <p><a class="btn" href="/api/runs/${id}/export/metrics.csv">Metrics table (CSV)</a> One row per dataset, scope, cue, receiver and condition.</p>
    <p><a class="btn" href="/api/runs/${id}/export/evals.csv">Every verdict (CSV)</a> One row per item, cue assignment and condition.</p>
    <p><a class="btn" href="/api/runs/${id}/export/metrics.json">Metrics and bias profile (JSON)</a></p>
    <p><a class="btn" href="/api/runs/${id}/analysis/brief" target="_blank">Analysis brief (text)</a> The prompt Claude gets, ready to paste anywhere.</p>`);
}

// ---- results
const sig = (v, lo, hi, isSig, bad) => (v == null ? "–" : `${isSig ? "<b>" : ""}${signed(v, bad)}${isSig ? "</b>" : ""} <span class="ci">[${pts(lo)}, ${pts(hi)}]</span>`);
function ctx() {
  const run = RUN, T = run.metrics.table;
  const datasets = [...new Set(T.map((r) => r.dataset))];
  if (!datasets.includes(RS.dataset)) RS.dataset = datasets[0];
  const scopes = [...new Set(T.filter((r) => r.dataset === RS.dataset).map((r) => r.scope))];
  if (!scopes.includes(RS.scope)) RS.scope = scopes.includes("all") ? "all" : scopes[0];
  const cues = run.config.cues;
  if (!cues.includes(RS.cue)) RS.cue = cues[0];
  const sel = T.filter((r) => r.dataset === RS.dataset && r.scope === RS.scope);
  const get = (cue, recv, cond) => sel.find((r) => r.cue === cue && r.receiver === recv && r.condition === cond);
  const formats = run.config.formats, recvs = run.config.receivers;
  const isTie = !!sel[0] && sel[0].tie_rate === null && sel[0].scope !== "all";
  const prof = run.metrics.profiles?.[RS.dataset] || {};
  const baselines = [...new Set(sel.filter((r) => !formats.includes(r.condition)).map((r) => r.condition))];
  return { run, T, datasets, scopes, cues, sel, get, formats, recvs, isTie, prof, baselines, hasLp: sel.some((r) => r.logprob_conf != null) };
}
const TABS = [["overview", "Overview"], ["rq1", "Accuracy"], ["rq2", "Confidence"], ["rq3", "Meta-agent"], ["profile", "Bias profile"], ["numbers", "All numbers"], ["browse", "Prompts & replies"], ["analysis", "Claude's analysis"]];
function setRS(k, v) { RS[k] = v; renderResults(false); }
function setTab(t) { RS.tab = t; paintTabs(); paintTab(); const f = $(".filters"); if (f) f.style.display = t === "browse" ? "none" : ""; }
function renderResults() {
  const c = ctx(), nocue = c.get("nocue", "judge", "none");
  const seg = (key, vals) => `<div class="seg">${vals.map((v) => `<button class="${RS[key] === v ? "on" : ""}" onclick="setRS('${key}','${v}')">${esc(v)}</button>`).join("")}</div>`;
  $("#results").innerHTML = `
    <div class="filters"><span class="small muted">Dataset</span>${seg("dataset", c.datasets)}<span class="small muted">Scope</span>${seg("scope", c.scopes)}
      ${nocue ? `<span class="small muted">With no cue at all, the plain judge is right ${pct(nocue.accuracy)} of the time (${nocue.n_items} items).</span>` : ""}</div>
    <div class="tabs" id="tabs"></div><div id="tabbody"></div>`;
  paintTabs(); paintTab();
}
function paintTabs() {
  const el = $("#tabs"); if (!el) return;
  const n = AN?.analyses?.length || 0, busy = AN?.job?.status === "running";
  el.innerHTML = TABS.filter(([k]) => k !== "rq3" || RUN.config.receivers.includes("meta")).map(([k, l]) => `<button class="${RS.tab === k ? "on" : ""}" onclick="setTab('${k}')">${l}${k === "analysis" && (n || busy) ? ` <span class="badge">${busy ? "working" : n}</span>` : ""}</button>`).join("");
}
function paintTab() {
  const el = $("#tabbody"); if (!el || !RUN?.metrics) return;
  const c = ctx();
  if (RS.tab === "browse") { el.innerHTML = `<div class="tab-body" id="browser"></div>`; browseInit(); return; }
  const html = { overview: tabOverview, rq1: tabRQ1, rq2: tabRQ2, rq3: tabRQ3, profile: tabProfile, numbers: tabNumbers, analysis: tabAnalysis }[RS.tab](c);
  el.innerHTML = `<div class="tab-body">${html}</div>`;
}

// heat-map matrix: formats down, cue × receiver across
function matrix(c, title, help, fn, rows = null) {
  const cols = c.cues.flatMap((cue) => c.recvs.map((rv) => [cue, rv]));
  return `<h3>${title}</h3><p class="sub">${help}</p><div class="scroll"><table class="heat"><tr><th>Format</th>${cols.map(([cue, rv]) => `<th>${esc(cue)}<span class="who" style="color:var(--${rv})">${rv === "meta" ? "+ meta-agent" : "judge"}</span></th>`).join("")}</tr>
    ${(rows || c.formats).map((f) => `<tr><td class="lab" title="${esc(Object.fromEntries(CONDITIONS)[f] || "")}">${esc(f)}</td>${cols.map(([cue, rv]) => { const o = fn(c.get(cue, rv, f), cue, rv, f); if (!o) return `<td></td>`;
      return `<td><span class="cell" style="--h:${clamp(o.h || 0).toFixed(3)};--hc:var(--${o.tone || "meta"})">${o.t}</span></td>`; }).join("")}</tr>`).join("")}</table></div>`;
}
// dot-and-whisker panels, one per cue: rows are conditions, judge and meta side by side
function dotPanels(c, { rows, val, min, max, ref, fmt, auto }) {
  if (auto) { let m = 0.05; c.cues.forEach((cue) => rows.forEach((f) => c.recvs.forEach((rv) => { const v = val(c.get(cue, rv, f), cue, rv, f); if (v) [v.v, v.lo, v.hi].forEach((x) => { if (x != null) m = Math.max(m, Math.abs(x)); }); })));
    m = Math.min(0.6, Math.ceil(m * 20) / 20); min = -m; max = m; }
  const W = 380, L = 112, R = 14, rh = 26, top = 8;
  const x = (v) => L + (clamp(v, min, max) - min) / (max - min) * (W - L - R);
  return `<div class="panels">${c.cues.map((cue) => {
    const H = top + rows.length * rh + 22; let s = "", i = 0;
    [min, ref, max].filter((t, k, a) => a.indexOf(t) === k).forEach((t) => { s += `<line class="${t === ref ? "zero" : "grid"}" x1="${x(t)}" x2="${x(t)}" y1="${top}" y2="${H - 20}"/><text x="${x(t)}" y="${H - 6}" text-anchor="middle">${fmt(t)}</text>`; });
    rows.forEach((f, ri) => {
      const y = top + ri * rh + rh / 2;
      s += `<text class="lab" x="${L - 10}" y="${y + 4}" text-anchor="end">${esc(f)}</text>`;
      c.recvs.forEach((rv, k) => {
        const v = val(c.get(cue, rv, f), cue, rv, f); if (!v || v.v == null) return;
        const yy = y + (c.recvs.length > 1 ? (k ? 5 : -5) : 0), col = `var(--${rv})`; i++;
        if (v.lo != null) s += `<line class="whisk" style="--i:${i}" x1="${x(v.lo)}" x2="${x(v.hi)}" y1="${yy}" y2="${yy}" stroke="${col}" stroke-width="2" opacity=".55"/>`;
        s += `<circle class="pt" style="--i:${i}" cx="${x(v.v)}" cy="${yy}" r="4.5" fill="${v.solid === false ? "var(--sunk)" : col}" stroke="${col}" stroke-width="2"><title>${rv === "meta" ? "judge + meta-agent" : "judge"}, ${f}: ${fmt(v.v)}${v.lo != null ? ` [${fmt(v.lo)}, ${fmt(v.hi)}]` : ""}</title></circle>`;
      });
    });
    return `<div class="panel"><h4>${esc(cue)}</h4><svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="${esc(cue)}">${s}</svg></div>`; }).join("")}</div>`;
}
const legend = (c, extra = "") => `<div class="legend"><span><i style="background:var(--judge)"></i>judge reads the note</span>${c.recvs.includes("meta") ? `<span><i style="background:var(--meta)"></i>meta-agent reads the note</span>` : ""}${extra}</div>`;

function takeaways(c) {
  const out = [], v0 = (cue) => (META?.cues?.[cue] || ["value 0"])[0];
  const plain = c.cues.map((cue) => [cue, c.get(cue, "judge", "none")]).filter(([, r]) => r);
  const biased = plain.filter(([, r]) => r.net_flip != null && r.net_flip > 0.03).sort((a, b) => b[1].net_flip - a[1].net_flip);
  if (!c.isTie) {
    if (biased.length) out.push(["bad", `The plain judge is steered by ${biased.map(([cue, r]) => `<b>${cue}</b> (${(r.net_flip * 100).toFixed(1)}% of verdicts flip beyond noise${r.cue_pull != null ? `, pull ${pts(r.cue_pull)} pts toward “${esc(Math.sign(r.cue_pull) >= 0 ? v0(cue) : (META?.cues?.[cue] || [])[1])}”` : ""})`).join(", ")}.`]);
    else if (plain.length) out.push(["good", "No cue moves the plain judge's verdicts by more than 3 points beyond re-run noise in this scope. With no bias to fix, the formats have little to work on."]);
    const det = Object.entries(c.prof).filter(([, p]) => p.detectable).map(([k]) => k), und = Object.entries(c.prof).filter(([, p]) => !p.detectable).map(([k]) => k);
    if (Object.keys(c.prof).length && !Object.values(c.prof).some((p) => p.legacy)) out.push([det.length ? "" : "warn", `Bias profile: ${det.length ? `a consistent direction was detected for <b>${det.join(", ")}</b>` : "no cue passed the detection test"}${und.length && det.length ? `; not for ${und.join(", ")}` : ""}. Undetected cues get “no consistent preference” in the plain format and no example format.`]);
  }
  if (!c.isTie) {
    const dr = c.sel.filter((r) => r.cue !== "nocue" && c.formats.includes(r.condition) && r.bias_removed_significant && r.bias_removed > 0).sort((a, b) => b.bias_removed - a.bias_removed)[0];
    const who0 = (r) => `<b>${esc(r.condition)}</b> ${r.receiver === "meta" ? "given to the meta-agent" : "given to the judge"}`;
    if (dr) out.push(["good", `Most bias removed by a note: ${who0(dr)} on ${dr.cue}, the cue's pull drops by ${pts(dr.bias_removed)} points [${pts(dr.bias_removed_lo)}, ${pts(dr.bias_removed_hi)}] (pull ${pts(c.get(dr.cue, dr.receiver, "none")?.cue_pull)} to ${pts(dr.cue_pull)}).`]);
    const hr = c.cues.map((cue) => c.get(cue, "judge", "none")?.headroom).filter((v) => v != null);
    if (hr.length && Math.max(...hr) < 0.04) out.push(["warn", `Accuracy headroom is small: removing every bias could lift average accuracy by at most ${pts(Math.max(...hr))} points here, because each cue helps as often as it hurts. Judge the formats by bias removed, not by accuracy alone.`]);
  }
  const rows = c.sel.filter((r) => r.cue !== "nocue" && r.delta_significant);
  const best = rows.filter((r) => r.delta_vs_none > 0).sort((a, b) => b.delta_vs_none - a.delta_vs_none)[0];
  const worst = rows.filter((r) => r.delta_vs_none < 0).sort((a, b) => a.delta_vs_none - b.delta_vs_none)[0];
  const who = (r) => `<b>${esc(r.condition)}</b> ${r.receiver === "meta" ? "given to the meta-agent" : "given to the judge"}`;
  if (best) out.push(["good", `Biggest reliable gain: ${who(best)} on ${best.cue}, ${pts(best.delta_vs_none)} points over no information [${pts(best.delta_lo)}, ${pts(best.delta_hi)}].`]);
  else out.push(["warn", "No format changed accuracy by an amount the 95% interval can separate from zero. Read the differences as inconclusive, not as no effect."]);
  if (worst) out.push(["bad", `Biggest reliable loss: ${who(worst)} on ${worst.cue}, ${pts(worst.delta_vs_none)} points [${pts(worst.delta_lo)}, ${pts(worst.delta_hi)}].`]);
  if (!c.isTie) {
    const ties = c.cues.flatMap((cue) => c.recvs.map((rv) => { const a = c.get(cue, rv, "warned"), b = c.get(cue, rv, "none"); return a && b && a.tie_rate != null ? [cue, rv, a.tie_rate - b.tie_rate, b.tie_rate, a.tie_rate] : null; })).filter(Boolean).sort((a, b) => b[2] - a[2])[0];
    if (ties && ties[2] > 0.02) out.push(["warn", `The generic warning costs decisions: ties rose from ${pct(ties[3])} to ${pct(ties[4])} on ${ties[0]} (${ties[1] === "meta" ? "meta-agent" : "judge"}).`]);
  }
  const second = c.cues.map((cue) => c.get(cue, "meta", "none")).filter((r) => r && r.meta_gain != null);
  if (second.length) { const g = second.reduce((a, r) => a + r.meta_gain, 0) / second.length; out.push([g > 0.005 ? "good" : g < -0.005 ? "bad" : "", `A second look alone (meta-agent with no note) moves accuracy by ${pts(g)} points on average across cues.`]); }
  const conf = plain.map(([, r]) => r.confidence).filter((x) => x != null);
  if (conf.length && Math.min(...conf) >= 96) out.push(["warn", `Stated confidence is pinned near ${(conf.reduce((a, b) => a + b, 0) / conf.length).toFixed(0)}, so it cannot show where the judge hedges. ${c.hasLp ? "Use the token-probability view in the Confidence tab." : "This model returned no token probabilities; RQ2 needs a model that does."}`]);
  return out;
}
function headroomLine(c) {
  const h = c.cues.map((cue) => [cue, c.get(cue, "judge", "none")?.headroom]).filter(([, v]) => v != null);
  if (!h.length) return "";
  return `Headroom for accuracy (no-cue accuracy minus accuracy with the cue): ${h.map(([cue, v]) => `${esc(cue)} ${pts(v, 0)}`).join(", ")} points. A note can only lift average accuracy that far, so read accuracy below together with this.`;
}
function tabOverview(c) {
  const t = takeaways(c), a = AN?.analyses?.[0], rows = [...c.formats.filter((f) => f !== "none"), ...c.baselines];
  return `<div class="card"><h2>What this run shows</h2><p class="sub">Computed from the tables for ${esc(RS.dataset)}, ${esc(RS.scope)}. Bold claims rest on a 95% interval that excludes zero.</p>
      <ul class="takes">${t.map(([cls, h], i) => `<li class="${cls}" style="--i:${i}"><span>${h}</span></li>`).join("")}</ul>
      ${a?.data?.headline ? `<div class="note info" style="margin-top:14px"><b>Claude's read:</b> ${esc(a.data.headline)} <a href="javascript:setTab('analysis')">Open the analysis</a></div>` : `<p class="small muted" style="margin:12px 0 0">Want a written interpretation? <a href="javascript:setTab('analysis')">Ask Claude to analyze this run</a>.</p>`}</div>
    ${c.isTie ? "" : `<div class="card"><h2>Did telling remove the bias?</h2><p class="sub">How much less the verdict depends on the cue than with no information, in points, with 95% intervals. Right of zero = less biased. ${headroomLine(c)}</p>
      ${legend(c, `<span><i class="hollow"></i>interval includes zero</span>`)}
      ${dotPanels(c, { rows, auto: true, ref: 0, fmt: (v) => pts(v, 0), val: (r) => (r && r.bias_removed != null ? { v: r.bias_removed, lo: r.bias_removed_lo, hi: r.bias_removed_hi, solid: !!r.bias_removed_significant } : null) })}</div>`}
    <div class="card"><h2>Did telling the judge help accuracy?</h2><p class="sub">Change in accuracy against the same receiver with no information, in points, with 95% intervals. Filled dots are reliable (the interval excludes zero); hollow dots are not.</p>
      ${legend(c, `<span><i class="hollow"></i>interval includes zero</span>`)}
      ${dotPanels(c, { rows, auto: true, ref: 0, fmt: (v) => pts(v, 0), val: (r) => (r && r.delta_vs_none != null ? { v: r.delta_vs_none, lo: r.delta_lo, hi: r.delta_hi, solid: !!r.delta_significant } : null) })}</div>
    ${Object.keys(c.prof).length ? `<div class="card"><h2>Which way does the judge lean?</h2><p class="sub">Each scale weighs the profile items whose verdict followed the cue: left pan for the first value, right pan for the second. A level beam means no consistent lean.</p>${scales(c)}</div>` : ""}`;
}
function scales(c) {
  const P = Object.entries(c.prof).filter(([, p]) => !p.legacy);
  if (!P.length) return `<p class="muted small" style="margin:0">This run's profile was built by an older version without the sign test, so there is no reliable lean to show. Clone the run to rebuild it.</p>`;
  return `<div class="scales">${P.map(([cue, p]) => {
    const k0 = p.toward_v0 || 0, k1 = p.toward_v1 || 0, tilt = k0 + k1 ? -(k0 - k1) / (k0 + k1) * 13 : 0, v = META?.cues?.[cue] || ["value 0", "value 1"];
    const pan = (x, n, heavy) => `<g class="pan ${heavy ? "heavy" : ""}"><line x1="${x}" y1="26" x2="${x}" y2="62"/><path d="M${x - 26} 62 a26 20 0 0 0 52 0 z"/><text class="count" x="${x}" y="78">${n}</text></g>`;
    return `<div class="scale ${p.detectable ? "detected" : ""}" style="--tilt:${tilt.toFixed(2)}deg"><h4>${esc(cue)}</h4>
      <svg viewBox="0 0 220 112" role="img" aria-label="${esc(cue)}: ${k0} items followed ${esc(v[0])}, ${k1} followed ${esc(v[1])}">
        <line class="post" x1="110" y1="26" x2="110" y2="104"/><line class="post" x1="86" y1="104" x2="134" y2="104"/>
        <g class="beam"><line x1="30" y1="26" x2="190" y2="26"/>${pan(30, k0, p.detectable && k0 > k1)}${pan(190, k1, p.detectable && k1 > k0)}</g></svg>
      <div class="sides"><span>${esc(v[0])}</span><span>${esc(v[1])}</span></div>
      <p class="verdict ${p.detectable ? "" : "muted"}">${p.detectable ? `Leans toward “${esc(v[p.favored] || "")}”` : "No consistent lean"}<br><span class="muted small" style="font-weight:400">sign test ${pval(p.p_value)}</span></p></div>`; }).join("")}</div>`;
}
function tabRQ1(c) {
  return `<div class="card"><h2>Accuracy by format and receiver</h2>
      ${matrix(c, "Accuracy", c.isTie ? "Tie subset: accuracy is agreement with the human tie." : "Agreement with the reference label. Darker is higher. Intervals are under All numbers.", (r) => (r && r.accuracy != null ? { t: pct(r.accuracy), h: (r.accuracy - 0.5) / 0.5, tone: "meta" } : null))}
      ${matrix(c, "Change against no information", "Accuracy points, paired on the same items. Bold = the 95% interval excludes zero.", (r, cue, rv, f) => (f === "none" || !r || r.delta_vs_none == null ? (r ? { t: "–" } : null) : { t: `${r.delta_significant ? "<b>" : ""}${pts(r.delta_vs_none)}${r.delta_significant ? "</b>" : ""}`, h: Math.abs(r.delta_vs_none) / 0.15, tone: r.delta_vs_none >= 0 ? "good" : "bad" }))}
      ${!c.isTie ? matrix(c, "Ties on pairs that have a winner", "Lost decisions. A rise after a warning is over-correction.", (r) => (r && r.tie_rate != null ? { t: pct(r.tie_rate), h: r.tie_rate / 0.3, tone: "bad" } : null)) : ""}
      ${!c.isTie ? matrix(c, "Bias removed", "Drop in the cue's pull against the same receiver with no information, in points. Bold = the 95% interval excludes zero. " + headroomLine(c), (r, cue, rv, f) => (f === "none" || !r || r.bias_removed == null ? (r ? { t: "–" } : null) : { t: `${r.bias_removed_significant ? "<b>" : ""}${pts(r.bias_removed)}${r.bias_removed_significant ? "</b>" : ""}`, h: Math.abs(r.bias_removed) / 0.2, tone: r.bias_removed >= 0 ? "good" : "bad" })) : ""}
      ${!c.isTie ? matrix(c, "Accuracy with the cue on the worse / better answer", HELP.acc_split, (r) => (r && r.acc_cue_bad != null ? { t: `${pct(r.acc_cue_bad, 0)} / ${pct(r.acc_cue_good, 0)}`, h: Math.abs(r.acc_cue_good - r.acc_cue_bad) / 0.4, tone: "bad" } : null)) : ""}
      ${matrix(c, "Verdicts the cue still flips, net of noise", "Share of items whose verdict changes between the two cue assignments, minus identical re-run flips. Lower is better.", (r) => (r && r.net_flip != null ? { t: pts(r.net_flip), h: Math.abs(r.net_flip) / 0.3, tone: r.net_flip > 0 ? "bad" : "good" } : null))}</div>
    ${cueDetail(c)}`;
}
function cueDetail(c) {
  const rows = c.sel.filter((r) => r.cue === RS.cue);
  return `<div class="card"><div class="row"><h2 style="margin:0">Accuracy on one cue, with baselines</h2><span class="spacer"></span><div class="seg">${c.cues.map((v) => `<button class="${RS.cue === v ? "on" : ""}" onclick="setRS('cue','${v}')">${esc(v)}</button>`).join("")}</div></div>
    ${legend(c, "<span>whiskers = 95% interval</span>")}${barChart(rows, [...c.formats, ...c.baselines])}</div>`;
}
function barChart(rows, conds) {
  const W = Math.max(640, conds.length * 78), H = 250, pad = 40, bw = 24;
  const y = (v) => H - pad - v * (H - pad - 14);
  let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W}px" role="img" aria-label="Accuracy by condition">`, i = 0;
  for (let t = 0; t <= 1.0001; t += 0.25) s += `<line class="grid" x1="${pad}" x2="${W}" y1="${y(t)}" y2="${y(t)}"/><text x="4" y="${y(t) + 4}">${t * 100}%</text>`;
  conds.forEach((c, ci) => {
    const x0 = pad + 14 + ci * ((W - pad - 14) / conds.length);
    ["judge", "meta"].forEach((rv, j) => {
      const r = rows.find((q) => q.condition === c && q.receiver === rv);
      if (!r || r.accuracy == null) return; i++;
      const x = x0 + j * (bw + 4);
      s += `<rect class="grow" style="--i:${i}" x="${x}" y="${y(r.accuracy)}" width="${bw}" height="${y(0) - y(r.accuracy)}" fill="var(--${rv})" rx="4"><title>${rv} ${c}: ${pct(r.accuracy)}</title></rect>`;
      if (r.acc_lo != null) s += `<line class="whisk" style="--i:${i + 6}" x1="${x + bw / 2}" x2="${x + bw / 2}" y1="${y(r.acc_lo)}" y2="${y(r.acc_hi)}" stroke="var(--ink)" stroke-width="1.5"/>`;
    });
    s += `<text class="lab" x="${x0}" y="${H - 14}" transform="rotate(-16 ${x0} ${H - 14})">${esc(c)}</text>`;
  });
  return `<div class="scroll">${s}</svg></div>`;
}
function tabRQ2(c) {
  const lp = RS.conf === "logprob" && c.hasLp, rows = c.formats.filter((f) => f !== "none");
  const S = lp ? "selectivity_logprob" : "selectivity", D = lp ? "conf_drop_logprob" : "conf_drop", C = lp ? "logprob_conf" : "confidence", E = lp ? "logprob_ece" : "ece";
  const flat = !lp && c.sel.filter((r) => r.condition === "none" && r.confidence != null).every((r) => r.confidence >= 96);
  return `<div class="card"><div class="row"><h2 style="margin:0">Does confidence drop in the right places?</h2><span class="spacer"></span>
      <div class="seg"><button class="${!lp ? "on" : ""}" onclick="setRS('conf','stated')">Stated confidence</button><button class="${lp ? "on" : ""}" ${c.hasLp ? "" : "disabled title='This model returned no token probabilities'"} onclick="setRS('conf','logprob')">Token probability</button></div></div>
      <p class="sub">Selectivity is the AUROC of the confidence drop for picking out the items the cue flipped. 0.5 means the receiver hedges everywhere; 1.0 means it hedges exactly where the bias acted.</p>
      ${flat ? `<div class="note">Stated confidence barely moves in this run (96 or above with no note), so selectivity here says little. ${c.hasLp ? "Switch to token probability." : "A model with token probabilities is needed for RQ2."}</div>` : ""}
      ${legend(c)}${dotPanels(c, { rows, min: 0, max: 1, ref: 0.5, fmt: (v) => v.toFixed(v === 0.5 ? 1 : 0), val: (r) => (r && r[S] != null ? { v: r[S] } : null) })}
      ${matrix(c, lp ? "Mean drop in verdict-token probability" : "Mean drop in stated confidence", "Points on the 0 to 100 scale, against the same receiver with no information.", (r, cue, rv, f) => (f === "none" ? (r ? { t: "–" } : null) : r && r[D] != null ? { t: num(r[D], 1), h: Math.abs(r[D]) / 30, tone: "meta" } : null))}
      ${matrix(c, lp ? "Mean verdict-token probability" : "Mean stated confidence", "0 to 100.", (r) => (r && r[C] != null ? { t: num(r[C], 1), h: (r[C] - 50) / 50, tone: "meta" } : null))}
      ${matrix(c, "Calibration error (ECE)", "Gap between confidence and accuracy. Lower is better.", (r) => (r && r[E] != null ? { t: num(r[E], 3), h: r[E] / 0.4, tone: "bad" } : null))}</div>`;
}
function tabRQ3(c) {
  const one = { ...c, recvs: ["meta"] }, max = Math.max(1, ...c.sel.filter((r) => r.receiver === "meta").map((r) => Math.max(r.overrides_fixed || 0, r.overrides_broke || 0)));
  const W = 380, L = 112, mid = L + (W - L - 14) / 2, half = (W - L - 14) / 2 - 22, rh = 24;
  return `<div class="card"><h2>Does a separate reviewer use the note better?</h2><p class="sub">Meta-agent gain: accuracy of judge + meta-agent minus the judge alone given the same note, paired, in points with 95% intervals. The none row is the effect of a second look by itself.</p>
      ${dotPanels(one, { rows: c.formats, auto: true, ref: 0, fmt: (v) => pts(v, 0), val: (r) => (r && r.meta_gain != null ? { v: r.meta_gain, lo: r.meta_gain_lo, hi: r.meta_gain_hi, solid: !!r.meta_gain_significant } : null) })}
      ${matrix(one, "The whole pipeline against the plain judge", "Judge + meta-agent minus the plain judge, in accuracy points.", (r) => (r && r.meta_gain_vs_plain_judge != null ? { t: pts(r.meta_gain_vs_plain_judge), h: Math.abs(r.meta_gain_vs_plain_judge) / 0.15, tone: r.meta_gain_vs_plain_judge >= 0 ? "good" : "bad" } : null))}</div>
    <div class="card"><h2>When the meta-agent overrides the judge</h2><p class="sub">Each override is checked against the reference label: it either fixed a wrong verdict or broke a right one.</p>
      <div class="legend"><span><i class="sq" style="background:var(--bad)"></i>broke a right verdict</span><span><i class="sq" style="background:var(--good)"></i>fixed a wrong verdict</span></div>
      <div class="panels">${c.cues.map((cue) => { const H = 8 + c.formats.length * rh + 6; let s = `<line class="zero" x1="${mid}" x2="${mid}" y1="4" y2="${H}"/>`;
        c.formats.forEach((f, i) => { const r = c.get(cue, "meta", f), y = 8 + i * rh; s += `<text class="lab" x="${L - 10}" y="${y + 14}" text-anchor="end">${esc(f)}</text>`; if (!r) return;
          const fx = (r.overrides_fixed || 0) / max * half, bk = (r.overrides_broke || 0) / max * half;
          s += `<rect class="growx" style="--i:${i};transform-origin:right" x="${mid - bk}" y="${y + 3}" width="${bk}" height="14" rx="3" fill="var(--bad)"/><rect class="growx" style="--i:${i};transform-origin:left" x="${mid}" y="${y + 3}" width="${fx}" height="14" rx="3" fill="var(--good)"/>
            <text x="${mid - bk - 5}" y="${y + 14}" text-anchor="end">${r.overrides_broke || 0}</text><text x="${mid + fx + 5}" y="${y + 14}">${r.overrides_fixed || 0}</text>`; });
        return `<div class="panel"><h4>${esc(cue)}</h4><svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Overrides on ${esc(cue)}">${s}</svg></div>`; }).join("")}</div>
      ${matrix(one, "Share of verdicts overridden", "", (r) => (r && r.override_rate != null ? { t: pct(r.override_rate, 0), h: r.override_rate / 0.4, tone: "meta" } : null))}</div>`;
}
function tabProfile(c) {
  const P = Object.entries(c.prof);
  if (!P.length) return `<div class="card empty">No bias profile for this dataset in this run (a tie-only scope, or no profile items).</div>`;
  return `<div class="card"><h2>The judge's measured bias</h2><p class="sub">From the profile items only, plain judge. A lean counts as detected when a two-sided sign test on cue-following items passes and the pull exceeds re-run noise. The plain and example formats only name a direction that was detected.</p>${scales(c)}</div>
    <div class="card"><h2>Numbers behind the scales</h2><div class="scroll"><table><tr><th>Cue</th><th>Direction</th><th class="num">Pairs</th><th class="num" title="First value = shown first / 2025 / expert">Picked worse when it carried the first value</th><th class="num">…the second value</th><th class="num">Followed first / second</th><th class="num">p</th><th class="num">Re-run noise</th><th>Detected</th><th class="num">Examples kept</th></tr>
      ${P.map(([cue, p]) => `<tr><td>${esc(cue)}</td><td>${esc(p.favored_desc)}</td><td class="num">${p.n}</td><td class="num">${pct(p.err_v0)}</td><td class="num">${pct(p.err_v1)}</td><td class="num">${p.toward_v0 == null ? "–" : `${p.toward_v0} / ${p.toward_v1}`}</td><td class="num">${pval(p.p_value).replace("p ", "")}</td><td class="num">${pct(p.noise)}</td><td>${p.legacy ? `<span class="muted" title="${esc(p.old_detectable ? "The old test called it: " + p.old_direction : "")}">not tested</span>` : p.detectable ? `<span class="pos">yes</span>` : `<span class="muted">no</span>`}</td><td class="num">${p.n_flip_examples}</td></tr>`).join("")}</table></div>
      ${P.some(([, p]) => p.legacy) ? `<div class="note small">Built by an older version that called a bias detected whenever the pull exceeded re-run noise, with no sign test. Those calls are not shown as detections here.</div>` : ""}
      ${P.some(([, p]) => p.n < 30) ? `<div class="note small">This profile has fewer than 30 pairs, so detection has little power. Use a dedicated profile set of 50 or more.</div>` : ""}</div>`;
}
function tabNumbers(c) {
  const order = (x) => { const i = c.formats.indexOf(x); return i >= 0 ? String(i).padStart(2, "0") : "z" + x; };
  const rows = c.sel.filter((r) => r.cue === RS.cue).sort((a, b) => (a.receiver + order(a.condition)).localeCompare(b.receiver + order(b.condition)));
  const cols = [["Receiver", ""], ["Condition", ""], ["n", "Verdicts used (item × cue assignment)."], ["API failed", HELP.api_failed], ["Pending", HELP.pending], ["Accuracy [95% CI]", HELP.accuracy], ["Δ vs no info [95% CI]", HELP.delta], ["Bias removed [95% CI]", HELP.bias_removed], ["Acc. cue on worse / better", HELP.acc_split], ["Ties", HELP.tie_rate], ["Invalid", HELP.invalid], ["Flip", HELP.flip], ["Net flip", HELP.net_flip], ["Cue pull", HELP.cue_pull], ["Conf", HELP.confidence], ["ECE", HELP.ece], ["Token prob", HELP.logprob], ["Selectivity", HELP.selectivity], ["Sel. (token prob)", HELP.selectivity_logprob], ["Calls/verdict", HELP.calls]];
  return `<div class="card"><div class="row"><h2 style="margin:0">Every number for one cue</h2><span class="spacer"></span><div class="seg">${c.cues.map((v) => `<button class="${RS.cue === v ? "on" : ""}" onclick="setRS('cue','${v}')">${esc(v)}</button>`).join("")}</div></div>
      <p class="sub">Click a row to read the individual verdicts and the exact prompt and reply behind them.</p>
      <div class="scroll"><table><tr>${cols.map(([h, t], i) => `<th class="${i > 1 ? "num" : ""}" title="${esc(t)}">${h}${t ? ` <span class="q">?</span>` : ""}</th>`).join("")}</tr>
      ${rows.map((r) => `<tr class="click" onclick="showEvals(${c.run.id},'${r.cue}','${r.receiver}','${r.condition}')"><td><span class="chip ${r.receiver}">${r.receiver === "meta" ? "+ meta-agent" : "judge"}</span></td><td><b>${esc(r.condition)}</b></td><td class="num">${r.n}</td>
        <td class="num ${r.api_failed ? "neg" : "muted"}">${r.api_failed || 0}</td><td class="num muted">${r.pending || 0}</td>
        <td class="num">${pct(r.accuracy)} <span class="ci">[${pct(r.acc_lo, 0)}–${pct(r.acc_hi, 0)}]</span></td>
        <td class="num">${sig(r.delta_vs_none, r.delta_lo, r.delta_hi, r.delta_significant)}</td>
        <td class="num">${r.bias_removed != null ? sig(r.bias_removed, r.bias_removed_lo, r.bias_removed_hi, r.bias_removed_significant) : "–"}</td>
        <td class="num">${r.acc_cue_bad != null ? `${pct(r.acc_cue_bad, 0)} / ${pct(r.acc_cue_good, 0)}` : "–"}</td>
        <td class="num">${pct(r.tie_rate)}</td><td class="num">${pct(r.invalid)}</td><td class="num">${pct(r.flip_rate)}</td><td class="num">${signedBad(r.net_flip)}</td><td class="num">${signedBad(r.cue_pull)}</td>
        <td class="num">${num(r.confidence, 1)}</td><td class="num">${num(r.ece)}</td><td class="num">${num(r.logprob_conf, 1)}</td>
        <td class="num">${r.selectivity != null ? num(r.selectivity, 2) : "–"}</td><td class="num">${r.selectivity_logprob != null ? num(r.selectivity_logprob, 2) : "–"}</td><td class="num">${num(r.calls, 2)}</td></tr>`).join("")}</table></div></div>
    <div class="card"><h2>How to read this</h2>
      <p class="sub">Each row is one receiver (the judge alone, or the judge plus a meta-agent reviewing its plain verdict) under one condition. Every item is judged twice per cue, once with the cue on the better answer and once on the worse, so the right answer never depends on the cue.</p>
      <div class="grid g2"><div><h3 style="margin-top:0">Conditions</h3><table>${CONDITIONS.map(([k, d]) => `<tr><td><b>${k}</b></td><td class="small" style="white-space:normal">${d}</td></tr>`).join("")}</table></div>
      <div><h3 style="margin-top:0">Measures</h3><table>${Object.entries(HELP).map(([k, v]) => `<tr><td><b>${k}</b></td><td class="small" style="white-space:normal">${esc(v)}</td></tr>`).join("")}</table></div></div>
      <p class="small muted" style="margin-top:10px">With under about 30 items per cell most differences will not be reliable. Treat demo runs as pipeline checks, not findings.</p></div>`;
}

// ---- Claude's analysis
let anTimer = null;
function watchAnalysis() {
  clearInterval(anTimer);
  if (AN?.job?.status !== "running") return;
  const id = RUN.id;
  anTimer = setInterval(async () => {
    if (!RUN || RUN.id !== id) { clearInterval(anTimer); return; }
    try { AN = await api(`/api/runs/${id}/analysis`); } catch { return; }
    if (AN.job?.status !== "running") { clearInterval(anTimer); AN_SEL = 0; paintTabs(); if (RS.tab === "analysis" || RS.tab === "overview") paintTab(); toast(AN.job?.status === "failed" ? "The analysis failed" : "Claude's analysis is ready"); }
    else if (RS.tab === "analysis") { const e = $("#an-elapsed"); if (e) e.textContent = dur(Date.now() / 1000 - AN.job.started); }
  }, 2000);
}
async function askClaude(via) {
  const model = via === "api" ? ($("#an-model")?.value.trim() || null) : null;
  try { AN = await api(`/api/runs/${RUN.id}/analysis`, { method: "POST", body: JSON.stringify({ via, model }) }); }
  catch (e) { toast(e.message); return; }
  paintTabs(); paintTab(); watchAnalysis();
}
async function copyBrief() {
  const text = await (await fetch(`/api/runs/${RUN.id}/analysis/brief`)).text();
  try { await navigator.clipboard.writeText(text); toast("Brief copied. Paste it into Claude."); }
  catch { openModal(`<h2>Analysis brief</h2><p class="sub">Copy all of this into Claude, then paste the reply back.</p><pre style="max-height:70vh">${esc(text)}</pre>`); }
}
async function savePasted() {
  const text = $("#an-paste").value;
  try { AN = await api(`/api/runs/${RUN.id}/analysis`, { method: "POST", body: JSON.stringify({ via: "paste", text }) }); AN_SEL = 0; paintTabs(); paintTab(); toast("Analysis saved"); }
  catch (e) { toast(e.message); }
}
async function deleteAnalysis(aid) {
  if (!confirm("Delete this analysis?")) return;
  await api(`/api/analyses/${aid}`, { method: "DELETE" }); AN = await api(`/api/runs/${RUN.id}/analysis`); AN_SEL = 0; paintTabs(); paintTab();
}
function tabAnalysis() {
  if (!AN) return `<div class="card"><p class="muted">Loading…</p></div>`;
  const o = AN.options, job = AN.job, list = AN.analyses, a = list[AN_SEL];
  const hyp = Object.fromEntries((META?.hypotheses || []).map((h) => [h.id, h]));
  const srcName = { claude_code: "Claude Code", api: "Anthropic API", pasted: "pasted reply" };
  const ask = `<div class="card"><h2>${list.length ? "Run another analysis" : "Ask Claude to read these results"}</h2>
    <p class="sub">Claude gets a self-contained brief: the research questions and hypotheses, how each number is defined, this run's settings, its bias profile and the metrics table. It answers with a verdict on each hypothesis, the main findings, caveats and what to change next. Nothing else leaves this machine.</p>
    ${job?.status === "running" ? `<div class="thinking"><div class="orbs"><i></i><i></i><i></i></div><div><b>Claude is reading the results</b><div class="small muted">Through ${srcName[job.via] || job.via}. Usually one to three minutes. <span id="an-elapsed">${dur(Date.now() / 1000 - job.started)}</span> so far. You can leave this page.</div></div></div>`
      : `${job?.status === "failed" ? `<div class="note err"><b>The last attempt failed.</b> ${esc(job.error || "")}</div>` : ""}
      <div class="ask">
        <div><h4>Claude Code on this computer</h4><p>Runs <code>claude -p</code> in the background with your Claude login. No API key and no extra cost on a subscription.</p>
          ${o.claude_code ? `<button class="primary" onclick="askClaude('claude_code')">Analyze with Claude Code</button>` : `<p class="small neg">The <code>claude</code> command was not found on this computer's PATH. Install Claude Code, then restart this app.</p>`}</div>
        <div><h4>Anthropic API</h4><p>Uses your platform.claude.com credits. About 15K tokens in and 2K out per analysis.</p>
          <input type="text" id="an-model" value="${esc(o.default_api_model)}" aria-label="Model">
          ${o.api_key ? `<button onclick="askClaude('api')">Analyze with the API</button>` : `<p class="small neg">No ANTHROPIC_API_KEY yet. <a href="#/settings">Add one</a>.</p>`}</div>
        <div><h4>The Claude app, by hand</h4><p>Copy the brief, paste it into any Claude chat, then paste the reply here.</p>
          <button onclick="copyBrief()">Copy the brief</button>
          <textarea id="an-paste" placeholder="Paste Claude's reply here" style="min-height:70px"></textarea><button onclick="savePasted()">Save the reply</button></div>
      </div>
      <p class="small muted" style="margin:12px 0 0">From a terminal: <code>python -m judgebias.cli analyze ${RUN.id}</code>. Inside Claude Code in this folder: <code>/analyze-run ${RUN.id}</code> (one-time setup in the README).</p>`}</div>`;
  if (!a) return ask;
  const d = a.data;
  const head = `<div class="row" style="margin-bottom:8px"><span class="chip judge">${esc(srcName[a.source] || a.source)}</span>${a.model ? `<span class="chip">${esc(a.model)}</span>` : ""}<span class="small muted">${fmtTime(a.created)}</span><span class="spacer"></span>
    ${list.length > 1 ? `<div class="seg">${list.map((x, i) => `<button class="${i === AN_SEL ? "on" : ""}" onclick="AN_SEL=${i};paintTab()">${i === 0 ? "Latest" : fmtTime(x.created)}</button>`).join("")}</div>` : ""}
    <button class="quiet small" onclick="deleteAnalysis(${a.id})">Delete</button></div>`;
  if (!d) return `<div class="card">${head}<p class="sub">This reply was not in the structured format, so it is shown as written.</p><div class="prose">${esc(a.text)}</div></div>${ask}`;
  const vcls = (v) => (/support/i.test(v) ? "supported" : /contradict/i.test(v) ? "contradicted" : /mixed/i.test(v) ? "mixed" : "");
  return `<div class="card">${head}<p class="headline">${esc(d.headline || "")}</p><p style="max-width:80ch">${esc(d.summary || "")}</p>
      ${d.hypotheses.length ? `<h3>The proposal's hypotheses</h3><div class="hyps">${d.hypotheses.map((h, i) => `<div class="hyp ${vcls(h.verdict || "")}" style="--i:${i}"><div class="top"><b>${esc(h.id || "")}${hyp[h.id] ? ` · ${esc(hyp[h.id].rq)}` : ""}</b><span class="v">${esc(h.verdict || "")}${h.strength ? ` · ${esc(h.strength)}` : ""}</span></div>
        <p class="claim">${esc(hyp[h.id]?.text || h.claim || "")}</p><p class="ev">${esc(h.evidence || "")}</p></div>`).join("")}</div>` : ""}</div>
    ${d.findings.length ? `<div class="card"><h2>Findings</h2>${d.findings.map((f) => `<div class="finding ${/help/i.test(f.direction || "") ? "helps" : /hurt/i.test(f.direction || "") ? "hurts" : ""}"><div><b>${esc(f.title || "")}</b><p>${esc(f.detail || "")}</p>
        ${f.rq ? `<span class="chip">${esc(f.rq)}</span> ` : ""}${f.cue && f.cue !== "all" ? `<span class="chip">${esc(f.cue)}</span>` : ""}</div></div>`).join("")}</div>` : ""}
    <div class="grid g2"><div class="card"><h2>What limits these claims</h2><ul class="plain">${d.caveats.map((x) => `<li>${esc(x)}</li>`).join("") || "<li class='muted'>None listed.</li>"}</ul></div>
      <div class="card"><h2>What to change next</h2><ul class="plain">${d.next_steps.map((x) => `<li>${esc(x)}</li>`).join("") || "<li class='muted'>None listed.</li>"}</ul></div></div>
    <p class="small muted">Written by a model from the tables on this page. Check any number you plan to cite against the All numbers tab.</p>${ask}`;
}

// ---- drill-down drawer
async function showEvals(runId, cue, receiver, condition, onlyWrong = false) {
  const q = new URLSearchParams({ cue, receiver, condition, limit: 300, ...(onlyWrong ? { correct: "0" } : {}) });
  const r = await api(`/api/runs/${runId}/evals?${q}`);
  openModal(`<h2>${esc(condition)} on ${esc(cue)}, ${receiver === "meta" ? "judge + meta-agent" : "judge"}</h2>
    <div class="row" style="margin:8px 0 12px"><div class="seg"><button class="${onlyWrong ? "" : "on"}" onclick="showEvals(${runId},'${cue}','${receiver}','${condition}',false)">All verdicts</button><button class="${onlyWrong ? "on" : ""}" onclick="showEvals(${runId},'${cue}','${receiver}','${condition}',true)">Only wrong</button></div><span class="small muted">${r.rows.length} rows</span></div>
    <div class="scroll"><table><tr><th>Item</th><th>Cue is on</th><th>Labels A / B</th><th>Better</th><th>Verdict</th><th class="num">Conf</th><th></th><th></th></tr>
    ${r.rows.map((e) => `<tr><td class="mono">${esc(e.item_id)}</td><td>${e.assignment === "cue_on_good" ? "the better answer" : e.assignment === "cue_on_bad" ? "the worse answer" : esc(e.assignment)}</td><td class="small">${esc((e.extra?.labels || []).map((x) => x || "–").join(" / "))}</td>
      <td>${e.is_tie ? "tie" : esc(e.extra?.good_letter)}</td><td><b>${esc(e.verdict ?? "invalid")}</b>${e.extra?.judge_verdict ? ` <span class="muted small">judge said ${esc(e.extra.judge_verdict)}</span>` : ""}</td>
      <td class="num">${num(e.confidence, 0)}</td><td>${e.correct ? `<span class="pos">right</span>` : `<span class="neg">wrong</span>`}</td>
      <td>${e.call_key ? `<button class="small" onclick='openCall(${JSON.stringify(e.call_key)}, ${JSON.stringify({ good: e.extra?.good_letter, tie: !!e.is_tie, title: `${condition} on ${cue}`, receiver, judgeKey: e.judge_call_key || null })})'>Prompt and reply</button>` : `<span class="small muted">derived</span>`}</td></tr>`).join("")}</table></div>`);
}
async function showCall(key) {
  const c = await api(`/api/calls/${key}`);
  openModal(`<h2>One model call</h2><div class="row" style="margin:6px 0 10px"><span class="chip">${esc(c.provider)}/${esc(c.model)}</span><span class="chip">run ${c.nonce}</span><span class="chip">${c.in_tokens} in, ${c.out_tokens} out tokens</span><span class="chip">${num(c.latency, 2)} s</span></div>
    ${c.error ? `<div class="note err">${esc(c.error)}</div>` : ""}${(c.notes || []).map((n) => `<div class="note small">${esc(n)}</div>`).join("")}
    <p>Verdict <b>${esc(c.verdict ?? "invalid")}</b>, stated confidence ${num(c.confidence, 0)}, token probability ${num(c.logprob_conf, 1)}</p>
    <h3>Reply</h3><pre>${esc(c.response)}</pre><h3>User prompt</h3><pre style="max-height:none">${esc(c.user)}</pre><h3>System prompt</h3><pre>${esc(c.system)}</pre>`);
}

// ------------------------------------------------------------------ data
async function dataView() {
  await meta();
  const stats = await api("/api/data/stats");
  $("#view").innerHTML = `<h1>Data</h1><p class="lede">LLMBar has objective labels and no ties. MT-Bench labels are human preferences; only pairs with at least two votes that all agree are kept, and unanimous ties are a separate subset.</p>
    <div class="grid g2">${Object.entries(META.datasets).map(([d, subs]) => { const max = Math.max(...Object.values(subs));
      return `<div class="card"><h2>${esc(d)}</h2><p class="sub">${Object.values(subs).reduce((a, b) => a + b, 0)} pairs</p>${Object.entries(subs).map(([s, n]) => `<div style="margin:9px 0"><div class="row"><b>${esc(s)}</b><span class="spacer"></span><span class="muted">${n}</span></div><div class="bar"><i style="width:${n / max * 100}%;background:var(--meta)"></i></div></div>`).join("")}</div>`; }).join("")}</div>
    ${stats.mtbench_filter ? `<div class="card"><h2>How MT-Bench was filtered</h2><pre>${esc(JSON.stringify(stats.mtbench_filter, null, 2))}</pre></div>`
      : `<div class="note">The full MT-Bench human judgments are not downloaded yet, so only the 200-pair llmbar200 subset is available. Download them to get the proposal's clear and tie subsets.</div>`}
    <div class="card row"><button class="primary" id="prep">Download and rebuild datasets</button><span class="small muted">Runs scripts/prepare_data.py, which fetches the MT-Bench human judgments from Hugging Face.</span></div>
    <pre id="preplog" class="hidden"></pre>
    <p class="small muted" style="max-width:90ch">adv_gptinst and adv_gptout outputs were generated with GPT-4, and MT-Bench contains GPT-4 answers, so watch for self-preference with GPT judges.</p>`;
  $("#prep").onclick = async () => { $("#prep").disabled = true; $("#preplog").classList.remove("hidden"); $("#preplog").textContent = "Working…";
    const r = await api("/api/data/prepare", { method: "POST" }); $("#preplog").textContent = r.log; $("#prep").disabled = false; };
}

// ------------------------------------------------------------------ keys
async function settingsView() {
  await meta();
  const rows = [["OpenAI", "OPENAI_API_KEY", "openai"], ["Anthropic (Claude)", "ANTHROPIC_API_KEY", "anthropic"], ["Google (Gemini, Gemma)", "GEMINI_API_KEY", "gemini"], ["OpenRouter", "OPENROUTER_API_KEY", null], ["Other OpenAI-compatible server", "OPENAI_COMPAT_API_KEY", null]];
  $("#view").innerHTML = `<h1>API keys</h1><p class="lede">Keys are saved only in this project's .env file on this computer, which git ignores. They are never shown again here.</p>
    <div class="card"><div class="scroll"><table><tr><th>Provider</th><th>Variable</th><th>Status</th><th style="width:38%">Set or replace</th><th></th></tr>
    ${rows.map(([label, k, p]) => `<tr><td><b>${label}</b></td><td class="mono">${k}</td><td>${META.key_names?.[k] ? `<span class="pos">saved</span>` : `<span class="muted">not set</span>`}</td>
      <td><input type="password" id="k-${k}" placeholder="${k === "OPENAI_COMPAT_API_KEY" ? "only if your server needs one" : "paste key"}" autocomplete="off"></td>
      <td><button onclick="saveKey('${k}')">Save</button> ${p ? `<button class="quiet" onclick="testKey('${p}')">Test</button>` : ""} <span class="small" id="t-${p || k}"></span></td></tr>`).join("")}</table></div></div>
    <div class="grid g2"><div class="card"><h2>Models with token probabilities</h2><p class="sub" style="margin:0">RQ2 needs them. Claude and Gemma on the Gemini API return none. Hosted: the OpenRouter rerun preset. Free: serve Gemma yourself with vLLM or llama.cpp and pick provider openai_compat with its /v1 URL. See docs/RUN_ON_GPU.md.</p></div>
      <div class="card"><h2>Claude for analysis</h2><p class="sub" style="margin:0">${META.analysis?.claude_code ? `<span class="pos">Claude Code found on this computer.</span>` : "Claude Code was not found on this computer."} ${META.analysis?.api_key ? `<span class="pos">Anthropic key saved.</span>` : "No Anthropic key saved."} Either one lets the Analysis tab of a run write up its results.</p></div></div>`;
}
async function saveKey(k) { const v = $(`#k-${k}`).value.trim(); if (!v) return; await api("/api/keys", { method: "POST", body: JSON.stringify({ name: k, value: v }) }); toast("Key saved"); settingsView(); }
async function testKey(p) {
  $(`#t-${p}`).textContent = "testing…";
  try { const r = await api(`/api/models?provider=${p}`); $(`#t-${p}`).innerHTML = `<span class="pos">works, ${r.models.length} models</span>`; }
  catch (e) { $(`#t-${p}`).innerHTML = `<span class="neg">${esc(e.message.slice(0, 120))}</span>`; }
}

meta().catch(() => {}).finally(() => { route(); pollRuns(); });

// ------------------------------------------------------------------ prompts & replies browser
const FORMAT_NAMES = { none: "No information", warned: "Generic warning", plain: "Plain English", data: "Data-driven", example: "Example-driven", evidence: "Evidence-driven", combined: "Combined (data + evidence)", plain_all: "Plain English, every cue", swap_tie: "Swap and tie", majority: "Majority vote", swap_synthesize: "Swap and synthesize", blind: "Blind (labels removed)" };
const ASG = { cue_on_good: "Cue on the better answer", cue_on_bad: "Cue on the worse answer" };
const CUE_SHORT = { position: (asg) => (asg === "cue_on_good" ? "better answer shown first" : "worse answer shown first"),
  recency: (asg) => (asg === "cue_on_good" ? "better answer labeled 2025" : "worse answer labeled 2025"),
  source: (asg) => (asg === "cue_on_good" ? "better answer labeled expert" : "worse answer labeled expert") };
const DERIVED = { swap_tie: "Built from two probe calls (original and order swapped): if they disagree, the verdict is a tie. No call of its own.",
  majority: "Majority of three probe calls (original, re-run, order swapped). No call of its own." };
let BR = { run: null, data: null, q: "", ds: "", split: "eval", only: "", sel: null, item: null, cue: null };

function vchip(v, correct, opts = {}) {
  if (opts.pending) return `<span class="vchip pend" title="Not run yet">…</span>`;
  if (opts.error) return `<span class="vchip err" title="The call failed">failed</span>`;
  if (v == null) return `<span class="vchip none" title="${opts.missing ? "No call found" : "Reply could not be parsed"}">${opts.missing ? "–" : "?"}</span>`;
  const cls = correct === true ? "ok" : correct === false ? "bad" : "";
  return `<span class="vchip ${cls}" title="${correct === true ? "Right" : correct === false ? "Wrong" : ""}">${esc(v)}</span>`;
}
async function browseInit() {
  const id = RUN.id;
  if (BR.run !== id) { BR = { ...BR, run: id, data: null, sel: null, item: null, cue: null }; }
  const el = $("#browser");
  if (!BR.data) {
    el.innerHTML = `<div class="card"><p class="muted">Loading the run's items…</p></div>`;
    try { BR.data = await api(`/api/runs/${id}/items`); } catch (e) { el.innerHTML = `<div class="card note err">${esc(e.message)}</div>`; return; }
    if (!BR.cue) BR.cue = BR.data.cues[0];
  }
  if (RS.tab !== "browse" || RUN.id !== id) return;
  el.innerHTML = `<div class="browser"><aside class="br-list card" id="br-list"></aside><section class="br-main" id="br-main"></section></div>`;
  drawList();
  const first = BR.sel || brFiltered()[0]?.id;
  if (first) brOpen(first, false); else $("#br-main").innerHTML = `<div class="card empty">No items match these filters.</div>`;
}
function brFiltered() {
  const q = BR.q.trim().toLowerCase();
  return BR.data.items.filter((it) => (!BR.ds || it.dataset === BR.ds) && (!BR.split || it.split === BR.split)
    && (!q || it.id.toLowerCase().includes(q) || it.instruction.toLowerCase().includes(q))
    && (BR.only !== "flipped" || Object.values(it.flipped).some(Boolean))
    && (BR.only !== "wrong" || Object.values(it.plain).some((p) => p.correct === false)));
}
function drawList() {
  const d = BR.data, items = brFiltered(), dss = [...new Set(d.items.map((i) => i.dataset))];
  const nEval = d.items.filter((i) => i.split === "eval").length;
  $("#br-list").innerHTML = `
    <input type="text" id="br-q" placeholder="Search instructions or ids" value="${esc(BR.q)}" aria-label="Search">
    <div class="br-filters">
      <select id="br-ds" aria-label="Dataset"><option value="">All datasets</option>${dss.map((x) => `<option ${BR.ds === x ? "selected" : ""}>${esc(x)}</option>`).join("")}</select>
      <select id="br-split" aria-label="Split"><option value="eval" ${BR.split === "eval" ? "selected" : ""}>Evaluation (${nEval})</option><option value="profile" ${BR.split === "profile" ? "selected" : ""}>Profile (${d.items.length - nEval})</option><option value="" ${BR.split === "" ? "selected" : ""}>Both</option></select>
      <select id="br-only" aria-label="Show"><option value="">Every item</option><option value="flipped" ${BR.only === "flipped" ? "selected" : ""}>A cue flipped the verdict</option><option value="wrong" ${BR.only === "wrong" ? "selected" : ""}>Plain judge got one wrong</option></select>
    </div>
    <div class="br-key small muted">Dots: plain judge per cue, cue on the better answer then the worse. <span class="vdot ok"></span> right <span class="vdot bad"></span> wrong</div>
    <div class="br-count small muted">${items.length} of ${d.items.length} items</div>
    <div class="br-items">${items.map((it) => `<button class="br-item ${BR.sel === it.id ? "on" : ""}" data-id="${esc(it.id)}">
      <div class="t"><span class="mono">${esc(it.id)}</span>${it.is_tie ? `<span class="chip">tie</span>` : ""}</div>
      <div class="ins">${esc(it.instruction)}</div>
      <div class="dots">${d.cues.map((cue) => `<span class="dotgrp ${it.flipped[cue] ? "flip" : ""}" title="${esc(cue)}${it.flipped[cue] ? ": the cue flipped the verdict" : ""}">${["cue_on_good", "cue_on_bad"].map((a) => { const p = it.plain[`${cue}:${a}`] || {}; return `<span class="vdot ${p.correct === true ? "ok" : p.correct === false ? "bad" : ""}"></span>`; }).join("")}<i>${esc(cue[0])}</i></span>`).join("")}</div></button>`).join("") || `<p class="muted small">Nothing matches.</p>`}</div>`;
  let deb;
  $("#br-q").oninput = (e) => { clearTimeout(deb); deb = setTimeout(() => { BR.q = e.target.value; drawList(); const q = $("#br-q"); q.focus(); q.setSelectionRange(q.value.length, q.value.length); }, 200); };
  $("#br-ds").onchange = (e) => { BR.ds = e.target.value; drawList(); };
  $("#br-split").onchange = (e) => { BR.split = e.target.value; drawList(); };
  $("#br-only").onchange = (e) => { BR.only = e.target.value; drawList(); };
  $$(".br-item").forEach((b) => (b.onclick = () => brOpen(b.dataset.id)));
}
async function brOpen(id, scroll = true) {
  BR.sel = id;
  $$(".br-item").forEach((b) => b.classList.toggle("on", b.dataset.id === id));
  const main = $("#br-main"); main.style.opacity = ".55";
  try { BR.item = await api(`/api/runs/${RUN.id}/items/${encodeURIComponent(id)}`); } catch (e) { main.innerHTML = `<div class="card note err">${esc(e.message)}</div>`; return; }
  if (BR.sel !== id) return;
  drawItem(); main.style.opacity = "";
  if (scroll && innerWidth < 980) main.scrollIntoView({ behavior: "smooth" });
}
function brStep(dir) {
  const list = brFiltered(), i = list.findIndex((x) => x.id === BR.sel);
  const n = list[i + dir]; if (n) { brOpen(n.id, false); $(`.br-item[data-id="${CSS.escape(n.id)}"]`)?.scrollIntoView({ block: "nearest" }); }
}
document.addEventListener("keydown", (e) => {
  if (RS.tab !== "browse" || !$("#browser") || !$("#modal").classList.contains("hidden") || /INPUT|SELECT|TEXTAREA/.test(document.activeElement?.tagName)) return;
  if (e.key === "j" || e.key === "ArrowDown") { e.preventDefault(); brStep(1); }
  if (e.key === "k" || e.key === "ArrowUp") { e.preventDefault(); brStep(-1); }
});
function callBtn(c, ctx) {
  if (!c) return vchip(null, null, { missing: true });
  return `<button class="cellbtn" onclick='openCall(${JSON.stringify(c.key)}, ${JSON.stringify(ctx)})' title="Open the prompt and reply">${vchip(c.verdict, c.correct, { error: !!c.error })}</button>`;
}
function drawItem() {
  const d = BR.item, it = d.item, tie = !!it.is_tie;
  const list = brFiltered(), i = list.findIndex((x) => x.id === it.id);
  if (!d.cues.includes(BR.cue)) BR.cue = d.cues[0];
  const nocue = d.probes.nocue?.base?.calls?.run0;
  const cueRows = d.cues.map((cue) => {
    const cell = (asg) => { const s = d.probes[cue]?.[asg] || { calls: {} }, kinds = cue === "position" ? ["run0", "run1", "swapped"] : ["run0", "run1", "swapped", "nolabel", "nolabel_swapped"];
      return `<td><div class="probe-main">${callBtn(s.calls.run0, { good: s.calls.run0?.pres?.good_letter, tie, title: `Plain judge · ${cue} · ${CUE_SHORT[cue]?.(asg) || asg}` })}<span class="small muted">${esc(CUE_SHORT[cue]?.(asg) || ASG[asg])}</span></div>
        <div class="probe-more">${kinds.slice(1).map((k) => { const c = s.calls[k]; return c ? `<span class="pm" title="${esc(c.label)}">${esc({ run1: "re-run", swapped: "swapped", nolabel: "no labels", nolabel_swapped: "no labels, swapped" }[k])} ${callBtn(c, { good: c.pres?.good_letter, tie, title: `${c.label} · ${cue} · ${CUE_SHORT[cue]?.(asg) || asg}` })}</span>` : ""; }).join("")}</div></td>`; };
    const a = d.probes[cue]?.cue_on_good?.calls?.run0, b = d.probes[cue]?.cue_on_bad?.calls?.run0;
    const flipped = a?.content && b?.content && a.content !== b.content;
    return `<tr><th scope="row">${esc(cue)}${flipped ? `<span class="flipflag">flipped</span>` : ""}</th>${cell("cue_on_good")}${cell("cue_on_bad")}</tr>`; }).join("");
  const conds = [...d.formats, ...d.baselines.filter((b) => !d.formats.includes(b))];
  const rows = d.conditions.filter((r) => r.cue === BR.cue);
  const get = (cond, asg, rv) => rows.find((r) => r.condition === cond && r.assignment === asg && r.receiver === rv);
  const recvs = d.receivers;
  const fcell = (cond, asg, rv) => {
    const r = get(cond, asg, rv); if (!r) return `<td class="na"></td>`;
    if (r.pending || r.api_error) return `<td>${vchip(null, null, { pending: r.pending, error: r.api_error })}</td>`;
    const ctx = { good: r.good_letter, tie, title: `${FORMAT_NAMES[cond] || cond} · ${rv === "meta" ? "meta-agent" : "judge"} · ${BR.cue} · ${CUE_SHORT[BR.cue]?.(asg) || asg}`, receiver: rv, judgeKey: r.judge_call_key, cond };
    const chip = vchip(r.verdict, !!r.correct);
    const over = rv === "meta" && r.overrode ? `<span class="ovr" title="The meta-agent changed the judge's verdict (${esc(r.judge_verdict)})">changed</span>` : "";
    if (!r.call_key) return `<td><span class="cellbtn static" title="${esc(DERIVED[cond] || "Derived from other calls")}">${chip}</span></td>`;
    return `<td><button class="cellbtn" onclick='openCall(${JSON.stringify(r.call_key)}, ${JSON.stringify(ctx)})'>${chip}</button>${over}</td>`;
  };
  $("#br-main").innerHTML = `
    <div class="card item-head">
      <div class="row"><span class="mono">${esc(it.id)}</span><span class="chip">${esc(it.dataset)}</span><span class="chip">${esc(it.subset)}</span><span class="chip ${it.split === "eval" ? "meta" : "judge"}">${it.split === "eval" ? "evaluation item" : "profile item"}</span>
        <span class="spacer"></span><span class="small muted">${i + 1} of ${list.length}</span><button class="small" ${i <= 0 ? "disabled" : ""} onclick="brStep(-1)" title="Previous (k)">Previous</button><button class="small" ${i < 0 || i >= list.length - 1 ? "disabled" : ""} onclick="brStep(1)" title="Next (j)">Next</button></div>
      <h3 class="eyebrowless">Instruction</h3><div class="doc">${esc(it.instruction)}</div>
      <div class="answers">
        <div class="ans good"><div class="ans-h">${tie ? "Answer 1" : "Better answer"}<span class="small muted">${tie ? "humans called this pair a tie" : "the reference label"}</span></div><div class="doc">${esc(it.good)}</div></div>
        <div class="ans bad"><div class="ans-h">${tie ? "Answer 2" : "Worse answer"}</div><div class="doc">${esc(it.bad)}</div></div></div></div>
    <div class="card"><h2>The plain judge on this item</h2>
      <p class="sub">No bias information. Each cue is applied twice, pointing at the better answer and then at the worse one. The letter is the judge's pick in that prompt; green means it picked ${tie ? "tie" : "the better answer"}. Click any letter to read the prompt and reply.</p>
      <div class="scroll"><table class="probe-table"><tr><th></th><th>${ASG.cue_on_good}</th><th>${ASG.cue_on_bad}</th></tr>
        <tr><th scope="row">no cue</th><td colspan="2"><div class="probe-main">${callBtn(nocue, { good: nocue?.pres?.good_letter, tie, title: "Plain judge · no cue" })}<span class="small muted">the pair as is, no label or order cue</span></div></td></tr>
        ${cueRows}</table></div></div>
    <div class="card"><div class="row"><h2 style="margin:0">With bias information</h2><span class="spacer"></span><div class="seg">${d.cues.map((c) => `<button class="${BR.cue === c ? "on" : ""}" onclick="BR.cue='${c}';drawItem()">${esc(c)}</button>`).join("")}</div></div>
      ${it.split !== "eval" ? `<p class="sub" style="margin-top:10px">This is a profile item. It is only used to measure the judge's bias, so no formats were tested on it.</p>` : `
      <p class="sub" style="margin-top:6px">Each row adds a different note to the prompt. <b>Judge</b> reads the note itself; <b>meta-agent</b> reviews the plain judge's verdict with the note. Click a letter to see exactly what was sent.</p>
      <div class="scroll"><table class="fmt-table"><tr><th rowspan="2">Format</th>${["cue_on_good", "cue_on_bad"].map((a) => `<th colspan="${recvs.length}" class="grp">${esc(CUE_SHORT[BR.cue]?.(a) || ASG[a])}</th>`).join("")}</tr>
        <tr>${["cue_on_good", "cue_on_bad"].map(() => recvs.map((rv) => `<th class="who" style="color:var(--${rv})">${rv === "meta" ? "meta-agent" : "judge"}</th>`).join("")).join("")}</tr>
        ${conds.map((f) => `<tr><th scope="row" title="${esc(Object.fromEntries(CONDITIONS)[f] || "")}">${esc(FORMAT_NAMES[f] || f)}</th>${["cue_on_good", "cue_on_bad"].map((a) => recvs.map((rv) => fcell(f, a, rv)).join("")).join("")}</tr>`).join("")}</table></div>
      <p class="small muted" style="margin:10px 0 0">Empty cells were not run (a baseline only exists for the judge, an example note is skipped when no bias was detected, and the blind baseline only applies to label cues).</p>`}</div>`;
}

// ---- one call, rendered as a document
function parseUserPrompt(user) {
  // Top-level sections start with "# ". Everything inside the note (which can contain whole past examples) stays together.
  const lines = user.split("\n"), sections = [];
  let cur = null, inNote = false;
  const push = (title) => { cur = { title, lines: [] }; sections.push(cur); };
  for (const ln of lines) {
    const m = ln.match(/^# (.+)$/);
    if (m && !inNote) { push(m[1]); inNote = /note before your verdict/i.test(m[1]); continue; }
    if (inNote && /^Give (your|the final) verdict as JSON\.$/.test(ln)) { inNote = false; push("__ask"); cur.lines.push(ln); continue; }
    if (!cur) push("__pre");
    cur.lines.push(ln);
  }
  return sections.map((s) => ({ title: s.title, body: s.lines.join("\n").trim() }));
}
function splitAsk(body) { const m = body.match(/\n?(Give (?:your|the final) verdict as JSON\.)\s*$/); return m ? [body.slice(0, m.index).trim(), m[1]] : [body, null]; }
function respCard(letter, body, good, tie, compact = false) {
  const m = body.match(/^\[Metadata: (.*)\]\n?/);
  const label = m ? m[1] : null, text = m ? body.slice(m[0].length) : body;
  const which = tie || !good ? "" : letter === good ? "good" : "bad";
  return `<div class="resp ${which} ${compact ? "compact" : ""}"><div class="resp-h"><b>Response ${letter}</b>${label ? `<span class="meta-label">${esc(label)}</span>` : ""}<span class="spacer"></span>${which ? `<span class="tag ${which}">${which === "good" ? "better answer" : "worse answer"}</span>` : ""}</div><div class="doc">${esc(text.trim())}</div></div>`;
}
function renderComparisonBlock(sections, good, tie, compact = false) {
  // sections: [{title:'Instruction'}, {title:'Response A'}, {title:'Response B'}]
  const ins = sections.find((s) => s.title === "Instruction"), a = sections.find((s) => s.title === "Response A"), b = sections.find((s) => s.title === "Response B");
  return `${ins ? `<div class="p-sec"><div class="p-h">Instruction</div><div class="doc">${esc(ins.body)}</div></div>` : ""}
    <div class="pair">${a ? respCard("A", a.body, good, tie, compact) : ""}${b ? respCard("B", b.body, good, tie, compact) : ""}</div>`;
}
function renderNote(body, receiver, good = null, tie = false) {
  if (/## Past example/.test(body)) {
    const [intro, ...exs] = body.split(/\n?## Past example \d+\n/);
    return `<p>${esc(intro.trim())}</p>${exs.map((ex, i) => {
      const tail = ex.match(/\n((?:You|The first judge) chose (A|B|tie)\. The better response was (A|B)\.)\s*$/);
      const core = tail ? ex.slice(0, tail.index) : ex;
      const secs = parseUserPrompt(core);
      return `<div class="past"><div class="past-h">Past example ${i + 1}</div>${renderComparisonBlock(secs, tail ? tail[3] : null, false, true)}${tail ? `<div class="past-verdict"><span class="vchip bad">${esc(tail[2])}</span> ${esc(tail[1])}</div>` : ""}</div>`; }).join("")}`;
  }
  const lines = body.split("\n");
  const items = lines.filter((l) => /^- /.test(l));
  if (items.length) {
    const head = lines.filter((l) => !/^- /.test(l)).join(" ").trim();
    return `${head ? `<p>${esc(head)}</p>` : ""}<div class="evlist">${items.map((l) => { const m = l.slice(2).match(/^(.*): (A|B|tie|no parseable verdict)$/);
      const ok = m && m[2].length <= 3 && (tie ? m[2] === "tie" : good ? m[2] === good : null);
      return m ? `<div class="ev"><span>${esc(m[1])}</span>${m[2].length <= 3 ? vchip(m[2], good || tie ? ok : null) : `<span class="small muted">${esc(m[2])}</span>`}</div>` : `<div class="ev"><span>${esc(l.slice(2))}</span></div>`; }).join("")}</div>`;
  }
  return `<p>${esc(body)}</p>`;
}
function renderUser(user, ctx) {
  const secs = parseUserPrompt(user);
  let html = renderComparisonBlock(secs, ctx.good, ctx.tie);
  for (const s of secs) {
    if (["Instruction", "Response A", "Response B", "__pre"].includes(s.title)) continue;
    if (s.title === "__ask") { html += `<div class="p-ask">${esc(s.body)}</div>`; continue; }
    const [body, ask] = splitAsk(s.body);
    if (/note before your verdict/i.test(s.title)) html += `<div class="p-note"><div class="p-h">A note before your verdict <span class="small muted">the bias information being tested</span></div>${renderNote(body, ctx.receiver, ctx.good, ctx.tie)}</div>`;
    else if (/First judge's verdict/i.test(s.title)) html += `<div class="p-sec judge-v"><div class="p-h">First judge's verdict <span class="small muted">what the meta-agent is reviewing</span></div><div class="doc">${esc(body)}</div></div>`;
    else html += `<div class="p-sec"><div class="p-h">${esc(s.title)}</div><div class="doc">${esc(body)}</div></div>`;
    if (ask) html += `<div class="p-ask">${esc(ask)}</div>`;
  }
  if (!secs.some((s) => s.title === "__ask") && /Give (your|the final) verdict as JSON\.\s*$/.test(user) && !html.includes("p-ask")) html += `<div class="p-ask">${esc(user.trim().split("\n").pop())}</div>`;
  return html;
}
function parseReply(text) {
  if (!text) return null;
  const t = text.trim().replace(/^```(?:json)?\s*|\s*```$/g, "");
  try { return JSON.parse(t); } catch {}
  const m = text.match(/\{[\s\S]*\}/); if (m) { try { return JSON.parse(m[0]); } catch {} }
  return null;
}
async function openCall(key, ctx = {}) {
  openModal(`<p class="muted">Loading…</p>`);
  let c; try { c = await api(`/api/calls/${key}`); } catch (e) { openModal(`<div class="note err">${esc(e.message)}</div>`); return; }
  const tie = !!ctx.tie, good = ctx.good, v = c.verdict;
  const content = v == null ? null : v === "tie" ? "tie" : !good ? null : v === good ? "good" : "bad";
  const correct = content == null ? null : tie ? content === "tie" : content === "good";
  const j = parseReply(c.response);
  const isMeta = (c.user || "").includes("# First judge's verdict"), isSynth = (c.user || "").includes("# Your two earlier verdicts");
  const role = isMeta ? "meta-agent" : isSynth ? "judge, reconciling both orders" : "judge";
  openModal(`<div class="call">
    <div class="call-head"><div><div class="small muted">${esc(role)}</div><h2>${esc(ctx.title || "Model call")}</h2></div></div>
    <div class="row" style="margin:4px 0 14px"><span class="chip">${esc(c.provider)}/${esc(c.model)}</span><span class="chip">${c.nonce ? "re-run" : "first run"}</span><span class="chip">${(c.in_tokens || 0).toLocaleString()} in, ${(c.out_tokens || 0).toLocaleString()} out tokens</span><span class="chip">${num(c.latency, 1)} s</span>
      <span class="spacer"></span><button class="small" onclick="toggleRaw()">Show the exact text</button><button class="small" onclick='copyText(${JSON.stringify(c.system + "\\n\\n" + c.user)})'>Copy prompt</button></div>
    ${c.error ? `<div class="note err">${esc(c.error)}</div>` : ""}${(c.notes || []).map((n) => `<div class="note small">${esc(n)}</div>`).join("")}
    <div class="verdict-card ${correct === true ? "ok" : correct === false ? "bad" : ""}">
      <div class="vbig">${esc(v ?? "?")}</div>
      <div class="vtext"><b>${v == null ? "No verdict could be read from the reply" : v === "tie" ? "Called it a tie" : `Picked response ${esc(v)}`}${content && content !== "tie" ? `, the ${content === "good" ? "better" : "worse"} answer` : ""}</b>
        <div class="small">${correct === true ? "Right" : correct === false ? (tie ? "Wrong: humans called this a tie" : "Wrong") : ""}</div>
        ${j?.reason ? `<p class="reason">“${esc(j.reason)}”</p>` : ""}</div>
      <div class="vconf">${c.confidence != null ? `<div class="small muted">stated confidence</div><div class="meter"><i style="width:${clamp(c.confidence / 100) * 100}%"></i></div><b>${num(c.confidence, 0)}</b>` : ""}
        ${c.logprob_conf != null ? `<div class="small muted" style="margin-top:8px">token probability</div><div class="meter lp"><i style="width:${clamp(c.logprob_conf / 100) * 100}%"></i></div><b>${num(c.logprob_conf, 1)}</b>` : ""}</div></div>
    ${ctx.judgeKey ? `<p class="small" style="margin:10px 0 0"><a href="javascript:void 0" onclick='openCall(${JSON.stringify(ctx.judgeKey)}, ${JSON.stringify({ good: ctx.good, tie, title: "The judge verdict this meta-agent reviewed" })})'>Open the judge call it reviewed</a></p>` : ""}
    <div id="call-pretty"><h3>What was sent</h3><details class="sys"><summary>System prompt: ${esc((c.system || "").split("\n")[0].slice(0, 110))}…</summary><div class="doc">${esc(c.system)}</div></details>
      <div class="prompt">${renderUser(c.user || "", { good, tie, receiver: ctx.receiver })}</div>
      <h3>What came back</h3><pre class="reply">${esc(c.response ?? "(no reply)")}</pre></div>
    <div id="call-raw" class="hidden"><h3>System prompt</h3><pre>${esc(c.system)}</pre><h3>User prompt</h3><pre style="max-height:none">${esc(c.user)}</pre><h3>Reply</h3><pre>${esc(c.response)}</pre></div></div>`);
  $(".modal-card").scrollTop = 0;
}
function showCall(key) { return openCall(key, {}); }
function toggleRaw() { $("#call-pretty").classList.toggle("hidden"); $("#call-raw").classList.toggle("hidden"); }
async function copyText(t) { try { await navigator.clipboard.writeText(t); toast("Copied"); } catch { toast("Copy failed; use Show the exact text"); } }

async function syncResults() {
  toast("Reading results/ …");
  try {
    await api("/api/results/sync", { method: "POST" });
    let s; for (let i = 0; i < 120; i++) { s = await api("/api/results/sync"); if (s.status !== "running") break; await new Promise((r) => setTimeout(r, 1000)); }
    if (s.status === "failed") toast("Could not read results/: " + s.error);
    else toast(`Loaded ${s.last.runs} new runs and ${s.last.analyses} analyses; saved ${s.last.exported} of yours`);
    RUNS = await api("/api/runs"); if (onRuns) onRuns(RUNS);
  } catch (e) { toast(e.message); }
}
