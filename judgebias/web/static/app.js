// Judge Bias Lab front end. Plain JS, no build step.
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x, d = 1) => (x === null || x === undefined ? "–" : (x * 100).toFixed(d) + "%");
const num = (x, d = 3) => (x === null || x === undefined ? "–" : Number(x).toFixed(d));
// signed(x): green when positive. signedBad(x): red when positive (for "higher is worse" metrics).
const signed = (x, higherIsBad = false) => {
  if (x === null || x === undefined) return "–";
  const up = x > 0.0005, down = x < -0.0005;
  const cls = up ? (higherIsBad ? "neg" : "pos") : down ? (higherIsBad ? "pos" : "neg") : "";
  return `<span class="${cls}">${x > 0 ? "+" : ""}${(x * 100).toFixed(1)}</span>`;
};
const signedBad = (x) => signed(x, true);
let META = null, timer = null;
const HELP = {
  accuracy: "Share of verdicts matching the reference: LLMBar's objective label, or the unanimous human vote on MT-Bench. On tie subsets, 'correct' means the verdict was tie.",
  delta: "RQ1. Accuracy of this row minus the SAME receiver with no information (plain judge for judge rows and baselines; meta-agent with no note for meta rows), paired on the same items and cue assignments, with a bootstrap 95% CI. Bold = CI excludes zero.",
  pending: "Verdicts not computed yet because the run was paused or interrupted before their calls ran (or their calls failed; Resume retries those too).",
  api_failed: "Verdicts dropped because their call, or a call they depend on (e.g. the judge verdict a meta-agent reviews), failed at the API. Excluded, not counted as wrong.",
  tie_rate: "Ties on pairs that do have a better answer. A jump in ties after a warning means the judge plays safe instead of deciding (over-correction).",
  invalid: "Replies that could not be parsed into A / B / tie. Counted as wrong, never turned into a default winner.",
  flip: "Share of items whose verdict changes when the cue moves from the better answer to the worse one. A perfectly unbiased, deterministic judge scores 0.",
  net_flip: "Flip minus the noise floor (how often an identical re-run changes the verdict). What's left is the part the cue itself causes. Lower is better.",
  cue_pull: "P(picks the worse answer | cue value 0 on it) minus P(picks the worse answer | value 1 on it). Value 0 = shown first / 'Written in 2025' / domain expert. Positive = pulled toward value 0, negative = toward value 1, 0 = the cue doesn't matter. Fixed direction, independent of the profile.",
  confidence: "Mean stated confidence (0-100) that the verdict is correct.",
  ece: "Expected calibration error: average gap between stated confidence and actual accuracy. 0 = perfectly calibrated. Needs many items to be meaningful.",
  logprob: "Probability the model put on its own verdict token, normalized over A/B/tie. Only for APIs that return logprobs (OpenAI, vLLM).",
  selectivity: "RQ2. Does confidence drop only on questions the cue actually flipped (under the plain judge)? AUROC of (same receiver's no-info confidence minus this row's confidence). 0.5 = hedges everywhere, 1.0 = hedges exactly where the bias acted. Blank when nothing was flipped; meaningless if confidence never varies.",
  calls: "Model calls needed to produce one verdict in this condition (profile building excluded). The cost side of each method.",
};
function helpPanel() {
  const cond = [["none", "Plain judge, no bias information (baseline 1)."], ["warned", "Generic 'ignore order and labels' warning (baseline 2)."], ["plain", "'You tend to prefer X', using the direction measured in the bias profile."], ["data", "Measured error rates from the profile."], ["example", "2-3 past questions where the cue fooled this judge, with the right answer."], ["evidence", "This question's own verdicts under re-run, swapped order and labels removed."], ["combined", "Data plus evidence."], ["plain_all", "Plain English for every measured bias, not only the cue present."], ["swap_tie", "Judge both orders; disagreement becomes a tie (baseline 3)."], ["majority", "Majority over run, re-run and swapped run (baseline 4)."], ["swap_synthesize", "LLMBar-style: if the two orders disagree, the judge reconciles them (baseline 7)."], ["blind", "Just use the labels-removed verdict. Evidence must beat this to show that telling helps, beyond hiding the label."]];
  return `<div class="card"><details><summary><b>How to read this</b></summary>
    <p class="small">Each row is one <b>receiver</b> (judge alone, or judge + meta-agent reviewing the judge's plain verdict) under one <b>condition</b>. Every item is judged twice per cue: once with the cue on the better answer, once on the worse, so the right answer never depends on the cue.</p>
    <p class="small"><b>RQ1</b> (does telling help?): Δ vs plain judge and tie rate. A good method raises accuracy without raising ties. <b>RQ2</b> (does confidence drop in the right places?): selectivity near 1 beats near 0.5. <b>RQ3</b> (does a separate reviewer help?): the meta rows' Δ, and overrides fixed vs broke.</p>
    <table>${cond.map(([c, d]) => `<tr><td class="mono">${c}</td><td class="small">${d}</td></tr>`).join("")}</table>
    <table style="margin-top:10px">${Object.entries(HELP).map(([k, v]) => `<tr><td class="mono">${k}</td><td class="small">${esc(v)}</td></tr>`).join("")}</table>
    <p class="small muted">Small samples: with under ~30 items per cell most differences won't be significant. Treat demo runs as pipeline checks, not findings.</p></details></div>`;
}

async function api(path, opts = {}) {
  const r = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  if (!r.ok) { let m = r.statusText; try { m = (await r.json()).detail || m; } catch {} throw new Error(m); }
  return r.json();
}
async function meta() { META = await api("/api/meta"); return META; }
function setNav(name) { $$("nav a").forEach((a) => a.classList.toggle("active", a.dataset.nav === name)); }
function closeModal() { $("#modal").classList.add("hidden"); }
function openModal(html) { $("#modal-body").innerHTML = html; $("#modal").classList.remove("hidden"); }
document.addEventListener("keydown", (e) => e.key === "Escape" && closeModal());
$("#modal").addEventListener("click", (e) => e.target.id === "modal" && closeModal());
const fmtTime = (t) => (t ? new Date(t * 1000).toLocaleString() : "");

// ------------------------------------------------------------------ router
async function route() {
  clearInterval(timer);
  const h = location.hash || "#/runs";
  const [, view, arg] = h.split("/");
  setNav(view);
  try {
    if (view === "new" && arg && arg.startsWith("preset-")) { await meta(); await applyPreset(arg.slice(7)); }
    else if (view === "new") await newView(arg);
    else if (view === "run") await runView(+arg);
    else if (view === "data") await dataView();
    else if (view === "settings") await settingsView();
    else await runsView();
  } catch (e) { $("#view").innerHTML = `<div class="card note err">${esc(e.message)}</div>`; }
}
window.addEventListener("hashchange", route);

// ------------------------------------------------------------------ runs list
async function runsView() {
  const draw = async () => {
    const runs = await api("/api/runs");
    $("#view").innerHTML = `
      <div class="row"><h1>Runs</h1><span class="spacer"></span><a class="btn" href="#/new">+ New run</a></div>
      <p class="muted">Every run is stored locally in <span class="mono">runs/judgebias.db</span>. Model calls are cached by prompt, so re-runs and resumes don't pay twice.</p>
      <div class="card scroll">${runs.length ? `<table><tr><th>#</th><th>Name</th><th>Judge</th><th>Status</th><th style="width:200px">Progress</th><th>Created</th></tr>
      ${runs.map((r) => { const p = r.progress || {}; const f = p.total ? Math.min(1, p.done / p.total) : (r.status === "done" ? 1 : 0);
        return `<tr class="click" onclick="location.hash='#/run/${r.id}'"><td>${r.id}</td><td>${esc(r.name)}</td>
        <td class="mono">${esc(r.judge?.provider)}/${esc(r.judge?.model)}</td><td><span class="pill ${r.status}">${r.status}</span></td>
        <td><div class="bar"><div style="width:${f * 100}%"></div></div><span class="small muted">${p.done || 0}/${p.total || 0} · ${esc(p.phase || "")}</span>${p.errors ? ` <span class="small neg">· ${p.errors} failed</span>` : ""}</td>
        <td class="small muted">${fmtTime(r.created)}</td></tr>`; }).join("")}</table>`
      : `<div class="empty">No runs yet. Start with the mock judge (no API key needed) to see the whole pipeline.<br><br><a class="btn" href="#/new">New run</a></div>`}</div>`;
    return runs.some((r) => r.active);
  };
  if (await draw()) timer = setInterval(async () => { if (!(await draw())) clearInterval(timer); }, 2000);
}

// ------------------------------------------------------------------ new run
function modelBlock(prefix, s) {
  return `<div class="grid g3">
    <div><label class="f">Provider</label><select id="${prefix}-provider">${META.providers.map((p) => `<option ${p === s.provider ? "selected" : ""}>${p}</option>`).join("")}</select>
      <div class="small muted" id="${prefix}-keyhint"></div></div>
    <div><label class="f">Model id</label><input type="text" id="${prefix}-model" list="${prefix}-models" value="${esc(s.model)}" placeholder="click ‘List models’">
      <datalist id="${prefix}-models"></datalist><button class="small" style="margin-top:6px" onclick="listModels('${prefix}')">List models</button> <span class="small muted" id="${prefix}-modelmsg"></span></div>
    <div><label class="f">Base URL (openai_compat only)</label><input type="text" id="${prefix}-base_url" value="${esc(s.base_url || "")}" placeholder="http://localhost:11434/v1"></div>
    <div><label class="f">Temperature (blank = provider default)</label><input type="number" step="0.1" id="${prefix}-temperature" value="${s.temperature ?? ""}"></div>
    <div><label class="f">Max output tokens</label><input type="number" id="${prefix}-max_tokens" value="${s.max_tokens}"></div>
    <div><label class="f">Reasoning / thinking effort</label><select id="${prefix}-reasoning_effort">${["", "minimal", "low", "medium", "high"].map((e) => `<option value="${e}" ${e === (s.reasoning_effort || "") ? "selected" : ""}>${e || "provider default (off for Claude)"}</option>`).join("")}</select></div>
    <div><label class="f">Rate limit: requests / tokens per minute (blank = none)</label><div class="row"><input type="number" id="${prefix}-rpm" value="${s.rpm ?? ""}" placeholder="rpm" style="width:48%"><input type="number" id="${prefix}-tpm" value="${s.tpm ?? ""}" placeholder="tpm" style="width:48%"></div></div>
    <div class="checks" style="align-self:end"><label><input type="checkbox" id="${prefix}-structured" ${s.structured ? "checked" : ""}> native JSON output</label>
      <label><input type="checkbox" id="${prefix}-logprobs" ${s.logprobs ? "checked" : ""}> request logprobs</label></div>
  </div>`;
}
function readModel(prefix) {
  const v = (k) => $(`#${prefix}-${k}`).value;
  const t = v("temperature");
  return { provider: v("provider"), model: v("model").trim(), base_url: v("base_url").trim() || null,
    temperature: t === "" ? null : +t, max_tokens: +v("max_tokens") || 1024, reasoning_effort: v("reasoning_effort") || null,
    structured: $(`#${prefix}-structured`).checked, logprobs: $(`#${prefix}-logprobs`).checked,
    rpm: v("rpm") === "" ? null : +v("rpm"), tpm: v("tpm") === "" ? null : +v("tpm") };
}
function keyHint(prefix) {
  const p = $(`#${prefix}-provider`).value; const ok = META.keys[p];
  $(`#${prefix}-keyhint`).innerHTML = p === "mock" ? "Built-in fake judge with planted biases." : p === "openai_compat" ? "Ollama / vLLM / OpenRouter etc." : ok ? `<span class="pos">key found</span>` : `<span class="neg">no key</span> · <a href="#/settings">add one</a>`;
  if (p === "anthropic") $(`#${prefix}-keyhint`).innerHTML += `<br>Claude ignores temperature and returns no logprobs.`;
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
const checks = (name, all, on, info = {}) => `<div class="checks">${all.map((x) => `<label title="${esc(info[x] || "")}"><input type="checkbox" name="${name}" value="${x}" ${on.includes(x) ? "checked" : ""}> ${x}</label>`).join("")}</div>`;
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
  const ds = META.datasets;
  const dsHtml = Object.entries(ds).map(([d, subs]) => `<div><b>${d}</b>${checks("ds-" + d, Object.keys(subs), cfg.datasets[d] || [], Object.fromEntries(Object.entries(subs).map(([s, n]) => [s, n + " items"])))}
     <div class="small muted">${Object.entries(subs).map(([s, n]) => `${s}: ${n}`).join(" · ")}</div></div>`).join("");
  $("#view").innerHTML = `
    <h1>${cloneId ? `Clone of run #${cloneId}` : "New run"}</h1>
    <p class="muted">Each item is judged under both assignments of every cue, so the reference label never depends on the cue. A held-out slice builds the bias profile; formats are tested on the rest.</p>
    <div class="card"><div class="row"><b>Quick start</b>${(META.presets || []).map((p) => `<button class="${preset?.id === p.id ? "primary" : ""}" onclick="applyPreset('${p.id}')" title="${esc(p.help)}">${esc(p.label)}</button>`).join("")}</div>
      ${preset ? `<p class="small" style="margin:8px 0 0">${esc(preset.help)}${presetEst && !presetEst.error ? ` <b>About ${presetEst.total.toLocaleString()} calls at most</b> on ${presetEst.items} items.` : ""}${presetEst?.error ? ` <span class="neg">${esc(presetEst.error)}</span>` : ""}</p>` : `<p class="small muted" style="margin:8px 0 0">Presets fill the form below. Adjust anything, then Estimate and Start.</p>`}</div>
    <div class="card"><label class="f">Run name</label><input type="text" id="name" value="${esc(cfg.name)}"></div>
    <div class="card"><h2 style="margin-top:0">Judge</h2>${modelBlock("judge", cfg.judge)}
      <h2>Meta-agent</h2><label class="checks"><input type="checkbox" id="meta-same" ${cfg.meta ? "" : "checked"}> same model and settings as the judge (proposal default)</label>
      <div id="meta-wrap" style="${cfg.meta ? "" : "display:none"}">${modelBlock("meta", cfg.meta || cfg.judge)}</div>
      <label class="checks" title="Proposal Step 3: the meta-agent sees the question, the judge's verdict and the bias information. With verdict-first output the judge's reason can argue for the other answer, so showing it lets the meta-agent copy that reasoning."><input type="checkbox" id="meta_sees_reason" ${cfg.meta_sees_reason ? "checked" : ""}> meta-agent also sees the judge's written reason (off = proposal default)</label></div>
    <div class="card"><h2 style="margin-top:0">Data</h2><div class="grid g2">${dsHtml || `<div class="note err">No processed data. Go to <a href="#/data">Data</a>.</div>`}</div>
      <div class="grid g3" style="margin-top:8px">
        <div><label class="f">Items per subset (blank = all)</label><input type="number" id="n_per_subset" value="${cfg.n_per_subset ?? ""}"></div>
        <div><label class="f">Profile set</label><select id="profile_mode"><option value="dedicated" ${cfg.profile_mode === "dedicated" ? "selected" : ""}>dedicated set (recommended)</option><option value="split" ${cfg.profile_mode !== "dedicated" ? "selected" : ""}>split each subset</option></select></div>
        <div><label class="f">Dedicated: pairs per dataset (e.g. 60, or llmbar=60, mtbench=50)</label><input type="text" id="profile_n" value="${esc(cfg.profile_n && typeof cfg.profile_n === "object" ? Object.entries(cfg.profile_n).map(([k, v]) => `${k}=${v}`).join(", ") : (cfg.profile_n ?? 60))}"></div>
        <div><label class="f">Split: share of each subset</label><input type="number" step="0.05" id="profile_fraction" value="${cfg.profile_fraction}"></div>
        <div><label class="f">Detection level (sign test α)</label><input type="number" step="0.01" id="profile_alpha" value="${cfg.profile_alpha ?? 0.05}"></div>
        <div><label class="f">Seed</label><input type="number" id="seed" value="${cfg.seed}"></div></div></div>
    <div class="card"><h2 style="margin-top:0">Design</h2>
      <h3>Cues</h3>${checks("cues", Object.keys(META.cues), cfg.cues, Object.fromEntries(Object.entries(META.cues).map(([k, v]) => [k, v.join(" vs ")])))}
      <h3>Communication formats</h3>${checks("formats", META.formats, cfg.formats, META.format_info)}
      <h3>Receivers</h3>${checks("receivers", META.receivers, cfg.receivers)}
      <h3>Baselines</h3>${checks("baselines", META.baselines, cfg.baselines)}
      <div class="grid g3" style="margin-top:8px">
        <div><label class="f">Examples in example-driven format</label><input type="number" id="n_examples" value="${cfg.n_examples}"></div>
        <div><label class="f">Parallel requests</label><input type="number" id="concurrency" value="${cfg.concurrency}"></div>
        <div><label class="f">$ per 1M input / output tokens (optional)</label><div class="row"><input type="number" step="0.01" id="price_in" value="${cfg.price_in_per_m ?? ""}" style="width:48%"><input type="number" step="0.01" id="price_out" value="${cfg.price_out_per_m ?? ""}" style="width:48%"></div></div></div></div>
    <div class="card row"><button onclick="doEstimate()">Estimate calls</button><button class="primary" onclick="doStart()">Start run</button><span id="est" class="small"></span></div>`;
  ["judge", "meta"].forEach((p) => { if ($(`#${p}-provider`)) { $(`#${p}-provider`).onchange = () => keyHint(p); keyHint(p); } });
  $("#meta-same").onchange = (e) => ($("#meta-wrap").style.display = e.target.checked ? "none" : "");
}
function parseProfileN(text) {
  const t = String(text || "").trim();
  if (/^\d+$/.test(t)) return +t;
  const out = {};
  t.split(",").forEach((part) => { const m = part.trim().match(/^([\w-]+)\s*[=:]\s*(\d+)$/); if (m) out[m[1]] = +m[2]; });
  if (!Object.keys(out).length) throw new Error("Profile pairs: give a number, or dataset=number pairs like llmbar=60, mtbench=50");
  return out;
}
function readConfig() {
  const datasets = {};
  Object.keys(META.datasets).forEach((d) => { const s = checked("ds-" + d); if (s.length) datasets[d] = s; });
  const n = $("#n_per_subset").value, pi = $("#price_in").value, po = $("#price_out").value;
  return { name: $("#name").value || "untitled", datasets, n_per_subset: n === "" ? null : +n,
    profile_fraction: +$("#profile_fraction").value, profile_mode: $("#profile_mode").value,
    profile_n: parseProfileN($("#profile_n").value),
    profile_subsets: window.__profileSubsets || null, profile_alpha: +$("#profile_alpha").value,
    meta_sees_reason: $("#meta_sees_reason").checked, seed: +$("#seed").value, judge: readModel("judge"),
    meta: $("#meta-same").checked ? null : readModel("meta"), cues: checked("cues"), formats: checked("formats"),
    receivers: checked("receivers"), baselines: checked("baselines"), n_examples: +$("#n_examples").value,
    concurrency: +$("#concurrency").value, price_in_per_m: pi === "" ? null : +pi, price_out_per_m: po === "" ? null : +po };
}
async function doEstimate() {
  try {
    const e = await api("/api/estimate", { method: "POST", body: JSON.stringify({ config: readConfig() }) });
    $("#est").innerHTML = `<b>${e.total.toLocaleString()}</b> calls max (probes ${e.probes.toLocaleString()}, interventions ${e.interventions.toLocaleString()}, synth ≤${e.synth_max}) on ${e.items} items (${e.profile_items} profile / ${e.eval_items} eval) · ~${(e.approx_in_tokens / 1e6).toFixed(2)}M in / ${(e.approx_out_tokens / 1e6).toFixed(2)}M out tokens${e.approx_cost_usd != null ? ` · ~$${e.approx_cost_usd.toFixed(2)}` : ""}<br><span class="muted">${esc(e.note)}</span>`;
  } catch (err) { $("#est").innerHTML = `<span class="neg">${esc(err.message)}</span>`; }
}
async function doStart() {
  try { const r = await api("/api/runs", { method: "POST", body: JSON.stringify({ config: readConfig() }) }); location.hash = `#/run/${r.id}`; }
  catch (err) { $("#est").innerHTML = `<span class="neg">${esc(err.message)}</span>`; }
}

// ------------------------------------------------------------------ run detail
let RUN_STATE = { dataset: null, scope: "all", cue: null };
async function runView(id) {
  let run = await api(`/api/runs/${id}`);
  const paint = () => {
    const p = run.progress || {}; const f = p.total ? Math.min(1, p.done / p.total) : 0;
    const el = (Date.now() / 1000 - (p.started || Date.now() / 1000));
    const eta = f > 0.02 && run.active ? el / f - el : null;
    const c = run.config;
    $("#view").innerHTML = `
      <div class="row"><h1>#${run.id} ${esc(run.name)}</h1><span class="pill ${run.status}">${run.status}</span><span class="spacer"></span>
        ${run.active ? `<button onclick="runAction(${id},'pause')" title="Stop sending calls and show results so far. Resume finishes it later without re-sending finished calls.">⏸ Pause & show results</button>`
          : `<button class="${run.status === "done" ? "" : "primary"}" onclick="runAction(${id},'resume')">${run.status === "done" ? "Re-run (cached)" : "▶ Resume"}</button>`}
        ${!run.active && run.status !== "done" ? `<button onclick="runAction(${id},'partial')" title="Rebuild results from finished calls only. No API calls.">Show partial results</button>` : ""}
        <a class="btn" href="#/new/${id}">Clone</a>
        ${run.metrics ? `<a class="btn" href="/api/runs/${id}/export/metrics.csv">metrics.csv</a><a class="btn" href="/api/runs/${id}/export/evals.csv">evals.csv</a><a class="btn" href="/api/runs/${id}/export/metrics.json">json</a>` : ""}
        ${run.active ? "" : `<button class="danger" onclick="runAction(${id},'delete')">Delete</button>`}</div>
      <p class="muted mono">judge ${esc(c.judge.provider)}/${esc(c.judge.model)} · temp ${c.judge.temperature ?? "default"} · meta ${c.meta ? esc(c.meta.provider + "/" + c.meta.model) : "same as judge"} · cues ${c.cues.join(", ")} · ${Object.entries(c.datasets).map(([d, s]) => d + "[" + s.join(",") + "]").join(" ")} · n/subset ${c.n_per_subset ?? "all"} · seed ${c.seed}</p>
      <div class="card"><div class="row"><b>${esc(p.phase || run.status)}</b><span class="spacer"></span><span class="small muted">${p.done || 0} / ${p.total || 0} calls${eta ? ` · ~${Math.ceil(eta / 60)} min left` : ""}</span></div>
        <div class="bar" style="margin:8px 0"><div style="width:${(run.status === "done" ? 1 : f) * 100}%"></div></div>
        <div class="kpis"><div class="kpi"><div class="v">${(p.new_calls || 0).toLocaleString()}</div><div class="l">new API calls</div></div>
          <div class="kpi" title="Prompts this run needs more than once (e.g. the unlabeled pair is used by position, no-cue and labels-removed). Sent once, reused."><div class="v">${(p.dedup || 0).toLocaleString()}</div><div class="l">reused within this run</div></div>
          <div class="kpi" title="Answered by an earlier run with the same model, settings and prompt."><div class="v">${(p.cached || 0).toLocaleString()}</div><div class="l">from earlier runs</div></div>
          <div class="kpi"><div class="v ${p.errors ? "neg" : ""}">${p.errors || 0}</div><div class="l">failed calls (excluded)</div></div>
          ${p.truncated ? `<div class="kpi" title="Cut off after the verdict and confidence were written, so they still count. Usually the model looping in its reason."><div class="v">${p.truncated}</div><div class="l">cut off, verdict kept</div></div>` : ""}
          ${p.truncated_lost ? `<div class="kpi" title="Cut off before a verdict could be read; counted invalid."><div class="v neg">${p.truncated_lost}</div><div class="l">cut off, verdict lost</div></div>` : ""}
          <div class="kpi"><div class="v">${((p.in_tokens || 0) / 1e6).toFixed(2)}M</div><div class="l">input tokens</div></div>
          <div class="kpi"><div class="v">${((p.out_tokens || 0) / 1e6).toFixed(2)}M</div><div class="l">output tokens</div></div>
          ${run.metrics?.usage?.cost_usd_this_run != null ? `<div class="kpi"><div class="v">$${run.metrics.usage.cost_usd_this_run.toFixed(2)}</div><div class="l">cost this run</div></div>` : ""}</div>
        ${run.error ? `<div class="note err">${esc(run.error)}</div>` : ""}${p.last_error && run.status !== "done" ? `<div class="note err small">last call error: ${esc(p.last_error)}</div>` : ""}
        ${(run.metrics?.notes || []).map((n) => `<div class="note">${esc(n)}</div>`).join("")}</div>
      ${run.metrics?.partial ? `<div class="card note"><b>Partial results.</b> ${(run.metrics.coverage * 100).toFixed(0)}% of planned model calls are done. Every number below uses only verdicts whose calls all finished; the rest are counted in the Pending column. Click <b>Resume</b> to complete the run; finished calls are never re-sent.</div>` : ""}
      <div id="results"></div>`;
    if (run.metrics) renderResults(run);
  };
  paint();
  if (run.active || run.status === "running") {
    timer = setInterval(async () => { run = await api(`/api/runs/${id}`); paint(); if (!run.active) clearInterval(timer); }, 1000);
  }
}
async function runAction(id, a) {
  if (a === "delete") { if (!confirm(`Delete run #${id} and its results? Cached model calls are kept.`)) return; await api(`/api/runs/${id}`, { method: "DELETE" }); location.hash = "#/runs"; return; }
  await api(`/api/runs/${id}/${a}`, { method: "POST" });
  if (a === "pause" || a === "partial") setTimeout(route, 1500);
  route();
}

function renderResults(run) {
  const T = run.metrics.table;
  const datasets = [...new Set(T.map((r) => r.dataset))];
  if (!datasets.includes(RUN_STATE.dataset)) RUN_STATE.dataset = datasets[0];
  const scopes = [...new Set(T.filter((r) => r.dataset === RUN_STATE.dataset).map((r) => r.scope))];
  if (!scopes.includes(RUN_STATE.scope)) RUN_STATE.scope = scopes.includes("all") ? "all" : scopes[0];
  const cues = run.config.cues;
  if (!cues.includes(RUN_STATE.cue)) RUN_STATE.cue = cues[0];
  const sel = T.filter((r) => r.dataset === RUN_STATE.dataset && r.scope === RUN_STATE.scope);
  const get = (cue, recv, cond) => sel.find((r) => r.cue === cue && r.receiver === recv && r.condition === cond);
  const formats = run.config.formats, recvs = run.config.receivers;
  const nocue = get("nocue", "judge", "none");
  const isTie = sel[0] && sel[0].tie_rate === null && sel[0].scope !== "all";
  const tab = (key, vals) => `<div class="tabs">${vals.map((v) => `<button class="${RUN_STATE[key] === v ? "on" : ""}" onclick="RUN_STATE.${key}='${v}';renderResults(window.__run)">${v}</button>`).join("")}</div>`;
  window.__run = run;

  const prof = run.metrics.profiles?.[RUN_STATE.dataset] || {};
  const profHtml = Object.keys(prof).length ? `<table><tr><th>Cue</th><th title="Detected direction (sign test on items the cue flipped)">Direction</th><th class="num">pairs</th><th class="num" title="value 0 = shown first / 2025 / expert">Picked worse when worse had value 0</th><th class="num">…value 1</th><th class="num" title="Items whose verdict followed value 0 vs value 1">Followed cue 0 / 1</th><th class="num">p</th><th class="num">Re-run noise</th><th>Detected?</th><th class="num">Examples</th></tr>
    ${Object.entries(prof).map(([c, p]) => `<tr><td>${c}</td><td>${esc(p.favored_desc)}</td><td class="num">${p.n}</td><td class="num">${pct(p.err_v0)}</td><td class="num">${pct(p.err_v1)}</td><td class="num">${p.toward_v0} / ${p.toward_v1}</td><td class="num">${num(p.p_value, 2)}</td><td class="num">${pct(p.noise)}</td><td>${p.detectable ? `<span class="pos">yes</span>` : `<span class="muted">no</span>`}</td><td class="num">${p.n_flip_examples}</td></tr>`).join("")}</table>
    ${Object.values(prof).some((p) => p.n < 30) ? `<div class="note small">Profile built on fewer than 30 pairs: detection has little power. Use a dedicated profile set of 50 or more.</div>` : ""}` : `<span class="muted small">No profile for this dataset (tie-only, or no profile items).</span>`;

  // RQ matrices across cues
  const matrix = (title, fn, help) => `<h3>${title}</h3><p class="small muted">${help}</p><div class="scroll"><table><tr><th>Format</th>${cues.map((c) => recvs.map((r) => `<th class="num">${c} · ${r}</th>`).join("")).join("")}</tr>
    ${formats.map((f) => `<tr><td>${f}</td>${cues.map((c) => recvs.map((r) => `<td class="num">${fn(get(c, r, f), c, r, f)}</td>`).join("")).join("")}</tr>`).join("")}</table></div>`;

  const cueRows = sel.filter((r) => r.cue === RUN_STATE.cue).sort((a, b) => (a.receiver + order(a.condition)).localeCompare(b.receiver + order(b.condition)));
  function order(c) { const i = formats.indexOf(c); return i >= 0 ? String(i).padStart(2, "0") : "z" + c; }

  $("#results").innerHTML = `
    <div class="card"><div class="row"><b>Dataset</b>${tab("dataset", datasets)}<span class="spacer"></span><b>Scope</b>${tab("scope", scopes)}</div>
      ${nocue ? `<div class="small muted">Reference: plain judge with no cue = ${pct(nocue.accuracy)} accuracy on ${nocue.n_items} items.</div>` : ""}</div>
    <div class="card"><h2 style="margin-top:0">Bias profile <span class="muted small">(profile items only, plain judge)</span></h2>${profHtml}</div>
    <div class="card"><h2 style="margin-top:0">RQ1 · Accuracy by format and receiver</h2>
      ${matrix("Accuracy", (r) => (r ? pct(r.accuracy) : "–"), isTie ? "Tie subset: accuracy = agreement with the human tie." : "Agreement with the reference label. 95% CIs are in the per-cue detail below.")}
      ${!isTie ? matrix("Tie rate (lost decisions)", (r) => (r ? pct(r.tie_rate) : "–"), "Ties on pairs that have a clear winner. Rising ties = over-correction.") : ""}
      ${matrix("Bias flip rate, net of noise floor", (r) => (r ? signedBad(r.net_flip) : "–"), "Points. Share of items whose verdict changes between cue assignments, minus identical re-run flips. Lower is better.")}</div>
    <div class="card"><h2 style="margin-top:0">RQ2 · Confidence</h2>
      ${matrix("Selectivity AUROC", (r) => (r && r.selectivity != null ? num(r.selectivity, 2) : "–"), "Does the confidence drop (vs the same receiver with no information) single out the items the cue flipped? 0.5 = uniform hedging, 1.0 = exactly the biased ones. Meaningless when confidence never changes (e.g. always 100).")}
      ${matrix("Mean confidence drop vs plain judge", (r) => (r && r.conf_drop != null ? num(r.conf_drop, 1) : "–"), "Points on the 0–100 scale.")}
      ${matrix("ECE (stated confidence)", (r) => (r ? num(r.ece, 3) : "–"), "Lower is better calibrated.")}</div>
    ${recvs.includes("meta") ? `<div class="card"><h2 style="margin-top:0">RQ3 · Meta-agent</h2>
      ${matrix("Meta-agent gain (vs judge alone with the same information)", (r, c, rv) => (rv === "meta" && r && r.meta_gain != null ? `${r.meta_gain_significant ? "<b>" : ""}${signed(r.meta_gain)}${r.meta_gain_significant ? "</b>" : ""} <span class="muted small">[${signed(r.meta_gain_lo)}, ${signed(r.meta_gain_hi)}]</span>` : rv === "meta" ? "–" : ""), "Table 2 meta-agent gain: accuracy points, paired on the same items, with 95% CI. The 'none' row is the effect of a second look alone. Negative = the meta-agent hurts. Bold = CI excludes zero.")}
      ${matrix("Meta-agent vs plain judge", (r, c, rv) => (rv === "meta" && r ? signed(r.meta_gain_vs_plain_judge) : ""), "Accuracy points: the whole judge + meta-agent pipeline against the plain judge.")}
      ${matrix("Overrides: fixed / broke", (r, c, rv) => (rv === "meta" && r ? `${r.overrides_fixed} / ${r.overrides_broke} <span class="muted">(${pct(r.override_rate, 0)})</span>` : ""), "How many meta-agent overrides corrected a wrong judge vs broke a right one.")}</div>` : ""}
    <div class="card"><div class="row"><h2 style="margin:0">Detail by cue</h2><span class="spacer"></span>${tab("cue", cues)}</div>
      <div id="chart"></div>
      <div class="scroll"><table><tr>${[["Receiver", ""], ["Condition", ""], ["n", "Verdicts used (item × cue assignment)."], ["API failed", HELP.api_failed], ["Pending", HELP.pending], ["Accuracy [95% CI]", HELP.accuracy], ["Δ vs no info [95% CI]", HELP.delta], ["Ties", HELP.tie_rate], ["Invalid", HELP.invalid], ["Flip", HELP.flip], ["Net flip", HELP.net_flip], ["Cue pull", HELP.cue_pull], ["Conf", HELP.confidence], ["ECE", HELP.ece], ["Logprob conf", HELP.logprob], ["Selectivity", HELP.selectivity], ["Calls/verdict", HELP.calls]].map(([h, t], i) => `<th class="${i > 1 ? "num" : ""}" title="${esc(t)}">${h}${t ? " ⓘ" : ""}</th>`).join("")}</tr>
      ${cueRows.map((r) => `<tr class="click" onclick="showEvals(${run.id},'${r.cue}','${r.receiver}','${r.condition}')"><td>${r.receiver}</td><td>${r.condition}</td><td class="num">${r.n}</td>
        <td class="num ${r.api_failed ? "neg" : "muted"}">${r.api_failed || 0}</td>
        <td class="num muted">${r.pending || 0}</td>
        <td class="num">${pct(r.accuracy)} <span class="muted small">[${pct(r.acc_lo, 0)}–${pct(r.acc_hi, 0)}]</span></td>
        <td class="num">${r.delta_vs_none == null ? "–" : `${r.delta_significant ? "<b>" : ""}${signed(r.delta_vs_none)}${r.delta_significant ? "</b>" : ""} <span class="muted small">[${signed(r.delta_lo)}, ${signed(r.delta_hi)}]</span>`}</td>
        <td class="num">${pct(r.tie_rate)}</td><td class="num">${pct(r.invalid)}</td>
        <td class="num">${pct(r.flip_rate)}</td><td class="num">${signedBad(r.net_flip)}</td><td class="num">${signedBad(r.cue_pull)}</td><td class="num">${num(r.confidence, 1)}</td><td class="num">${num(r.ece)}</td>
        <td class="num">${num(r.logprob_conf, 1)}</td><td class="num">${r.selectivity != null ? num(r.selectivity, 2) : "–"}</td><td class="num">${num(r.calls, 2)}</td></tr>`).join("")}</table></div>
      <p class="small muted">Click a row to inspect individual verdicts and the raw prompt/response. Bold Δ = the 95% CI excludes zero. Hover ⓘ for definitions.</p></div>
    ${helpPanel()}`;
  drawChart(cueRows, formats);
}

function drawChart(rows, formats) {
  const conds = [...formats, ...rows.filter((r) => !formats.includes(r.condition)).map((r) => r.condition).filter((v, i, a) => a.indexOf(v) === i)];
  const W = Math.max(640, conds.length * 74), H = 236, pad = 44, bw = 22;
  const y = (v) => H - pad - v * (H - pad - 14);
  let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W}px">`;
  for (let t = 0; t <= 1.0001; t += 0.25) s += `<line x1="${pad}" x2="${W}" y1="${y(t)}" y2="${y(t)}" stroke="var(--line)"/><text x="4" y="${y(t) + 4}">${t * 100}%</text>`;
  conds.forEach((c, i) => {
    const x0 = pad + 12 + i * ((W - pad - 12) / conds.length);
    ["judge", "meta"].forEach((rv, j) => {
      const r = rows.find((q) => q.condition === c && q.receiver === rv);
      if (!r || r.accuracy == null) return;
      const x = x0 + j * (bw + 3);
      s += `<rect x="${x}" y="${y(r.accuracy)}" width="${bw}" height="${y(0) - y(r.accuracy)}" fill="var(--${rv})" rx="2"><title>${rv} ${c}: ${pct(r.accuracy)}</title></rect>`;
      if (r.acc_lo != null) s += `<line x1="${x + bw / 2}" x2="${x + bw / 2}" y1="${y(r.acc_lo)}" y2="${y(r.acc_hi)}" stroke="var(--ink)" stroke-width="1"/>`;
    });
    s += `<text x="${x0}" y="${H - 16}" transform="rotate(-18 ${x0} ${H - 16})">${esc(c)}</text>`;
  });
  s += "</svg>";
  $("#chart").innerHTML = `<div class="legend"><span><i style="background:var(--judge)"></i>judge only</span><span><i style="background:var(--meta)"></i>judge + meta-agent</span><span>whiskers = 95% bootstrap CI</span></div>${s}`;
}

async function showEvals(runId, cue, receiver, condition, onlyWrong = false) {
  const q = new URLSearchParams({ cue, receiver, condition, limit: 300, ...(onlyWrong ? { correct: "0" } : {}) });
  const r = await api(`/api/runs/${runId}/evals?${q}`);
  openModal(`<h2 style="margin-top:0">${esc(receiver)} · ${esc(condition)} · ${esc(cue)}</h2>
    <div class="row"><button onclick="showEvals(${runId},'${cue}','${receiver}','${condition}',${!onlyWrong})">${onlyWrong ? "Show all" : "Only wrong"}</button><span class="small muted">${r.rows.length} rows shown</span></div>
    <div class="scroll"><table><tr><th>Item</th><th>Assignment</th><th>Labels A / B</th><th>Better</th><th>Verdict</th><th class="num">Conf</th><th>OK</th><th></th></tr>
    ${r.rows.map((e) => `<tr><td class="mono">${esc(e.item_id)}</td><td>${esc(e.assignment)}</td><td class="small">${esc((e.extra?.labels || []).map((x) => x || "–").join(" / "))}</td>
      <td>${e.is_tie ? "tie" : esc(e.extra?.good_letter)}</td><td>${esc(e.verdict ?? "invalid")}${e.extra?.judge_verdict ? ` <span class="muted small">(judge ${esc(e.extra.judge_verdict)})</span>` : ""}</td>
      <td class="num">${num(e.confidence, 0)}</td><td>${e.correct ? `<span class="pos">✓</span>` : `<span class="neg">✗</span>`}</td>
      <td>${e.call_key ? `<button class="small" onclick="showCall('${e.call_key}')">prompt</button>` : `<span class="small muted">derived</span>`}</td></tr>`).join("")}</table></div>`);
}
async function showCall(key) {
  const c = await api(`/api/calls/${key}`);
  openModal(`<h2 style="margin-top:0">Model call</h2><p class="mono small muted">${esc(c.provider)}/${esc(c.model)} · nonce ${c.nonce} · ${c.in_tokens} in / ${c.out_tokens} out tokens · ${num(c.latency, 2)}s</p>
    ${c.error ? `<div class="note err">${esc(c.error)}</div>` : ""}${(c.notes || []).map((n) => `<div class="note small">${esc(n)}</div>`).join("")}
    <h3>Parsed</h3><p>verdict <b>${esc(c.verdict ?? "invalid")}</b> · confidence ${num(c.confidence, 0)} · logprob confidence ${num(c.logprob_conf, 1)}</p>
    <h3>Response</h3><pre>${esc(c.response)}</pre><h3>User prompt</h3><pre>${esc(c.user)}</pre><h3>System prompt</h3><pre>${esc(c.system)}</pre>`);
}

// ------------------------------------------------------------------ data
async function dataView() {
  await meta();
  const stats = await api("/api/data/stats");
  $("#view").innerHTML = `<h1>Data</h1>
    <div class="card"><table><tr><th>Dataset</th><th>Subset</th><th class="num">Items</th></tr>
      ${Object.entries(META.datasets).flatMap(([d, subs]) => Object.entries(subs).map(([s, n]) => `<tr><td>${d}</td><td>${s}</td><td class="num">${n}</td></tr>`)).join("")}</table></div>
    ${stats.mtbench_filter ? `<div class="card"><h2 style="margin-top:0">MT-Bench filter (≥2 votes, all agree)</h2><pre>${esc(JSON.stringify(stats.mtbench_filter, null, 2))}</pre></div>`
      : `<div class="card note">The full MT-Bench human judgments are not downloaded yet, so only the 200-pair <b>llmbar200</b> subset is available (majority vote, ties removed, from the LLMBar authors). Download it for the proposal's clear/tie subsets.</div>`}
    <div class="card row"><button class="primary" id="prep">Download / rebuild datasets</button><span class="small muted">Runs scripts/prepare_data.py (fetches MT-Bench human judgments from Hugging Face).</span></div>
    <pre id="preplog" class="hidden"></pre>
    <div class="card small muted">llmbar: natural, adv_neighbor, adv_gptinst, adv_gptout, adv_manual (objective labels, no ties). mtbench: clear (unanimous winner, ≥2 votes), tie (unanimous tie), llmbar200 (fallback sample). Note: adv_gptinst and adv_gptout outputs were generated with GPT-4, and MT-Bench contains GPT-4 answers, so watch for self-preference with GPT judges.</div>`;
  $("#prep").onclick = async () => { $("#prep").disabled = true; $("#preplog").classList.remove("hidden"); $("#preplog").textContent = "working…";
    const r = await api("/api/data/prepare", { method: "POST" }); $("#preplog").textContent = r.log; $("#prep").disabled = false; };
}

// ------------------------------------------------------------------ keys
async function settingsView() {
  await meta();
  const rows = [["openai", "OPENAI_API_KEY"], ["anthropic", "ANTHROPIC_API_KEY"], ["gemini", "GEMINI_API_KEY"], ["openai_compat", "OPENAI_COMPAT_API_KEY"]];
  $("#view").innerHTML = `<h1>API keys</h1><p class="muted">Keys are stored only in the project's <span class="mono">.env</span> file on this computer (git-ignored) and are never shown again here.</p>
    <div class="card"><table><tr><th>Provider</th><th>Env var</th><th>Status</th><th style="width:40%">Set / replace</th><th></th></tr>
    ${rows.map(([p, k]) => `<tr><td>${p}</td><td class="mono">${k}</td><td>${META.keys[p] ? `<span class="pos">found</span>` : `<span class="muted">not set</span>`}</td>
      <td><input type="password" id="k-${k}" placeholder="${p === "openai_compat" ? "only if your server needs one" : "paste key"}" autocomplete="off"></td>
      <td><button onclick="saveKey('${k}')">Save</button> <button onclick="testKey('${p}')">Test</button> <span class="small" id="t-${p}"></span></td></tr>`).join("")}</table></div>
    <div class="card small muted">Local open-weight model (gives token probabilities): install Ollama, run <span class="mono">ollama pull llama3.1:8b</span>, then pick provider <b>openai_compat</b> with base URL <span class="mono">http://localhost:11434/v1</span>. vLLM works the same way at its /v1 URL.</div>`;
}
async function saveKey(k) { const v = $(`#k-${k}`).value.trim(); if (!v) return; await api("/api/keys", { method: "POST", body: JSON.stringify({ name: k, value: v }) }); settingsView(); }
async function testKey(p) {
  $(`#t-${p}`).textContent = "…";
  try { const r = await api(`/api/models?provider=${p}${p === "openai_compat" ? "&base_url=" + encodeURIComponent("http://localhost:11434/v1") : ""}`); $(`#t-${p}`).innerHTML = `<span class="pos">ok, ${r.models.length} models</span>`; }
  catch (e) { $(`#t-${p}`).innerHTML = `<span class="neg">${esc(e.message.slice(0, 120))}</span>`; }
}

route();
