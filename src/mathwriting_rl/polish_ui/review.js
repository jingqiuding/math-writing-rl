"use strict";

const byId = (id) => document.getElementById(id);
const passage = byId("passage");
const bibliography = byId("bibliography");
const query = byId("literature-query");
const runButton = byId("run-review");
const exampleButton = byId("worked-example");
const notes = byId("review-notes");
const feedback = byId("review-feedback");
const settingsForm = byId("settings-form");
const modelId = byId("model-id");
const providerUrl = byId("provider-url");
const providerKey = byId("provider-key");
const changeModel = byId("change-model");
const settingsFeedback = byId("settings-feedback");
const defaultUrl = "https://api.openai.com/v1";
const limits = new Map([[passage, 24000], [bibliography, 8000], [query, 240]]);
const categories = new Map([
  ["reasoning", "Reasoning"],
  ["literature", "Related literature"],
  ["simplification", "Simplification"]
]);
let reviewerReady = false;
let busy = false;
let inputVersion = 0;
let notesVisible = false;
let saved = {model: "", base_url: "", host: "", has_key: false};
let settingsDirty = false;
let saving = false;
let checking = false;
let openLinkedSettings = location.hash === "#model-settings";
let plan = {mode: "api_key", model: "", connected: false, signed_in: false, connecting: false};
let planWorking = false;
let planModels = [];
let pollTimer = null;
let pollDeadline = 0;
const planSelect = byId("plan-model");
const planFeedback = byId("plan-feedback");
const authLink = byId("chatgpt-auth-link");
const fileInput = byId("paper-file");
const sectionPicker = byId("paper-section");
const sectionText = byId("paper-text");
let paperMode = location.hash === "#paper-upload";
let paper = null;
let fileVersion = 0;
let extracting = false;
let connectionRevision = "";
let paperRun = null;
let pauseRequested = false;

function item(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function updateControls() {
  let withinLimits = true;
  for (const [field, limit] of limits) {
    const size = Array.from(field.value).length;
    const over = size > limit;
    if (over && !(paperMode && field === passage)) withinLimits = false;
    field.setAttribute("aria-invalid", String(over));
    const counter = field === passage ? byId("passage-count") : field === bibliography ? byId("bib-count") : null;
    if (counter) {
      counter.textContent = size.toLocaleString() + " / " + limit.toLocaleString() + " characters";
      counter.classList.toggle("over", over);
    }
  }
  const longQuery = query.getAttribute("aria-invalid") === "true";
  byId("query-detail").classList.toggle("over", longQuery);
  byId("query-detail").textContent = longQuery ? "Use up to 240 characters for the literature search."
    : "Crossref receives these keywords when you run a review. Leave blank to skip the search.";
  const locked = busy || saving || checking || planWorking;
  const editingDestination = settingsDirty || (plan.mode === "chatgpt" && planSelect.value !== plan.model);
  const hasSource = paperMode ? Boolean(paper && !extracting && connectionRevision) : Boolean(passage.value.trim());
  runButton.disabled = locked || plan.connecting || editingDestination || !reviewerReady || !withinLimits || !hasSource;
  let runLabel = "Run review";
  if (paperMode) {
    runLabel = "Review whole paper";
    if (paperRun && paperRun.revision !== connectionRevision) {
      runLabel = "Restart with selected model";
    } else if (paperRun && paperRun.reports.length < paper.chunks.length) {
      runLabel = busy ? "Reviewing paper…" : "Resume paper review";
    } else if (paperRun) {
      runLabel = "Review paper again";
    }
  }
  runButton.firstChild.textContent = runLabel + " ";
  byId("use-excerpt").disabled = busy;
  byId("use-paper").disabled = busy;
  fileInput.disabled = busy;
  for (const field of [bibliography, query]) field.readOnly = busy && paperMode;
  byId("pause-review").hidden = !(paperMode && busy && paperRun);
  byId("pause-review").disabled = pauseRequested;
  byId("pause-review").textContent = pauseRequested ? "Pausing after this section…" : "Pause after this section";
  exampleButton.disabled = busy;
  exampleButton.hidden = paperMode || Boolean(passage.value || bibliography.value || query.value);
  byId("save-model").disabled = locked || plan.connecting;
  changeModel.disabled = locked;
  byId("retry-status").disabled = locked;
  byId("chatgpt-connect").disabled = locked || plan.connecting;
  byId("chatgpt-switch").disabled = locked || plan.connecting;
  byId("use-api").disabled = locked || plan.connecting;
  byId("chatgpt-disconnect").disabled = locked;
  byId("refresh-models").disabled = locked;
  planSelect.disabled = locked || !planModels.length;
  const selected = plan.mode === "chatgpt" && planSelect.value && planSelect.value === plan.model;
  byId("use-plan").disabled = locked || !planSelect.value || Boolean(selected);
  byId("use-plan").textContent = selected ? "Using ChatGPT plan" : "Use ChatGPT plan";
}

async function getJson(url, options) {
  const response = await fetch(url, options);
  let data;
  try {
    data = await response.json();
  } catch {
    throw new Error("Margin could not read the server response. Try again.");
  }
  if (!response.ok) {
    const error = new Error(data.error || "The request failed. Try again.");
    error.status = response.status;
    throw error;
  }
  return data;
}

function showSettings(open) {
  settingsForm.hidden = !open;
  changeModel.hidden = !saved.ready && plan.mode === "api_key";
  changeModel.setAttribute("aria-expanded", String(open));
  changeModel.textContent = open ? "Cancel changes" : saved.ready ? "Change model" : "Configure API key";
}

function endpoint(value) {
  try { return new URL(value.trim() || defaultUrl).href.replace(/\/+$/, ""); }
  catch { return ""; }
}

function keyHint() {
  const selectedURL = endpoint(providerUrl.value);
  if (saved.has_key && selectedURL && selectedURL === endpoint(saved.base_url)) {
    byId("key-hint").textContent = "A key is set. Leave blank to keep it for this endpoint.";
    return;
  }
  const host = selectedURL ? new URL(selectedURL).hostname : "";
  byId("key-hint").textContent = host === "localhost" || host === "[::1]" || /^127(?:\.\d{1,3}){3}$/.test(host)
    ? "Optional for a provider running on this computer."
    : "Enter a key for this endpoint.";
}

function restoreSettings() {
  modelId.value = saved.model;
  providerUrl.value = saved.base_url;
  providerKey.value = "";
  settingsDirty = false;
  keyHint();
}

function useStatus(status) {
  connectionRevision = status.connection_revision || "";
  saved = {model: status.model || "", base_url: status.base_url || "", host: status.host || "",
    has_key: Boolean(status.has_key), ready: Boolean(status.ready)};
  if (!settingsDirty) restoreSettings();
  keyHint();
  showSettings((!saved.ready && plan.mode === "api_key") || settingsDirty || openLinkedSettings);
  openLinkedSettings = false;
  byId("settings-current").textContent = saved.ready
    ? saved.model + " · " + (saved.base_url || saved.host) : "Configure a hosted or local provider.";
  renderPlan();
  byId("retry-status").hidden = reviewerReady;
}

async function checkReviewer() {
  if (saving || checking || planWorking) return;
  checking = true;
  updateControls();
  try {
    const [status, connection] = await Promise.all([getJson("/api/review/status"), getJson("/api/chatgpt/status")]);
    plan = connection;
    if (plan.connected && !plan.connecting) await loadPlanModels();
    else planModels = [];
    useStatus(status);
    if (plan.connecting && !pollTimer) startPolling();
  } catch (error) {
    reviewerReady = false;
    byId("reviewer-detail").textContent = error.message;
    byId("retry-status").hidden = false;
    showSettings(true);
  } finally {
    checking = false;
    updateControls();
  }
}

async function saveSettings(event) {
  event.preventDefault();
  if (saving || checking || busy || planWorking || plan.connecting) return;
  saving = true;
  updateControls();
  for (const field of [modelId, providerUrl, providerKey]) field.readOnly = true;
  settingsFeedback.textContent = "Saving model settings…";
  try {
    const status = await getJson("/api/review/settings", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({model: modelId.value.trim(), base_url: providerUrl.value.trim() || defaultUrl, api_key: providerKey.value})
    });
    providerKey.value = "";
    settingsDirty = false;
    plan.mode = "api_key";
    useStatus(status);
    settingsFeedback.textContent = reviewerReady ? "Model settings saved." : status.detail || "Finish configuring the model.";
  } catch (error) {
    settingsFeedback.textContent = error.message;
  } finally {
    saving = false;
    for (const field of [modelId, providerUrl, providerKey]) field.readOnly = false;
    updateControls();
    if (settingsForm.hidden) changeModel.focus();
  }
}

function post(url, body = {}) {
  return getJson(url, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
}

function renderPlan() {
  const active = plan.mode === "chatgpt";
  reviewerReady = active ? Boolean(plan.connected && !plan.connecting && plan.model && planModels.includes(plan.model)) : saved.ready;
  const account = typeof plan.account === "string" && plan.account ? " · " + plan.account : "";
  const planDetail = byId("plan-detail");
  if (plan.connecting) planDetail.textContent = "Finish sign-in in the ChatGPT tab, then return here.";
  else if (plan.connected) planDetail.textContent = "Connected to ChatGPT" + account;
  else if (plan.detail && (plan.signed_in || active)) planDetail.textContent = plan.detail;
  else planDetail.textContent = "Review with your eligible ChatGPT Plus or Pro plan.";
  byId("chatgpt-connect").hidden = plan.connected || plan.connecting;
  byId("chatgpt-switch").hidden = !plan.registered || plan.connecting;
  const disconnect = byId("chatgpt-disconnect");
  disconnect.hidden = !(plan.signed_in || plan.connected || plan.connecting);
  disconnect.textContent = plan.connecting ? "Cancel sign-in" : "Disconnect";
  byId("plan-model-controls").hidden = !plan.connected || plan.connecting;
  byId("refresh-models").hidden = !plan.connected || plan.connecting || planModels.length > 0;
  byId("use-api").hidden = !active || !saved.ready;
  byId("manage-plan-usage").hidden = !active || !plan.connected;
  const reviewerDetail = byId("reviewer-detail");
  const material = paperMode ? "paper sections, surrounding context and supplied bibliography" : "excerpt and bibliography";
  if (active) {
    reviewerDetail.textContent = reviewerReady
      ? "Using ChatGPT plan · " + plan.model + ". Running the review sends the " + material + " to OpenAI."
      : "Connect your ChatGPT plan and select an available model to review this excerpt.";
  } else {
    reviewerDetail.textContent = reviewerReady
      ? "Using API key · " + saved.model + ". Running the review sends the " + material + " to " + saved.host + "."
      : "Choose a ChatGPT plan or configure a provider above to review this excerpt.";
  }
  updateControls();
}

async function loadPlanModels() {
  planModels = [];
  planSelect.replaceChildren();
  try {
    const data = await getJson("/api/chatgpt/models");
    if (!Array.isArray(data.models)) throw new Error("ChatGPT returned an unreadable model list.");
    const labels = new Map((data.catalog || []).map(row => [row.slug, row.display_name]));
    planModels = data.models.filter(slug => typeof slug === "string" && slug);
    for (const slug of planModels) {
      const name = labels.get(slug);
      const option = item("option", "", name && name !== slug ? name + " (" + slug + ")" : slug);
      option.value = slug;
      planSelect.append(option);
    }
    if (planModels.includes(plan.model)) planSelect.value = plan.model;
    if (!planModels.length) planFeedback.textContent = "No eligible review models were returned for this account.";
  } catch (error) {
    planFeedback.textContent = error.message;
  }
}

async function chooseMode(mode, model = "") {
  await post("/api/review/mode", mode === "chatgpt" ? {mode, model} : {mode});
  connectionRevision = (await getJson("/api/review/status")).connection_revision || "";
  plan.mode = mode;
  if (mode === "chatgpt") plan.model = model;
  restoreSettings();
  showSettings(!saved.ready && mode === "api_key");
  renderPlan();
}

async function planAction(action) {
  if (planWorking || saving || checking || busy) return;
  planWorking = true;
  planFeedback.textContent = "";
  updateControls();
  try {
    await action();
  } catch (error) {
    planFeedback.textContent = error.message;
  } finally {
    planWorking = false;
    renderPlan();
  }
}

function stopPolling() {
  clearTimeout(pollTimer);
  pollTimer = null;
  authLink.hidden = true;
  authLink.removeAttribute("href");
}

function welcome() {
  const flag = "margin.chatgpt.welcome";
  try {
    if (localStorage.getItem(flag)) return;
    localStorage.setItem(flag, "seen");
  } catch { /* A private browser session can still show the notice. */ }
  if (!byId("plan-welcome").open) byId("plan-welcome").showModal();
}

async function pollConnection() {
  if (!pollTimer) return;
  try {
    const result = await getJson("/api/chatgpt/status");
    if (!pollTimer) return; // The author cancelled while the check was outstanding.
    plan = result;
    renderPlan();
    if (!plan.connecting && plan.connected && (checking || planWorking || saving || busy)) {
      pollTimer = setTimeout(pollConnection, 500);
      return;
    }
    if (!plan.connecting && plan.connected) {
      stopPolling();
      await planAction(async () => {
        await loadPlanModels();
        if (plan.mode === "chatgpt" && !plan.model && planModels.length) {
          await chooseMode("chatgpt", planModels[0]);
        }
        if (plan.mode === "chatgpt") welcome();
      });
      return;
    }
    if (!plan.connecting) {
      stopPolling();
      planFeedback.textContent = plan.detail || "Sign-in ended. You can try again.";
      return;
    }
  } catch (error) {
    planFeedback.textContent = error.message;
  }
  if (Date.now() >= pollDeadline) {
    stopPolling();
    planFeedback.textContent = "Sign-in timed out. Cancel the pending sign-in or refresh its status.";
    byId("retry-status").hidden = false;
    return;
  }
  pollTimer = setTimeout(pollConnection, 1600);
}

function startPolling() {
  clearTimeout(pollTimer);
  pollDeadline = Date.now() + 5 * 60 * 1000;
  pollTimer = setTimeout(pollConnection, 800);
}

function connectPlan(newAccount = false) {
  if (planWorking || checking || saving || busy) return;
  // Reserve a tab during the click gesture; browsers may block one opened after fetch.
  const tab = window.open("about:blank", "_blank");
  if (tab) tab.opener = null;
  planAction(async () => {
    try {
      const data = await post("/api/chatgpt/connect", newAccount ? {new_account: true} : {});
      const url = new URL(data.url);
      if (url.origin !== "https://auth.openai.com" || url.username || url.password) {
        throw new Error("Margin received an unexpected sign-in address. Please retry.");
      }
      plan.mode = "chatgpt";
      plan.model = "";
      plan.connecting = true;
      plan.connected = false;
      restoreSettings();
      showSettings(false);
      authLink.href = url.href;
      authLink.hidden = false;
      startPolling();
      if (tab && !tab.closed) tab.location.replace(url.href);
      else planFeedback.textContent = "Use the sign-in link above to open ChatGPT in a new tab.";
    } catch (error) {
      if (tab && !tab.closed) tab.close();
      throw error;
    }
  });
}

function setCount(count) {
  const label = count + (count === 1 ? " note" : " notes");
  byId("notes-count").textContent = count;
  byId("notes-count").setAttribute("aria-label", label);
  return label;
}

function emptyState(title, description, loading = false) {
  const section = item("div", "empty-state");
  const icon = item("div", loading ? "spinner" : "paper-icon");
  icon.setAttribute("aria-hidden", "true");
  section.append(icon, item("h3", "", title), item("p", "", description));
  return section;
}

function sourceLink(source) {
  if (!source || typeof source.url !== "string" || !source.title) return null;
  let url;
  try { url = new URL(source.url); } catch { return null; }
  if (url.origin !== "https://doi.org" || url.username || url.password) return null;
  const wrapper = item("div", "note-source");
  const link = item("a", "", source.title);
  link.href = url.href;
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  wrapper.append(link);
  const details = [source.authors, source.year].filter(Boolean).join(" · ");
  if (details) wrapper.append(item("p", "field-hint", details));
  return wrapper;
}

function sourceQuote(quote, sectionIndex) {
  const block = item("blockquote", "note-quote", quote);
  const inPaper = Number.isInteger(sectionIndex);
  const source = inPaper ? paper.chunks[sectionIndex].text : passage.value;
  const start = source.indexOf(quote);
  if (!quote || start === -1 || source.indexOf(quote, start + 1) !== -1) return block;
  const locate = item("button", "text-button locate-quote", inPaper ? "Locate in " + paper.chunks[sectionIndex].label : "Locate in excerpt");
  locate.type = "button";
  locate.addEventListener("click", () => {
    const field = inPaper ? sectionText : passage;
    if (inPaper) showSection(sectionIndex);
    field.focus();
    field.setSelectionRange(start, start + quote.length);
    feedback.textContent = inPaper ? "The quoted text is selected in " + paper.chunks[sectionIndex].label + "." : "The quoted text is selected in the excerpt.";
  });
  block.append(locate);
  return block;
}

function noteCard(finding, sectionIndex) {
  const card = item("article", "review-note");
  const label = item("p", "note-kind", categories.get(finding.kind));
  if (finding.assessment === "counterexample") label.append(" · Proposed counterexample");
  if (finding.assessment === "needs_context") label.append(" · Needs context");
  card.append(label, item("h3", "", finding.title), sourceQuote(finding.quote, sectionIndex),
    item("p", "note-why", finding.explanation));
  const source = sourceLink(finding.source);
  if (source) {
    source.prepend(item("p", "source-label", "Publication record"));
    card.append(source);
  }
  const next = item("div", "note-next");
  next.append(item("strong", "", finding.kind === "simplification" ? "Try this approach" : "What to check"),
    item("p", "", finding.next_step));
  card.append(next);
  return card;
}

function display(data, worked) {
  if (!Array.isArray(data.findings)) throw new Error("The review did not contain readable findings.");
  // Stable grouping leaves the reviewer's ordering within each category intact.
  const findings = Array.from(categories.keys()).flatMap(kind =>
    data.findings.filter(finding => finding.kind === kind));
  const count = setCount(findings.length);
  const context = item("div", "notes-context");
  context.append(item("strong", "", worked ? "Worked example · Author-prepared notes" : "Reviewed by " + data.model));
  if (data.literature_warning) {
    context.append(item("p", "", data.literature_warning));
  } else if (worked || data.query) {
    if (!worked && Number.isInteger(data.source_count)) {
      context.append(item("p", "", "Crossref returned " + data.source_count +
        (data.source_count === 1 ? " publication record." : " publication records.")));
    }
    context.append(item("p", "", "A publication record suggests a source to read. Check the result and your bibliography before treating it as a missing citation."));
  } else {
    context.append(item("p", "", "Literature search was off for this review."));
  }
  notes.replaceChildren(context);
  if (findings.length) {
    notes.append(...findings.map(finding => noteCard(finding)));
  } else {
    notes.append(emptyState("No specific findings returned", "A reader can still check the proof and look for relevant sources."));
  }
  notesVisible = true;
  feedback.textContent = worked ? "Worked example loaded. " + count + "." : "Review complete. " + count + ".";
  byId("notes-title").focus();
}

function changed() {
  inputVersion++;
  paperRun = null;
  if (notesVisible || busy) {
    setCount(0);
    notes.replaceChildren(emptyState("Excerpt or context changed", "Run a review to see notes for this version."));
    notesVisible = false;
    feedback.textContent = "";
  }
  updateControls();
}

function showSection(index) {
  sectionPicker.value = String(index);
  sectionText.value = paper.chunks[index].text;
  sectionText.scrollTop = 0;
}

function showSource(usePaper) {
  paperMode = usePaper;
  byId("use-paper").setAttribute("aria-pressed", String(usePaper));
  byId("use-excerpt").setAttribute("aria-pressed", String(!usePaper));
  byId("paper-upload-controls").hidden = !usePaper;
  byId("excerpt-fields").hidden = usePaper;
  byId("paper-preview").hidden = !usePaper || !paper;
  byId("passage-title").textContent = usePaper ? "Extracted paper text" : "Manuscript excerpt";
  setCount(0);
  notesVisible = false;
  feedback.textContent = "";
  notes.replaceChildren(emptyState("No review yet", usePaper ? "Choose a file, check its extracted text, then run the paper review." : "Run a review or open the worked example."));
  if (usePaper && paperRun) renderPaperRun();
  renderPlan();
}

async function extractPaper() {
  const version = ++fileVersion;
  const file = fileInput.files[0];
  paper = null;
  paperRun = null;
  extracting = Boolean(file);
  sectionPicker.replaceChildren();
  sectionText.value = "";
  const warnings = byId("paper-warnings");
  warnings.replaceChildren();
  warnings.hidden = true;
  showSource(true);
  const status = byId("paper-file-status");
  status.textContent = "";
  if (!file) return;
  try {
    if (file.size > 20 * 1024 * 1024) throw new Error("Choose a paper of up to 20 MiB.");
    status.textContent = "Extracting " + file.name + " on this computer…";
    const result = await getJson("/api/review/paper", {
      method: "POST", headers: {"Content-Type": "application/octet-stream", "X-Paper-Name": encodeURIComponent(file.name)}, body: file
    });
    if (version !== fileVersion) return;
    if (!Array.isArray(result.chunks) || !result.chunks.length ||
        !result.chunks.every(chunk => typeof chunk.text === "string" && chunk.text.length && typeof chunk.label === "string")) {
      throw new Error("Margin could not read the extracted sections.");
    }
    paper = result;
    for (const [index, chunk] of paper.chunks.entries()) sectionPicker.add(new Option(chunk.label, String(index)));
    showSection(0);
    byId("paper-preview").hidden = !paperMode;
    for (const warning of paper.warnings || []) warnings.append(item("li", "", warning));
    warnings.hidden = !warnings.childElementCount;
    const pages = paper.page_count ? paper.page_count + (paper.page_count === 1 ? " page · " : " pages · ") : "";
    const count = paper.chunks.length;
    status.textContent = file.name + " · " + pages + count + (count === 1 ? " section" : " sections") +
      ". Review the extracted text below. Running the review makes one model request per section.";
  } catch (error) {
    if (version === fileVersion) {
      fileInput.value = "";
      status.textContent = error.message;
    }
  } finally {
    if (version === fileVersion) {
      extracting = false;
      updateControls();
    }
  }
}

function reviewerTarget() {
  return plan.mode === "chatgpt" ? {mode: "chatgpt", model: plan.model} : {model: saved.model, base_url: saved.base_url};
}

function neighboringText(index) {
  const context = [];
  const chunks = paper.chunks;
  const take = (text, start, end) => Array.from(text).slice(start, end).join("");
  if (index > 1) context.push("Opening of paper\n" + take(chunks[0].text, 0, 1600));
  if (index > 0) context.push("End of preceding section\n" + take(chunks[index - 1].text, -700));
  if (index + 1 < chunks.length) context.push("Start of following section\n" + take(chunks[index + 1].text, 0, 700));
  return context.join("\n\n");
}

function renderPaperRun() {
  const run = paperRun;
  const total = paper.chunks.length;
  const done = run.reports.length;
  const count = run.reports.reduce((sum, report) => sum + report.findings.length, 0);
  setCount(count);
  const context = item("div", "notes-context");
  context.append(item("strong", "", paper.filename + " · " + run.model),
    item("p", "", done + " of " + total + " sections reviewed · " + count + (count === 1 ? " note." : " notes.")));
  if (run.error) {
    context.append(item("p", "section-error", "Review stopped at " + paper.chunks[done].label + ". " + run.error));
  } else if (done < total) {
    context.append(item("p", "", busy ? "Reviewing " + paper.chunks[done].label + "…" : "Paused before " + paper.chunks[done].label + "."));
  } else if (!count) {
    context.append(item("p", "", "The model returned no specific findings across the reviewed sections."));
  }
  const warnings = new Set(run.reports.map(report => report.literature_warning).filter(Boolean));
  for (const warning of warnings) context.append(item("p", "", warning));
  notes.replaceChildren(context);
  for (const [index, report] of run.reports.entries()) {
    if (!report.findings.length) continue;
    notes.append(item("h3", "section-notes-heading", paper.chunks[index].label));
    for (const finding of report.findings) notes.append(noteCard(finding, index));
  }
  notesVisible = true;
}

async function requestPaperReview() {
  if (runButton.disabled || !paper) return;
  const total = paper.chunks.length;
  if (!paperRun || paperRun.revision !== connectionRevision || paperRun.reports.length === total) {
    paperRun = {revision: connectionRevision, target: reviewerTarget(), model: plan.mode === "chatgpt" ? plan.model : saved.model,
      bibliography: bibliography.value, query: query.value, reports: [], error: ""};
  }
  const run = paperRun;
  busy = true;
  pauseRequested = false;
  run.error = "";
  updateControls();
  renderPaperRun();
  try {
    for (let index = run.reports.length; index < total; index++) {
      feedback.textContent = "Reviewing section " + (index + 1) + " of " + total + "…";
      const report = await post("/api/review/paper/section", {
        text: paper.chunks[index].text, document_context: neighboringText(index), target: run.target,
        connection_revision: run.revision, bibliography: run.bibliography, query: run.query
      });
      if (!Array.isArray(report.findings)) throw new Error("The model returned an unreadable review.");
      run.reports.push(report);
      if (pauseRequested) break;
      renderPaperRun();
    }
  } catch (error) {
    run.error = error.message;
    if (error.status === 409) byId("retry-status").hidden = false;
  } finally {
    busy = false;
    pauseRequested = false;
    updateControls();
    renderPaperRun();
    const done = run.reports.length;
    feedback.textContent = done === total ? "Paper review complete." : "Paper review paused. " + done + " of " + total + " sections reviewed.";
    byId("notes-title").focus();
  }
}

async function requestReview(worked) {
  if (busy || (worked ? exampleButton.hidden : runButton.disabled)) return;
  const version = inputVersion;
  busy = true;
  updateControls();
  feedback.textContent = worked ? "Loading the worked example…" : "Reviewing the excerpt…";
  notes.replaceChildren(emptyState(worked ? "Opening example…" : "Review in progress…",
    worked ? "Loading the passage and its prepared notes." : "Gathering findings for this version of the passage.", true));
  setCount(0);
  try {
    const data = worked ? await getJson("/api/review/example") : await getJson("/api/review", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: passage.value, bibliography: bibliography.value, query: query.value,
        target: reviewerTarget() })
    });
    if (version !== inputVersion) return;
    if (worked) {
      passage.value = data.text;
      bibliography.value = data.bibliography || "";
      query.value = data.query || "";
    }
    display(data, worked);
  } catch (error) {
    if (version === inputVersion) {
      notesVisible = true;
      notes.replaceChildren(emptyState("Couldn’t complete the review", error.message));
      feedback.textContent = error.message;
      if (error.status === 409) byId("retry-status").hidden = false;
    }
  } finally {
    busy = false;
    updateControls();
  }
}

for (const field of limits.keys()) field.addEventListener("input", changed);
byId("use-excerpt").addEventListener("click", () => {if (paperMode) showSource(false);});
byId("use-paper").addEventListener("click", () => {if (!paperMode) showSource(true); fileInput.focus();});
fileInput.addEventListener("change", extractPaper);
sectionPicker.addEventListener("change", () => showSection(Number(sectionPicker.value)));
byId("pause-review").addEventListener("click", () => {
  pauseRequested = true;
  updateControls();
});
byId("review-form").addEventListener("submit", event => {
  event.preventDefault();
  if (paperMode) requestPaperReview();
  else requestReview(false);
});
exampleButton.addEventListener("click", () => requestReview(true));
byId("retry-status").addEventListener("click", checkReviewer);
settingsForm.addEventListener("submit", saveSettings);
byId("chatgpt-connect").addEventListener("click", () => connectPlan());
byId("chatgpt-switch").addEventListener("click", () => connectPlan(true));
byId("chatgpt-disconnect").addEventListener("click", () => planAction(async () => {
  await post("/api/chatgpt/disconnect");
  stopPolling();
  plan = await getJson("/api/chatgpt/status");
  planModels = [];
  planSelect.replaceChildren();
  planFeedback.textContent = "ChatGPT disconnected from Margin.";
}));
byId("use-plan").addEventListener("click", () => planAction(() => chooseMode("chatgpt", planSelect.value)));
byId("use-api").addEventListener("click", () => planAction(() => chooseMode("api_key")));
byId("refresh-models").addEventListener("click", () => planAction(loadPlanModels));
planSelect.addEventListener("change", updateControls);
window.addEventListener("hashchange", () => {
  if (location.hash === "#model-settings") showSettings(true);
  if (location.hash === "#paper-upload" && !busy && !paperMode) showSource(true);
});
changeModel.addEventListener("click", () => {
  const open = settingsForm.hidden;
  restoreSettings();
  settingsFeedback.textContent = "";
  showSettings(open);
  if (open) modelId.focus();
  updateControls();
});
for (const field of [modelId, providerUrl, providerKey]) {
  field.addEventListener("input", () => {
    settingsDirty = true;
    settingsFeedback.textContent = "";
    if (field === providerUrl) providerKey.value = "";
    keyHint();
    updateControls();
  });
}
showSource(paperMode);
checkReviewer();
