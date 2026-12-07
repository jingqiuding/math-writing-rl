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
    if (over) withinLimits = false;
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
  runButton.disabled = locked || plan.connecting || editingDestination || !reviewerReady || !withinLimits || !passage.value.trim();
  exampleButton.disabled = busy;
  exampleButton.hidden = Boolean(passage.value || bibliography.value || query.value);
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
  if (active) {
    reviewerDetail.textContent = reviewerReady
      ? "Using ChatGPT plan · " + plan.model + ". Run review sends the excerpt and bibliography to OpenAI."
      : "Connect your ChatGPT plan and select an available model to review this excerpt.";
  } else {
    reviewerDetail.textContent = reviewerReady
      ? "Using API key · " + saved.model + ". Run review sends the excerpt and bibliography to " + saved.host + "."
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

function sourceQuote(quote) {
  const block = item("blockquote", "note-quote", quote);
  const start = passage.value.indexOf(quote);
  if (!quote || start === -1 || passage.value.indexOf(quote, start + 1) !== -1) return block;
  const locate = item("button", "text-button locate-quote", "Locate in excerpt");
  locate.type = "button";
  locate.addEventListener("click", () => {
    passage.focus();
    passage.setSelectionRange(start, start + quote.length);
    feedback.textContent = "The quoted text is selected in the excerpt.";
  });
  block.append(locate);
  return block;
}

function noteCard(finding) {
  const card = item("article", "review-note");
  const label = item("p", "note-kind", categories.get(finding.kind));
  if (finding.assessment === "counterexample") label.append(" · Proposed counterexample");
  if (finding.assessment === "needs_context") label.append(" · Needs context");
  card.append(label, item("h3", "", finding.title), sourceQuote(finding.quote),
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
    notes.append(...findings.map(noteCard));
  } else {
    notes.append(emptyState("No specific findings returned", "A reader can still check the proof and look for relevant sources."));
  }
  notesVisible = true;
  feedback.textContent = worked ? "Worked example loaded. " + count + "." : "Review complete. " + count + ".";
  byId("notes-title").focus();
}

function changed() {
  inputVersion++;
  if (notesVisible || busy) {
    setCount(0);
    notes.replaceChildren(emptyState("Excerpt or context changed", "Run a review to see notes for this version."));
    notesVisible = false;
    feedback.textContent = "";
  }
  updateControls();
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
        target: plan.mode === "chatgpt" ? {mode: "chatgpt", model: plan.model}
          : {model: saved.model, base_url: saved.base_url} })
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
byId("review-form").addEventListener("submit", event => {
  event.preventDefault();
  requestReview(false);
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
updateControls();
checkReviewer();
