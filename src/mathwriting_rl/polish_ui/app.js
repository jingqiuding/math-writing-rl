"use strict";

const byId = (id) => document.getElementById(id);
const draft = byId("draft");
const modelSource = byId("polish-source");
const apiModel = byId("cloud-model-id");
const apiUrl = byId("cloud-provider-url");
const apiKey = byId("cloud-api-key");
const planPicker = byId("cloud-plan-model");
const suggestButton = byId("suggest");
const copyButton = byId("copy");
const suggestionsBody = byId("suggestions-body");
const limit = 4000;
const example = String.raw`Let $G$ be a finite graph and let $M$ be a maximal matching of $G$. We observe that every edge of $G$ has at least one endpoint incident to an edge of $M$. This is due to the fact that an edge with two unmatched endpoints could be added to $M$, which contradicts maximality.`;

let draftVersion = 0;
let connection = null;
let checkingModel = false;
let statusVersion = 0;
let pendingVersion = null;
let result = null;
let requestError = "";
let currentView = "draft";
let apiSettings = null;
let editingApi = false;
let planChoice = "";
let savingSettings = false;

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function words(text) {
  return text.trim() ? text.trim().split(/\s+/u).length : 0;
}

function connectionKey() {
  if (!connection?.ready) return "";
  return modelSource.value === "local" ? "local" : JSON.stringify(connection.target);
}

function modelLabel() {
  if (modelSource.value === "local") return connection?.model || "local editor";
  return connection.mode === "chatgpt" ? connection.model + " · ChatGPT plan" : connection.model + " · " + connection.host;
}

function updateControls() {
  const size = Array.from(draft.value).length;
  const quantity = words(draft.value);
  byId("word-count").textContent = quantity + (quantity === 1 ? " word" : " words");
  byId("length-count").textContent = size.toLocaleString() + " / 4,000 characters";
  byId("limit-text").classList.toggle("over", size > limit);
  draft.setAttribute("aria-invalid", String(size > limit));
  byId("example").hidden = draft.value.length > 0;
  const reviewed = result !== null && result.connectionKey === connectionKey();
  const busy = pendingVersion !== null || savingSettings;
  const pendingSettings = modelSource.value === "cloud" && (editingApi || Boolean(planChoice));
  suggestButton.disabled = busy || checkingModel || pendingSettings || !connectionKey() || reviewed || size > limit || !draft.value.trim();
  modelSource.disabled = busy;
  byId("refresh").disabled = busy || checkingModel;
  for (const field of [apiModel, apiUrl, apiKey]) field.readOnly = busy;
  byId("cloud-api-save").disabled = busy || !apiSettings;
  byId("cloud-api-discard").hidden = !editingApi;
  byId("cloud-api-discard").disabled = busy;
  planPicker.disabled = busy || planPicker.options.length < 2;
  byId("cloud-plan-use").disabled = busy || editingApi || !planChoice;
  const label = pendingVersion !== null ? "Polishing…" : reviewed ? "Reviewed" : "Suggest edits";
  suggestButton.firstChild.textContent = label + " ";
  copyButton.disabled = !draft.value.trim();
}

function setView(view, focusTab = false) {
  currentView = view;
  for (const name of ["draft", "review"]) {
    const active = name === view;
    const tab = byId(name + "-tab");
    tab.setAttribute("aria-selected", String(active));
    tab.tabIndex = active ? 0 : -1;
    byId(name + "-view").hidden = !active;
    if (active && focusTab) tab.focus();
  }
  suggestButton.hidden = view !== "draft";
  copyButton.hidden = view !== "review";
  if (view === "review") renderReviewed();
}

function renderReviewed() {
  const container = byId("reviewed");
  container.replaceChildren();
  container.classList.toggle("empty", !draft.value);
  if (!draft.value) {
    container.textContent = "Your reviewed passage will appear here.";
    return;
  }
  if (!result) {
    container.textContent = draft.value;
    return;
  }
  let cursor = 0;
  for (const edit of result.edits) {
    if (edit.decision !== "accepted") continue;
    container.append(result.characters.slice(cursor, edit.start).join(""));
    if (edit.replacement) container.append(element("mark", "", edit.replacement));
    cursor = edit.end;
  }
  container.append(result.characters.slice(cursor).join(""));
}

function emptyState(title, detail, loading = false) {
  const panel = element("div", "empty-state");
  const icon = element("span", loading ? "spinner" : "paper-icon");
  icon.setAttribute("aria-hidden", "true");
  panel.append(icon, element("h3", "", title));
  if (detail) panel.append(element("p", "", detail));
  return panel;
}

function addContext(diff, characters, edit) {
  // A short window shows exactly where an insertion or repeated word occurs.
  const left = Math.max(0, edit.start - 27);
  const right = Math.min(characters.length, edit.end + 27);
  diff.append((left ? "…" : "") + characters.slice(left, edit.start).join(""));
  if (edit.original) {
    diff.append(element("span", "visually-hidden", " Remove "), element("del", "", edit.original));
  }
  if (edit.replacement) {
    if (edit.original) diff.append(" ");
    diff.append(element("span", "visually-hidden", " Insert "), element("ins", "", edit.replacement));
  }
  diff.append(characters.slice(edit.end, right).join("") + (right < characters.length ? "…" : ""));
}

function setDecision(index, decision) {
  result.edits[index].decision = decision;
  if (decision === "accepted") setView("review");
  renderReviewed();
  renderSuggestions();
  const card = byId("change-" + index);
  card.querySelector("button").focus({ preventScroll: true });
  const kept = result.edits.filter((edit) => edit.decision === "accepted").length;
  byId("feedback").textContent = kept + (kept === 1 ? " change" : " changes") + " accepted.";
}

function editCard(edit, index) {
  const card = element("article", "change");
  card.id = "change-" + index;
  const heading = element("div", "change-head");
  const line = 1 + result.characters.slice(0, edit.start).filter((c) => c === "\n").length;
  heading.append(element("span", "", "Change " + (index + 1) + " · Line " + line));
  if (edit.decision) {
    const label = edit.decision === "accepted" ? "Accepted" : "Dismissed";
    heading.append(element("span", "decision " + edit.decision, label));
  }
  const diff = element("p", "diff");
  addContext(diff, result.characters, edit);
  const actions = element("div", "actions");
  const choices = edit.decision ? [["Undo", null]] : [["Accept", "accepted"], ["Dismiss", "dismissed"]];
  for (const [label, decision] of choices) {
    const button = element("button", decision === "accepted" ? "choice accept" : "choice", label);
    button.type = "button";
    button.setAttribute("aria-label", label + " change " + (index + 1));
    button.addEventListener("click", () => setDecision(index, decision));
    actions.append(button);
  }
  card.append(heading, diff, actions);
  return card;
}

function renderSuggestions() {
  const count = result?.edits.length ?? 0;
  byId("suggestion-count").textContent = String(count);
  byId("suggestion-count").setAttribute("aria-label", count + (count === 1 ? " suggestion" : " suggestions"));
  suggestionsBody.replaceChildren();
  suggestionsBody.setAttribute("aria-busy", String(pendingVersion !== null));
  if (pendingVersion !== null) {
    const stale = draftVersion !== pendingVersion;
    const detail = modelSource.value === "local" ? "The local editor is polishing your text. This can take a few minutes."
      : modelLabel() + " is polishing this passage.";
    suggestionsBody.append(emptyState(stale ? "Your draft has changed" : "Reading your passage",
      stale ? "You can request fresh suggestions when the current request finishes." : detail, true));
    return;
  }
  if (requestError) suggestionsBody.append(emptyState("Couldn’t finish polishing", requestError));
  if (result) {
    suggestionsBody.append(element("p", "review-message", "Suggestions from " + result.model));
    if (count) {
      if (result.message) suggestionsBody.append(element("p", "review-message", result.message));
      result.edits.forEach((edit, index) => suggestionsBody.append(editCard(edit, index)));
    } else {
      suggestionsBody.append(emptyState("No changes to review", result.message || "The model returned your original wording."));
    }
  } else if (!requestError) {
    if (connection && !connection.ready && modelSource.value === "local") {
      suggestionsBody.append(emptyState("Model unavailable", byId("model-detail").textContent));
    } else {
      suggestionsBody.append(emptyState("No suggestions yet", "Request edits to see proposed wording here."));
    }
  }
}

function onDraftChange() {
  const hadReview = result !== null;
  draftVersion++;
  result = null;
  requestError = "";
  byId("feedback").textContent = hadReview ? "Draft changed. Request a new review for this version." : "";
  updateControls();
  renderSuggestions();
  if (currentView === "review") renderReviewed();
}

async function settingsRequest(url, data) {
  const options = data === undefined ? {cache: "no-store"} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data)
  };
  const response = await fetch(url, options);
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || "Could not update the model connection.");
  return payload;
}

function providerEndpoint(value) {
  return (value.trim() || "https://api.openai.com/v1").replace(/\/+$/, "");
}

function updateKeyHint() {
  const url = providerEndpoint(apiUrl.value);
  let host = "";
  try { host = new URL(url).hostname; } catch { /* The URL field also validates on submit. */ }
  const keepKey = apiSettings?.has_key && url === providerEndpoint(apiSettings.base_url);
  const loopback = host === "localhost" || host === "[::1]" || /^127(?:\.\d{1,3}){3}$/.test(host);
  apiKey.required = !keepKey && !loopback;
  byId("cloud-key-hint").textContent = keepKey ? "A key is saved for this endpoint. Leave blank to keep it."
    : loopback ? "Optional for a local endpoint." : "Enter the key for this endpoint.";
}

function restoreApiSettings() {
  apiModel.value = apiSettings?.model || "";
  apiUrl.value = apiSettings?.base_url || "";
  apiKey.value = "";
  editingApi = false;
  updateKeyHint();
}

async function loadApiSettings(version) {
  try {
    const status = await settingsRequest("/api/review/status");
    if (version !== statusVersion) return;
    apiSettings = status;
    if (!editingApi) restoreApiSettings();
    else updateKeyHint();
  } catch {
    if (version !== statusVersion) return;
    apiSettings = null;
    byId("cloud-save-detail").textContent = "Could not load API settings. Refresh model status to retry.";
  }
  updateControls();
}

async function loadPlanPicker(version) {
  try {
    const auth = await settingsRequest("/api/chatgpt/status");
    if (version !== statusVersion) return;
    const signedIn = auth.connected && !auth.connecting;
    byId("cloud-plan-controls").hidden = !signedIn;
    byId("cloud-plan-link-label").textContent = signedIn ? "ChatGPT account settings" : "Connect a ChatGPT plan";
    byId("cloud-plan-detail").textContent = auth.connecting ? "Finish sign-in in the ChatGPT tab." : "";
    if (!signedIn) {
      planChoice = "";
      planPicker.replaceChildren();
    } else {
      const {models, catalog} = await settingsRequest("/api/chatgpt/models");
      if (version !== statusVersion) return;
      const labels = new Map((catalog || []).map(entry => [entry.slug, entry.display_name]));
      const choices = [new Option("Choose a model", "")];
      choices[0].disabled = auth.mode === "chatgpt" && models.includes(auth.model);
      for (const id of models) {
        const name = labels.get(id);
        choices.push(new Option(name && name !== id ? name + " (" + id + ")" : id, id));
      }
      if (!models.includes(planChoice) || (auth.mode === "chatgpt" && auth.model === planChoice)) planChoice = "";
      planPicker.replaceChildren(...choices);
      planPicker.value = planChoice || (auth.mode === "chatgpt" && models.includes(auth.model) ? auth.model : "");
      if (!models.length) byId("cloud-plan-detail").textContent = "No eligible models are available for this plan.";
    }
  } catch {
    if (version !== statusVersion) return;
    planPicker.replaceChildren();
    planChoice = "";
    byId("cloud-plan-detail").textContent = "Could not load ChatGPT models. Refresh model status to retry.";
  }
  updateControls();
}

async function useCloudSettings(url, data) {
  if (savingSettings || pendingVersion !== null) return;
  // Disregard status reads that started before this explicit connection change.
  statusVersion++;
  savingSettings = true;
  updateControls();
  const feedback = byId("cloud-save-detail");
  feedback.textContent = "Updating the model connection…";
  try {
    const status = await settingsRequest(url, data);
    if (url === "/api/review/settings") {
      apiSettings = status;
      restoreApiSettings();
      feedback.textContent = status.ready ? "API model selected." : status.detail;
    } else {
      feedback.textContent = "ChatGPT plan model selected.";
    }
    planChoice = "";
    requestError = "";
  } catch (error) {
    feedback.textContent = error.message;
  } finally {
    savingSettings = false;
    await checkModel();
  }
}

async function checkModel() {
  if (pendingVersion !== null || savingSettings) return;
  const version = ++statusVersion;
  const cloud = modelSource.value === "cloud";
  const previous = connectionKey();
  checkingModel = true;
  byId("cloud-controls").hidden = !cloud;
  if (cloud) {
    loadApiSettings(version);
    loadPlanPicker(version);
  }
  byId("model-attribute").textContent = cloud ? "Provider" : "Adapter";
  if (!connection) {
    byId("model-state").textContent = "Checking model";
    byId("model-dot").className = "dot";
    for (const id of ["checkpoint", "adapter", "model-detail"]) byId(id).textContent = "Loading…";
    byId("polish-destination").textContent = cloud ? "Checking your cloud connection…" : "The local editor processes this passage on your computer.";
  }
  updateControls();
  try {
    const response = await fetch(cloud ? "/api/polish/connection" : "/api/status", { cache: "no-store" });
    if (!response.ok) throw new Error();
    const status = await response.json();
    if (version !== statusVersion) return;
    connection = status;
    connection.ready = status.ready === true && (!cloud || Boolean(status.target && status.model && status.host));
  } catch {
    if (version !== statusVersion) return;
    connection = {ready: false, detail: "Margin could not check the connection. Reconnect and refresh the model status."};
  }
  checkingModel = false;
  const {ready, model, host, adapter, detail, mode} = connection;
  byId("checkpoint").textContent = model || "Unavailable";
  byId("adapter").textContent = (cloud ? host : adapter) || "Unavailable";
  byId("model-detail").textContent = detail || (ready ? "Ready for polishing." : "Check the model settings.");
  byId("model-state").textContent = ready ? (cloud ? "Cloud model ready" : "Local model ready") : "Model unavailable";
  byId("model-dot").className = ready ? "dot ready" : "dot offline";
  let destination = "The local editor processes this passage on your computer.";
  if (cloud && ready) {
    const via = mode === "chatgpt" ? "your ChatGPT plan" : "your configured API connection";
    destination = "Suggest edits sends this passage to " + host + " for " + model + " using " + via + ".";
    if (previous && previous !== connectionKey()) destination = "Your connection changed. " + destination;
  } else if (cloud) {
    destination = "Choose an API model or connect your ChatGPT plan to polish this passage.";
  }
  byId("polish-destination").textContent = destination;
  updateControls();
  renderSuggestions();
}

function validatedResult(text, payload) {
  const characters = Array.from(text);
  if (!Array.isArray(payload?.suggestions)) throw new Error("The model response was incomplete. Try requesting edits again.");
  const edits = payload.suggestions.map((item) => ({ ...item, decision: null }));
  edits.sort((a, b) => a.start - b.start || a.end - b.end);
  let end = 0;
  for (const edit of edits) {
    if (!Number.isInteger(edit.start) || !Number.isInteger(edit.end) || edit.start < end ||
        edit.end < edit.start || edit.end > characters.length ||
        typeof edit.replacement !== "string" || characters.slice(edit.start, edit.end).join("") !== edit.original) {
      throw new Error("The suggested changes did not match this draft. Request fresh suggestions.");
    }
    end = edit.end;
  }
  return { characters, edits, message: typeof payload.message === "string" ? payload.message : "" };
}

async function requestSuggestions() {
  if (suggestButton.disabled) return;
  const version = draftVersion;
  const text = draft.value;
  const source = modelSource.value;
  const selectedModel = modelLabel();
  const selectedKey = connectionKey();
  const body = source === "cloud" ? {text, source, target: connection.target} : {text};
  pendingVersion = version;
  requestError = "";
  updateControls();
  renderSuggestions();
  byId("feedback").textContent = "Review in progress.";
  try {
    const response = await fetch("/api/suggest", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body)
    });
    const payload = await response.json();
    if (!response.ok) {
      if (source === "cloud" && response.status === 409) connection = null;
      throw new Error(payload.error || payload.message || "The request failed. Try again.");
    }
    if (version === draftVersion) {
      result = {...validatedResult(text, payload), model: selectedModel, connectionKey: selectedKey};
      const count = result.edits.length;
      byId("feedback").textContent = count ? count + (count === 1 ? " suggestion ready." : " suggestions ready.") : "Review complete.";
    }
  } catch (error) {
    if (version === draftVersion) {
      requestError = error instanceof SyntaxError ? "The server returned an unreadable response. Try again." : error.message;
      byId("feedback").textContent = requestError;
    }
  } finally {
    pendingVersion = null;
    if (source === "cloud" && connection === null) checkModel();
    updateControls();
    renderSuggestions();
    if (currentView === "review") renderReviewed();
    if (version !== draftVersion) byId("feedback").textContent = "Your revised draft is ready for a new request.";
  }
}

draft.addEventListener("input", onDraftChange);
byId("example").addEventListener("click", () => {
  draft.value = example;
  setView("draft");
  onDraftChange();
  draft.focus();
});
byId("refresh").addEventListener("click", checkModel);
byId("cloud-api-form").addEventListener("input", () => {
  editingApi = true;
  updateKeyHint();
  byId("cloud-save-detail").textContent = "Use API model to apply these settings.";
  updateControls();
});
byId("cloud-api-discard").addEventListener("click", () => {
  restoreApiSettings();
  byId("cloud-save-detail").textContent = "";
  updateControls();
});
byId("cloud-api-form").addEventListener("submit", event => {
  event.preventDefault();
  updateKeyHint();
  if (!apiSettings || !event.currentTarget.reportValidity()) return;
  useCloudSettings("/api/review/settings", {model: apiModel.value.trim(), base_url: apiUrl.value.trim(), api_key: apiKey.value});
});
planPicker.addEventListener("change", () => {
  planChoice = connection?.mode === "chatgpt" && connection.model === planPicker.value ? "" : planPicker.value;
  byId("cloud-save-detail").textContent = planChoice ? "Use ChatGPT model to apply this selection." : "";
  updateControls();
});
byId("cloud-plan-use").addEventListener("click", () => {
  if (planChoice && !editingApi) useCloudSettings("/api/review/mode", {mode: "chatgpt", model: planChoice});
});
modelSource.addEventListener("change", () => {
  connection = null;
  requestError = "";
  byId("feedback").textContent = "";
  checkModel();
  renderSuggestions();
});
window.addEventListener("focus", () => {
  if (modelSource.value === "cloud") checkModel();
});
suggestButton.addEventListener("click", requestSuggestions);
draft.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
    event.preventDefault();
    requestSuggestions();
  }
});
for (const view of ["draft", "review"]) {
  const tab = byId(view + "-tab");
  tab.addEventListener("click", () => setView(view));
  tab.addEventListener("keydown", (event) => {
    if (!["ArrowRight", "ArrowLeft", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    const next = event.key === "Home" ? "draft" : event.key === "End" ? "review" : view === "draft" ? "review" : "draft";
    setView(next, true);
  });
}
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && byId("model-info").open) {
    byId("model-info").open = false;
    byId("model-info").querySelector("summary").focus();
  }
});
document.addEventListener("click", (event) => {
  if (!byId("model-info").contains(event.target)) byId("model-info").open = false;
});
copyButton.addEventListener("click", async () => {
  const preview = byId("reviewed");
  try {
    await navigator.clipboard.writeText(preview.textContent);
    byId("feedback").textContent = "Reviewed text copied.";
  } catch {
    const selection = window.getSelection();
    const range = document.createRange();
    range.selectNodeContents(preview);
    selection.removeAllRanges();
    selection.addRange(range);
    byId("feedback").textContent = "Reviewed text selected. Use your browser’s Copy command.";
  }
});

modelSource.value = new URLSearchParams(location.search).get("model") === "cloud" || location.hash === "#cloud-model-id" ? "cloud" : "local";
updateControls();
renderSuggestions();
checkModel();
if (modelSource.value === "cloud" && location.hash === "#cloud-model-id") apiModel.focus();
