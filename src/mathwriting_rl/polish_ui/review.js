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
  runButton.disabled = busy || saving || checking || settingsDirty || !reviewerReady || !withinLimits || !passage.value.trim();
  exampleButton.disabled = busy;
  exampleButton.hidden = Boolean(passage.value || bibliography.value || query.value);
  byId("save-model").disabled = busy || saving || checking;
  changeModel.disabled = busy || saving || checking;
  byId("retry-status").disabled = saving || checking;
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
  changeModel.hidden = !reviewerReady;
  changeModel.setAttribute("aria-expanded", String(open));
  changeModel.textContent = open ? "Cancel changes" : "Change model";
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
  saved = {model: status.model || "", base_url: status.base_url || "", host: status.host || "", has_key: Boolean(status.has_key)};
  reviewerReady = Boolean(status.ready);
  if (!settingsDirty) restoreSettings();
  keyHint();
  showSettings(!reviewerReady || settingsDirty || openLinkedSettings);
  openLinkedSettings = false;
  byId("settings-current").textContent = reviewerReady
    ? saved.model + " · " + (saved.base_url || saved.host) : status.detail || "Choose the model that will read your excerpt.";
  byId("reviewer-detail").textContent = reviewerReady
    ? "Run review sends your excerpt and bibliography to " + saved.model + " at " + saved.host + "."
    : "Save your review model above to review your own excerpt.";
  byId("retry-status").hidden = reviewerReady;
}

async function checkReviewer() {
  if (saving || checking) return;
  checking = true;
  updateControls();
  try {
    useStatus(await getJson("/api/review/status"));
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
  if (saving || checking || busy) return;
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
        target: {model: saved.model, base_url: saved.base_url} })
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
