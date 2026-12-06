"use strict";

const byId = (id) => document.getElementById(id);
const draft = byId("draft");
const suggestButton = byId("suggest");
const copyButton = byId("copy");
const suggestionsBody = byId("suggestions-body");
const limit = 4000;
const example = String.raw`Let $G$ be a finite graph and let $M$ be a maximal matching of $G$. We observe that every edge of $G$ has at least one endpoint incident to an edge of $M$. This is due to the fact that an edge with two unmatched endpoints could be added to $M$, which contradicts maximality.`;

let draftVersion = 0;
let modelReady = false;
let modelChecked = false;
let pendingVersion = null;
let result = null;
let requestError = "";
let currentView = "draft";

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function words(text) {
  return text.trim() ? text.trim().split(/\s+/u).length : 0;
}

function updateControls() {
  const size = Array.from(draft.value).length;
  const quantity = words(draft.value);
  byId("word-count").textContent = quantity + (quantity === 1 ? " word" : " words");
  byId("length-count").textContent = size.toLocaleString() + " / 4,000 characters";
  byId("limit-text").classList.toggle("over", size > limit);
  draft.setAttribute("aria-invalid", String(size > limit));
  byId("example").hidden = draft.value.length > 0;
  suggestButton.disabled = !modelReady || pendingVersion !== null || result !== null || size > limit || !draft.value.trim();
  const label = pendingVersion !== null ? "Reviewing…" : result ? "Reviewed" : "Suggest edits";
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
    suggestionsBody.append(emptyState(stale ? "Your draft has changed" : "Reading your passage",
      stale ? "You can request fresh suggestions when the current review finishes." :
        "The local model is reviewing your text. This can take a few minutes.", true));
  } else if (requestError) {
    suggestionsBody.append(emptyState("Couldn’t finish this review", requestError));
  } else if (result && !count) {
    suggestionsBody.append(emptyState("No changes to review", result.message || "The model returned your original wording."));
  } else if (result) {
    if (result.message) suggestionsBody.append(element("p", "review-message", result.message));
    result.edits.forEach((edit, index) => suggestionsBody.append(editCard(edit, index)));
  } else if (modelChecked && !modelReady) {
    suggestionsBody.append(emptyState("Model unavailable", byId("model-detail").textContent));
  } else {
    suggestionsBody.append(emptyState("No suggestions yet", "Request edits to see proposed wording here."));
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

async function checkModel() {
  byId("refresh").disabled = true;
  try {
    const response = await fetch("/api/status", { cache: "no-store" });
    if (!response.ok) throw new Error();
    const status = await response.json();
    modelReady = status.ready === true;
    byId("checkpoint").textContent = status.model || "Unavailable";
    byId("adapter").textContent = status.adapter || "Unavailable";
    byId("model-detail").textContent = status.detail || (modelReady ? "" : "Check the editor server and refresh the model status.");
  } catch {
    modelReady = false;
    byId("checkpoint").textContent = "Unavailable";
    byId("adapter").textContent = "Unavailable";
    byId("model-detail").textContent = "The editor server could not be reached. Reconnect and refresh the model status.";
  }
  modelChecked = true;
  byId("refresh").disabled = false;
  byId("model-state").textContent = modelReady ? "Local model ready" : "Model unavailable";
  byId("model-dot").className = modelReady ? "dot ready" : "dot offline";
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
  pendingVersion = version;
  requestError = "";
  updateControls();
  renderSuggestions();
  byId("feedback").textContent = "Review in progress.";
  try {
    const response = await fetch("/api/suggest", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text })
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || payload.message || "The request failed. Try again.");
    if (version === draftVersion) {
      result = validatedResult(text, payload);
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

updateControls();
renderSuggestions();
checkModel();
