const titleForm = document.querySelector("#title-form");
const preferenceForm = document.querySelector("#preference-form");
const resultsSection = document.querySelector("#results-section");
const resultsTitle = document.querySelector("#results-title");
const resultCount = document.querySelector("#result-count");
const statusMessage = document.querySelector("#status");
const recommendations = document.querySelector("#recommendations");
const dialog = document.querySelector("#book-dialog");

function showStatus(message, isError = false) {
  statusMessage.textContent = message;
  statusMessage.style.color = isError ? "#8b493b" : "";
}

function renderBooks(books) {
  recommendations.replaceChildren();
  resultCount.textContent = `${books.length} ${books.length === 1 ? "match" : "matches"}`;
  for (const book of books) {
    const card = document.createElement("article");
    card.className = "book-card";
    card.tabIndex = 0;
    card.setAttribute("role", "button");
    const spine = document.createElement("div");
    spine.className = "book-spine";
    spine.setAttribute("aria-hidden", "true");
    const title = document.createElement("h3");
    title.textContent = book.title;
    const author = document.createElement("p");
    author.className = "author";
    author.textContent = book.author ? `by ${book.author}` : "Author not listed";
    const score = document.createElement("p");
    score.className = "similarity";
    score.textContent = Number.isFinite(book.similarity)
      ? `CONTENT MATCH · ${(book.similarity * 100).toFixed(1)}%`
      : "RECOMMENDED FOR YOU";
    card.append(spine, title, author, score);
    card.addEventListener("click", () => showDetails(book));
    card.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        showDetails(book);
      }
    });
    recommendations.append(card);
  }
}

function showDetails(book) {
  document.querySelector("#dialog-title").textContent = book.title;
  const meta = document.querySelector("#dialog-meta");
  meta.replaceChildren();
  for (const [label, key] of [["Author", "author"], ["Genre", "genre"], ["Topic", "topic"], ["Publisher", "publisher"], ["Year", "year"], ["ISBN", "isbn"]]) {
    if (!book[key]) continue;
    const line = document.createElement("div");
    line.textContent = `${label}: ${book[key]}`;
    meta.append(line);
  }
  document.querySelector("#dialog-score").textContent = Number.isFinite(book.similarity)
    ? `Content similarity score: ${(book.similarity * 100).toFixed(1)}%`
    : "Selected from your preference terms.";
  dialog.showModal();
}

async function requestJson(url, options) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = data.detail;
    if (typeof detail === "object" && detail !== null) {
      const error = new Error(detail.message || "Request failed.");
      error.suggestions = detail.suggestions || [];
      throw error;
    }
    throw new Error(detail || "Something went wrong. Please try again.");
  }
  return data;
}

function renderTitleSuggestions(titles) {
  recommendations.replaceChildren();
  for (const suggestedTitle of titles) {
    const button = document.createElement("button");
    button.className = "book-card title-suggestion";
    button.type = "button";
    button.textContent = suggestedTitle;
    button.addEventListener("click", () => {
      document.querySelector("#book-title").value = suggestedTitle;
      titleForm.requestSubmit();
    });
    recommendations.append(button);
  }
  resultCount.textContent = `${titles.length} title suggestions`;
}

function beginSearch(heading) {
  resultsSection.hidden = false;
  resultsTitle.textContent = heading;
  recommendations.replaceChildren();
  resultCount.textContent = "";
  showStatus("Finding thoughtful matches…");
  resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
}

titleForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const title = new FormData(titleForm).get("title").trim();
  if (!title) return;
  beginSearch(`Because you liked “${title}”`);
  try {
    const data = await requestJson(`/api/recommendations/title?title=${encodeURIComponent(title)}`);
    showStatus(data.recommendations.length ? "" : "No close matches were found for this title.");
    renderBooks(data.recommendations);
  } catch (error) {
    if (error.suggestions?.length) {
      showStatus("No exact title match. Choose a suggested catalog title to see recommendations.");
      renderTitleSuggestions(error.suggestions);
    } else {
      showStatus(error.message, true);
      resultCount.textContent = "";
    }
  }
});

preferenceForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const values = document.querySelector("#preference-input").value.split(",").map((value) => value.trim()).filter(Boolean);
  const kinds = [...preferenceForm.querySelectorAll('input[name="kind"]:checked')].map((input) => input.value);
  if (!values.length) {
    beginSearch("Your recommendations");
    showStatus("Add at least one interest, separated by commas.", true);
    return;
  }
  const preferences = { authors: [], genres: [], topics: [], keywords: [] };
  for (const kind of kinds) preferences[kind] = values;
  beginSearch("Books picked for your interests");
  try {
    const data = await requestJson("/api/recommendations/preferences", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...preferences, limit: 10 }),
    });
    showStatus(data.recommendations.length ? "" : "No matching book text was found for those interests.");
    renderBooks(data.recommendations);
  } catch (error) {
    showStatus(error.message, true);
    resultCount.textContent = "";
  }
});

document.querySelector("#dialog-close").addEventListener("click", () => dialog.close());
dialog.addEventListener("click", (event) => {
  if (event.target === dialog) dialog.close();
});
