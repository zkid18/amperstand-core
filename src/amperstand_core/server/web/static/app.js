/* Amperstand vault web view — vanilla JS, hash-routed.
 *
 * Three views:
 *   #/                  recent docs (paginated via cursor)
 *   #/search?q=...      BM25 search results
 *   #/doc/<id_prefix>   full doc with markdown rendered to HTML
 *
 * Auth: enter AMPERSTAND_API_KEY once, store in localStorage, attach as
 * Bearer to every fetch. 401 → forget it and ask again, saying why.
 *
 * Saved docs are other people's HTML. They are shown in a sandboxed frame,
 * where no script runs.
 */

const KEY_STORAGE = "amperstand_api_key";
const PAGE_SIZE = 20;

const root = () => document.getElementById("root");

function escapeHtml(s) {
  if (s == null) return "";
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

// Snippet from the server is HTML-ish: contains literal <mark>…</mark>.
// Escape everything, then re-promote the mark tags.
function snippetToSafeHtml(snippet) {
  if (!snippet) return "";
  return escapeHtml(snippet)
    .replace(/&lt;mark&gt;/g, "<mark>")
    .replace(/&lt;\/mark&gt;/g, "</mark>");
}

function getKey() {
  return localStorage.getItem(KEY_STORAGE);
}

// A form in the page, not window.prompt: in-app browsers block prompts, and
// a prompt has no room to say that the last key was wrong.
function askForKey(problem) {
  root().innerHTML = `
    <form id="keyForm" class="key-form">
      <h2>Vault key</h2>
      ${problem ? `<div class="error">${escapeHtml(problem)}</div>` : ""}
      <p class="muted">The value of <code>AMPERSTAND_API_KEY</code> on your server. This browser remembers it.</p>
      <input id="keyInput" type="password" autocomplete="off" autocapitalize="off"
             spellcheck="false" aria-label="Vault key" required>
      <button type="submit">Open the vault</button>
    </form>
  `;
  document.getElementById("keyForm").addEventListener("submit", (e) => {
    e.preventDefault();
    const key = document.getElementById("keyInput").value.trim();
    if (!key) return;
    localStorage.setItem(KEY_STORAGE, key);
    dispatch();
  });
}

const WRONG_KEY =
  "The server refused this key. It has to be the vault's own key, not the password of a connector or app.";
const UNSENDABLE_KEY =
  "This key has characters that can't be sent, such as curly quotes from a paste. Type it again, or paste it as plain text.";

async function api(path, opts = {}) {
  const key = getKey();
  if (!key) {
    askForKey();
    throw new Error("unauthorized");
  }
  // A header can't hold every character, and fetch would fail as if the
  // server were down.
  if (!/^[\x21-\x7e]+$/.test(key)) {
    localStorage.removeItem(KEY_STORAGE);
    askForKey(UNSENDABLE_KEY);
    throw new Error("unauthorized");
  }
  const r = await fetch(path, {
    ...opts,
    headers: {
      "Content-Type": "application/json",
      ...(opts.headers || {}),
      Authorization: "Bearer " + key,
    },
  });
  if (r.status === 401) {
    localStorage.removeItem(KEY_STORAGE);
    askForKey(WRONG_KEY);
    throw new Error("unauthorized");
  }
  return r;
}

function showLoading(label) {
  root().innerHTML = `<p class="muted">${escapeHtml(label || "loading…")}</p>`;
}

function showError(msg) {
  root().innerHTML = `<div class="error">${escapeHtml(msg)}</div>`;
}

function fmtDate(iso) {
  if (!iso) return "";
  return iso.slice(0, 10);
}

function shortId(id) {
  return id ? id.slice(0, 10) + "…" : "";
}

// ── views ──────────────────────────────────────────────────────────

let _recentCursor = null;
let _recentItems = [];
let _recentOrder = "updated";  // "updated" | "captured"

async function viewRecent(order) {
  _recentOrder = order === "captured" ? "captured" : "updated";
  showLoading(_recentOrder === "captured" ? "loading recently added…" : "loading recently updated…");
  _recentCursor = null;
  _recentItems = [];
  await loadRecentPage();
}

async function loadRecentPage() {
  let url = `/vault?limit=${PAGE_SIZE}&order=${_recentOrder}`;
  if (_recentCursor) url += `&cursor=${encodeURIComponent(_recentCursor)}`;
  let r;
  try {
    r = await api(url);
  } catch (e) {
    if (e.message !== "unauthorized") showError("failed to fetch recent: " + e.message);
    return;
  }
  if (!r.ok) {
    showError("failed to fetch recent: HTTP " + r.status);
    return;
  }
  const data = await r.json();
  _recentItems = _recentItems.concat(data.items || []);
  _recentCursor = data.next_cursor || null;
  renderRecent();
}

function renderRecent() {
  const heading = _recentOrder === "captured" ? "Recently added" : "Recently updated";
  if (!_recentItems.length) {
    root().innerHTML = `
      <div class="section-head"><h2>${heading}</h2></div>
      <p class="muted">vault is empty</p>`;
    return;
  }
  const dateField = _recentOrder === "captured" ? "captured_at" : "updated_at";
  const items = _recentItems
    .map((m) => {
      const title = escapeHtml(m.title || "(untitled)");
      const date = fmtDate(m[dateField] || m.captured_at);
      const tags = (m.tags || []).map(escapeHtml).join(", ");
      const meta = [date, tags].filter(Boolean).join(" · ");
      return `<li>
        <a class="title" href="#/doc/${escapeHtml(m.id)}">${title}</a>
        <div class="meta">${escapeHtml(meta)}</div>
      </li>`;
    })
    .join("");
  const more = _recentCursor
    ? `<button class="more-btn" id="more">load more</button>`
    : "";
  root().innerHTML = `
    <div class="section-head">
      <h2>${heading}</h2>
      <span class="count">${_recentItems.length}${_recentCursor ? "+" : ""}</span>
    </div>
    <ul class="doc-list">${items}</ul>
    ${more}
  `;
  const moreBtn = document.getElementById("more");
  if (moreBtn) {
    moreBtn.onclick = async () => {
      moreBtn.disabled = true;
      moreBtn.textContent = "loading…";
      await loadRecentPage();
    };
  }
}

async function viewSearch(query) {
  if (!query) return viewRecent();
  showLoading(`searching for ${query}…`);
  let r;
  try {
    r = await api("/vault/search", {
      method: "POST",
      body: JSON.stringify({ q: query, limit: 30, mode: "any" }),
    });
  } catch (e) {
    if (e.message !== "unauthorized") showError("search failed: " + e.message);
    return;
  }
  if (!r.ok) {
    showError("search failed: HTTP " + r.status);
    return;
  }
  const data = await r.json();
  const results = data.results || [];

  // Dedupe by doc_id, keep best section per doc
  const seen = new Set();
  const docs = [];
  for (const x of results) {
    if (seen.has(x.doc_id)) continue;
    seen.add(x.doc_id);
    docs.push(x);
  }

  if (!docs.length) {
    root().innerHTML = `
      <div class="section-head">
        <h2>Search</h2>
        <span class="count">0 for ${escapeHtml(query)}</span>
      </div>
      <p class="muted">no matches for <em>${escapeHtml(query)}</em></p>`;
    return;
  }

  const items = docs
    .map((r) => {
      const path = (r.section_path || []);
      // Collapse consecutive duplicates in the path
      const collapsed = [];
      for (const p of path) if (!collapsed.length || collapsed[collapsed.length - 1] !== p) collapsed.push(p);
      const title = escapeHtml(collapsed[collapsed.length - 1] || "(untitled)");
      const crumb = collapsed.length > 1 ? collapsed.slice(0, -1).map(escapeHtml).join(" › ") : "";
      const snippet = snippetToSafeHtml(r.snippet);
      return `<li>
        ${crumb ? `<div class="crumb">${crumb}</div>` : ""}
        <a class="title" href="#/doc/${escapeHtml(r.doc_id)}">${title}</a>
        <div class="snippet">${snippet}</div>
      </li>`;
    })
    .join("");

  root().innerHTML = `
    <div class="section-head">
      <h2>Search</h2>
      <span class="count">${docs.length} result${docs.length === 1 ? "" : "s"} for ${escapeHtml(query)}</span>
    </div>
    <ul class="doc-list">${items}</ul>
  `;
}

// Resolve an ID (full or prefix) to a real doc, then render it
async function viewDoc(idOrPrefix) {
  showLoading("loading doc…");
  let id = idOrPrefix;
  // Full ULID is 26 chars; if shorter, look up by prefix
  if (id.length < 26) {
    let r;
    try {
      r = await api(`/vault?limit=500`);
    } catch (e) {
      if (e.message !== "unauthorized") showError("lookup failed: " + e.message);
      return;
    }
    if (!r.ok) {
      showError("lookup failed: HTTP " + r.status);
      return;
    }
    const data = await r.json();
    const matches = (data.items || []).filter((m) => m.id.startsWith(id.toUpperCase()));
    if (!matches.length) {
      showError(`no doc found with id prefix "${id}"`);
      return;
    }
    if (matches.length > 1) {
      showError(`prefix "${id}" matches ${matches.length} docs — be more specific`);
      return;
    }
    id = matches[0].id;
  }

  let r;
  try {
    r = await api(`/vault/${encodeURIComponent(id)}`);
  } catch (e) {
    if (e.message !== "unauthorized") showError("fetch failed: " + e.message);
    return;
  }
  if (!r.ok) {
    showError("fetch failed: HTTP " + r.status);
    return;
  }
  const doc = await r.json();
  renderDoc(doc);
}

function renderDoc(doc) {
  const title = escapeHtml(doc.title || "(untitled)");
  const date = fmtDate(doc.captured_at);
  const tags = (doc.tags || []).map(escapeHtml).join(", ");
  const source = doc.source
    ? `<a href="${escapeHtml(doc.source)}" target="_blank" rel="noopener noreferrer">source</a>`
    : "";
  const author = doc.extra && doc.extra.author ? escapeHtml(doc.extra.author) : "";
  const metaBits = [date, author, tags, source].filter(Boolean).join(" · ");

  let bodyHtml = "";
  try {
    bodyHtml = window.marked ? window.marked.parse(doc.body || "") : escapeHtml(doc.body || "");
  } catch (e) {
    bodyHtml = `<pre>${escapeHtml(doc.body || "")}</pre>`;
  }

  const isEmail = (doc.source || "").startsWith("email://");
  const deleteHint = isEmail
    ? "delete this doc and feed it back as a SKIP signal for the classifier"
    : "delete this doc";

  root().innerHTML = `
    <article class="doc">
      <div class="doc-toolbar">
        <button id="doc-delete" class="doc-delete" title="${escapeHtml(deleteHint)}">delete</button>
      </div>
      <h1>${title}</h1>
      <div class="doc-meta">${metaBits}</div>
    </article>
  `;
  showBody(doc.id, bodyHtml);

  document.getElementById("doc-delete").addEventListener("click", async () => {
    const confirmMsg = isEmail
      ? `Delete "${doc.title || doc.id}" and tell the classifier to skip future ones like it?`
      : `Delete "${doc.title || doc.id}"?`;
    if (!confirm(confirmMsg)) return;
    const r = await api(`/vault/${encodeURIComponent(doc.id)}`, { method: "DELETE" });
    if (!r.ok && r.status !== 204) {
      showError("delete failed: HTTP " + r.status);
      return;
    }
    location.hash = "#/";
  });
}

// The text of a doc comes from mails and web pages. In a sandbox without
// `allow-scripts` nothing in it can run, so it can't reach the stored key.
// `allow-same-origin` only lets this page look in, to fit the height, follow
// in-page links and fill in the images.
//
// The text is written into the frame's empty document instead of `srcdoc`, so
// all of that starts at once. With `srcdoc` it waited for the frame's `load`,
// which comes only after every remote image in a mail has arrived.
function showBody(docId, html) {
  const frame = document.createElement("iframe");
  frame.className = "doc-frame";
  frame.title = "Document text";
  frame.setAttribute("sandbox", "allow-same-origin allow-popups allow-popups-to-escape-sandbox");
  document.querySelector("article.doc").appendChild(frame);
  const inside = frame.contentDocument;
  inside.open();
  inside.write(`<!DOCTYPE html><html><head><base target="_blank">
    <link rel="stylesheet" href="/ui/static/app.css"></head>
    <body class="framed"><div class="doc-body">${html}</div></body></html>`);
  inside.close();
  const fit = () => { frame.style.height = inside.documentElement.offsetHeight + "px"; };
  fit();
  new ResizeObserver(fit).observe(inside.documentElement);
  inside.addEventListener("click", (e) => followInPageLink(e, inside));
  // Embedded images use doc-relative links (./{id-slug}/photo.jpg) that the
  // browser can't fetch directly — the asset route needs a Bearer key. Pull
  // each one as an authed blob and swap in an object URL.
  hydrateDocImages(docId, inside);
}

// A link to #section or a footnote scrolls to its target. Left alone, it
// would open the vault page in a new tab, as every other link opens a new tab
// through <base target="_blank">.
function followInPageLink(e, inside) {
  const a = e.target.closest && e.target.closest('a[href^="#"]');
  if (!a) return;
  e.preventDefault();
  let id = a.getAttribute("href").slice(1);
  try { id = decodeURIComponent(id); } catch (_) { /* keep it as written */ }
  const target = id && (inside.getElementById(id) || inside.getElementsByName(id)[0]);
  if (target) target.scrollIntoView();
}

// Fetch embedded doc images through the authed asset route and swap each
// <img> src for an object URL. Links are doc-relative: `./{stem}/{file}`
// or `{stem}/{file}` — we only need the trailing `{file}` for the API path
// (GET /vault/{id}/assets/{filename}).
async function hydrateDocImages(docId, within) {
  const imgs = Array.from(within.querySelectorAll(".doc-body img"));
  for (const img of imgs) {
    const raw = img.getAttribute("src") || "";
    // Leave absolute/data URLs alone — only rewrite our relative asset links.
    if (/^(https?:|data:|blob:)/i.test(raw)) continue;
    const filename = raw.split("/").filter(Boolean).pop();
    if (!filename) continue;
    try {
      const r = await api(`/vault/${encodeURIComponent(docId)}/assets/${encodeURIComponent(filename)}`);
      if (!r.ok) { img.alt = `image unavailable (${r.status})`; continue; }
      const blob = await r.blob();
      img.src = URL.createObjectURL(blob);
      img.style.maxWidth = "100%";
    } catch (e) {
      // The key was refused and the form is up; more requests would only
      // replace it with one that doesn't say why.
      if (e.message === "unauthorized") return;
      img.alt = "image failed to load";
    }
  }
}

// ── router ─────────────────────────────────────────────────────────

function highlightTab(name) {
  document.querySelectorAll(".tabs a").forEach((a) => {
    a.classList.toggle("active", a.dataset.tab === name);
  });
}

function dispatch() {
  const h = location.hash || "#/";
  if (h.startsWith("#/search")) {
    const qs = new URLSearchParams(h.split("?")[1] || "");
    const q = qs.get("q") || "";
    document.getElementById("q").value = q;
    highlightTab(null);
    viewSearch(q);
  } else if (h.startsWith("#/doc/")) {
    document.getElementById("q").value = "";
    highlightTab(null);
    viewDoc(decodeURIComponent(h.slice(6)));
  } else if (h.startsWith("#/added")) {
    document.getElementById("q").value = "";
    highlightTab("added");
    viewRecent("captured");
  } else {
    document.getElementById("q").value = "";
    highlightTab("updated");
    viewRecent("updated");
  }
}

addEventListener("hashchange", dispatch);

addEventListener("DOMContentLoaded", () => {
  document.getElementById("searchForm").addEventListener("submit", (e) => {
    e.preventDefault();
    const q = document.getElementById("q").value.trim();
    if (q) location.hash = "#/search?q=" + encodeURIComponent(q);
    else location.hash = "#/";
  });
  document.getElementById("logout").onclick = () => {
    if (confirm("Forget the saved API key?")) {
      localStorage.removeItem(KEY_STORAGE);
      location.reload();
    }
  };
  dispatch();
});
