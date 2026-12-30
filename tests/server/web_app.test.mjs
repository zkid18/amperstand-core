// Runs app.js against a page made of just enough DOM. Started by test_web.py.
import assert from "node:assert";
import fs from "node:fs";
import vm from "node:vm";

const code = fs.readFileSync(process.argv[2], "utf-8");

function open({ stored = null, goodKey = "good", hash = "#/", doc = null } = {}) {
  const els = {};
  const el = (name) => (els[name] ??= {
    name, innerHTML: "", value: "", style: {}, dataset: {}, attrs: {}, handlers: {}, children: [],
    classList: { toggle() {} },
    addEventListener(type, fn) { this.handlers[type] = fn; },
    setAttribute(k, v) { this.attrs[k] = v; },
    appendChild(c) { this.children.push(c); },
  });
  const page = { els, calls: [], reloads: 0, prompts: 0, store: { ...(stored && { amperstand_api_key: stored }) } };
  const on = {};
  const ctx = vm.createContext({
    console, URLSearchParams, encodeURIComponent, decodeURIComponent,
    addEventListener: (type, fn) => { on[type] = fn; },
    location: { hash, reload: () => { page.reloads++; } },
    localStorage: {
      getItem: (k) => page.store[k] ?? null,
      setItem: (k, v) => { page.store[k] = v; },
      removeItem: (k) => { delete page.store[k]; },
    },
    document: {
      getElementById: el, querySelector: el, querySelectorAll: () => [],
      createElement: (tag) => (page.created = el(`new ${tag}`)),
    },
    fetch: async (path, opts) => {
      page.calls.push(path);
      const ok = opts.headers.Authorization === `Bearer ${goodKey}`;
      return { ok, status: ok ? 200 : 401, json: async () => doc ?? { items: [] } };
    },
  });
  ctx.window = { prompt: () => { page.prompts++; return null; }, marked: { parse: (s) => s } };
  vm.runInContext(code, ctx);
  on.DOMContentLoaded();
  page.root = el("root");
  page.settle = () => new Promise((r) => setTimeout(r, 5));
  page.enter = async (key) => {
    el("keyInput").value = key;
    el("keyForm").handlers.submit({ preventDefault() {} });
    await page.settle();
  };
  return page;
}

// Without a key: asks in the page and doesn't bother the server.
let p = open();
await p.settle();
assert.match(p.root.innerHTML, /id="keyForm"/);
assert.doesNotMatch(p.root.innerHTML, /class="error"/);
assert.deepEqual([p.calls.length, p.prompts, p.reloads], [0, 0, 0]);

// A wrong key: says so once, forgets it, and doesn't reload.
await p.enter("some-password");
assert.match(p.root.innerHTML, /refused this key/);
assert.equal(p.store.amperstand_api_key, undefined);
assert.deepEqual([p.calls.length, p.reloads], [1, 0]);

// A key that can't be sent in a header gets the same answer.
await p.enter("“good”");
assert.match(p.root.innerHTML, /refused this key/);
assert.equal(p.calls.length, 1);

// The right one, with a stray space from pasting, opens the page.
await p.enter(" good ");
assert.equal(p.store.amperstand_api_key, "good");
assert.doesNotMatch(p.root.innerHTML, /keyForm/);

// A saved doc goes into a frame where scripts can't run, never into the page.
p = open({ stored: "good", hash: "#/doc/01KAAAAAAAAAAAAAAAAAAAAAAA", doc: { id: "01KAAAAAAAAAAAAAAAAAAAAAAA", title: "T", body: "<img src=x onerror=alert(1)>" } });
await p.settle();
assert.doesNotMatch(p.root.innerHTML, /onerror/);
assert.match(p.created.srcdoc, /onerror/);
assert.ok(!p.created.attrs.sandbox.includes("allow-scripts"));
assert.equal(p.els["article.doc"].children[0], p.created);
