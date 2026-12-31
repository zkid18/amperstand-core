// Runs app.js against a page made of just enough DOM. Started by test_web.py.
import assert from "node:assert";
import fs from "node:fs";
import vm from "node:vm";

const code = fs.readFileSync(process.argv[2], "utf-8");

// The document inside the doc frame: records what was written, its listeners
// and the images the page asks for.
function frameDocument(imgSrcs) {
  const imgs = imgSrcs.map((src) => ({ src, alt: "", style: {}, getAttribute: () => src }));
  const anchors = {};
  return {
    written: "", opened: 0, closed: 0, handlers: {}, imgs, anchors,
    documentElement: { offsetHeight: 1234 },
    open() { this.opened++; this.written = ""; },
    write(s) { this.written += s; },
    close() { this.closed++; },
    addEventListener(type, fn) { this.handlers[type] = fn; },
    querySelectorAll: (sel) => (sel === ".doc-body img" ? imgs : []),
    getElementById: (id) => anchors[id] ?? null,
    getElementsByName: () => [],
  };
}

// respond(path, opts, key) may return a response object, or throw to act as
// a network failure. By default only `goodKey` is let in.
function open({ stored = null, goodKey = "good", hash = "#/", doc = null, imgs = [], respond = null } = {}) {
  const els = {};
  const el = (name) => (els[name] ??= {
    name, innerHTML: "", value: "", style: {}, dataset: {}, attrs: {}, handlers: {}, children: [],
    classList: { toggle() {} },
    addEventListener(type, fn) { this.handlers[type] = fn; },
    setAttribute(k, v) { this.attrs[k] = v; },
    appendChild(c) { this.children.push(c); },
  });
  const page = { els, calls: [], reloads: 0, prompts: 0, observed: [], store: { ...(stored && { amperstand_api_key: stored }) } };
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
      createElement: (tag) => {
        page.created = el(`new ${tag}`);
        page.created.contentDocument = page.frameDoc = frameDocument(imgs);
        return page.created;
      },
    },
    ResizeObserver: class { observe(t) { page.observed.push(t); } },
    URL: { createObjectURL: () => "blob:test" },
    fetch: async (path, opts) => {
      page.calls.push(path);
      const key = opts.headers.Authorization.slice("Bearer ".length);
      if (respond) return respond(path, opts, key);
      const ok = key === goodKey;
      return { ok, status: ok ? 200 : 401, json: async () => doc ?? { items: [] }, blob: async () => ({}) };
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

const DOC_ID = "01KAAAAAAAAAAAAAAAAAAAAAAA";
const docHash = `#/doc/${DOC_ID}`;
const evilDoc = { id: DOC_ID, title: "T", body: "<img src=x onerror=alert(1)>" };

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

// A key that can't be sent in a header: never sent, and the page says why.
await p.enter("“good”");
assert.match(p.root.innerHTML, /can&#39;t be sent/);
assert.doesNotMatch(p.root.innerHTML, /refused/);
assert.equal(p.store.amperstand_api_key, undefined);
assert.equal(p.calls.length, 1);

// The right one, with a stray space from pasting, opens the page.
await p.enter(" good ");
assert.equal(p.store.amperstand_api_key, "good");
assert.doesNotMatch(p.root.innerHTML, /keyForm/);

// A server error is shown as one, and the key is kept.
p = open({ stored: "good", respond: () => ({ ok: false, status: 502 }) });
await p.settle();
assert.match(p.root.innerHTML, /HTTP 502/);
assert.doesNotMatch(p.root.innerHTML, /keyForm/);
assert.equal(p.store.amperstand_api_key, "good");

// So is a server that can't be reached.
p = open({ stored: "good", respond: () => { throw new TypeError("Failed to fetch"); } });
await p.settle();
assert.match(p.root.innerHTML, /Failed to fetch/);
assert.doesNotMatch(p.root.innerHTML, /keyForm/);
assert.equal(p.store.amperstand_api_key, "good");

// A saved doc is written into a frame where scripts can't run, never into the
// page. The height is set and the images are filled in at once, without
// waiting for the frame to finish loading.
p = open({ stored: "good", hash: docHash, doc: evilDoc, imgs: ["./stem/photo.png", "https://example.com/a.png"] });
await p.settle();
assert.doesNotMatch(p.root.innerHTML, /onerror/);
assert.match(p.frameDoc.written, /onerror/);
assert.deepEqual([p.frameDoc.opened, p.frameDoc.closed], [1, 1]);
assert.ok(!p.created.attrs.sandbox.includes("allow-scripts"));
assert.equal(p.created.srcdoc, undefined);
assert.equal(p.els["article.doc"].children[0], p.created);
assert.equal(p.created.style.height, "1234px");
assert.equal(p.observed[0], p.frameDoc.documentElement);
assert.equal(p.frameDoc.imgs[0].src, "blob:test");
assert.equal(p.frameDoc.imgs[1].src, "https://example.com/a.png");
assert.ok(p.calls.includes(`/vault/${DOC_ID}/assets/photo.png`));

// A link to #section scrolls to it; other links are left to the browser.
let scrolled = 0, prevented = 0;
p.frameDoc.anchors.sec2 = { scrollIntoView() { scrolled++; } };
const click = (href) => p.frameDoc.handlers.click({
  target: { closest: (sel) => (sel === 'a[href^="#"]' && href.startsWith("#") ? { getAttribute: () => href } : null) },
  preventDefault() { prevented++; },
});
click("#sec2");
assert.deepEqual([scrolled, prevented], [1, 1]);
click("https://example.com/");
assert.deepEqual([scrolled, prevented], [1, 1]);

// If the key is refused while the images load, the form says why and stays.
p = open({
  stored: "good", hash: docHash, doc: evilDoc, imgs: ["./stem/a.png", "./stem/b.png"],
  respond: (path) => (path.includes("/assets/")
    ? { ok: false, status: 401 }
    : { ok: true, status: 200, json: async () => evilDoc }),
});
await p.settle();
assert.match(p.root.innerHTML, /refused this key/);
assert.equal(p.calls.filter((c) => c.includes("/assets/")).length, 1);
