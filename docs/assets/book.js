// Hidden Information · Gnomon Static Book UX (KaTeX, Theme/Font, Sidebar, Client Search, Copy Code)
(function () {
  const htmlEl = document.documentElement;
  // Private browsing and a downloaded reader may have no storage at all.
  const prefs = {
    get(key) { try { return localStorage.getItem(key); } catch { return null; } },
    set(key, val) { try { localStorage.setItem(key, val); } catch {} }
  };
  const savedTheme = prefs.get("hi-theme");
  const savedFont = prefs.get("hi-font");
  if (savedTheme) htmlEl.setAttribute("data-theme", savedTheme);
  if (savedFont) htmlEl.setAttribute("data-font", savedFont);

  document.addEventListener("DOMContentLoaded", function () {
    // Old bookmarks may now belong to a different volume. The offline
    // reader handles these anchors in its iframe navigation instead.
    function followBookmark() {
      const a = document.getElementById(location.hash.slice(1));
      if (a?.matches("a.moved-heading") && location.protocol !== "about:") {
        location.replace(a.href);
      }
    }
    window.addEventListener("hashchange", followBookmark);
    followBookmark();
    // The Markdown parser has already located every equation. Scanning the
    // entire page again would turn currency and code samples into math.
    if (window.katex) {
      for (const node of document.querySelectorAll(".math-inline, .math-block, .math-display")) {
        const displayMode = !node.classList.contains("math-inline");
        const n = displayMode ? 2 : 1;
        // A closing comma or period belongs on the same line as the last
        // term. TeX can keep them together when the inline formula wraps.
        let tex = node.textContent.slice(n, -n);
        const after = node.nextSibling;
        if (!displayMode && after?.nodeType === Node.TEXT_NODE) {
          const punctuation = after.data.match(/^[.,;:?!]+(?=\s|$)/);
          if (punctuation) {
            tex += "\\text{" + punctuation[0] + "}";
            after.deleteData(0, punctuation[0].length);
          }
        }
        katex.render(tex, node, {
          displayMode, throwOnError: false, strict: false
        });
      }
    }

    // 2. Theme & Font toggles
    const themeBtn = document.getElementById("theme-toggle");
    if (themeBtn) {
      themeBtn.addEventListener("click", function () {
        const nxt = htmlEl.getAttribute("data-theme") === "dark" ? "light" : "dark";
        htmlEl.setAttribute("data-theme", nxt);
        prefs.set("hi-theme", nxt);
      });
    }
    const fontBtn = document.getElementById("font-toggle");
    if (fontBtn) {
      fontBtn.addEventListener("click", function () {
        const nxt = htmlEl.getAttribute("data-font") === "sans" ? "serif" : "sans";
        htmlEl.setAttribute("data-font", nxt);
        prefs.set("hi-font", nxt);
      });
    }

    // If a comparison is wider than the text column, offer both ways to
    // read it. One row at a time is the default only when columns won't fit.
    const wrappers = [...document.querySelectorAll(".table-wrap")];
    const prepared = new WeakMap();
    function sizeTable(wrap, force) {
      const width = wrap.clientWidth;
      if (!width) return;
      const table = wrap.querySelector("table");
      let state = prepared.get(wrap);
      if (!force && state?.width === width) return;
      table.classList.remove("row-view", "tight-table");
      if (table.scrollWidth > width + 1) table.classList.add("tight-table");
      const needsRows = table.scrollWidth > width + 1;
      if (!state && !needsRows) return;
      if (!state) {
        const th = [...table.tHead.rows[0].cells];
        for (const row of table.tBodies[0].rows) {
          for (const cell of row.cells) {
            const key = document.createElement("span");
            key.className = "column-label";
            key.setAttribute("aria-hidden", "true");
            key.innerHTML = th[cell.cellIndex].innerHTML;
            const val = document.createElement("span");
            val.className = "column-value";
            val.append(...cell.childNodes);
            cell.replaceChildren(key, val);
          }
        }
        const choice = document.createElement("button");
        choice.type = "button";
        choice.className = "table-choice";
        // Keep the toggle outside the scrollable element so it cannot be lost.
        wrap.before(choice);
        state = { row: true, choice, width };
        prepared.set(wrap, state);
        choice.addEventListener("click", () => {
          state.row = !state.row;
          wrap.scrollLeft = 0;
          sizeTable(wrap, true);
        });
      }
      state.width = width;
      state.choice.hidden = !needsRows;
      table.classList.toggle("row-view", needsRows && state.row);
      state.choice.textContent = state.row ? "Compare columns" : "Read one row at a time";
      if (needsRows && !state.row) wrap.tabIndex = 0;
      else wrap.removeAttribute("tabindex");
    }
    function reflow() { for (const wrap of wrappers) sizeTable(wrap, true); }
    if (wrappers.length && window.ResizeObserver) {
      const sizing = new ResizeObserver(changes => {
        for (const change of changes) sizeTable(change.target, false);
      });
      for (const wrap of wrappers) sizing.observe(wrap);
      document.fonts.ready.then(reflow);
      document.fonts.addEventListener("loadingdone", reflow);
      document.getElementById("font-toggle")?.addEventListener("click", () => requestAnimationFrame(reflow));
    }

    // 3. Sidebar toggle (and auto-close on outside click on mobile)
    const menuBtn = document.getElementById("menu-toggle");
    const sidebar = document.getElementById("sidebar");
    if (menuBtn && sidebar && menuBtn.tagName === "BUTTON") {
      menuBtn.addEventListener("click", function (ev) {
        ev.stopPropagation();
        if (window.innerWidth <= 920) {
          sidebar.classList.toggle("open");
        } else {
          sidebar.classList.toggle("collapsed");
        }
      });
      document.addEventListener("click", function (ev) {
        if (window.innerWidth <= 920 && sidebar.classList.contains("open") && !sidebar.contains(ev.target)) {
          sidebar.classList.remove("open");
        }
      });
    }

    // 4. Instant client-side search
    const searchInput = document.getElementById("search-input");
    const searchBox = document.getElementById("search-results");
    let indexCache = null;

    async function loadIndex() {
      if (indexCache) return indexCache;
      if (window.localBookIndex) return window.localBookIndex;
      if (location.protocol === "file:") {
        return new Promise(resolve => {
          const script = document.createElement("script");
          script.src = "assets/local-index.js";
          script.onload = () => { indexCache = window.localBookIndex; resolve(indexCache); };
          script.onerror = () => resolve([]);
          document.head.appendChild(script);
        });
      }
      try {
        const resp = await fetch("search-index.json");
        indexCache = await resp.json();
      } catch (e) {
        indexCache = [];
      }
      return indexCache;
    }

    if (searchInput && searchBox) {
      searchInput.addEventListener("keydown", ev => {
        if (!searchBox.hidden && (ev.key === "Enter" || ev.key === "ArrowDown")) {
          const hit = searchBox.querySelector(".search-item[href]");
          if (hit) {
            ev.preventDefault();
            if (ev.key === "Enter") hit.click();
            else hit.focus();
          }
        }
      });
      searchBox.addEventListener("click", ev => {
        if (ev.target.closest("a")) searchBox.hidden = true;
      });
      searchInput.addEventListener("input", async function () {
        const q = searchInput.value.trim().toLowerCase();
        if (q.length < 2) {
          searchBox.hidden = true;
          searchBox.innerHTML = "";
          return;
        }
        const docs = await loadIndex();
        if (searchInput.value.trim().toLowerCase() !== q) return;
        const terms = q.split(/\s+/).filter(Boolean);
        const hits = [];
        for (const d of docs) {
          const hay = ([d.title, d.subtitle, d.text, ...(d.aliases || [])].join(" ")).toLowerCase();
          if (terms.every(t => hay.includes(t))) {
            const pos = d.text.toLowerCase().indexOf(terms[0]);
            const start = Math.max(0, pos - 45);
            const snip = (start > 0 ? "…" : "") + d.text.slice(start, start + 130) + "…";
            const title = d.title.toLowerCase();
            const alias = (d.aliases || []).some(name => name.toLowerCase() === q);
            const priority = title.startsWith(q + " ·") || alias ? 2 : title.includes(q) ? 1 : 0;
            hits.push({ d, snip, priority });
          }
        }
        hits.sort((a,b) => b.priority - a.priority);
        if (hits.length === 0) {
          searchBox.innerHTML = '<div class="search-item"><span class="search-item-snip">No matching sections found.</span></div>';
        } else {
          searchBox.replaceChildren(...hits.slice(0, 10).map(h => {
            const a = document.createElement("a");
            a.href = h.d.slug;
            a.className = "search-item";
            for (const [cls,value] of [["title",h.d.title],["snip",h.snip]]) {
              const el = document.createElement("div");
              el.className = "search-item-" + cls;
              el.textContent = value;
              a.append(el);
            }
            return a;
          }));
        }
        searchBox.hidden = false;
      });

      document.addEventListener("click", function (ev) {
        if (!searchBox.contains(ev.target) && ev.target !== searchInput) {
          searchBox.hidden = true;
        }
      });

      document.addEventListener("keydown", function (ev) {
        if (ev.key === "/" && document.activeElement !== searchInput && document.activeElement.tagName !== "INPUT") {
          ev.preventDefault();
          searchInput.focus();
        } else if (ev.key === "Escape") {
          searchBox.hidden = true;
          searchInput.blur();
        }
      });
    }
  });

  // Include proof and solution text in print, leaving raw data collapsed.
  let drawers = [];
  window.addEventListener("beforeprint", () => {
    drawers = [...document.querySelectorAll(".proof-drawer:not([open]), .solution-drawer:not([open])")];
    for (const node of drawers) node.open = true;
  });
  window.addEventListener("afterprint", () => {
    for (const node of drawers) node.open = false;
    drawers = [];
  });

  window.copyCode = function (btn) {
    const code = btn.closest(".code-wrap").querySelector("code").innerText;
    navigator.clipboard.writeText(code).then(function () {
      const old = btn.innerText;
      btn.innerText = "Copied!";
      setTimeout(function () { btn.innerText = old; }, 1400);
    });
  };
})();
