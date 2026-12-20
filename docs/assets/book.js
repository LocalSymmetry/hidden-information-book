// Hidden Information — Gnomon Static Book UX (KaTeX, Theme/Font, Sidebar, Client Search, Copy Code)
(function () {
  const htmlEl = document.documentElement;
  const savedTheme = localStorage.getItem("hi-theme");
  const savedFont = localStorage.getItem("hi-font");
  if (savedTheme) htmlEl.setAttribute("data-theme", savedTheme);
  if (savedFont) htmlEl.setAttribute("data-font", savedFont);

  document.addEventListener("DOMContentLoaded", function () {
    // 1. Render KaTeX safely
    if (typeof renderMathInElement === "function") {
      renderMathInElement(document.body, {
        ignoredClasses: ["book-figure", "experiment"],
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "$", right: "$", display: false }
        ],
        throwOnError: false,
        strict: false
      });
    }

    // 2. Theme & Font toggles
    const themeBtn = document.getElementById("theme-toggle");
    if (themeBtn) {
      themeBtn.addEventListener("click", function () {
        const nxt = htmlEl.getAttribute("data-theme") === "dark" ? "light" : "dark";
        htmlEl.setAttribute("data-theme", nxt);
        localStorage.setItem("hi-theme", nxt);
      });
    }
    const fontBtn = document.getElementById("font-toggle");
    if (fontBtn) {
      fontBtn.addEventListener("click", function () {
        const nxt = htmlEl.getAttribute("data-font") === "sans" ? "serif" : "sans";
        htmlEl.setAttribute("data-font", nxt);
        localStorage.setItem("hi-font", nxt);
      });
    }

    // 3. Sidebar toggle (and auto-close on outside click on mobile)
    const menuBtn = document.getElementById("menu-toggle");
    const sidebar = document.getElementById("sidebar");
    if (menuBtn && sidebar) {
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
      searchInput.addEventListener("input", async function () {
        const q = searchInput.value.trim().toLowerCase();
        if (q.length < 2) {
          searchBox.hidden = true;
          searchBox.innerHTML = "";
          return;
        }
        const docs = await loadIndex();
        const terms = q.split(/\s+/).filter(Boolean);
        const hits = [];
        for (const d of docs) {
          const hay = (d.title + " " + d.subtitle + " " + d.text).toLowerCase();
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

  window.copyCode = function (btn) {
    const code = btn.closest(".code-wrap").querySelector("code").innerText;
    navigator.clipboard.writeText(code).then(function () {
      const old = btn.innerText;
      btn.innerText = "Copied!";
      setTimeout(function () { btn.innerText = old; }, 1400);
    });
  };
})();
