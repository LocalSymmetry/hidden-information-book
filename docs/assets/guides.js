// The links and complete guides work without JavaScript. Enhance just the first
// occurrence of each term in prose, leaving equations, proofs and examples alone.
(() => {
  "use strict";
  const norm = s => s.toLowerCase().replace(/[–‑−-]/g, " ").trim();
  const matches = link => [link.textContent, ...link.dataset.aliases.split("|")].filter(Boolean);

  function directory(filter) {
    filter.hidden = false;
    const input = filter.querySelector("input");
    const status = filter.querySelector("[role=status]");
    const rows = Array.from(document.querySelectorAll(".guide-row"));
    function update() {
      const query = norm(input.value).replace(/^(chapter|ch\.?)\s+/, "");
      let chapters = 0, count = 0;
      for (const row of rows) {
        const all = row.id === "chapter-" + Number(query) || norm(row.querySelector("h2").textContent).includes(query);
        let visible = 0;
        for (const link of row.querySelectorAll(".word-list a")) {
          link.hidden = !all && !matches(link).some(t => norm(t).includes(query));
          if (!link.hidden) visible++;
        }
        row.hidden = visible === 0;
        if (visible) chapters++;
        count += visible;
      }
      status.textContent = count ?
        count + (count === 1 ? " entry in " : " entries in ") + chapters + (chapters === 1 ? " chapter" : " chapters") :
        "No match. Try a shorter term or a chapter number.";
    }
    input.addEventListener("input", update);
    update();
  }

  function markFirstUses(body, links) {
    const walker = document.createTreeWalker(body, NodeFilter.SHOW_TEXT);
    const nodes = [];
    while (walker.nextNode()) {
      const node = walker.currentNode;
      const el = node.parentElement;
      if (el.closest("p,li") && !el.closest("a,details,figure,code,.math-inline,.math-display,.katex,table")) {
        nodes.push(node);
      }
    }
    for (const link of links) {
      const names = matches(link).map(name => name.replace(/[.*+?^$\\{}()|[\]]/g, "\\$&"));
      const re = new RegExp("\\b(" + names.join("|") + ")\\b", "i");
      for (let i = 0; i < nodes.length; i++) {
        const node = nodes[i];
        const match = node.data.match(re);
        if (!match) continue;
        const after = node.splitText(match.index);
        const rest = after.splitText(match[0].length);
        nodes.splice(i+1, 0, rest);
        const a = link.cloneNode(false);
        a.className = "term-link";
        a.textContent = match[0];
        a.title = "Glossary · " + link.textContent;
        after.replaceWith(a);
        break;
      }
    }
  }

  function enableLookups(nav) {
    const body = document.querySelector(".chapter-text");
    const fullGuide = document.querySelector(".chapter-glossary .full-guide");
    if (!fullGuide) return;
    const links = Array.from(nav.querySelectorAll("[data-lookup]"));
    const canShowDialog = window.HTMLDialogElement && HTMLDialogElement.prototype.showModal;
    if (canShowDialog) for (const link of links) link.setAttribute("aria-haspopup", "dialog");
    markFirstUses(body, links);
    if (!canShowDialog) return;
    const dlg = document.createElement("dialog");
    dlg.className = "lookup";
    dlg.setAttribute("aria-labelledby", "lookup-heading");
    dlg.innerHTML = '<div class="lookup-bar"><a>Full guide →</a>' +
      '<button type="button" autofocus>Back to reading ×</button></div><div class="lookup-body"></div>';
    document.body.append(dlg);
    const close = dlg.querySelector("button");
    const container = dlg.querySelector(".lookup-body");
    close.addEventListener("click", () => dlg.close());
    dlg.addEventListener("click", ev => {
      const link = ev.target.closest("a[href]");
      if (ev.target === dlg || (link && link.target !== "_blank" && !ev.ctrlKey && !ev.metaKey && !ev.shiftKey)) {
        dlg.close();
      }
    });
    dlg.addEventListener("close", () => {
      if (!dlg.open) container.replaceChildren();
    });
    document.addEventListener("click", event => {
      const a = event.target.closest("a[data-lookup]");
      if (!a || event.defaultPrevented || event.button || event.metaKey || event.altKey || event.ctrlKey || event.shiftKey) return;
      const source = document.getElementById(a.hash.slice(1));
      if (!source) return;
      // Reuse the typeset entry without changing its open state or fetching a second page.
      const entry = source.cloneNode(true);
      entry.removeAttribute("id");
      entry.removeAttribute("tabindex");
      entry.querySelector("h3").id = "lookup-heading";
      const example = entry.querySelector(".term-example");
      example.querySelector("summary").remove();
      example.replaceWith(...example.childNodes);
      entry.querySelector(".word-body > div").prepend(entry.querySelector("p"));
      container.replaceChildren(entry);
      dlg.querySelector(".lookup-bar a").href = fullGuide.getAttribute("href") + "#" + a.dataset.lookup;
      dlg.showModal();
      container.scrollTop = 0;
      event.preventDefault();
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    const filter = document.querySelector(".word-filter");
    if (filter) directory(filter);
    const nav = document.querySelector(".guide-nav");
    if (nav) enableLookups(nav);
    // Print the complete examples and solutions, preserving the reader's place.
    let closed = [];
    window.addEventListener("beforeprint", () => {
      closed = Array.from(document.querySelectorAll(".term-example:not([open]), .guide-check details:not([open])"));
      for (const item of closed) item.open = true;
    });
    window.addEventListener("afterprint", () => {
      for (const item of closed) item.open = false;
    });
  });
})();
