// Chapter 18 works with the recorded factors and knots, including offline.
(() => {
  "use strict";
  const fmt = (x, places = 6) => (x >= 0 ? "+" : "") + x.toFixed(places).replace("-", "−");
  const pct = x => (100 * x).toFixed(2) + "%";

  for (const root of document.querySelectorAll('[data-visual="writes"]')) {
    const grid = root.querySelector(".lw-grid");
    const buttons = [...grid.querySelectorAll("button")];
    const values = buttons.map(b => JSON.parse(b.dataset.pulse));
    const measure = root.querySelector("select");
    const result = root.querySelector(".lw-readout");
    const displays = [...root.querySelectorAll(".lw-total")];
    let current = 17, terms, totals;

    function read(index) {
      buttons[current].setAttribute("aria-pressed", "false");
      buttons[current].tabIndex = -1;
      current = index;
      const target = buttons[current];
      target.setAttribute("aria-pressed", "true");
      target.tabIndex = 0;
      const pass = Math.floor(index / 18);
      const [name, , product, caption, sum] = result.children;
      name.textContent = target.dataset.label;
      const v = values[index];
      product.textContent = fmt(v[0]) + " × " + fmt(v[1 + Number(measure.value)]) + " = " + fmt(terms[index]);
      caption.textContent = "All positions on pass " + (pass + 1);
      sum.textContent = fmt(totals[pass]);
    }

    function show(k, index) {
      measure.value = k;
      terms = values.map(d => d[0] * d[1 + Number(k)]);
      totals = displays.map((display, pass) => {
        const row = terms.slice(18 * pass, 18 * pass + 18);
        const peak = Math.max(...row.map(Math.abs));
        row.forEach((term, t) => {
          const b = buttons[pass * 18 + t];
          b.dataset.level = peak ? Math.round(8 * Math.sqrt(Math.abs(term) / peak)) : 0;
          b.dataset.ink = term > 0 ? "plus" : term < 0 ? "minus" : "zero";
          b.textContent = term > 0 ? "+" : term < 0 ? "−" : "·";
          b.setAttribute("aria-label", b.dataset.label + ", contribution " + fmt(term, 7));
        });
        const total = row.reduce((a, b) => a + b, 0);
        display.textContent = fmt(total, 5);
        return total;
      });
      read(index);
    }

    buttons.forEach((button, index) => {
      button.disabled = false;
      button.tabIndex = -1;
      button.addEventListener("click", () => read(index));
      button.addEventListener("keydown", e => {
        const transpose = getComputedStyle(grid).getPropertyValue("--transposed").trim() === "1";
        const x = transpose ? 18 : 1, y = transpose ? 1 : 18;
        const step = {ArrowLeft:-x, ArrowRight:x, ArrowUp:-y, ArrowDown:y}[e.key];
        if (!step && e.key !== "Home" && e.key !== "End") return;
        e.preventDefault();
        const next = e.key === "Home" ? 0 : e.key === "End" ? 71 : index + step;
        if (next < 0 || next > 71 || (Math.abs(step) === 1 && Math.floor(next/18) !== Math.floor(index/18))) return;
        read(next);
        buttons[next].focus();
      });
    });
    show(0, current);
    measure.addEventListener("change", () => show(measure.value, current));
    root.querySelector("label").hidden = false;
    root.querySelector(".lw-hint").hidden = false;
    root.querySelector(".lw-plain").hidden = true;
    let state;
    window.addEventListener("beforeprint", () => { state = [measure.value, current]; show(0, 17); });
    window.addEventListener("afterprint", () => { if (state) show(...state); });
  }

  for (const root of document.querySelectorAll('[data-visual="chord"]')) {
    const knots = JSON.parse(root.dataset.knots);
    const slider = root.querySelector("input");
    const marker = (sel, attrs) => {
      const el = root.querySelector(sel);
      for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
    };
    function show(index) {
      const row = knots[index];
      slider.value = index;
      const fraction = index === 0 ? "0" : index === 16 ? "1" : index === 8 ? "½" : index + "/16";
      slider.setAttribute("aria-valuetext", pct(row.s));
      for (const el of root.querySelectorAll("[data-knot]")) {
        const k = el.dataset.knot;
        el.textContent = k === "gain" ? row.gain.toFixed(6) + " nats" : k === "s" ? fraction : pct(row[k]);
      }
      marker(".lc-gap", {x1:row.x, x2:row.x, y1:row.y, y2:row.lower});
      marker(".lc-top", {cx:row.x, cy:row.y});
      marker(".lc-bottom", {x:row.x - 4.5, y:row.lower - 4.5});
    }
    root.querySelector("label").hidden = false;
    slider.addEventListener("input", () => show(slider.valueAsNumber));
    let last;
    window.addEventListener("beforeprint", () => { last = slider.valueAsNumber; show(8); });
    window.addEventListener("afterprint", () => { if (last !== undefined) show(last); });
    show(8);
  }
})();
