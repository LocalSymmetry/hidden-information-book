// Interactive figures for Hidden Information. See interactive_figures.py for the print edition.
(() => {
  "use strict";

  const fixed = (n, places) => (Math.abs(n) < 1e-12 ? 0 : n).toFixed(places).replace(/^-/, "−");
  const signed = (n, places) => (n > 1e-12 ? "+" : "") + fixed(n, places);
  const integer = n => n.toLocaleString("en-US");

  // The real range input and the drawing share endpoints. Readers can use either.
  function range(id, label, min, max, step, start, ticks, plot = "") {
    return `<div class="scrub">
      <label for="${id}">${label} <strong id="${id}-value" aria-hidden="true"></strong></label>
      <div class="scale">
        ${plot ? `<div class="plot ${id}-plot" aria-hidden="true">${plot}<i class="cursor"></i></div>` : ""}
        <input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${start}">
        <div class="ticks" aria-hidden="true">${ticks.map(t => `<span>${t}</span>`).join("")}</div>
      </div></div>`;
  }

  function mark(input, value, spoken = value) {
    const scale = input.closest(".scrub");
    scale.querySelector("strong").textContent = value;
    input.setAttribute("aria-valuetext", spoken);
    const fraction = (input.valueAsNumber - input.min) / (input.max - input.min);
    scale.style.setProperty("--at", `${100 * fraction}%`);
  }

  function choices(name, label, options, start) {
    return `<fieldset><legend>${label}</legend><div class="choices">${options.map(option =>
      `<label><input type="radio" name="${name}" value="${option}" ${option === start ? "checked" : ""}>
       <span>${option}</span></label>`).join("")}</div></fieldset>`;
  }

  // Commit a description when the reader releases the pointer. Keyboard changes
  // reach the same update through the native change event.
  function drag(surface, input, read) {
    function move(event) {
      const box = surface.getBoundingClientRect();
      input.value = read((event.clientX - box.left) / box.width, (event.clientY - box.top) / box.height);
      input.dispatchEvent(new Event("input", { bubbles: true }));
    }
    surface.addEventListener("pointerdown", event => {
      if (!event.isPrimary || event.button !== 0) return;
      surface.setPointerCapture(event.pointerId);
      input.focus({ preventScroll: true });
      move(event);
    });
    surface.addEventListener("pointermove", event => {
      if (surface.hasPointerCapture(event.pointerId)) move(event);
    });
    surface.addEventListener("lostpointercapture", () =>
      input.dispatchEvent(new Event("change", { bubbles: true })));
  }

  function jump(input, value) {
    input.value = value;
    input.dispatchEvent(new Event("change", { bubbles: true }));
  }

  // A fixed viewBox keeps text out of the drawing and SVG strokes at CSS-pixel width.
  function trace(fn, samples = 200) {
    const points = Array.from({ length: samples + 1 }, (_, i) => {
      const x = i / samples;
      return `${(600 * x).toFixed(2)},${(100 * (1 - fn(x))).toFixed(3)}`;
    });
    return points.join(" ");
  }

  function cycles(form, $) {
    form.innerHTML = `<p>Start with ten copies of <i>X</i>₂. Each square is one link. Tap a + to add a link.
      Which other cells must change to keep all four totals fixed?</p>
      <table class="matrix">
        <thead><tr><td></td><th scope="col"><i>b</i>₁ = 100</th><th scope="col"><i>b</i>₂ = 1</th><th scope="col">Total</th></tr></thead>
        <tbody>${[100, 1].map((a, i) => `<tr><th scope="row"><i>a</i>${i ? "₂" : "₁"} = ${a}</th>
          ${[0, 1].map(j => `<td><button type="button" data-move="${i === j ? 1 : -1}">
            <span class="units" aria-hidden="true">${"<i></i>".repeat(10)}</span><b></b>
          </button></td>`).join("")}<td>10</td></tr>`).join("")}
        <tr><th scope="row">Total</th><td>10</td><td>10</td><td>20</td></tr></tbody>
      </table>
      ${range("pairs", "Counts in each diagonal cell", 0, 10, 1, 0, ["10 X₂", "5 X₁ + 5 X₂", "10 X₁"])}
      <div class="answers">
        <div>Sum of <i>a<sub>i</sub></i> + <i>b<sub>j</sub></i><strong>2,020</strong></div>
        <div>Sum of <i>a<sub>i</sub></i> × <i>b<sub>j</sub></i><strong id="product"></strong></div>
      </div>`;
    const input = $("#pairs");
    const cells = form.querySelectorAll("[data-move]");
    for (const cell of cells) {
      cell.addEventListener("click", () => {
        if (cell.getAttribute("aria-disabled") !== "true") jump(input, input.valueAsNumber + Number(cell.dataset.move));
      });
    }
    return () => {
      const k = input.valueAsNumber;
      mark(input, k);
      cells.forEach((cell, index) => {
        const count = cell.dataset.move === "1" ? k : 10 - k;
        cell.setAttribute("aria-disabled", count === 10);
        cell.setAttribute("aria-label", `Row ${1 + (index >> 1)}, column ${1 + index % 2}, ${count} links. ${count === 10 ? "Full" : "Add one link"}`);
        cell.querySelector("b").textContent = count;
        cell.querySelectorAll("i").forEach((unit, i) => unit.classList.toggle("filled", i < count));
      });
      const product = integer(2000 + 9801 * k);
      $("#product").textContent = product;
      const move = k === 0 ? "All ten pairs are off the diagonal." :
        k === 10 ? "All ten pairs are on the diagonal." : `${k} ${k === 1 ? "pair is" : "pairs are"} on the diagonal.`;
      return [`<strong>${move}</strong> Moving a pair onto the diagonal replaces 100 + 100 by 10,000 + 1.
        The product sum rises by 9,801. Moving it back undoes the gain. The additive sum still counts each attribute ten times.`,
        `Diagonal counts ${k}, other counts ${10-k}. Margins 10. Additive sum 2,020. Product sum ${product}.`];
    };
  }

  function noise(form, $) {
    form.innerHTML = `<p>Drag the square around the circle. Its distance from the center stays at 0.01.
      With the gap at 0.001, can you make the error in <i>x</i>₂ vanish? Can you make it exceed 10?</p>
      <div class="noise-grid">
        <div class="dial-plane">
          <input class="visually-hidden" type="range" id="angle" aria-label="Noise angle in degrees" min="0" max="359" value="45">
          <svg class="noise-plane" aria-hidden="true" viewBox="-108 -108 216 216">
            <circle r="74" fill="var(--mist)" stroke="var(--slate)"/>
            <path d="M-80 0H80 M0 -80V80" stroke="var(--slate)"/>
            <path d="M-52.33 -52.33L52.33 52.33 M-52.33 52.33L52.33 -52.33" stroke="var(--slate)" stroke-dasharray="3 4"/>
            <text x="84" y="5">η₁</text><text x="0" y="-87" text-anchor="middle">η₂</text>
            <path id="legs" fill="none" stroke="var(--violet)" stroke-width="2"/>
            <line id="radius" stroke="var(--green)" stroke-width="2"/>
            <rect id="handle" width="13" height="13" fill="var(--yellow)" stroke="var(--ink)" stroke-width="1.5"/>
          </svg>
        </div>
        <div class="errors">
          <div class="components"><span>η₁ <b id="eta1"></b></span><span>η₂ <b id="eta2"></b></span></div>
          <div>Error in <i>x</i>₂ <strong id="difference"></strong>
            <small id="difference-law"></small></div>
          <div>Error in <i>x</i>₁ + <i>x</i>₂ <strong id="sum"></strong>
            <small id="sum-law"></small></div>
        </div>
      </div>
      <div class="jumps">
        <button type="button" data-angle="45">Equal errors</button>
        <button type="button" data-angle="135">Opposite errors</button>
      </div>
      ${choices("gap", "Sensor gap ε in the second row", ["0.1", "0.01", "0.001", "0"], "0.001")}
      <p class="note">Here 0.01 bounds the length of the whole error vector. The opening example used a standard deviation per reading.</p>`;
    const angle = $("#angle");
    drag($(".noise-plane"), angle, (x, y) => {
      const deg = Math.round(Math.atan2(.5 - y, x - .5) * 180 / Math.PI + 360) % 360;
      // Make exact cancellation and the worst case easy to reach with a fingertip.
      const diagonal = 90 * Math.floor(deg / 90) + 45;
      return Math.abs(deg - diagonal) <= 3 ? diagonal : deg;
    });
    for (const button of form.querySelectorAll("[data-angle]")) {
      button.addEventListener("click", () => jump(angle, button.dataset.angle));
    }
    return () => {
      const degrees = angle.valueAsNumber;
      const theta = degrees * Math.PI / 180;
      const x = Math.cos(theta), y = Math.sin(theta);
      const gap = Number(form.elements.gap.value);
      $("#legs").setAttribute("d", `M0 0H${74*x}V${-74*y}`);
      $("#radius").setAttribute("x2", 74*x);
      $("#radius").setAttribute("y2", -74*y);
      $("#handle").setAttribute("x", 74*x - 6.5);
      $("#handle").setAttribute("y", -74*y - 6.5);
      $("#eta1").textContent = signed(.01*x, 5);
      $("#eta2").textContent = signed(.01*y, 5);

      const diff = gap ? signed(.01*(y-x)/gap, 4) : "Unknown";
      const sum = signed(gap ? .01*x : .005*(x+y), 5);
      $("#difference").textContent = diff;
      $("#sum").textContent = sum;
      $("#difference-law").textContent = gap ? "(η₂ − η₁) / ε" : "Unbounded worst-case error";
      $("#sum-law").textContent = gap ? "η₁" : "(η₁ + η₂) / 2";
      const worst = gap && fixed(.01 * Math.SQRT2 / gap, 4);
      let insight;
      if (!gap) {
        insight = "<strong>Now the two rows coincide.</strong> Add any multiple of (−1, 1) to the state. Both readings stay fixed. Averaging the readings estimates the sum with worst error 0.01/√2.";
      } else if (degrees % 180 === 45) {
        insight = `<strong>Equal errors cancel.</strong> Subtract the first reading from the second and only ε<i>x</i>₂ remains. With the same noise budget the error can reach ${worst}. Try opposite errors.`;
      } else if (degrees % 180 === 135) {
        insight = `<strong>This is a worst direction for <i>x</i>₂.</strong> Subtraction makes the errors add. Dividing by the gap gives an error of magnitude ${worst}. Now close the gap to zero.`;
      } else {
        insight = `<strong>Only the difference gets amplified.</strong> The worst error on <i>x</i>₂ is 0.01√2 / ε = ${worst}. The sum comes straight from the first reading, within 0.01.`;
      }
      return [insight, `Error in x two ${diff}. Error in the sum ${sum}.`];
    };
  }

  function cancellation(form, $, figure) {
    form.innerHTML = `<p class="probe-prompt"></p>
      <div class="settings">
        ${choices("pattern", "Signed masses", ["Ring", "Ray"], "Ring")}
        ${choices("activation", "Activation φ", ["tanh", "ReLU", "SiLU"], "tanh")}
      </div>
      <div class="probe-view">
        <div class="probe-map"></div>
        <div class="probe-values">
          <b>Contribution of each point · <i>t<sub>v</sub></i> φ(<i>wv</i>)</b>
          <div class="terms"></div>
          <div class="partials" role="group" aria-label="Trace a subtotal"></div>
        </div>
      </div>
      <p class="note">Mass is inside, position below. Hollow marks give zero. Select a subtotal to trace it.</p>
      <div class="pair-label"><span>Sum over all points</span><strong id="response"></strong></div>
      ${range("weight", "Sum as the weight varies", -2, 2, .01, 1, ["−2", "−1", "0", "1", "2"], `
        <svg viewBox="0 0 600 100" preserveAspectRatio="none">
          <path d="M0 50H600 M300 0V100" stroke="var(--slate)" stroke-dasharray="3 4"/>
          <polyline stroke="var(--green)" stroke-width="2.5" fill="none"/>
        </svg><span class="ceiling"></span><span class="zero">0</span><span class="floor"></span><i class="pin"></i>`)}
      <div class="jumps"><button type="button" data-w="-1"><i>w</i> = −1</button>
        <button type="button" data-w="0"><i>w</i> = 0</button>
        <button type="button" data-w="1"><i>w</i> = 1</button></div>`;

    const weight = $("#weight");
    const patterns = figure.querySelector(".mass-maps").cloneNode(true);
    $(".probe-map").append(patterns);
    const activations = {
      tanh: Math.tanh,
      ReLU: z => Math.max(0, z),
      SiLU: z => z / (1 + Math.exp(-z)),
    };
    let lastCurve, points, groups;
    const view = $(".probe-view");
    // Tracing links only the geometry and its terms. All points still enter the sum.
    function highlight(part) {
      for (const el of view.querySelectorAll("[data-part]")) {
        const selected = el.dataset.part === part && !el.closest("[hidden]");
        el.classList.toggle("traced", selected);
        if (el.matches("button")) el.setAttribute("aria-pressed", selected);
      }
    }
    view.addEventListener("click", event => {
      const target = event.target.closest("[data-part]");
      if (target) highlight(target.classList.contains("traced") ? null : target.dataset.part);
    });
    form.addEventListener("reset", () => highlight("0"));
    for (const button of form.querySelectorAll("[data-w]")) {
      button.addEventListener("click", () => jump(weight, button.dataset.w));
    }
    return () => {
      const pattern = form.elements.pattern.value;
      const ring = pattern === "Ring";
      const name = form.elements.activation.value;
      const phi = activations[name];
      const terms = w => points.map(p => p.mass * phi(w*p.v));
      const sum = w => terms(w).reduce((a, b) => a + b, 0);
      const w = weight.valueAsNumber;
      const extent = ring ? 1 : .25;
      const level = w => .5 + sum(w) / (2*extent);

      if (patterns.dataset.current !== pattern) {
        patterns.dataset.current = pattern;
        highlight(null);
        $(".probe-prompt").textContent = ring ?
          "Switch from tanh to SiLU. Do opposite points still cancel at each radius?" :
          "Switch from ReLU to SiLU. Does the middle term still cancel the two ends?";
        for (const map of patterns.children) map.hidden = map.dataset.pattern !== pattern;
        points = Array.from(patterns.querySelectorAll("[data-pattern]:not([hidden]) [data-v]"),
          mark => ({ mark, v: +mark.dataset.v, mass: +mark.dataset.mass }));
        groups = ring ? [["Inner pair (±1)", [1, 3]], ["Outer pair (±2)", [0, 4]]]
                      : [["Ends (1 and 3)", [0, 2]], ["Middle (2)", [1]]];
        $(".terms").innerHTML = points.map(p => `
          <div><small><i>v</i> = ${signed(p.v, 0)}</small>
            <div class="stem" aria-hidden="true"><i></i></div><span></span></div>`).join("");
        $(".partials").innerHTML = groups.map(([label], i) => `
          <button type="button" data-part="${i}" aria-pressed="false"><span>${label}</span><b></b></button>`).join("");
        points.forEach((p, i) => {
          p.term = $(".terms").children[i];
          const group = groups.findIndex(([, indices]) => indices.includes(i));
          if (group !== -1) p.mark.dataset.part = p.term.dataset.part = group;
        });
        highlight("0");
      }
      if (lastCurve !== name + ring) {
        lastCurve = name + ring;
        $("polyline").setAttribute("points", trace(x => level(4*x-2), 400));
        $(".ceiling").textContent = "+" + extent;
        $(".floor").textContent = "−" + extent;
      }
      const contributions = terms(w);
      const value = sum(w);
      mark(weight, "w = " + fixed(w, 2));
      $(".pin").style.bottom = `${100 * level(w)}%`;
      $("#response").textContent = fixed(value, 6);
      // A unit of contribution keeps its height when the activation changes.
      const termMax = ring ? 4 : 8;
      points.forEach((p, i) => {
        const t = contributions[i];
        p.mark.classList.toggle("hollow", t === 0);
        const bar = p.term.querySelector(".stem i");
        bar.style.height = 50 * Math.abs(t) / termMax + "%";
        bar.classList.toggle("below", t < 0);
        p.term.querySelector("span").textContent = signed(t, 3);
      });
      const parts = groups.map(([, indices]) => indices.reduce((s, i) => s + contributions[i], 0));
      form.querySelectorAll(".partials b").forEach((b, i) => b.textContent = signed(parts[i], 6));
      let why;
      if (w === 0) {
        why = "<strong>Every term is zero here.</strong> All three activations vanish at the origin. One nonzero sum proves visibility. A row of zero readings still calls for a proof of cancellation.";
      } else if (name === "ReLU") {
        why = ring ?
          "<strong>Zero for every weight.</strong> On the active side, the point twice as far out gets half the absolute mass. The two terms are −2|<i>w</i>| and 2|<i>w</i>|." :
          "<strong>Zero for every weight.</strong> For positive weights the sum is <i>w</i> − 4<i>w</i> + 3<i>w</i>. For negative weights all three points are on the flat side of ReLU.";
      } else if (name === "tanh" && ring) {
        why = "<strong>Zero for every weight.</strong> Opposite points carry equal signed mass. Since tanh is odd, the terms at each radius cancel in pairs.";
      } else if (name === "SiLU" && ring) {
        why = "<strong>One reading settles it.</strong> SiLU bends differently at the two radii. The odd terms cancel but the even terms leave 2<i>w</i> [tanh(<i>w</i>) − tanh(<i>w</i>/2)].";
      } else {
        why = `<strong>The three points reveal a bend.</strong> Twice the middle response differs from the sum of its neighbors. ${name === "tanh" ? "Reversing the weight reverses the sign." : "The linear part cancels. Reversing the weight leaves the same sum."}`;
      }
      const totals = groups.map(([label], i) => label + " " + signed(parts[i], 6));
      return [why, `${pattern}, ${name}. ${totals.join(", ")}. Sum ${fixed(value, 6)}.`];
    };
  }

  function readers(form, $) {
    form.innerHTML = `<p>The two runs exchange the encoder and reader learning rates. Follow both toward
      <i>g</i> = 0. When could the same hidden reading come from either sign of <i>v</i>?</p>
      ${range("flow", "Shared coefficient g = ab", 0, 100, 1, 50, ["Start · 1", "0.5", "Limit · 0"])}
      <div class="shared">Both models give log-odds <strong id="logits"></strong></div>
      ${choices("disturbance", "Error allowed in the hidden reading", ["None", "±0.1"], "±0.1")}
      <div class="key"><span>v = −1</span><span>v = +1</span></div>
      ${["Slower encoder", "Faster encoder"].map((name, i) => `
        <div class="run">
          <div class="pair-label"><b>${name}</b><span>a = <b class="encoder"></b> · b = <b class="reader"></b></span></div>
          <div class="intervals" aria-hidden="true"><i></i><i></i></div>
          <div class="pair-label"><small>η<sub>a</sub> = ${i ? "1" : "¼"}, η<sub>b</sub> = ${i ? "¼" : "1"}</small><span class="separation"></span></div>
        </div>`).join("")}
      <div class="jumps"><button type="button" data-g="0">Start</button>
        <button type="button" data-g="95">At <i>g</i> = 0.05</button>
        <button type="button" data-g="100">Limit</button></div>
      <p class="note">Each band shows the possible readings of <i>av</i> on a scale from −1.1 to 1.1.
      A vertical line through both bands gives a reading that fits either sign. The slider tracks the product along gradient flow.</p>`;
    const flow = $("#flow");
    for (const button of form.querySelectorAll("[data-g]")) {
      button.addEventListener("click", () => jump(flow, button.dataset.g));
    }
    return () => {
      const g = (100 - flow.valueAsNumber) / 100;
      // Along the first flow 4a² − b² = 3 and ab = g. Exchanging rates swaps the factors.
      const a = Math.sqrt((3 + Math.sqrt(9 + 16*g*g)) / 8);
      const b = g / a;
      const noise = form.elements.disturbance.value === "None" ? 0 : .1;
      mark(flow, fixed(g, 2), `g equals ${fixed(g, 2)}${g === 0 ? ", limit" : ""}`);
      $("#logits").textContent = g === 0 ? "1.2u" : `1.2u + ${fixed(g, 2)}v`;
      form.querySelectorAll(".run").forEach((run, i) => {
        const size = i ? b : a;
        run.querySelector(".encoder").textContent = fixed(size, 3);
        run.querySelector(".reader").textContent = fixed(i ? a : b, 3);
        run.style.setProperty("--amplitude", `${100*size/2.2}%`);
        run.style.setProperty("--band", `${100*noise/1.1}%`);
        run.querySelector(".separation").textContent = size === 0 ? "Same state" :
          size <= noise ? "Overlap" : "Signs separated";
      });
      let why;
      if (!g) {
        why = "<strong>Both outputs have lost the sign.</strong> In the first run the reader has gone silent and the encoder retains √3/2. In the second the encoder itself sends zero.";
      } else if (b <= noise) {
        why = "<strong>Try a hidden reading of zero.</strong> In the second run either sign could have produced it within the error budget. Switch the noise off and the sign is still there.";
      } else if (!noise) {
        why = "<strong>Both signs are still recoverable.</strong> However small the positive amplitude, a noiseless reader can take its sign. Follow the flow all the way to the limit.";
      } else {
        why = "<strong>Both runs still separate the signs.</strong> Their outputs agree because the product is the same. Watch the second pair of bands as <i>g</i> drops below 0.09.";
      }
      return [why, `Encoder amplitudes ${fixed(a,3)} and ${fixed(b,3)}. ${!g ? "Second state lost the sign." : b <= noise ? "Only the first separates the signs." : "Both separate the signs."}`];
    };
  }

  function sink(form, $) {
    // For Lab F the trace-normalized matrix is diagonal. Interpolate in log
    // weight with an exact stop at the analytical tie, including for keyboard users.
    const raw = 1/250001, tie = 1/401, recipe = 1/4;
    const cut = Math.round(480 * Math.log(tie/raw) / Math.log(recipe/raw));
    function share(step) {
      if (step === cut) return tie;
      if (step === 480) return recipe;
      return step < cut ? raw * (tie/raw) ** (step/cut) :
        tie * (recipe/tie) ** ((step-cut)/(480-cut));
    }
    // RMS-normalized score, with a common coordinate scale that cancels.
    const logit = x => 6 * Math.SQRT2 * x / Math.hypot(1, x);
    const attention = (start, body) => 1 / (1 + 2500 * Math.exp(logit(body) - logit(start)));
    const teacher = attention(1, -1);
    const outputs = [attention(-1, -1), attention(1, -1.1)];
    const costs = [w => 4*w, w => .01*(1-w)];
    const level = loss => (Math.log10(loss) + 5.1) / 5.4;
    form.innerHTML = `<p>One start, 2,500 body tokens. The teacher uses (1, −1). The cheaper of two codewords wins.
        Give the start more weight in the loss. Will its share of the last token’s attention rise gradually?</p>
      <div class="key costs">
        <span>A · Flip the sink<small>(−1, −1)</small><small>4ω = <b id="cost-a"></b></small></span>
        <span>B · Keep the sink<small>(1, −1.1)</small><small>0.01(1 − ω) = <b id="cost-b"></b></small></span>
      </div>
      ${range("share", "Sink weight ω", 0, 480, 1, 0, ["0.0004%", "Log scale", "25%"], `
        <svg viewBox="0 0 600 100" preserveAspectRatio="none">
          ${[1, .01, .0001].map(loss => `<path d="M0 ${100 * (1 - level(loss))}h600" stroke="var(--rule)"/>`).join("")}
          <line x1="${600*cut/480}" x2="${600*cut/480}" y2="100" stroke="var(--slate)" stroke-dasharray="2 4"/>
          ${costs.map((cost, i) => `<polyline points="${trace(x => level(cost(share(480*x))), 480)}"
            stroke="var(--${i ? "violet" : "green"})" stroke-width="2.5" ${i ? 'stroke-dasharray="7 4"' : ""} fill="none"/>`).join("")}
        </svg><span class="cost-label">Loss · log scale</span>
        ${[1, .01, .0001].map(loss => `<span class="loss-tick" style="bottom:${100*level(loss)}%">${loss}</span>`).join("")}
        <span class="tie-marker" style="left:${100*cut/480}%">Tie</span>
        <i class="pin"></i><i class="pin second"></i>`)}
      <div class="jumps">
        <button type="button" data-step="0">Raw trace</button>
        <button type="button" data-step="${cut}">Tie · 1/401</button>
        <button type="button" data-step="480">Lab · 25%</button>
      </div>
      <div class="pair-label"><span id="picked"></span><strong id="attention"></strong></div>
      <div class="attention" aria-hidden="true"><i></i><b style="left:${100*teacher}%"></b></div>
      <div class="pair-label"><small>Final attention to token 0</small><small>Teacher ${fixed(teacher, 4)}</small></div>
      <p class="note">The vertical mark shows the teacher’s attention in this two-coordinate lab.
        The raw weight comes from the trace. The lab raises it to 25%.</p>`;

    const input = $("#share");
    for (const button of form.querySelectorAll("[data-step]")) {
      button.addEventListener("click", () => jump(input, button.dataset.step));
    }
    return () => {
      const step = input.valueAsNumber;
      const w = share(step);
      const percent = step === cut ? "1/401 ≈ 0.24938%" : `${Number((100*w).toPrecision(5))}%`;
      mark(input, percent);
      const selected = step <= cut ? 0 : 1;
      const output = fixed(outputs[selected], 4);
      const loss = costs.map(c => c(w));
      $("#cost-a").textContent = fixed(loss[0], 6);
      $("#cost-b").textContent = fixed(loss[1], 6);
      form.querySelectorAll(".pin").forEach((pin, i) => pin.style.bottom = `${100 * level(loss[i])}%`);
      $(".attention i").style.width = `${100 * outputs[selected]}%`;
      $(".attention i").classList.toggle("second", selected === 1);
      $("#attention").textContent = output;
      $("#picked").textContent = step === cut ? "Tie · A listed first" : selected ? "B wins · (1, −1.1)" : "A wins · (−1, −1)";
      let why;
      if (step === cut) {
        why = "<strong>Both codewords minimize the loss.</strong> Taking the first gives 0.0004. Taking the second gives 0.9885. Move one step to the right to break the tie.";
      } else if (!selected) {
        why = "<strong>A fits the body exactly.</strong> It reverses the first key, so all 2,501 tokens get the same score. The start receives just 1/2,501 of the attention.";
      } else {
        why = "<strong>B keeps the first key.</strong> A small body error is now cheaper than reversing the start. The costs cross smoothly, but the selected codeword changes in one step.";
      }
      return [why, `${$("#picked").textContent}. Attention ${output}.`];
    };
  }

  function needles(form, $) {
    form.innerHTML = `<p>Hold the 32 keys and values fixed. Lower the logit gap until the error bound
      falls below 0.1. Has the rank changed? Now drag the cut across the spectrum.</p>
      ${range("logits-gap", "Logit gap s", 0, 10, .1, 10, ["0", "2", "4", "6", "8", "10"])}
      <div class="pair-label"><span>32 singular values</span><span>Rank <b id="rank"></b></span></div>
      ${range("slots", "Shared value rows b", 1, 32, 1, 8, ["1", "32"], `
        <div class="spectrum">${"<i></i>".repeat(32)}</div>`)}
      <div class="key tail"><span id="kept"></span><span id="omitted"></span></div>
      <div class="floor-math">
        <div>RMS lower bound <strong id="bound"></strong></div>
        <div id="calculation"></div>
      </div>
      <p class="note">The first bar has height 1. Each of the other 31 has height λ. Sum the squared heights beyond the cut,
        divide by 32 and take the square root. This bounds the RMS error per query from below.</p>`;
    const gap = $("#logits-gap"), slots = $("#slots");
    const bars = form.querySelectorAll(".spectrum i");
    return () => {
      const s = gap.valueAsNumber, b = slots.valueAsNumber;
      const extra = Math.expm1(s);
      const lambda = extra / (extra + 32);
      const bound = lambda * Math.sqrt((32-b)/32);
      const rank = s ? 32 : 1;
      mark(gap, fixed(s, 1));
      mark(slots, b);
      $("#rank").textContent = rank;
      $(".spectrum").style.setProperty("--height", `${100*lambda}%`);
      bars.forEach((bar, i) => bar.classList.toggle("discarded", i >= b));
      $("#kept").textContent = `${b} within budget`;
      $("#omitted").textContent = `${32-b} in the tail`;
      $("#bound").textContent = `≈ ${fixed(bound, 4)}`;
      $("#calculation").textContent = `λ √((32 − b) / 32) ≈ ${fixed(lambda, 5)} × √(${32-b}/32)`;
      let why;
      if (!s) {
        why = "<strong>Every query returns the mean.</strong> The first singular value stays at 1. The other 31 vanish. One shared value can now answer every query exactly.";
      } else if (b === 32) {
        why = "<strong>There is no tail.</strong> Keeping the original 32 values permits exact recovery. A zero lower bound alone would give no guarantee for a particular compression method.";
      } else if (bound < .1) {
        why = "<strong>The lower bound has fallen below 0.1.</strong> All 32 singular values are still positive, even when a bar is thinner than a pixel. Exact recovery needs 32 rows. For these 32 queries, the grouped construction in this chapter attains the bound with freely chosen keys. New queries require a separate check.";
      } else {
        why = `<strong>At least ${32-b} ${b === 31 ? "direction lies" : "directions lie"} beyond the budget.</strong> Every shared bank of ${b} ${b === 1 ? "row" : "rows"} misses the 0.1 target. The bound applies even if the attention weights can be chosen freely.`;
      }
      return [why, `Rank ${rank}, ${32-b} in the tail. RMS lower bound ${fixed(bound, 4)}.`];
    };
  }

  // Only combinations present in the recorded run are selectable.
  function drawers(form, $, figure) {
    const cards = JSON.parse(figure.dataset.readings);
    form.innerHTML = `<p>Ask for drawer 2 first. Leave the request alone when you change the setting.</p>
      <div class="settings">
        ${choices("request", "Read drawer", ["1","2"], "1")}
        ${choices("setting", "Coordinate 138", ["−2.5","+2.5"], "−2.5")}
      </div>
      <p class="pair-label"><span>First token</span><strong class="answer"></strong></p>
      <p class="note">The mark ␠ stands for a space. Both spellings take one token.</p>
      <div class="probability"></div>`;
    const percent = n => (100*n).toFixed(1) + "%";
    function bar(name, value) {
      return `<p class="pair-label"><span>${name}</span><b>${percent(value)}</b></p>
        <div class="likelihood" aria-hidden="true"><i style="width:${100*value}%"></i></div>`;
    }
    return () => {
      const {letter, out} = cards[Number(form.elements.request.value)-1];
      const [token, , mass, share] = out[form.elements.setting.value === "−2.5" ? 1 : 2];
      $(".answer").textContent = token.replace(" ", "␠");
      $(".probability").innerHTML = bar("Any bare capital",mass) + bar(letter+" among bare capitals",share);
      const text = token === letter ? "Both graders accept the token." :
        "The exact-token grader rejects it. The grader that trims spaces accepts it.";
      return [text, `${token === letter ? "" : "Space then "}${letter}. A bare capital has probability ${percent(mass)}. Given one, ${letter} has probability ${percent(share)}.`];
    };
  }

  function signs(form, $, figure) {
    const pairs = JSON.parse(figure.dataset.readings);
    const options = ["Neither","Keys","Values","Both"];
    form.innerHTML = `<p>Borrow from <b>484 + 229</b>. Keep the last number, 189, fixed.</p>
      ${choices("borrow", "Replace in the original cache", options, "Neither")}
      <p class="pair-label"><span>Minus branch</span><strong class="minus"></strong></p>
      <p class="pair-label"><span>Plus branch</span><strong class="plus"></strong></p>
      <p class="note">Both branches start with the same cache. These are the first two continuations in the confirmation sample.</p>`;
    return () => {
      const [minus,plus] = pairs[options.indexOf(form.elements.borrow.value)];
      $(".minus").textContent = minus;
      $(".plus").textContent = plus;
      return [`The midpoint is <b>${(plus+minus)/2}</b>, the ${minus===524 ? "borrowed" : "original"} sum. Half the gap is <b>${(plus-minus)/2}</b>.`,
              `Minus ${minus}. Plus ${plus}.`];
    };
  }

  const experiments = { cycles, noise, cancellation, readers, drawers, sink, signs, needles };
  for (const figure of document.querySelectorAll("[data-experiment]")) {
    const form = document.createElement("form");
    form.autocomplete = "off";
    form.addEventListener("submit", event => event.preventDefault());
    const $ = selector => form.querySelector(selector);
    const paint = experiments[figure.dataset.experiment](form, $, figure);
    form.insertAdjacentHTML("beforeend", `<p class="finding"></p>
      <div class="visually-hidden" role="status" aria-atomic="true"></div>
      <button type="button" class="restore">Reset</button>`);
    const draw = announce => {
      const [explanation, numbers] = paint();
      $(".finding").innerHTML = explanation;
      if (announce) $("[role=status]").textContent = numbers + " " + $(".finding").textContent;
    };
    form.addEventListener("input", () => draw(false));
    form.addEventListener("change", () => draw(true));
    $(".restore").addEventListener("click", () => {
      form.reset();
      draw(true);
    });
    const plot = $(".plot");
    if (plot) {
      const input = plot.nextElementSibling;
      drag(plot, input, x => Number(input.min) + x * (input.max - input.min));
    }
    draw(false);
    figure.append(form);
    figure.classList.add("ready");
  }
})();
