// Each comparison starts as a worked, printable example. Keep that version for print.
(() => {
  "use strict";
  const decimal = (x, places = 2) => String(Number(x.toFixed(places))).replace("-", "−");
  const point = (mark, x, y) => {
    mark.setAttribute("cx", x);
    mark.setAttribute("cy", y);
  };

  function atlas(root) {
    const rows = Array.from(root.querySelectorAll("tbody tr"), tr => [...tr.querySelectorAll("button")]);
    const names = [...root.querySelectorAll("tbody th")].map(th => th.textContent);
    const result = root.querySelector(".atlas-result");
    const start = root.querySelector("[data-initial]");
    const count = root.querySelector(".covered-count");
    let last;

    // On a short screen the explanation can be a full screen below the
    // chosen cell. Leave the whole table in place while comparing rows.
    const jump = document.createElement("button");
    jump.className = "atlas-jump vt-controls";
    jump.type = "button";
    jump.textContent = "See why ↓";
    jump.addEventListener("click", () => {
      result.tabIndex = -1;
      result.focus({preventScroll:true});
      result.scrollIntoView({block:"center", behavior:"instant"});
    });
    root.querySelector("thead th").append(jump);
    const back = document.createElement("button");
    back.type = "button";
    back.className = "atlas-jump vt-controls";
    back.textContent = "Back to the selected cell ↑";
    back.addEventListener("click", () => {
      last.focus({preventScroll:true});
      last.scrollIntoView({block:"center", behavior:"instant"});
    });

    result.after(back);

    function inspect(button) {
      result.hidden = jump.hidden = back.hidden = !button;
      if (!button || last === button) return;
      if (last) {
        last.tabIndex = -1;
        last.setAttribute("aria-pressed", "false");
        last.closest("tr").classList.remove("reading");
      }
      last = button;
      button.tabIndex = 0;
      button.setAttribute("aria-pressed", "true");
      button.closest("tr").classList.add("reading");
      for (const th of root.querySelectorAll("thead th")) {
        th.classList.toggle("reading", th.cellIndex === button.closest("td").cellIndex);
      }
      result.replaceChildren(button.nextElementSibling.content.cloneNode(true));
    }

    rows.forEach((row, i) => row.forEach(button => {
      button.previousElementSibling.hidden = true;
      button.hidden = false;
      button.tabIndex = -1;
      button.setAttribute("aria-pressed", "false");
      button.addEventListener("click", () => inspect(button));
      button.addEventListener("keydown", ev => {
        const available = row.filter(b => !b.hidden);
        const j = available.indexOf(button);
        const move = {
          ArrowLeft: [i, j-1], ArrowRight: [i, j+1], ArrowUp: [i-1, j], ArrowDown: [i+1, j],
          Home: [i, 0], End: [i, available.length-1]
        }[ev.key];
        if (!move) return;
        ev.preventDefault();
        const target = rows[move[0]]?.filter(b => !b.hidden)[move[1]];
        if (target) {
          inspect(target);
          target.focus();
        }
      });
    }));
    inspect(start);

    if (!count) {
      let saved;
      window.addEventListener("beforeprint", () => { saved = last; inspect(start); });
      window.addEventListener("afterprint", () => { if (saved) inspect(saved); });
      return;
    }
    const status = count.querySelector("[role=status]");
    const instruction = status.textContent;
    count.hidden = false;
    // Compare the remaining binary strings. An existing tie is not a new loss.
    const bits = rows.map(row => row.map(button => button.textContent));
    const full = bits.map(row => row.join(""));
    const total = new Set(full).size;
    const headings = [...root.querySelectorAll("thead th")].slice(1);
    const covers = headings.map(th => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "cover-test";
      b.setAttribute("aria-label", "Cover " + th.getAttribute("aria-label"));
      b.setAttribute("aria-pressed", "false");
      b.append(...th.childNodes);
      th.append(b);
      b.addEventListener("click", () => {
        b.setAttribute("aria-pressed", String(b.getAttribute("aria-pressed") !== "true"));
        coverColumns(last);
      });
      return b;
    });

    function coverColumns(preferred) {
      const mask = covers.map(b => b.getAttribute("aria-pressed") === "true");
      rows.forEach(row => row.forEach((button, j) => {
        button.hidden = mask[j];
        button.closest("td").classList.toggle("covered", mask[j]);
      }));
      inspect(preferred.hidden ? rows.find(row => row.includes(preferred)).find(b => !b.hidden) : preferred);
      const reset = count.querySelector("button");
      reset.disabled = !mask.some(Boolean);
      if (reset.disabled) {
        status.textContent = instruction;
        return;
      }
      const remaining = bits.map(row => row.filter((_, i) => !mask[i]).join(""));
      const distinct = new Set(remaining).size;
      let note = "All " + total + " answer patterns are still distinct.";
      if (distinct === 1) {
        note = "With every test covered, all the rows look alike.";
      } else if (distinct < total) {
        const i = remaining.findIndex((value, i) => remaining.some((other,j) =>
          j > i && value === other && full[i] !== full[j]));
        const j = remaining.findIndex((value, j) => remaining[i] === value && full[i] !== full[j]);
        note = "Only " + distinct + " answer patterns remain. " + names[i] + " now matches " + names[j] + ".";
      }
      status.textContent = note;
    }

    function restore(states, selection) {
      covers.forEach((b, j) => b.setAttribute("aria-pressed", states?.[j] || "false"));
      coverColumns(selection);
    }
    count.querySelector("button").addEventListener("click", () => {
      restore(null, last);
      last.focus({preventScroll:true});
    });
    let memorized;
    window.addEventListener("beforeprint", () => {
      memorized = [covers.map(b => b.getAttribute("aria-pressed")), last];
      restore(null, start);
    });
    window.addEventListener("afterprint", () => {
      if (memorized) restore(...memorized);
      memorized = null;
    });
  }

  const turn = (root, angle) => {
    root.querySelector("[data-axis]").setAttribute("transform", "rotate(" + (-angle) + ")");
    return [Math.cos(angle*Math.PI/180), Math.sin(angle*Math.PI/180)];
  };

  function tilt(root, angle) {
    const [c,s] = turn(root, angle);
    const projections = Array.from({length:6},(_,i) =>
      c*Math.cos(i*Math.PI/3) + s*Math.sin(i*Math.PI/3));
    const feet = root.querySelectorAll("[data-projection]");
    root.querySelectorAll("[data-drop]").forEach((line,i)=>{
      const d = 1.76*39*projections[i], x = 108 + d*c, y = 108 - d*s;
      line.setAttribute("x2", x);
      line.setAttribute("y2", y);
      point(feet[i],x,y);
    });
    // Separate superposed markers vertically, preserving their exact abscissae.
    const placed = [[],[]];
    for(const dot of root.querySelectorAll("[data-vertex]")){
      const i = Number(dot.dataset.vertex), x = 123 + 97*projections[i];
      const lane = placed[i%2];
      let y = i%2 ? 147 : 56;
      while(lane.some(p=>p.y===y && Math.abs(x-p.x)<14)) y-=15;
      lane.push({x,y});
      point(dot,x,y);
    }
    const funcs = [x=>Math.max(x,0), x=>Math.max(x,0)**2, Math.tanh, x=>x/(1+Math.exp(-x))];
    const format = x => (Math.abs(x)<.0000001?0:x).toFixed(4).replace("-", "−");
    root.querySelectorAll("tbody tr").forEach((tr,j)=>{
      const p = projections.map(funcs[j]);
      const a = p[0]+p[2]+p[4], b = p[1]+p[3]+p[5];
      [...tr.querySelectorAll("td")].forEach((td,i)=>td.textContent=format([a,b,a-b][i]));
    });
    root.querySelector(".angle-readings").setAttribute("aria-label",
      ["Positive vertices", "Negative vertices"].map((label,i)=>
        label+" project to "+projections.filter((_,k)=>k%2===i).map(x=>decimal(x,3)).join(", ")+".").join(" "));
    root.querySelector("[role=status]").textContent = angle%60===30 ?
      "The projected triples are identical. Every activation of this projection gives equal sums." :
      angle%60===0 ? "Squaring changes the two sums to " + (angle%120===0 ? "1 and ½" : "½ and 1") +
        ". A single ReLU still gives 1 for each triangle." :
      "The projections differ. ReLU and SiLU still give equal sums. The squared ReLU and tanh separate the triangles.";
    return angle+"°";
  }

  function project(root, angle) {
    const [c,s] = turn(root, angle);
    const dots = root.querySelectorAll("[data-image]");
    const numbers = root.querySelectorAll("[data-dot]");
    const positions = [];
    root.querySelectorAll("[data-foot]").forEach((line,i) => {
      const d = c + Number(line.dataset.foot)*s, x = 130+31*d*c, y = 130-31*d*s;
      positions.push(d);
      line.setAttribute("x2",x);
      line.setAttribute("y2",y);
      point(dots[i],x,y);
      numbers[i].textContent=decimal(d,4);
    });
    root.querySelector(".key-plane").setAttribute("aria-label", "Projections of keys A and B are " +
      decimal(positions[0],4)+" and "+decimal(positions[1],4)+".");
    root.querySelectorAll("[data-query]").forEach(tr=>{
      const delta = tr.dataset.query*(positions[0]-positions[1]);
      const p = 2/(2+3*Math.exp(-delta));
      tr.querySelector(".vt-weights span").style.width = 100*p+"%";
      tr.querySelector("[data-share]").textContent=decimal(100*p,1)+"% · "+decimal(100*(1-p),1)+"%";
      tr.querySelector("[data-output]").textContent=decimal(10*p+20*(1-p),3);
    });
    root.querySelector("[role=status]").textContent = angle===0 ?
      "Both projected keys equal 1. At every t the weight ratio stays 2 to 3." :
      "At t = 0 the answer stays at 16. At t = 1 the larger score favors " + (s>0?"A":"B") +
      ". Reversing the query favors the other slot.";
    return decimal(angle,0)+"°";
  }

  function groups(root, size) {
    const errors = root.querySelectorAll("[data-error]");
    const rows = root.querySelectorAll(".averaged span");
    for(let i=0;i<4;i++) {
      const m = i<size ? size : 4-size;
      errors[i].textContent = (2/3 * Math.sqrt(1-1/m)).toFixed(4);
      for(let j=0;j<4;j++) {
        const el=rows[4*i+j], same=(j<size)===(i<size), value=same?1+8/m:1;
        el.textContent = m===3 && same ? "11/3" : String(value);
        el.previousElementSibling.style.width = 100*(value-1)/8+"%";
        el.parentElement.classList.toggle("divide", j===size-1);
      }
    }
    root.querySelector("[role=status]").textContent = size===2 ?
     "Every query has error √2/3. Neither pair is favored." :
     "Query "+(size===1?1:4)+" is now exact. The other three errors have grown. The root mean square is unchanged.";
    return String(size);
  }

  function hinge(root, s) {
    const x = 20 + 50 * s;
    const values = [1, 2, 3].map(p => Math.max(0, p-s));
    const h = values[0] - 2*values[1] + values[2];
    root.querySelector("[data-hinge]").setAttribute("d", `M20 138H${x}L220 ${138-30*(4-s)}`);
    for (const path of root.querySelectorAll("[data-ruler]")) path.setAttribute("d", `M${x} 10V138`);
    root.querySelectorAll("[data-sample]").forEach((circle, i) => circle.setAttribute("cy", 138-30*values[i]));
    point(root.querySelector("[data-current]"), x, 138-120*h);
    const [a, b, c] = values.map(v => decimal(v));
    root.querySelector("[data-calc]").textContent = `H(${s}) = ${a} − 2 × ${b} + ${c} = ${decimal(h)}`;
    root.querySelector("[data-why]").textContent =
      s <= 1 ? "All three values lie on one straight line, so the second difference vanishes." :
      s < 2 ? "Only the last two points lie above the threshold." :
      s === 2 ? "The middle point is at the hinge. Only the rightmost point contributes." :
      s < 3 ? "The last point contributes 3 − s. The other two give zero." :
      "No point lies above the threshold.";
    return String(s);
  }

  function rates(root, u) {
    const time = 10**u, label = decimal(time, 5);
    const x = 36 + (u+2)*100;
    const values = root.querySelectorAll("[data-value]");
    root.querySelector("[data-ruler]").setAttribute("d", `M${x} 24V198`);
    root.querySelectorAll("[data-mode]").forEach((circle, i) => {
      const rate = Number(circle.dataset.mode), residual = Math.exp(-rate*time);
      point(circle, x, 198-174*residual);
      values[i].textContent = !rate ? "1" : residual < .000001 ? "< 0.000001" : residual.toFixed(6);
    });
    root.querySelector("[data-why]").textContent = `At t ≈ ${label}, ` +
      (u < 0 ? "the x residual falls faster than the y residual. The product has rate zero." :
       u < 1 ? "almost all the x error has gone. Most of the y error remains." :
       u < 2 ? "the y residual is falling. The product is still missing from the fit." :
       "the y coefficient is catching up. The fit still has no term for xy.");
    return label;
  }

  function growth(root, t) {
    const x = 8 + 6.25*t;
    root.querySelector("[data-time]").textContent = `At t = ${t}`;
    const weak = [];
    for (const row of root.querySelectorAll("tbody tr")) {
      const points = row.querySelectorAll("[data-point]");
      row.querySelector("[data-ruler]").setAttribute("d", `M${x} 5V99`);
      row.querySelectorAll("[data-a]").forEach((cell, i) => {
        const a = +cell.dataset.a, b = +cell.dataset.b;
        const c = a / (b + (a/.01 - b)*Math.exp(-2*a*t));
        point(points[i], x, 96-88*c);
        cell.textContent = c < .00005 ? "< 0.0001" : c.toFixed(4);
        if (i) weak.push(cell.textContent);
      });
    }
    root.querySelector("[role=status]").textContent = t === 0 ?
      "All six coefficients start at 0.01. Which one will get smaller?" :
      `At t = ${t} the weak coefficients are ${weak[0]} without a penalty, ${weak[1]} with decay and ${weak[2]} with coverage.`;
    return String(t);
  }

  function rounding(root, w) {
    const outputs = [];
    for (const row of root.querySelectorAll("tr[data-step]")) {
      const scale = +row.dataset.scale, step = +row.dataset.step;
      const value = scale * w, rounded = value > step/2 ? step : 0;
      const x = 152 + 66*value, center = 152 + 66*rounded;
      row.querySelector("[data-weight]").setAttribute("x", x-5);
      row.querySelector("[data-selected]").setAttribute("cx", center);
      row.querySelector("[data-round]").setAttribute("d", `M${x} 25L${center} 46`);
      row.querySelector("[data-w]").setAttribute("x", x);
      row.querySelector("[data-w]").textContent = decimal(value);
      row.querySelector("[data-restored]").textContent = rounded/scale;
      outputs.push(rounded/scale);
    }
    root.querySelector("[role=status]").textContent = `At w = ${w}, the three results are ${outputs.join(", ")}. ` +
       (w === .25 ? "The doubled point sits on a tie. Choosing zero gives agreement here." :
        w === .5 ? "The first and third rows are ties. The second lands exactly on 1." :
        w < .25 ? "Even the doubled point stays inside the central interval." :
        w < .5 ? "Only the second row crosses the right boundary of the central interval." :
        "All three rows select their largest codeword. Its value in original units depends on the scale.");
    return String(w);
  }

  function corners(root, ratio) {
    const weight = node => +node.dataset.mass * ratio ** (+node.dataset.y / 2);
    root.querySelector("[data-query]").textContent =
      `Each top corner weighs ${decimal(ratio)} and each bottom corner weighs ${decimal(1/ratio, 3)}.`;
    const answers = [];
    for (const row of root.querySelectorAll("tbody tr")) {
      const keys = [...row.querySelectorAll("circle[data-mass]")];
      const mass = keys.reduce((sum, node) => sum + weight(node), 0);
      // Left-right symmetry gives a zero group mean, so the slope is E[x²].
      let slope = 0;
      for (const node of keys) {
        const share = weight(node) / mass;
        node.setAttribute("r", 18 * Math.sqrt(share));
        slope += share * (+node.dataset.x) ** 2;
      }
      row.querySelector("[data-slope]").textContent = decimal(slope, 3);
      row.querySelector("[data-total]").textContent = decimal(mass, 3);
      const answer = decimal(30 / (1 + mass), 3);
      row.querySelector("[data-answer]").textContent = answer;
      answers.push(answer);
    }
    root.querySelector("[role=status]").textContent = ratio === 1 ?
      "All four groups give 6. The vertical pair alone has zero horizontal slope." :
      `The horizontal pair gives ${answers[1]}. The four corners give ${answers[0]}.`;
    return decimal(ratio) + "×";
  }

  function swap(root, percent) {
    const p = percent/100, q = .5*Math.log(p/(1-p));
    root.querySelector("[data-q]").textContent =
      (percent === 75 ? "Take q = (log 3)/2 ≈ 0.5493." :
       `For this share, q = ½ log(p/(1 − p)) ≈ ${decimal(q, 4)}.`) + " Compare the middle row with its two neighbors.";
    root.querySelectorAll("tbody tr").forEach((row, i) => {
      const left = [percent, 50, 100-percent][i];
      row.querySelector(".vt-weights span").style.width = left + "%";
      row.querySelector("[data-ratio]").textContent = `${left}% · ${100-left}%`;
      row.querySelector("[data-a]").textContent = decimal(6-.04*left);
      row.querySelector("[data-b]").textContent = decimal(2+.04*left);
    });
    root.querySelector("[role=status]").textContent = percent === 50 ?
      "All three queries are now zero. Each memory returns 4 every time." :
      `All three agree at zero. On either outside query, swapping the values changes the answer by ${decimal(8*p-4)}. The single slot misses each answer by ${decimal(4*p-2)}.`;
    return percent + "%";
  }

  function seats(root, delta) {
    const scores = [-6 + delta, 2 - delta, 4];
    for (const slot of root.querySelectorAll("[data-seat]")) {
      const i = +slot.dataset.seat;
      slot.querySelector("b").textContent = decimal(scores[i]);
      slot.classList.toggle("unexpected-score", delta !== 0 && i < 2);
    }
    root.querySelector("[role=status]").textContent =
      "The test gives " + [scores[2], scores[0], scores[1]].map(x => decimal(x)).join(", ") +
      ". Answer 6 still wins. " + (delta === 0 ? "All three scores agree with the prediction." :
      "Two scores miss the prediction by " + decimal(delta) + (delta === 1 ? " point" : " points") + " each.");
    return decimal(delta);
  }

  function mixing(root, angle) {
    const c = Math.cos(angle * Math.PI / 90);
    const a = 2 + c, b = 2 - c, costs = [a*a + b*b, 8, b*b];
    root.querySelector("[data-axes]").setAttribute("transform", "rotate(" + (-angle) + ")");
    root.querySelector("svg").setAttribute("aria-label",
      "A covariance ellipse with two perpendicular axes turned " + angle + " degrees");
    root.querySelector("[data-turn]").textContent = angle + "°";
    root.querySelector("[data-first]").textContent = decimal(a, 3);
    root.querySelector("[data-second]").textContent = decimal(b, 3);
    const bars = root.querySelectorAll(".mix-costs > i > i");
    const labels = root.querySelectorAll(".mix-costs b");
    costs.forEach((v,i) => {
      bars[i].style.width = (10*v) + "%";
      labels[i].textContent = decimal(v, 3);
    });
    root.querySelector("[role=status]").textContent = angle === 0 ?
      "No rotation. Deleting the smaller coordinate costs 1." :
      "Mixing saves " + decimal(10-costs[0], 3) + " on the channel cost. Deleting the second coordinate now costs " +
      decimal(costs[2], 3) + " instead of 1.";
    return angle + "°";
  }

  function drift(root, scale) {
    const sigma = scale / 1000;
    const items = Array.from(root.querySelectorAll(".risk-stack"), (row,i) => {
      const t = i + 4, s = (2.25**t-1)/1.25;
      const estimate = 1/t + 1/s, added = sigma*sigma*s;
      return {row, t, estimate, added, total: estimate+added};
    });
    const top = Math.max(.4, Math.ceil(2.7 * Math.max(...items.map(d => d.total))) * .4);
    const best = items.reduce((a,b) => a.total <= b.total ? a : b);
    root.querySelectorAll(".ruler span").forEach((span,i) => span.textContent = decimal(top*(4-i)/4));
    for (const {row,t,estimate,added,total} of items) {
      row.querySelector("b").style.bottom = (100*total/top) + "%";
      row.querySelector("b").textContent = decimal(total, 3);
      row.querySelector("i").style.height = (100*estimate/top) + "%";
      row.querySelector("i+i").style.height = (100*added/top) + "%";
      row.classList.toggle("best-risk", t === best.t);
      row.setAttribute("aria-label", "Pass " + t + ". Estimation " + decimal(estimate, 4) +
                        ", drift " + decimal(added, 4) + ", total " + decimal(total, 4));
    }
    root.querySelector("[data-sigma]").textContent = decimal(sigma, 3);
    root.querySelector("[role=status]").textContent =
      "Stop after " + best.t + " passes. The risk there is " + decimal(best.total, 4) +
      ". The eighth observation " + (items[4].total < items[3].total ? "lowers" : "raises") +
      " the risk by " + decimal(Math.abs(items[4].total - items[3].total),4) + ".";
    return decimal(sigma, 3);
  }

  for (const root of document.querySelectorAll("[data-visual]")) {
    const key = root.dataset.visual;
    if (root.classList.contains("loop-example")) continue; // loop_figures.js
    if (key === "atlas" || key === "river") {
      atlas(root);
    } else {
      const input = root.querySelector("input"), label = root.querySelector("[data-reading]");
      const render = {tilt, hinge, rates, growth, rounding, project, corners, swap, groups, seats, mixing, drift}[key];
      function update() {
        const text = render(root, input.valueAsNumber);
        input.setAttribute("aria-valuetext", text);
        label.textContent = text;
        for (const button of root.querySelectorAll("[data-set]"))
          button.setAttribute("aria-pressed", String(+button.dataset.set === input.valueAsNumber));
      }
      input.addEventListener("input", update);
      for (const button of root.querySelectorAll("[data-set]"))
        button.addEventListener("click", () => { input.value = button.dataset.set; update(); });
      let last;
      window.addEventListener("beforeprint", () => { last = input.value; input.value = input.defaultValue; update(); });
      window.addEventListener("afterprint", () => { if (last !== undefined) { input.value = last; update(); } });
      update();
    }
    root.querySelector(".vt-controls").hidden = false;
  }
})();
