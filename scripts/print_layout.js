// Paginate one unit of the print edition. Work on copies of the typeset
// elements, so the web reader and all of its controls are left unchanged.
async input => {
  "use strict";
  const {slug, guide, extra}=input;
  const HEIGHT = 899;
  const source = document.querySelector("article.prose").cloneNode(true);
  const find = (where, selector) => [...where.querySelectorAll(selector)];
  const kids = where => [...where.children];
  const make = (kind, className = "", contents = "") => {
    const el = document.createElement(kind);
    if (className) el.className = className;
    if (contents) el.innerHTML = contents;
    return el;
  };
  const text = el => el.textContent.trim().replace(/\s+/g, " ");
  const width = el => el.getBoundingClientRect().width;
  const height = el => el.getBoundingClientRect().height;
  const galley = make("article", "prose galley");
  const nodes = [], warnings = [], redirects = {};
  const chapter = /^ch\d+\.html$/.test(slug);
  const study = /^study\d+\.html$/.test(slug);
  const practice = /^part\d-problems/.test(slug);
  let sourceList = slug === "sources.html", inGlossary = false, group = 0;
  let title = source.querySelector("h1")?.textContent || "";
  const typeset = html => {
    const box = make("div", "", html);
    for (const n of find(box, ".math-inline, .math-block, .math-display")) {
      if (n.querySelector(".katex")) continue;
      const displayMode = !n.classList.contains("math-inline");
      const count = displayMode ? 2 : 1;
      katex.render(n.textContent.slice(count,-count), n, {displayMode, strict:false, throwOnError:true});
    }
    return box;
  };
  // Before printing, all folds are turned into ordinary headings and text.
  // Answers are kept close to the question even when a proof spans a page.
  function add(el, options={}) {
    const leaf = make("div", "leaf");
    if (options.className) leaf.classList.add(options.className);
    // An evidence label stays with the block it describes, as a heading does.
    const heading = el.matches("h1,h2,h3,h4,h5,.folio-title,.proof-title,.problem-head,.gloss-title,.badge-bar");
    const display = el.matches(".math-block");
    const plate = el.matches("figure,.theorem-box,.table-wrap,.track-list,.code-wrap,.guide-check");
    const block = {
      leaf, el, heading, display, plate, kind: el.className || el.tagName,
      gap: heading ? 19 : plate ? 14 : display ? 5 : 8,
      keep: heading, section: el.matches("h1,h2,h3,h4,h5,.problem-head,.gloss-title"),
      ...options
    };
    if (el.matches("h5")) block.gap = 12;
    if (nodes.at(-1)?.heading && !heading) block.gap = 7;
    if (nodes.at(-1)?.display && el.matches("p")) block.gap = 5;
    if (el.matches(".definition")) block.gap = 9;
    if (el.matches(".gloss-title")) block.gap = 24;
    if (block.group && nodes.at(-1)?.group === block.group) block.gap = 5;
    if (block.group && nodes.at(-1)?.group !== block.group) block.gap = 13;
    if (nodes.at(-1)?.group && !block.group && !heading) block.gap = 13;
    if (inGlossary) block.gloss = true;
    leaf.append(el);
    galley.append(leaf);
    nodes.push(block);
  }

  function read(el, opts={}) {
    if (el.matches("nav,hr,.study-bridge,.read-meta,.table-choice,.river-view,.page-kicker,.outline,.guide-trail,script,style")) return;
    if (el.matches(".moved-heading")) {
      redirects[el.id] = el.getAttribute("href");
      return;
    }
    if (el.matches(".chapter-text,.problem-body")) {
      for (const child of kids(el)) read(child, opts);
      return;
    }
    if (el.matches(".problem-card")) {
      const head = el.querySelector(".problem-head");
      head.id = el.id;
      add(head);
      read(el.querySelector(".problem-body"));
      return;
    }
    if (el.matches(".proof-drawer,.solution-drawer")) {
      const isProof = el.classList.contains("proof-drawer");
      const args = {className:isProof?"in-proof":"in-solution", group:++group};
      const heading = make("div", "proof-title", el.querySelector("summary").innerHTML);
      if (!isProof) heading.textContent = "Worked solution";
      if (el.id) heading.id = el.id;
      add(heading, args);
      for (const piece of kids(el.querySelector(".proof-body,.solution-body"))) read(piece, args);
      return;
    }
    if (el.matches("details")) {
      // The long data dumps and formal source belong with the replay files.
      const label = text(el.querySelector("summary"));
      const name = label.split(" ").pop();
      const link = make("a");
      link.href = "https://github.com/LocalSymmetry/hidden-information-book/blob/main/labs/recordings/"
        + (name.endsWith(".json") ? name : "Role.lean");
      link.textContent = name.endsWith(".json") ? "Data file · " + name : "Read the Lean source · Role.lean";
      const para = make("p");
      para.id = el.id;
      para.append(link);
      add(para);
      return;
    }
    if (el.matches(".chapter-glossary")) {
      inGlossary = true;
      // The companion guide contains the same examples together with the
      // opening question and the check for this chapter. Include each once.
      const src = typeset(guide);
      const h = make("div","gloss-title");
      h.id = "glossary";
      const label = make("div","folio-label");
      label.id = "glossary-heading";
      label.textContent = text(el.querySelector("h2"));
      if (study) {
        label.textContent = "Research companion";
        h.append(label, make("h2","","Terms in this study"));
      } else {
        h.append(label, make("h2","",src.querySelector("h1").innerHTML),src.querySelector(".guide-intro"));
      }
      const here = new Set(find(el, ".definition").map(d => d.id));
      add(h);
      for(const d of find(src, ".definition")) {
        d.id = "glossary-" + d.id;
        if (here.has(d.id)) add(d);
      }
      if (study) return;
      const check = src.querySelector(".guide-check");
      const details = check.querySelector("details");
      details.querySelector("summary").remove();
      const answer = details.querySelector("p");
      if (answer) answer.prepend(make("strong","","Answer. "));
      details.replaceWith(...details.childNodes);
      check.id = "check-yourself";
      add(check);
      return;
    }
    if (el.matches(".ch-open")) {
      el.className = "folio-title";
      find(el, ".dial,.read-meta,.part-intro").forEach(e => e.remove());
      const h = el.querySelector("h1");
      if (chapter || study) {
        const split = title.indexOf(" · ");
        const label = make("span", "chapter-label", title.slice(0,split));
        el.querySelector(".page-kicker").prepend(label, "     /     ");
        h.textContent = title.slice(split+3);
      }
      if (practice) {
        el.querySelector(".badge-bar")?.remove();
        h.textContent = "Practice problems and worked solutions";
      }
      add(el);
      return;
    }
    if (el.matches("h4[id^=sources-and-contributions]")) sourceList = true;
    if (el.matches("ul,ol")) {
      const ordered = el.tagName === "OL";
      let index = Number(el.getAttribute("start") || "1");
      for (const item of kids(el)) {
        const list = el.cloneNode(false);
        if (ordered) list.start = index++;
        list.append(item);
        add(list, {className:sourceList?"bibliography":"list-item", ...opts, gap:5});
      }
      return;
    }
    if (el.matches(".experiment")) {
      el.classList.remove("ready");
      for (const piece of kids(el)) {
        if (!piece.matches("figcaption,.paper-example,.mass-maps,.static-example")) piece.remove();
      }
      if (!el.querySelector(".paper-example,.mass-maps")) warnings.push("Missing static worked example "+el.id);
    }
    if (el.matches(".table-wrap")) {
      const table = el.querySelector("table");
      table.classList.remove("row-view","tight-table");
      find(table, ".column-label").forEach(e=>e.remove());
      find(table, ".column-value").forEach(e=>e.replaceWith(...e.childNodes));
    }
    if (el.matches("p") && /^Sources and contributions$/.test(text(el))) return;
    if (el.matches("p") && !text(el)) return;
    if (el.matches("h1")) {
      const h = make("header","folio-title");
      const kicker = source.querySelector(":scope > .page-kicker");
      if (kicker) h.append(kicker.cloneNode(true));
      h.append(el);
      add(h);
      return;
    }
    add(el,opts);
  }

  // Typeset the book text in a full-width galley before choosing page breaks.
  const elements = kids(source);
  if (slug==="index.html") {
    title = "Preface";
    const opener = make("header","folio-title",'<div class="page-kicker">Preface · Hidden Information</div><h1 id="preface"></h1>');
    const heading = source.querySelector(".mast-copy h2");
    opener.querySelector("h1").append(...heading.childNodes);
    heading.remove();
    add(opener);
    for (const container of find(source, ".mast-copy,.reading-paths,.practice-intro")) {
      for (const e of kids(container)) read(e);
    }
    if (extra) for(const e of kids(typeset(extra))) read(e);
  } else {
    for (const e of elements) read(e);
  }
  document.body.replaceChildren(galley);
  await document.fonts.ready;
  galley.getBoundingClientRect();
  await document.fonts.ready;
  for (const n of nodes) {
    const box = n.leaf;
    if(n.el.matches(".table-wrap")) {
      const t = box.querySelector("table");
      if (width(t)>width(box)+.5 || t.tHead.rows[0].cells.length>=6) t.classList.add("tight-table");
      if (width(t)>width(box)+.5) t.classList.add("widest");
      if (width(t)>width(box)+.5) {
        // Long identifiers can break where necessary; preserve all columns.
        t.style.overflowWrap = "anywhere";
        for(const cell of find(t,"td,th")) cell.style.overflowWrap = "anywhere";
      }
    }
    if(n.el.matches(".code-wrap") && height(box)>805) n.el.classList.add("compact-code");
    for(const formula of find(box,".katex-display")) {
      const math = formula.querySelector(".katex");
      const room = width(formula);
      const need = Math.max(math.scrollWidth,formula.scrollWidth);
      if(need>room+1) {
        const factor = room/need*.996;
        if (factor>=.8) {
          math.style.fontSize = parseFloat(getComputedStyle(math).fontSize)*factor+"px";
        } else {
          math.style.whiteSpace="normal";
          math.style.textWrap="balance";
        }
      }
    }
    if(n.el.matches("figure") && height(box)>HEIGHT-14) {
      n.el.style.zoom = Math.min(1,(HEIGHT-22)/height(box));
    }
  }

  const parts=[];
  for (const n of nodes) {
    n.h=height(n.leaf);
    if (n.el.matches(".table-wrap") && n.h > 355 && n.el.querySelectorAll("tbody tr").length>=4) {
      const table=n.el.querySelector("table");
      const widths = [...table.tHead.rows[0].cells].map(c=>width(c));
      const rows = [...table.tBodies[0].rows];
      const sizes=rows.map(r=>height(r));
      const head = n.h - sizes.reduce((x,y)=>x+y,0);
      for (let i=0; i<rows.length; i++) parts.push({
        ...n, h:sizes[i], table:n, widths, row:i, length:rows.length, head,
        gap:i===0?n.gap:0, keep:i===0||i===rows.length-2
      });
    } else {
      if(n.h>HEIGHT) warnings.push(["oversize", n.h, n.el.id || text(n.el).slice(0,55)]);
      parts.push(n);
    }
  }
  const n=parts.length;
  const best=Array(n+1).fill(Infinity), next=Array(n), fills=Array(n);
  best[n]=0;
  // Penalize large white gaps, detached headings and broken equations. A
  // table continuation is priced with its own repeated heading row.
  for(let i=n-1;i>=0;i--){
    let used=0;
    for(let j=i;j<n;j++){
      const p=parts[j], after=parts[j+1];
      used+=p.h+(j===i?0:p.gap);
      if(p.table && (j===i||p.row===0)) used+=p.head;
      if(used>HEIGHT) break;
      if(p.keep && after) continue;
      const fraction=(HEIGHT-used)/HEIGHT;
      let cost=120+1200*fraction**2;
      if(!after) cost=120+100*fraction**2+Math.max(0, .29-used/HEIGHT)*350;
      if(after){
        if(after.display) cost+=280;
        if(p.display) cost+=115;
        if(p.group && p.group===after.group) cost+=45;
        if(p.table && p.table===after.table) cost+=75;
        if(after.section) cost-=40;
        if(after.el.matches(".definition")) cost-=5;
        if(p.el.matches("p")) {
          const tail = text(p.el).slice(-55);
          if(/[,=:]$/.test(tail)) cost+=180;
          if(/[?]$/.test(tail) && (after.plate||after.group)) cost+=48;
          if(/(below|following|we get|we have|yields|satisfies|gives|since|becomes|is)$/.test(tail)) cost+=90;
        }
      }
      cost+=best[j+1];
      if(cost<best[i]) { best[i]=cost; next[i]=j+1; fills[i]=used; }
    }
  }
  if (!Number.isFinite(best[0])) {
    const fail = parts.findLastIndex((p,i)=>!Number.isFinite(best[i]));
    throw new Error(slug+" cannot break at "+fail+": "+JSON.stringify(
      parts.slice(fail,fail+3).map(p=>[p.kind,p.el.id,p.h,text(p.el).slice(0,50)]))+" "+JSON.stringify(warnings));
  }
  const sheets=[], heads=[], ids={}, links=[], stats=[], definitions=[];
  for(let first=0; first<n;first=next[first]){
    const last=next[first];
    const sheet=make("section","sheet");
    const page=make("article","prose");
    sheet.append(page);
    document.body.append(sheet);
    const space=HEIGHT-fills[first];
    const stretch=Math.min(2.75, Math.max(0, space-8)/Math.max(1,last-first-1));
    for(let i=first;i<last;i++){
      const current=parts[i], prev=parts[i-1];
      let leaf=current.leaf;
      if(current.table){
        let end=i;
        while(end+1<last && current.table===parts[end+1].table) end++;
        leaf=current.leaf.cloneNode(true);
        const tbl=leaf.querySelector("table");
        const rows=[...tbl.tBodies[0].rows];
        rows.forEach((r,k)=>{ if(k<current.row || k>parts[end].row)r.remove(); });
        const cg=make("colgroup");
        current.widths.forEach(value=>{const col=make("col"); col.style.width=value+"px"; cg.append(col);});
        tbl.prepend(cg);
        tbl.style.tableLayout="fixed";
        i=end;
      }
      if(page.childElementCount){
        const gap = current.gap+stretch;
        if(current.group && prev?.group===current.group) leaf.style.paddingTop = gap + "px";
        else leaf.style.marginTop = gap + "px";
      }
      page.append(leaf);
    }
    sheets.push({sheet,page,predicted:fills[first]});
  }
  galley.remove();
  await document.fonts.ready;
  for (const [index,{sheet,page,predicted}] of sheets.entries()) {
    const rect=sheet.getBoundingClientRect();
    const loc = r => [index, +(r.x-rect.x).toFixed(2), +(r.y-rect.y).toFixed(2),
                      +(r.right-rect.x).toFixed(2), +(r.bottom-rect.y).toFixed(2)];
    if (height(page)>HEIGHT+3) warnings.push(["page height",index,height(page),predicted]);
    if (page.scrollWidth>page.clientWidth+1) warnings.push(["page width",index,page.scrollWidth]);
    for(const el of find(page,"[id]")) {
      if(!el.id)continue;
      const r = el.getBoundingClientRect();
      if(r.height || r.width) ids[el.id] = loc(r);
    }
    for(const el of find(page,"a[href]")) {
      for(const r of el.getClientRects()) if(r.height>1 && r.width>1)
        links.push([el.getAttribute("href"),...loc(r)]);
      el.removeAttribute("href");
    }
    for(const el of find(page,".leaf > h2,.leaf > h3,.leaf > h4,.problem-head,.gloss-title")) {
      if (!el.id) continue;
      const heading = el.matches(".problem-head") ? text(el.querySelector(".problem-id"))+" · "+text(el.querySelector(".problem-title")) :
        el.matches(".gloss-title") ? (study ? "Terms in this study" : "Glossary and self-check") : text(el);
      heads.push([heading,el.id]);
    }
    for(const el of find(page,".leaf > .definition")) definitions.push([text(el.querySelector("h2")),el.id]);
    for(const el of find(page,".leaf,.katex-display,.table-wrap,pre,p,li")){
      if (el.clientWidth && el.scrollWidth>el.clientWidth+3)
        warnings.push(["overflow",index,el.className,el.scrollWidth-el.clientWidth,text(el).slice(0,72)]);
    }
    stats.push({h:height(page),n:page.children.length,
      first:text(page.firstElementChild).slice(0,60),last:text(page.lastElementChild).slice(-55)});
  }
  return {title, pages:sheets.length, ids, heads, links, warnings, stats, definitions, redirects};
}
