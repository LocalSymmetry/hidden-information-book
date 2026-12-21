"""Print Figures 8.4 and 8.3 on opposite sides of a single letter-size sheet."""

import argparse
from pathlib import Path

import fitz
from export_print import HERE, browser

STYLE = """
.sheet { padding: 40px 66px 42px; }
.sheet .prose { width: 684px; max-width: 684px; }
.sheet .plate-head, .sheet .plate-foot {
  color: var(--slate); display: flex; align-items: baseline; justify-content: space-between;
  font-size: .94rem; line-height: 1.2;
}
.sheet .plate-head { padding-bottom: 9px; border-bottom: 1.6px solid var(--ink); }
.sheet .plate-head b { font-weight: 600; color: var(--green); letter-spacing: .09em; font-size: .87rem; }
.sheet .plate-foot {
  position:absolute; bottom: 40px; right: 66px; left: 66px;
  border-top: 1px solid var(--rule); padding-top: 10px; font-size: .84rem;
}
.plate-foot a { color: var(--green); text-decoration: none; }
.plate-foot strong { color: var(--ink); }
.sheet .leaf .book-figure { border: 0; padding: 0; }
.sheet .leaf .book-figure figcaption { margin: 15px 0 11px; }
.sheet .leaf .book-figure figcaption strong {
  font-size: 1.86rem; letter-spacing: -.012em; line-height: 1.1;
}
.sheet .book-figure :is(.drawing p,.takeaway) { font-size: 1.01rem; }
.sheet .key-note { margin: 12px 0 0; padding: 10px 14px; background: var(--mist); }
.sheet .key-note p { margin: 0; font-size: .99rem; line-height: 1.36; }
.sheet .key-note p + p { margin: 6px 0 0; }
.sheet .key-note .definitions { display: flex; gap: 25px; justify-content: space-around; }
.sheet math-ex { white-space: nowrap; }
.sheet .atlas-result { padding: 9px 13px; }
.sheet .atlas-result strong { display:block; }
.sheet .atlas td button { min-height: 26px; font-size: 1rem; }
.sheet .atlas table { font-size: 1rem; }
.sheet .activation-reference table { font-size: .97rem; }
.sheet .activation-reference svg { width: 78px; }
.sheet .atlas .vt-caption { margin-top: 10px; }
.plate-head i { color:var(--ink); }
"""

BUILD = r"""async () => {
  const figures=["activation_reference", "activation_atlas"].map(key =>
    document.getElementById("fig-"+key).cloneNode(true));
  document.body.replaceChildren();
  const notes=[
    String.raw`<p>Put a signed mass <math-ex>t_v</math-ex> at each point <math-ex>v</math-ex>. With zero bias the reading is
    <math-ex>\sum_v t_v\,\phi(w^\top v)</math-ex>. Use the moments</p>
    <p class="definitions"><math-ex>M_0=\sum_v t_v,</math-ex>
    <math-ex>M_1=\sum_v t_v v,</math-ex><math-ex>M_2=\sum_v t_v vv^\top.</math-ex></p>
    <p>For a signed second moment on one line, pick a positive direction.
    On each ray sum mass times squared distance. Subtract the negative ray’s sum from the positive ray’s sum.</p>`,
    String.raw`<p><strong>Try covering a column.</strong> Can you still tell the same rows apart?
    Count the different answer patterns before and after you cover the ray.</p>
    <p>There are nine patterns either way. You can also cover the ring instead. Three yes-or-no
    tests have at most eight outcomes, so you need at least four.</p>`
  ];
  for (const [i,fig] of figures.entries()){
    const sheet=document.createElement("section");
    sheet.className="sheet";
    sheet.innerHTML=`<article class="prose"><div class="plate-head">
      <b>HIDDEN INFORMATION</b><i>Chapter 8 · Figure 8.`+(i?3:4)+`</i></div>
      <div class="leaf"></div><div class="key-note">`+notes[i]+`</div></article>
      <div class="plate-foot"><span>LocalSymmetry · Gnomon Research Series · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a></span>
      <a href="https://localsymmetry.github.io/hidden-information-book/">Hidden Information · Second edition</a>
      <strong>`+(i+1)+` / 2</strong></div>`;
    fig.querySelector(".track-tag").remove();
    if(i===1){
      fig.querySelector(".atlas .vt-caption:last-child").textContent =
        "On the unit circle put +1 at east and west and −1 at north and south for the axes test. " +
        "The origin test uses a single mass of +1 at zero.";
      fig.querySelector(".takeaway").textContent =
        "A check needs only one choice of weights. Four units at 1 and a mass of −1 at 2 give a new test. " +
        "At weight 1 the ReLU reading is 4 − 2 = 2. The squared ReLU reading is 4 − 4 = 0 and stays zero at every weight.";
    }
    sheet.querySelector(".leaf").append(fig);
    for(const span of sheet.querySelectorAll("math-ex")){
      katex.render(span.textContent,span,{throwOnError:true,strict:false});
    }
    document.body.append(sheet);
  }
  await document.fonts.ready;
  const records=[];
  for(const sheet of document.querySelectorAll(".sheet")){
    const body=sheet.querySelector("article"), foot=sheet.querySelector(".plate-foot");
    const gap=()=>foot.getBoundingClientRect().top-body.getBoundingClientRect().bottom;
    if(gap()<14) {
      const fig=body.querySelector("figure");
      fig.style.zoom=1-(18-gap())/fig.getBoundingClientRect().height;
    }
    const space=gap();
    if(space>38) {
      const rows=body.querySelectorAll("tbody tr");
      for(const row of rows) row.style.height=(row.getBoundingClientRect().height + Math.min(6,(space-28)/rows.length))+"px";
    }
    records.push({gap:gap(),width:body.scrollWidth-body.clientWidth,rows:body.querySelectorAll("tbody tr").length});
  }
  return records;
}"""


def export(target):
    with browser() as (page, base):
        page.goto(base + "ch08.html")
        page.add_style_tag(content=(HERE / "print.css").read_text(encoding="utf-8") + STYLE)
        records = page.evaluate(BUILD)
        print(records)
        assert all(r["rows"] == 12 and r["width"] <= 1 and r["gap"] >= 9 for r in records)
        raw = page.pdf(print_background=True, prefer_css_page_size=True, tagged=False)
    with fitz.open(stream=raw, filetype="pdf") as doc:
        assert len(doc) == 2
        for i, page in enumerate(doc):
            text = page.get_text()
            assert f"Figure 8.{4 - i}" in text
            assert "ReLU" in text and "SwiGLU" in text and "ELU" in text
            assert "\ufffd" not in text and "\u2014" not in text
            assert len(page.get_links()) == 2 and all(
                link["uri"].startswith("https:") for link in page.get_links()
            )
        doc.set_toc([[1, "What each family keeps", 1], [1, "Five tests on signed masses", 2]])
        doc.set_metadata(
            dict(
                title="What can an activation see? · Hidden Information, Chapter 8",
                author="LocalSymmetry / Gnomon Research Series",
                subject="Families of activations, geometric tests and counterexamples",
            )
        )
        doc.save(target, garbage=4, deflate=True, use_objstms=1)
    print("Two sides, 12 families and 60 comparisons in", target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", type=Path)
    args = p.parse_args()
    if args.target.exists():
        p.error("Choose a new file for the tables.")
    args.target.parent.mkdir(parents=True, exist_ok=True)
    export(args.target)
