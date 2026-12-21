"""Build the linked print edition from local web chapters and reference notes.

Requires Playwright, a Chromium installation, PyMuPDF and ReportLab. Run
build_site.py first. Only the loopback server is reachable during typesetting.
"""

import argparse
import json
import re
from contextlib import contextmanager
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.parse import unquote, urljoin, urlsplit

import fitz
from activation_atlas import markdown_readings
from build_site import SITE_DIR, md_to_html, parse_all_parts
from playwright.sync_api import sync_playwright
from print_frontmatter import REFERENCES, Plates, diagram_svg
from reading_nav import list_figures
from render_illustrations import QuietHandler

HERE = Path(__file__).resolve().parent
WEB = "https://localsymmetry.github.io/hidden-information-book/"
TITLE = "Hidden Information: What Data, Neural Networks, and Transformers Can and Cannot See"
NOTE = """### Reading on paper

The figures show worked examples at the starting settings. In the web edition you can change the measurements, turn the weights and try new inputs. In this edition the six part openers link to the figures and the index of terms links to the chapter glossaries. Select a page number in the footer to return to the contents."""
NUMERIC = "##### A set of readings for Figure 8.3\n\n" + markdown_readings()


def plan(chapters):
    sections = [
        dict(slug="cover", title="Hidden Information", pages=1, kind="plate"),
        dict(slug="cover-task", title="The cover problem", pages=1, kind="plate"),
        dict(slug="contents", title="Contents", pages=2, kind="plate"),
        dict(slug="index.html", title="Preface", kind="unit"),
    ]
    for part in range(1, 7):
        group = [c for c in chapters if c["part_idx"] == part]
        part_num = group[0]["part_num"]
        info = dict(part=part, part_num=part_num)
        sections.append(
            dict(
                slug=f"part-{part}",
                title=part_num + " · " + group[0]["part_title"],
                pages=1,
                kind="part",
                **info,
            )
        )
        for c in group:
            sections.append(dict(slug=c["slug"], title=c["title"], number=c["num"], kind="unit", **info))
        sections.append(
            dict(
                slug=f"part{part}-problems.html",
                title=part_num + " problems and solutions",
                kind="unit",
                **info,
            )
        )
    for slug, title in REFERENCES:
        if slug == "glossary.html":
            sections.append(dict(slug=slug, title=title, pages=2, kind="plate"))
        else:
            sections.append(dict(slug=slug, title=title, kind="unit"))
    return sections


@contextmanager
def browser():
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=str(SITE_DIR))) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_port}/"
        try:
            with sync_playwright() as pw:
                b = pw.chromium.launch(executable_path=which("chromium"))
                p = b.new_page(reduced_motion="reduce", viewport=dict(width=1360, height=990))
                failures = []
                p.on("pageerror", lambda e: failures.append(str(e)))
                p.on("response", lambda r: failures.append(r.url) if r.status >= 400 else None)
                p.route("**/*", lambda r: r.continue_() if r.request.url.startswith(base) else r.abort())
                p.emulate_media(media="print")
                yield p, base
                b.close()
                assert not failures, failures
        finally:
            server.shutdown()


def typeset(sections, temp):
    style = (HERE / "print.css").read_text(encoding="utf-8")
    paginate = (HERE / "print_layout.js").read_text(encoding="utf-8")
    with browser() as (page, base):
        for s in sections:
            if s["kind"] != "unit":
                continue
            slug = s["slug"]
            guide = ""
            if "number" in s:
                page.goto(base + f"guide{s['number']:02d}.html")
                guide = page.locator(".guide-page").evaluate("e=>e.innerHTML")
            page.goto(base + slug)
            page.add_style_tag(content=style)
            inputs = dict(slug=slug, guide=guide, numericKey=md_to_html(NUMERIC), extra=md_to_html(NOTE))
            meta = page.evaluate(paginate, inputs)
            path = temp / Path(slug).stem
            path.with_suffix(".json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            assert not meta["warnings"], (slug, meta["warnings"][:8])
            page.pdf(
                path=path.with_suffix(".pdf"),
                print_background=True,
                prefer_css_page_size=True,
                tagged=False,
                outline=False,
            )
            print(f"{slug:24s} {meta['pages']:>2} pages", flush=True)


def gather(sections, temp):
    """Collect the measured locations before drawing any contents or folios."""
    targets, links, terms = [], [], []
    # Give a picture the same searchable title on screen and in the PDF.
    index = json.loads((SITE_DIR / "search-index.json").read_bytes())
    indexed = {e["slug"]: e["title"] for e in index if re.search(r"#(?:fig-|theorem-)", e["slug"])}
    toc = []
    start = 0
    for s in sections:
        slug = s["slug"]
        level = 2 if s.get("part") and s["kind"] == "unit" else 1
        label = (f"Chapter {s['number']} · " if "number" in s else "") + s["title"]
        targets.append((slug, (start, 0)))
        toc.append((level, label, slug))
        if s["kind"] == "unit":
            path = temp / Path(slug).stem
            meta = json.loads(path.with_suffix(".json").read_bytes())
            s["pages"] = meta["pages"]
            for id_, (page, _, top, _, _) in meta["ids"].items():
                targets.append((slug + "#" + id_, (start + page, max(0, top * 0.75 - 18))))
            # Keep figures and theorem statements under the section that
            # introduces them. Figures before the first heading stand alone.
            entries = {key: label for label, key in meta["heads"] if "#" not in label and label.strip()}
            inside_section = False
            for key, box in sorted(meta["ids"].items(), key=lambda kv: (kv[1][0], kv[1][2])):
                dest = slug + "#" + key
                if dest in indexed:
                    toc.append((level + 1 + int(inside_section), indexed[dest], dest))
                elif key in entries:
                    toc.append((level + 1, entries[key], dest))
                    inside_section = True
            for name, id_ in meta["definitions"]:
                terms.append((name, slug + "#" + id_))
            for href, page, x0, y0, x1, y1 in meta["links"]:
                links.append(
                    (start + page, (0.75 * x0, 0.75 * y0, 0.75 * x1, 0.75 * y1), urljoin(slug, href))
                )
        start += s["pages"]
    assert set(indexed) <= {where for _, _, where in toc}
    assert len(terms) == 122
    assert len(targets) == len(dict(targets))
    terms.sort(key=lambda entry: entry[0].casefold())
    return dict(targets), links, terms, toc


def normalize(link):
    if link.startswith(WEB):
        link = link[len(WEB) :] or "index.html"
    if link.startswith("labs/") or link == "evidence.json":
        return WEB + link
    match = re.fullmatch(r"guide(\d\d)\.html(?:#(.+))?", link)
    if match:
        return f"ch{match[1]}.html#glossary" + ("-" + match[2] if match[2] else "")
    return link


def assemble(sections, chapters, temp, out):
    targets, links, terms, toc = gather(sections, temp)
    art, index_links, images = Plates(sections, targets, chapters, terms).draw()
    plates = fitz.open(stream=art, filetype="pdf")
    doc = fitz.open()
    for s in sections:
        if s["kind"] == "unit":
            with fitz.open(temp / (Path(s["slug"]).stem + ".pdf")) as pages:
                assert len(pages) == s["pages"], s["slug"]
                doc.insert_pdf(pages, links=False)
        else:
            for _ in range(s["pages"]):
                doc.new_page(width=612, height=792)
    assert len(doc) == len(plates)
    for i, p in enumerate(doc):
        p.show_pdf_page(p.rect, plates, i)
    plates.close()
    for i, box, key in images:
        with fitz.open(stream=diagram_svg(key), filetype="pdf") as icon:
            doc[i].show_pdf_page(fitz.Rect(box), icon, 0)
    assert len(images) == sum(len(list(list_figures(c["body_md"]))) for c in chapters)
    count = 0
    for i, box, ref in links + index_links:
        dest = normalize(ref)
        if urlsplit(dest).scheme in ("https", "http", "mailto"):
            action = dict(kind=fitz.LINK_URI, uri=dest)
        else:
            where, top = targets[unquote(dest)]
            action = dict(kind=fitz.LINK_GOTO, page=where, to=fitz.Point(0, top), zoom=0)
            count += 1
        doc[i].insert_link({"from": fitz.Rect(box), **action})
    doc.set_toc(
        [[level, title, targets[key][0] + 1, targets[key][1]] for level, title, key in toc], collapse=1
    )
    doc.set_metadata(
        {
            "title": TITLE,
            "author": "LocalSymmetry / Gnomon Research Series",
            "subject": "Second edition · Illustrated revision",
            "keywords": "data, neural activations, measurements, attention, Transformer memory",
            "creator": "Hidden Information · print edition",
            "producer": "Chromium / ReportLab / PyMuPDF",
        }
    )
    # The imported web chapters reuse the same local typefaces.
    doc.save(out, garbage=4, deflate=True, deflate_fonts=True, use_objstms=1)
    print(
        len(doc),
        "pages,",
        len(toc),
        "bookmarks,",
        count,
        "internal links,",
        len(links) + len(index_links) - count,
        "source and lab links",
    )
    doc.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", type=Path)
    args = p.parse_args()
    if args.target.exists():
        p.error("Choose a new file for the print edition.")
    args.target.parent.mkdir(parents=True, exist_ok=True)
    chapters, _ = parse_all_parts()
    sections = plan(chapters)
    with TemporaryDirectory(prefix="hi-print-") as tmp:
        typeset(sections, Path(tmp))
        assemble(sections, chapters, Path(tmp), args.target)


if __name__ == "__main__":
    main()
