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
import editions
from build_site import SITE_DIR, md_to_html, parse_all_parts
from playwright.sync_api import sync_playwright
from print_frontmatter import REFERENCES, STUDY_NOTES, Plates, StudyPlates, diagram_svg
from reading_nav import list_figures
from render_illustrations import QuietHandler

HERE = Path(__file__).resolve().parent
WEB = "https://localsymmetry.github.io/hidden-information-book/"
TITLE = "Hidden Information: What Data, Neural Networks, and Transformers Can and Cannot See"
NOTE = """### Reading on paper

In the PDF, each part opens with links to its figures. The index links terms to chapter glossaries. Select a page number in the footer to return to the contents. Links to [research studies](companion.html) open the corresponding pages online."""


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


def study_plan(studies):
    sections = [
        dict(slug="cover", title="Hidden Information · Research companion", pages=1, kind="plate"),
        dict(slug="cover-task", title="The cover problem", pages=1, kind="plate"),
        dict(slug="contents", title="Contents", pages=1, kind="plate"),
        dict(slug=editions.CONTENTS, title="How to read the studies", kind="unit"),
    ]
    for part, (number, roman, name, _) in enumerate(editions.GROUPS, 1):
        info = dict(part=part, part_num="Part " + roman)
        sections.append(dict(slug=f"part-{part}", title=f"Part {roman} · {name}",
                             kind="part", pages=1, **info))
        for item in studies:
            if item["group"] == part:
                sections.append(dict(slug=item["slug"], title=item["title"], study=item["study"],
                                     source=number, kind="unit", **info))
    for slug, title in STUDY_NOTES:
        sections.append(dict(slug=slug, title=title, kind="unit"))
    sections.append(dict(slug="glossary.html", title="Index of terms", kind="plate", pages=1))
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
            if number := s.get("number", s.get("source")):
                page.goto(base + f"guide{number:02d}.html")
                guide = page.locator(".guide-page").evaluate("e=>e.innerHTML")
            page.goto(base + slug)
            page.add_style_tag(content=style)
            inputs = dict(slug=slug, guide=guide, extra=md_to_html(NOTE))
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
    slugs = {s["slug"] for s in sections}
    indexed = {e["slug"]: e["title"] for e in index if e["slug"].partition("#")[0] in slugs
               and re.search(r"#(?:fig-|theorem-)", e["slug"])}
    toc = []
    start = 0
    for s in sections:
        slug = s["slug"]
        level = 2 if s.get("part") and s["kind"] == "unit" else 1
        lead = f"Chapter {s['number']} · " if "number" in s else ""
        if "study" in s:
            lead = f"Study {s['study']} · "
        label = lead + s["title"]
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
    assert len(terms) == (len(editions.TERM_PAGE) if editions.CONTENTS in slugs
                          else 122 - len(editions.TERM_PAGE)), len(terms)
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
        link = f"ch{match[1]}.html#glossary" + ("-" + match[2] if match[2] else "")
    return editions.BOOKMARKS.get(link, link)


def online_target(dest):
    """Allow a cross-volume URI only if the corresponding web target exists."""
    page, _, anchor = unquote(dest).partition("#")
    path = (SITE_DIR / page).resolve()
    if not page.endswith(".html") or not path.is_relative_to(SITE_DIR) or not path.is_file():
        raise KeyError(f"Unknown print link {dest}")
    if anchor and f'id="{anchor}"' not in path.read_text(encoding="utf-8"):
        raise KeyError(f"Missing web anchor {dest}")
    return WEB + dest


def assemble(sections, chapters, temp, out):
    targets, links, terms, toc = gather(sections, temp)
    research = editions.CONTENTS in targets
    layout = StudyPlates if research else Plates
    art, index_links, images = layout(sections, targets, chapters, terms).draw()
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
        elif unquote(dest) not in targets and dest.partition("#")[0] not in targets:
            action = dict(kind=fitz.LINK_URI, uri=online_target(dest))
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
            "title": "Hidden Information · Research companion" if research else TITLE,
            "author": "LocalSymmetry / Gnomon Research Series",
            "subject": "Second edition · " + ("Research companion" if research else "Practitioner book"),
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
    p.add_argument("--companion", action="store_true", help="export the fourteen research studies")
    args = p.parse_args()
    if args.target.exists():
        p.error("Choose a new file for the print edition.")
    args.target.parent.mkdir(parents=True, exist_ok=True)
    if args.companion:
        chapters = editions.studies()
        sections = study_plan(chapters)
    else:
        chapters, _ = parse_all_parts()
        sections = plan(chapters)
    with TemporaryDirectory(prefix="hi-print-") as tmp:
        typeset(sections, Path(tmp))
        assemble(sections, chapters, Path(tmp), args.target)


if __name__ == "__main__":
    main()
