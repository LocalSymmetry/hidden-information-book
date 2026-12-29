"""Exercise a saved single-file edition with every other resource unavailable.

Run this after export_reader.py. No server or Internet connection is needed.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from shutil import which

from export_reader import SITE
from playwright.sync_api import sync_playwright


def audit(reader, path):
    url = "http://127.0.0.1/Hidden-Information.html"
    errors, requests = [], []

    def only_file(route):
        requested = route.request.url
        requests.append(requested)
        if requested == url:
            route.fulfill(path=path, content_type="text/html; charset=utf-8")
        else:
            errors.append(requested)
            route.abort()

    reader.route("**/*", only_file)
    reader.on("pageerror", lambda e: errors.append(str(e)))
    reader.set_default_timeout(8500)
    reader.goto(url)
    reader.context.set_offline(True)
    frame = reader.frame_locator("iframe")

    def ready(slug):
        reader.wait_for_function(
            """page => {
          const doc = document.querySelector("iframe").contentDocument;
          return doc?.documentElement?.dataset.readerPage===page &&
              doc.readyState==="complete" && doc.title===document.title &&
              doc.fonts.status==="loaded";
        }""",
            arg=slug,
        )
        assert not errors, errors

    def visit(slug):
        reader.evaluate("p => location.hash='/'+p", slug)
        ready(slug.split("#")[0])

    def at(key):
        reader.wait_for_function(
            """id=>{
          const doc=document.querySelector("iframe").contentDocument;
          const box=doc.getElementById(id)?.getBoundingClientRect();
          return box && box.top>=0 && box.top<doc.documentElement.clientHeight;
        }""",
            arg=key,
        )

    ready("index.html")
    frame.locator('.begin a[href="companion.html"]').click()
    ready("companion.html")
    visit("index.html")
    frame.locator('.research-entry a[href^="study02.html#"]').click()
    ready("study02.html")
    at("are-fifteen-pairs-fifteen-trials")
    visit("index.html")
    print("PASS research companion and linked study offline", flush=True)
    frame.locator('.begin a[href="#reading-tracks"]').click()
    at("reading-tracks")
    frame.locator('.track-list a[href="ch20.html#fig-cache_swap"]').click()
    ready("ch20.html")
    at("fig-cache_swap")
    reader.evaluate("history.back()")
    ready("index.html")
    at("reading-tracks")
    frame.locator('.river-view label:last-child').click()
    assert frame.locator(".river-plot:visible").count() == 2
    frame.locator("#menu-toggle").click()
    assert frame.locator("#sidebar").is_visible()
    reader.keyboard.press("Escape")
    assert not frame.locator("#sidebar").is_visible()
    print("PASS reading guide, chapter return, river report and contents", flush=True)
    frame.locator('a[href="sources.html#books-to-read-alongside-this-one"]').click()
    ready("sources.html")
    at("books-to-read-alongside-this-one")
    assert frame.locator("#books-to-read-alongside-this-one ~ ul").first.locator("em a").count() == 9
    frame.locator('a[href="ch19.html#fig-cache_corners"]').first.click()
    ready("ch19.html")
    at("fig-cache_corners")
    corners = frame.locator('[data-visual="corners"]')
    assert corners.locator("[data-answer]").all_text_contents() == ["5", "6", "5", "5"]
    corners.locator('[data-set="1"]').click()
    assert corners.locator("[data-answer]").all_text_contents() == ["6"] * 4
    visit("index.html")
    print("PASS related books, four corners and extra slot", flush=True)
    frame.locator('.mast a[href="ch08.html#fig-activation_atlas"]').click()
    ready("ch08.html")
    at("fig-activation_atlas")
    frame.locator(".atlas .cover-test").first.click()
    assert frame.locator(".atlas td.covered").count() == 12
    frame.locator(".atlas .covered-count button").click()
    assert frame.locator(".atlas td.covered").count() == 0
    frame.locator(".atlas [data-initial]").press("ArrowDown")
    assert frame.locator(".atlas-result strong").text_content() == "Two ReLU layers · Triangles"

    search = frame.locator("#search-input")
    search.fill("7.4")
    frame.locator('#search-results a[href="ch07.html#fig-turn_triangles"]').first.click()
    ready("ch07.html")
    at("fig-turn_triangles")
    frame.locator('.tilt [data-set="30"]').click()
    assert frame.locator(".tilt tbody td:last-child").all_text_contents() == ["0.0000"] * 4
    frame.locator(".term-link").first.click()
    guide = frame.locator(".lookup-bar a")
    key = guide.get_attribute("href")
    assert key.startswith("guide07.html#"), key
    guide.click()
    ready("guide07.html")
    at(key.split("#")[1])
    reader.evaluate("history.back()")
    ready("ch07.html")
    at("fig-turn_triangles")
    reader.evaluate("history.forward()")
    ready("guide07.html")
    at(key.split("#")[1])
    print("PASS comparison, keyboard, search, slider, glossary, history", flush=True)

    reader.set_viewport_size(dict(width=390, height=820))
    frame.locator("#theme-toggle").click()
    frame.locator("#font-toggle").click()
    frame.locator("#menu-toggle").click()
    frame.locator('#sidebar a[href="ch15.html"]').first.click()
    ready("ch15.html")
    assert frame.locator("html").get_attribute("data-theme") == "dark"
    assert frame.locator("html").get_attribute("data-font") == "sans"
    frame.locator('.study-bridge a[href="companion.html"]').click()
    ready("companion.html")
    frame.locator('article a[href="study10.html"]').first.click()
    ready("study10.html")
    frame.locator('a[href="labs/cells.html"]').first.click()
    ready("labs/cells.html")
    frame.locator('a[href="probes.html"]').first.click()
    ready("labs/probes.html")
    frame.locator('a[href^="../study03.html"]').first.click()
    ready("study03.html")
    at("the-contents-of-a-signal")
    visit("evidence.html")
    with reader.expect_download() as download:
        frame.locator('a[href="evidence.json"]').first.click()
    assert json.loads(download.value.path().read_bytes()) == json.loads(
        (SITE / "evidence.json").read_bytes()
    )
    print("PASS sidebar, theme, fonts, cross-directory lab links, data download", flush=True)

    reader.evaluate("location.hash='/ch18.html#fig-signed_writes'")
    ready("study13.html")
    at("fig-signed_writes")
    assert frame.locator(".lw-cell").count() == 72
    assert frame.locator(".lw-total").first.inner_text() == "+0.04350"
    frame.locator(".lw-head select").select_option("1")
    assert frame.locator(".lw-total").first.inner_text() == "−0.01513"
    frame.locator('[data-site="17"]').press("ArrowRight")
    assert frame.locator('[data-site="35"]').get_attribute("aria-pressed") == "true"
    frame.locator('.pager .next').click()
    ready("study14.html")
    frame.locator('[data-visual="chord"] input').press("End")
    assert frame.locator('[data-knot="gain"]').inner_text() == "0.000000 nats"
    assert frame.locator('[data-room="yes"]').inner_text() == "38"
    frame.locator(".mr-control input").press("Home")
    assert frame.locator('[data-room="yes"]').inner_text() == "0"
    frame.locator(".mr-control input").press("End")
    assert frame.locator('[data-room="yes"]').inner_text() == "64"
    frame.locator('.pager .prev').click()
    ready("study13.html")
    frame.locator('a[href="labs/loop-returns.html#memory"]').first.click()
    ready("labs/loop-returns.html")
    at("memory")
    assert frame.locator("#jboard button").count() == 72
    frame.locator('a[href^="../study13.html"]').first.click()
    ready("study13.html")
    at("a-measurement-at-every-position")
    print("PASS signed measurements, endpoint chord, answer mass and standalone Ouro notebook", flush=True)

    pages = sorted(f.relative_to(SITE).as_posix() for f in SITE.rglob("*.html"))
    total = Counter()
    assert pages == reader.evaluate("Object.keys(data.pages).sort()")
    for slug in pages:
        visit(slug)
        counts = frame.locator("html").evaluate("""async el=>{
          const doc=el.ownerDocument;
          await doc.fonts.ready;
          const count=s=>el.querySelectorAll(s).length;
          const files=[...doc.styleSheets].every(s=>!s.href || s.href.startsWith("blob:"));
          const scripts=[...doc.scripts].every(s=>!s.src || s.src.startsWith("blob:"));
          return {math: count(".katex"), figures: count("figure[id^=fig-]"),
                  lookups: count(".term-link"), invalid:count(".katex-error"),
                  assets:files && scripts && doc.styleSheets.length>0,
                  fonts:[...doc.fonts].filter(f=>f.status==="error").length};
        }""")
        assert not counts.pop("invalid") and counts.pop("assets") and not counts.pop("fonts"), (
            slug,
            counts,
        )
        total.update(counts)
    assert total["figures"] == 42 and total["lookups"] == 122 and total["math"] > 5000, total
    assert not errors and requests == [url], (errors, requests[:8])
    print(
        "PASS",
        len(pages),
        "pages offline,",
        total["math"],
        "expressions,",
        total["figures"],
        "figures and",
        total["lookups"],
        "inline glossary links",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=which("chromium"))
        audit(browser.new_page(reduced_motion="reduce"), args.path)
        browser.close()


if __name__ == "__main__":
    main()
