"""Export each worked diagram to the continuous Markdown edition.

The web edition draws the same example as HTML and SVG. Run this after changing
the drawing code, with Chromium and Playwright installed.
"""

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from shutil import which
from threading import Thread

from editions import reading_units
from build_site import BOOK_DIR, SITE_DIR, parse_all_parts
from playwright.sync_api import sync_playwright
from reading_nav import list_figures


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


CSS = """
.topbar, .sidebar, .site-footer, .pager {display:none}
.layout,.content {display:block;width:100%; max-width:none; padding:0}
.content {container-type:inline-size}
.prose {max-width:680px;margin:0 auto}
.prose > .chapter-text > figure, .prose .experiment, .prose .book-figure {
  margin:0; padding: 14px 20px; border-width:0; background:var(--paper)
}
.prose figure figcaption, .prose figure .takeaway, .prose .experiment .static-example {display:none!important}
.drawing {margin:0}
.paper-example {padding:0}
.atlas td button {min-height:31px}
.atlas thead svg {max-width:72px}
.geo-key svg {max-width:222px}
.atlas table {font-size:1.04rem}
"""


def export(browser, base: str, dest: Path):
    page = browser.new_page(
        viewport={"width": 760, "height": 1500}, device_scale_factor=2, reduced_motion="reduce"
    )
    page.route("**/*", lambda r: r.continue_() if r.request.url.startswith(base) else r.abort())
    page.emulate_media(media="print")
    count = 0
    for chapter in reading_units(parse_all_parts()[0]):
        page.goto(base + chapter["slug"])
        page.add_style_tag(content=CSS)
        page.evaluate("document.fonts.ready")
        for key, fig in list_figures(chapter["body_md"]):
            el = page.locator("#fig-" + key)
            assert el.evaluate("e => e.scrollWidth <= e.clientWidth + 1 && e.clientHeight > 40"), key
            el.screenshot(path=dest / (key + ".png"), animations="disabled")
            count += 1
    page.close()
    print(count, "worked diagrams in", dest)


def main():
    dest = BOOK_DIR / "figures"
    dest.mkdir(exist_ok=True)
    handler = partial(QuietHandler, directory=str(SITE_DIR))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(executable_path=which("chromium"))
                export(browser, f"http://127.0.0.1:{server.server_port}/", dest)
                browser.close()
        finally:
            server.shutdown()


if __name__ == "__main__":
    main()
