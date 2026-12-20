"""Exercise the generated book with Playwright, Chromium and no external requests."""

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from math import exp, isclose, sqrt
from pathlib import Path
from shutil import which
from threading import Thread

from playwright.sync_api import Page, sync_playwright

from interactive_figures import FIGURES as EXPERIMENTS
from svg_figures import FIGURES as DIAGRAMS

DOCS = Path(__file__).resolve().parents[1] / "docs"


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def exercise(page: Page, key: str):
    """Use real controls and check the answer at each pedagogical boundary."""
    get = page.locator

    def numeric(selector):
        return float(get(selector).inner_text().replace("−", "-").replace(",", "").strip("≈ "))

    def choose(name, value):
        get(f'input[name="{name}"][value="{value}"]').check()

    initial = get(".finding").inner_text()
    if key == "cycles":
        assert numeric("#product") == 2000
        get('[data-move="1"]').first.tap()
        assert numeric("#product") == 11801
        get("#pairs").press("End")
        assert numeric("#product") == 100010
        get('[data-move="-1"]').first.press("Enter")
        assert [int(s) for s in get(".matrix button b").all_text_contents()] == [9, 1, 1, 9]
        assert numeric(".answers div:first-child strong") == 2020
    elif key == "noise":
        assert numeric("#difference") == 0
        plane = get(".noise-plane")
        box = plane.bounding_box()
        plane.tap(position={"x": box["width"] / 4, "y": box["height"] / 4})
        assert get("#angle").input_value() == "135"
        for eps in ("0.001", "0.01", "0.1"):
            choose("gap", eps)
            assert isclose(numeric("#difference"), sqrt(2) * .01 / float(eps), abs_tol=.00005)
        choose("gap", "0")
        assert numeric("#sum") == 0 and get("#difference").inner_text() == "Unknown"
        get('[data-angle="45"]').click()
        assert numeric("#sum") == .00707
    elif key == "cancellation":
        for activation in ("tanh", "ReLU", "SiLU"):
            choose("activation", activation)
            assert numeric("#response") == (.598954 if activation == "SiLU" else 0)
        get('[data-w="0"]').click()
        assert numeric("#response") == 0
        choose("pattern", "Ray")
        get("#weight").press("End")
        def silu(x):
            return x / (1 + exp(-x))

        assert isclose(numeric("#response"), silu(2) - 2*silu(4) + silu(6), abs_tol=5e-7)
        choose("activation", "ReLU")
        assert numeric("#response") == 0
    elif key == "readers":
        get('[data-g="95"]').click()
        assert get(".separation").all_text_contents() == ["Signs separated", "Overlap"]
        choose("disturbance", "None")
        assert get(".separation").all_text_contents() == ["Signs separated"] * 2
        get("#flow").press("End")
        assert get(".encoder").all_text_contents() == ["0.866", "0.000"]
        assert get(".reader").all_text_contents() == ["0.000", "0.866"]
        assert get("#logits").inner_text() == "1.2u"
    elif key == "sink":
        assert numeric("#attention") == .0004
        get(".jumps button").nth(1).click()
        assert numeric("#cost-a") == numeric("#cost-b") and "Tie" in get("#picked").inner_text()
        get("#share").press("ArrowRight")
        assert numeric("#attention") == .9885 and numeric("#cost-a") > numeric("#cost-b")
        get("#share").press("ArrowLeft")
        get("#share").press("ArrowLeft")
        assert numeric("#attention") == .0004 and numeric("#cost-a") < numeric("#cost-b")
        get("#share").press("End")
        assert get("#share-value").inner_text() == "25%" and numeric("#attention") == .9885
    elif key == "needles":
        assert numeric("#bound") == .8648 and get(".discarded").count() == 24
        get("#slots").press("End")
        assert numeric("#bound") == 0 and get(".discarded").count() == 0
        get("#slots").press("Home")
        get("#logits-gap").press("Home")
        assert numeric("#bound") == 0 and numeric("#rank") == 1
        get("#logits-gap").press("ArrowRight")
        expected = (exp(.1) - 1) / (exp(.1) + 31) * sqrt(31 / 32)
        assert numeric("#rank") == 32 and isclose(numeric("#bound"), expected, abs_tol=.00005)
    else:
        raise AssertionError(key)
    assert get(".experiment [role=status]").text_content()
    get(".restore").click()
    assert get(".finding").inner_text() == initial


def check_site(browser, origin):
    failures = []

    def connect(js):
        page = browser.new_page(has_touch=True, java_script_enabled=js, reduced_motion="reduce")
        page.set_default_timeout(4000)
        page.on("pageerror", lambda error: failures.append(str(error)))
        page.on("response", lambda r: failures.append(r.url) if r.status >= 400 else None)

        def local_only(route):
            if route.request.url.startswith(origin):
                route.continue_()
            else:
                failures.append(route.request.url)
                route.abort()

        page.route("**/*", local_only)
        return page

    page, plain = connect(True), connect(False)
    page.goto(origin)
    links = page.locator('.roadmap a[href*="#fig-"]').evaluate_all("links => links.map(a => a.getAttribute('href'))")
    assert links == [f"ch{x.chapter:02d}.html#fig-{key}" for key, x in EXPERIMENTS.items()]
    for key, figure in {**DIAGRAMS, **EXPERIMENTS}.items():
        page.locator("#search-input").fill(f"Figure {figure.number}")
        page.locator(f'.search-item[href$="#fig-{key}"]').wait_for()
    for key, href in zip(EXPERIMENTS, links, strict=True):
        page.goto(origin + href)
        assert page.locator(".experiment.ready").is_visible() and page.locator(".katex").count()
        exercise(page, key)
        page.emulate_media(media="print")
        assert page.locator(".static-example").is_visible() and page.locator(".experiment form").is_hidden()
        page.emulate_media(media="screen")
        plain.goto(origin + href)
        assert plain.locator(".static-example").inner_text() == EXPERIMENTS[key].example
        print(f"PASS {key}, reset, print and no-script")

    chapters = {int(x.number.split(".")[0]) for x in (*DIAGRAMS.values(), *EXPERIMENTS.values())}
    seen = set()
    for chapter in [0, *sorted(chapters)]:
        page.goto(origin + (f"ch{chapter:02d}.html" if chapter else "index.html"))
        seen.update(page.locator(".book-figure").evaluate_all("figs => figs.map(f => f.id)"))
        for width, theme, font in ((320, "dark", "sans"), (390, "light", "serif"), (1280, "light", "serif")):
            page.set_viewport_size({"width": width, "height": 850})
            page.evaluate("""async ([theme, font]) => {
                Object.assign(document.documentElement.dataset, {theme, font});
                document.body.getBoundingClientRect();
                await document.fonts.ready;
            }""", [theme, font])
            overflow = page.locator("figure, .roadmap").evaluate_all("""figs => figs.filter(
                f => f.scrollWidth > f.clientWidth + 1).map(f => f.id || f.className)""")
            assert not overflow, (chapter, width, overflow)
    assert seen == {"fig-" + key for key in DIAGRAMS}
    assert not failures, failures
    print(f"PASS {len(seen)} diagrams, {len(links)} experiments and home at 320, 390 and 1280 px")


def main():
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=str(DOCS))) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(executable_path=which("chromium"))
                check_site(browser, f"http://127.0.0.1:{server.server_port}/")
                browser.close()
        finally:
            server.shutdown()


if __name__ == "__main__":
    main()
