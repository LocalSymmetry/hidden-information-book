"""Exercise the generated book with Playwright, Chromium and no external requests."""

from editions import BOOKMARKS, GROUPS, RESEARCHER_GUIDE, studies
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from math import exp, isclose, sqrt, tanh
from pathlib import Path
from shutil import which
from threading import Thread

from playwright.sync_api import Page, sync_playwright

from interactive_figures import FIGURES as EXPERIMENTS, PART_FIGURES
from svg_figures import FIGURES as DIAGRAMS

DOCS = Path(__file__).resolve().parents[1] / "docs"


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def exercise(page: Page, key: str):
    """Use real controls and check the answer at each pedagogical boundary."""
    get = page.locator("#fig-" + key).locator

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
        def traced():
            return get(".terms .traced small").all_text_contents()

        assert traced() == ["v = −1", "v = +1"]
        get(".partials button").last.press("Enter")
        assert traced() == ["v = −2", "v = +2"]
        choose("activation", "SiLU")
        assert numeric("#response") == .598954
        assert get(".partials b").all_text_contents() == ["−0.924234", "+1.523188"]
        assert traced() == ["v = −2", "v = +2"]
        get('.probe-map [data-pattern="Ring"] [data-v="-1"] text').first.tap()
        assert traced() == ["v = −1", "v = +1"] and numeric("#response") == .598954
        choose("activation", "ReLU")
        get('[data-w="-1"]').click()
        active = get('.probe-map [data-pattern="Ring"] .mass:not(.hollow)')
        assert active.evaluate_all("marks => marks.map(m => +m.dataset.v)") == [-2, -1]
        get('[data-w="0"]').click()
        assert active.count() == 0 and numeric("#response") == 0
        choose("pattern", "Ray")
        get("#weight").press("End")
        assert traced() == ["v = +1", "v = +3"]
        assert get(".partials b").all_text_contents() == ["+8.000000", "−8.000000"]
        check_weights(page)
    elif key == "readers":
        get('[data-g="95"]').click()
        assert get(".separation").all_text_contents() == ["Signs separated", "Overlap"]
        choose("disturbance", "None")
        assert get(".separation").all_text_contents() == ["Signs separated"] * 2
        get("#flow").press("End")
        assert get(".encoder").all_text_contents() == ["0.866", "0.000"]
        assert get(".reader").all_text_contents() == ["0.000", "0.866"]
        assert get("#logits").inner_text() == "1.2u"
    elif key == "drawers":
        for request, letter in (("1", "K"), ("2", "H")):
            choose("request", request)
            for setting, token in (("−2.5", "␠" + letter), ("+2.5", letter)):
                choose("setting", setting)
                assert get(".answer").text_content() == token
    elif key == "signs":
        for option in ["Neither", "Keys", "Values", "Both"]:
            choose("borrow", option)
            assert [numeric(".minus"), numeric(".plus")] == ([524, 902] if option == "Values" else [357, 735])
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
    assert get("[role=status]").text_content()
    get(".restore").click()
    assert get(".finding").inner_text() == initial
    if key == "cancellation":
        assert traced() == ["v = −1", "v = +1"] and get("#weight").input_value() == "1"


def check_weights(page):
    """Check the full slider against pair formulas, separately from the plotted point masses."""
    values = page.locator("#fig-cancellation form").evaluate("""form => {
        const weights = form.elements.weight;
        const number = el => Number(el.textContent.replace("−", "-"));
        const response = form.querySelector("#response");
        const rows = [];
        for (const pattern of ["Ring", "Ray"]) {
            form.querySelector('input[value="' + pattern + '"]').click();
            for (const name of ["tanh", "ReLU", "SiLU"]) {
                form.querySelector('input[value="' + name + '"]').click();
                const parts = form.querySelectorAll(".partials b");
                for (let i = -200; i <= 200; ++i) {
                    weights.value = i/100;
                    weights.dispatchEvent(new Event("input", {bubbles:true}));
                    rows.push([pattern, name, weights.valueAsNumber, ...Array.from(parts, number), number(response)]);
                }
            }
        }
        return rows;
    }""")
    assert len(values) == 2406
    for pattern, name, w, first, second, total in values:
        if pattern == "Ring":
            if name == "tanh":
                a, b = 0, 0
            elif name == "ReLU":
                a, b = -2 * abs(w), 2 * abs(w)
            else:
                a, b = -2*w*tanh(w/2), 2*w*tanh(w)
        else:
            phi = {"tanh": tanh, "ReLU": lambda x: max(x, 0), "SiLU": lambda x: x / (1 + exp(-x))}[name]
            a, b = phi(w) + phi(3*w), -2 * phi(2*w)
        for actual, expected in ((first, a), (second, b), (total, a+b)):
            assert isclose(actual, expected, abs_tol=5.01e-7), (pattern, name, w, actual, expected)
    print("PASS 2,406 ring and ray weights, subtotals and sums")


def check_recorded_labs(page: Page, origin: str):
    """Replay each setting through the same buttons a reader uses."""
    page.set_viewport_size({"width": 320, "height": 850})
    page.goto(origin + "labs/two-boxes.html")
    cases = page.evaluate("""() => {
      const choose = (id, value) => {
        document.getElementById(id).value = value;
        document.getElementById(id).dispatchEvent(new Event("change"));
      };
      const sites = document.querySelectorAll("#sites button");
      const answer = document.getElementById("answer");
      let checked = 0;
      for (let rule = 0; rule <= 1; rule++) {
        choose("family", rule);
        for (let i = 0; i < 16; i++) {
          choose("pair", i);
          const a = Math.floor(i/4), b = i%4, c = (a+1)%4, d = (b+rule)%4;
          document.querySelector('[data-m="0"]').click();
          let successful = 0;
          // Gray code traverses all subsets by changing a single switch.
          for (let j = 0; j < 128; j++) {
            if (j) sites[Math.log2(j & -j)].click();
            const mask = j ^ (j >> 1);
            const first = mask & 2 ? c : a, second = mask & 64 ? d : b;
            const equal = mask & 64 ? c === d : a === b;
            const expected = ["ABCD"[first], "ABCD"[second], equal ? "Yes" : "No"];
            const actual = Array.from(answer.rows, r => r.cells[2].textContent.replace("× ", ""));
            if (expected.join() !== actual.join()) throw Error([rule, i, mask, actual]);
            if (first === c && second === b && equal === (c === b)) successful++;
            checked++;
          }
          if (+document.querySelector("#counts .selected").textContent !== successful)
            throw Error("Incorrect count for " + [rule,i]);
        }
      }
      return checked;
    }""")
    assert cases == 4096
    page.locator("#compare").click()
    assert page.locator("#counts .empty").count() == 0
    page.locator("#compare").click()
    assert page.locator("#counts .empty").count() == 8
    page.locator("details").last.locator("summary").click()
    page.locator("#probability").click()
    confidence = page.locator("#answer tr").nth(1).locator("td").last
    assert confidence.inner_text() == "86.49%"
    page.locator('[data-k="0"]').click()
    assert confidence.inner_text() == "98.21%"

    page.goto(origin + "labs/decoder-bridge.html")
    tally = page.evaluate("""() => {
      const pick = document.getElementById("pick");
      let correct = 0, unchanged = 0, lost = 0, cases = 0;
      for (let i = 0; i < 64; ++i) {
        pick.value = i;
        pick.dispatchEvent(new Event("change"));
        for (let corner = 0; corner < 4; ++corner) {
          document.querySelectorAll(".tile")[corner].click();
          const w = worlds[4*i+corner], donor = worlds[4*i+(corner^3)];
          const original = w.maps[1][w.maps[0][w.x]];
          const target = w.maps[1][donor.maps[0][donor.x]];
          if (w.fx === target) correct++;
          if (w.f === target && w.fx === target) unchanged++;
          if (w.f === target && w.fx !== target) lost++;
          for (const swapped of [false, true]) {
            const last = document.querySelector("#route b:last-child").textContent;
            const head = document.querySelector("#read .result:last-child b").textContent;
            const expected = "ABCDEFGH"[swapped ? target : original];
            if (expected !== last || !head.endsWith(expected)) throw Error([i, corner, swapped]);
            document.getElementById("switch").click();
            cases++;
          }
        }
      }
      return [cases, correct, unchanged, lost];
    }""")
    assert tally == [512, 40, 23, 7]
    page.locator('[data-show="bound"]').click()
    assert page.locator("#guarantee").inner_text() == "94.53%"
    page.locator("#eps").press("Home")
    assert page.locator("#guarantee").inner_text() == "100.00%"
    print("PASS 4,096 two-box edits, 512 decoder states and the code-mass bound")


def check_memory_labs(page: Page, origin: str):
    """Exercise the two editable memories, then test each gain and noise setting."""
    page.goto(origin + "labs/one-division.html")
    get = page.locator
    assert "16,384" in get("#summary").inner_text()
    assert get("#ea").inner_text() == get("#eb").inner_text() == "0.400000"
    get("#erase").press("Enter")
    assert get("#da").inner_text() == get("#ea").inner_text() == f"{14/34:.6f}"
    assert get("#db").inner_text() == get("#eb").inner_text() == "0.400000"
    get("#same").click()
    assert get("#message").inner_text() == "Identical memories"
    get("#worst").click()
    assert isclose(float(get("#ra").inner_text()), 17/1280, abs_tol=1e-6)
    get("#reset").click()
    page.goto(origin + "labs/head-gain.html")
    assert get("#fe").inner_text() == "4.224" and get("#td").inner_text() == "51"
    assert get("#fc").inner_text() == "128" and get("#tc").inner_text() == "126"
    get("#bits button").first.press("Enter")
    assert get("#truth").inner_text().endswith("−1")
    get("#reset").click()
    cases = page.evaluate("""() => {
      const node = id => document.getElementById(id);
      const number = id => Number(node(id).textContent.replaceAll(",", "").replace("−","-"));
      const vary = (id, run) => {
        const ctl = node(id);
        for (const option of ctl.options) {
          ctl.value = option.value;
          ctl.dispatchEvent(new Event('change'));
          run(+ctl.value);
        }
      };
      let cases = 0;
      vary('n', n => vary('ratio', k => vary('delta', e => {
        let gain = 2**(n-1);
        for (let j=1; j<n; j++) gain *= 1+n/(j*(k-1));
        for (let i=0; i<2; i++) {
          const count = node("bits").querySelectorAll('[aria-pressed=true]').length;
          const target = (-1)**count;
          // The lab displays 4 significant digits in scientific notation and 6 otherwise.
          const near = (x,y) => {
            if (!y) return x === 0;
            const a = Math.abs(y), digits = a < .0001 || a >= 1e7 ? 4 : 6;
            return Math.abs(x-y) <= .50001 * 10**(Math.floor(Math.log10(a))+1-digits);
          };
          if (Math.abs(data[n+"-"+k].free - gain) > 1e-12*gain) throw Error([n,k,gain]);
          if (!near(number("fe"), e*gain) || !near(number("fy"), target*(1-e*gain)) ||
              number("he") < number("fe") || Math.abs(number("ty")-target) > (e ? .01 : 0) ||
              number("tc") !== 18*(n-1) || number("td") !== 17*Math.ceil(Math.log2(n)))
            throw Error([n,k,e,target]);
          cases++;
          node("bits").firstChild.click();
        }
      })));
      return cases;
    }""")
    assert cases == 448
    print("PASS 16,384 memory states, shared edits and 448 attention gain cases")


def check_preface(page: Page, origin: str, js: bool):
    """Check that the controls work with a keyboard, on paper and without scripts."""
    page.goto(origin)
    heading = page.locator("#reading-tracks")
    paths = page.locator(".track-list tbody td:first-of-type a")
    assert paths.evaluate_all("items => items.map(a => a.getAttribute('href'))") == [
        "ch01.html#fig-fig01_fibers", "ch12.html#fig-learning_modes",
        "ch17.html#fig-fig06_attention_sink", "ch20.html#fig-cache_swap",
    ]
    assert page.locator(".practice-intro ol li").count() == 5
    entry = page.locator('.begin a[href="companion.html"]')
    assert page.locator('.research-entry a[href="companion.html"]').is_visible()
    assert page.locator('.research-entry li a').count() == len(GROUPS)
    invite = page.locator(".join-research a")
    assert invite.get_attribute("href") == RESEARCHER_GUIDE
    assert invite.inner_text() == "Want to join us in open source research?"
    for w, h, font in [(320, 660, "sans"), (390, 810, "serif"), (608, 780, "sans"), (1280, 800, "serif")]:
        page.set_viewport_size(dict(width=w, height=h))
        page.evaluate("""async font => {
            document.documentElement.dataset.font = font;
            document.body.offsetHeight;
            await document.fonts.ready;
            window.scrollTo(0, 0);
        }""", font)
        for link in (entry, page.locator('.begin a[href="#reading-tracks"]')):
            box = link.bounding_box()
            assert box and box["y"] + box["height"] <= h, (w, h, box)
        assert page.locator('.mast a[href="ch08.html#fig-activation_atlas"]').is_visible()
        overflow = page.locator(
            ".topbar-left,.topbar-right,.mast h1,.begin,.research-entry,.research-entry li a,"
            ".track-list,.track-list td,.river-view,.river-log"
        ).evaluate_all("items => items.filter(e => e.scrollWidth > e.clientWidth + 1).map(e => e.outerHTML.slice(0,60))")
        assert not overflow, (w, font, overflow)
        menu = page.locator("#menu-toggle")
        menu.press("Enter")
        assert page.locator('#sidebar a[href="ch01.html"]').is_visible()
        menu.press("Escape" if js else "Enter")
        assert not page.locator("#sidebar").is_visible()
        page.locator('.begin a[href="#reading-tracks"]').click()
        assert 51 <= heading.bounding_box()["y"] < h
    page.set_viewport_size(dict(width=390, height=830))
    bit, chart = page.locator(".river-bit > span"), page.locator(".river-pair > span")
    assert page.locator(".river-log tbody td:first-of-type").all_inner_texts() == ["4", "4"]
    mean = page.locator('.river-view input[value="mean"]')
    assert mean.is_checked() and not bit.first.is_visible() and not chart.first.is_visible()
    mean.press("ArrowRight")
    assert bit.first.is_visible() and bit.all_inner_texts() == ["Yes", "No"]
    assert not chart.first.is_visible()
    page.locator(".river-view label:last-child").tap()
    assert chart.first.is_visible()
    assert [" ".join(t.split()) for t in chart.all_inner_texts()] == ["2 to 6", "6 to 2"]
    page.locator(".river-view label:first-of-type").tap()
    assert mean.is_checked() and not chart.first.is_visible()
    page.emulate_media(media="print")
    assert page.locator(".river-view").is_hidden()
    assert bit.first.is_visible() and chart.first.is_visible()
    page.emulate_media(media="screen")
    print("PASS reading tracks, contents and river exercise", "with scripts" if js else "without scripts")
    entry.press("Enter")
    page.wait_for_url(origin + "companion.html")
    assert page.locator(f'article a[href="{RESEARCHER_GUIDE}"]').is_visible()
    for chapter, _, _, numbers in GROUPS:
        page.goto(origin + f"ch{chapter:02}.html")
        links = page.locator(".chapter-studies")
        if len(numbers) > 1:
            links.locator("summary").press("Enter")
        for n in numbers:
            assert links.locator(f'a[href="study{n:02}.html"]').is_visible(), (chapter, n)
    print("PASS companion and chapter links", "with scripts" if js else "without scripts")


def check_site(browser, origin):
    failures = []

    def connect(js):
        page = browser.new_page(has_touch=True, java_script_enabled=js, reduced_motion="reduce")
        page.set_default_timeout(4000)
        page.set_default_navigation_timeout(20000)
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
    check_preface(page, origin, True)
    check_preface(plain, origin, False)
    page.set_viewport_size(dict(width=1280, height=820))
    page.goto(origin)
    for query in ("research companion", "researcher compendium", "14 studies"):
        page.locator("#search-input").fill(query)
        page.locator('.search-item[href="companion.html"]:first-child').wait_for()
        page.locator("#search-input").clear()
    links = page.locator('.roadmap a[href*="#fig-"]').evaluate_all("links => links.map(a => a.getAttribute('href'))")
    assert links == [f"ch{x.chapter:02d}.html#fig-{key}" for key, x in PART_FIGURES.items()]
    for key, figure in {**DIAGRAMS, **EXPERIMENTS}.items():
        page.locator("#search-input").fill(f"Figure {figure.number}")
        page.locator(f'.search-item[href$="#fig-{key}"]').wait_for()
    for key, x in EXPERIMENTS.items():
        href = f"ch{x.chapter:02d}.html#fig-{key}"
        href = BOOKMARKS.get(href, href)
        page.goto(origin + href)
        assert page.locator(f"#fig-{key}.ready").is_visible() and page.locator(".katex").count()
        exercise(page, key)
        page.emulate_media(media="print")
        assert page.locator(f"#fig-{key} .static-example").is_visible() and page.locator(f"#fig-{key} form").is_hidden()
        if key == "cancellation":
            assert page.locator(".mass-maps svg:visible").count() == 2
        page.emulate_media(media="screen")
        plain.goto(origin + href)
        assert plain.locator(f"#fig-{key} .static-example").inner_text() == EXPERIMENTS[key].example
        if key == "cancellation":
            assert plain.locator(".mass-maps svg:visible").count() == 2
        print(f"PASS {key}, reset, print and no-script")

    chapters = {int(x.number.split(".")[0]) for x in (*DIAGRAMS.values(), *EXPERIMENTS.values())}
    seen = set()
    pages = ["index.html", *(f"ch{n:02d}.html" for n in sorted(chapters)),
             "companion.html", *(s["slug"] for s in studies())]
    for slug in pages:
        page.goto(origin + slug)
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
            assert not overflow, (slug, width, overflow)
    assert seen == {"fig-" + key for key in DIAGRAMS}
    check_recorded_labs(page, origin)
    check_memory_labs(page, origin)
    assert not failures, failures
    print(f"PASS {len(seen)} diagrams, {len(EXPERIMENTS)} experiments and home at 320, 390 and 1280 px")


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
