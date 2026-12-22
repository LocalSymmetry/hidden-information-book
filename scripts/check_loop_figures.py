"""Test the recorded Chapter 18 figures at every setting. No Internet access."""
from pathlib import Path
from shutil import which
from playwright.sync_api import sync_playwright
from loop_figures import DATA, chord_table, number, mass_rows

ROOT = Path(__file__).resolve().parents[1]
ORIGIN = "http://127.0.0.1/"
DOCS = ROOT / "docs"


def exercise(browser, width, scripts=True, snap=None):
    page = browser.new_page(viewport={"width": width, "height": 890},
                            java_script_enabled=scripts, offline=True)
    page.set_default_timeout(5000)
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    def local(route):
        url = route.request.url
        path = (DOCS / url.removeprefix(ORIGIN)).resolve()
        if url.startswith(ORIGIN) and path.is_relative_to(DOCS) and path.is_file():
            route.fulfill(path=path)
        else:
            route.abort()
    page.route("**/*", local)
    early = browser.new_page(viewport={"width": width, "height": 890},
                             java_script_enabled=scripts, offline=True)
    early.set_default_timeout(5000)
    early.route("**/*", local)
    early.on("pageerror", lambda exc: errors.append(str(exc)))
    for use, slug in ((early, "study13.html"), (page, "study14.html")):
        use.goto(ORIGIN + slug)
        if scripts and width == 320:
            use.evaluate("""Object.assign(document.documentElement.dataset,{theme:'dark',font:'sans'})""")
        use.evaluate("document.fonts.ready")
    left = early.locator("#fig-signed_writes")
    right = page.locator("#fig-probability_chord")
    mass = page.locator("#fig-mass_room")
    assert mass.locator(".mr-cell").count() == 64
    assert mass.locator('[data-room="yes"]').inner_text() == "38"
    assert mass.locator('[data-room="min"]').inner_text() == "94.5314%"
    assert left.locator("button").count() == 72
    assert right.locator('[data-knot="gain"]').inner_text() == "0.002096 nats"
    assert "−0.015073" in left.locator(".lw-readout").inner_text()
    for i, el in enumerate((left, right, mass)):
        assert el.evaluate("""node => [node,...node.querySelectorAll('.loop-example,.lw-grid,.lc-numbers,.lw-total,.mr-grid,.mr-info')]
            .every(e => e.scrollWidth<=e.clientWidth+1)"""), (width, i)
        if snap:
            el.screenshot(path=snap / f"loop-{width}-{i}.png")
    if scripts:
        live = DATA["signed"]
        for k in range(3):
            left.locator("select").select_option(str(k))
            totals = [number(v) for v in live["by_pass"][k]]
            assert left.locator(".lw-total").all_text_contents() == totals
            labels = left.locator("button").evaluate_all("bs => bs.map(b => b.getAttribute('aria-label'))")
            for i, label in enumerate(labels):
                s, j = divmod(i, 18)
                expected = live["reads"][s][j] * live["prices"][s][k][j]
                assert label.endswith(number(expected, 7)), (s, j, label)
        left.locator('[data-site="17"]').press("Home")
        left.locator('[data-site="0"]').press("ArrowRight")
        assert left.evaluate("""el => {
            const from = el.querySelector('[data-site="0"]').getBoundingClientRect();
            const to = el.querySelector('[aria-pressed="true"]').getBoundingClientRect();
            return to.x > from.x && Math.abs(to.y - from.y) < 1;
        }"""), width
        left.locator('[data-site="70"]').click()
        assert "Pass 4" in left.locator(".lw-readout").inner_text()
        slider = right.locator("input")
        slider.press("Home")
        for i, row in enumerate(chord_table()):
            if i:
                slider.press("ArrowRight")
            for key in ("q", "mass", "weight", "mix"):
                observed = right.locator(f'[data-knot="{key}"]').inner_text()
                assert observed == f"{row[key]:.2%}", (i, key, observed, row[key], slider.input_value())
            assert right.locator('[data-knot="gain"]').inner_text() == f"{row['gain']:.6f} nats"
            assert abs(float(right.locator(".lc-bottom").get_attribute("y")) + 4.5 - row["lower"]) < .0001
        values = mass.evaluate("""node => {
            const buttons = [...node.querySelectorAll('.mr-cell')];
            const slider = node.querySelector('input');
            const values = [];
            for (let i=900;i<=1000;i++) {
                slider.value=i;
                slider.dispatchEvent(new Event("input"));
                values.push([buttons.map(b=>b.dataset.ok).join(""),Number(node.querySelector('[data-room="yes"]').textContent)]);
            }
            return values;
        }""")
        rows = mass_rows()
        for tick, (keys,count) in enumerate(values, 900):
            expected = "".join(str(int(r["minimum"] <= tick/1000)) for r in rows)
            assert keys == expected and count == expected.count("1")
        mass.locator("input").press("Home")
        mass.locator(".mr-cell").nth(28).press("ArrowLeft")
        assert mass.locator('[data-room="label"]').inner_text() == "Pair 28"
        assert "over" in mass.locator('[data-room="result"]').inner_text()
        mass.locator(".mr-cell").nth(63).click()
        assert mass.locator('[data-room="label"]').inner_text() == "Pair 64"
        page.evaluate("window.dispatchEvent(new Event('beforeprint'))")
        early.evaluate("window.dispatchEvent(new Event('beforeprint'))")
        assert mass.locator('[data-room="yes"]').inner_text() == "38"
        assert mass.locator('[data-room="label"]').inner_text() == "Pair 29"
        assert "−0.015073" in left.locator(".lw-readout").inner_text()
        assert slider.input_value() == "8"
        page.evaluate("window.dispatchEvent(new Event('afterprint'))")
        early.evaluate("window.dispatchEvent(new Event('afterprint'))")
        assert mass.locator('[data-room="yes"]').inner_text() == "0"
        assert mass.locator('[data-room="label"]').inner_text() == "Pair 64"
        assert slider.input_value() == "16" and left.locator("select").input_value() == "2"
    else:
        assert mass.locator("input").is_hidden()
        assert left.locator("select").is_hidden() and right.locator("input").is_hidden()
    assert not errors, errors
    early.close()
    page.close()
    print("PASS", width, "scripted" if scripts else "static")


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=which("chromium"))
        for width in (320, 390, 600, 760, 1280):
            exercise(browser, width)
        for width in (320, 1280):
            exercise(browser, width, scripts=False)
        browser.close()
