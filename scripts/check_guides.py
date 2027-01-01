"""Check the built illustrated glossary, lookup dialogs and return to reading."""

from editions import TERM_PAGE
from functools import partial
from http.server import ThreadingHTTPServer
from shutil import which
from threading import Thread

from playwright.sync_api import sync_playwright

from check_figures import DOCS, QuietHandler
from guide_drawings import PLOTS

LAYOUTS = [(320, "dark", "sans"), (390, "light", "serif"), (1280, "light", "serif")]

# Check the labels in SVG units, so clipping can't be masked by a smaller preview.
AUDIT = """async () => {
  const problems = [];
  document.body.getBoundingClientRect();
  await document.fonts.ready;
  const qa = s => Array.from(document.querySelectorAll(s));
  for (const el of qa('.guide-page,.chapter-glossary,.term-example,.definition,.guide-check,.word-body,.guide-row,.guide-nav,.lookup[open],.lookup-body')) {
    if (el.scrollWidth > el.clientWidth + 1)
      problems.push([el.id || el.className, el.scrollWidth - el.clientWidth]);
  }
  for (const svg of qa('.word-body figure > svg')) {
    if (!svg.getClientRects().length) continue;
    const box = svg.viewBox.baseVal;
    for (const t of svg.querySelectorAll('text')) {
      const b = t.getBBox();
      if (b.x < -.5 || b.y < -.5 || b.x+b.width > box.width+.5 || b.y+b.height > box.height+.5)
        problems.push([svg.closest('section').id, t.textContent, b.x, b.y, b.width, b.height]);
    }
  }
  for (const el of qa('.katex-error')) problems.push(['math', el.textContent]);
  return problems;
}"""

# A real keyboard round trip is tested separately from this exhaustive check.
LOOKUPS = """async audit => {
  const problems = [];
  const dlg = document.querySelector('.lookup');
  for (const a of document.querySelectorAll('.guide-nav [data-lookup]')) {
    a.focus({preventScroll:true});
    a.click();
    const start = Date.now();
    while (!dlg.open && Date.now()-start < 5000)
      await new Promise(resolve => setTimeout(resolve, 10));
    const entry = dlg.querySelector('.definition');
    const full = document.querySelector('.full-guide').href + '#' + a.dataset.lookup;
    if (!dlg.open || !entry || entry.querySelector('details') ||
        !entry.querySelector('.word-credit a') || entry.querySelector('#lookup-heading').textContent !== a.textContent ||
        dlg.querySelector('.lookup-bar a').href !== full || !dlg.contains(document.activeElement)) {
      problems.push(['lookup', a.textContent]);
    } else {
      problems.push(...await audit());
    }
    dlg.querySelector('button').click();
    if (dlg.open || document.activeElement !== a) problems.push(['return focus', a.textContent]);
  }
  return problems;
}"""


def check_guides(browser, origin):
    failures = []
    page = browser.new_page(reduced_motion="reduce")
    page.set_default_timeout(12000)
    page.set_default_navigation_timeout(30000)
    page.on("pageerror", lambda e: failures.append(str(e)))
    page.on("response", lambda r: failures.append(r.url) if r.status >= 400 else None)

    def local_only(route):
        if route.request.url.startswith(origin):
            route.continue_()
        else:
            failures.append(route.request.url)
            route.abort()

    page.route("**/*", local_only)
    get = page.locator

    def layout(width, theme, font):
        page.set_viewport_size({"width": width, "height": 860})
        page.evaluate("""([theme, font]) => Object.assign(document.documentElement.dataset, {theme, font})""",
                      [theme, font])

    page.goto(origin + "glossary.html")
    directory = get(".guide-row .word-list a").evaluate_all(
        "links => links.map(a => a.getAttribute('href'))")
    assert len(set(directory)) == len(directory)
    assert get(".guide-row").count() == 21
    for settings in LAYOUTS:
        layout(*settings)
        assert not (errors := page.evaluate(AUDIT)), (settings, errors)
    for query, first in [("SVD", "guide06.html#singular-value-decomposition"),
                         ("chapter 15", "guide15.html#gauge-symmetry"),
                         ("SiLU", "guide07.html#silu"), ("unknown term", None)]:
        get("#find-term").fill(query)
        shown = get(".word-list a:visible")
        if first:
            assert shown.first.get_attribute("href") == first
        else:
            assert shown.count() == 0
    get("#find-term").fill("")
    assert get(".word-list a:visible").count() == len(directory)
    get("#search-input").fill("SVD")
    assert get(".search-item").first.get_attribute("href") == "guide06.html#singular-value-decomposition"
    print("PASS chapter picker, aliases, book search and no-match recovery")

    diagrams, linked, first_uses = 0, [], 0
    for n in range(1, 22):
        name = f"guide{n:02}.html"
        page.goto(origin + name)
        terms = get(".definition").evaluate_all("es => es.map(e => e.id)")
        copy = get(".definition").evaluate_all("es => es.map(e => e.querySelector('p').textContent)")
        assert [f"{name}#{key}" for key in terms] == [s for s in directory if s.startswith(name)]
        assert get(".definition .word-credit a").count() >= len(terms)
        diagrams += get(".word-body figure > svg[role=img][aria-label]").count()
        answer = get(".guide-check details p")
        assert not answer.is_visible()
        get(".guide-check summary").press("Enter")
        assert answer.is_visible()
        for settings in LAYOUTS:
            layout(*settings)
            errors = page.evaluate(AUDIT)
            assert not errors, (name, settings, errors)
        complete = dict(zip(terms, copy, strict=True))
        units = {TERM_PAGE.get((n, key), 0) for key in complete}
        for study in sorted(units):
            terms = [k for k in complete if TERM_PAGE.get((n, k), 0) == study]
            copy = [complete[k] for k in terms]
            heading = f"Study {study}" if study else f"Chapter {n}"
            slug = f"study{study:02}.html" if study else f"ch{n:02}.html"
            page.goto(origin + slug)
            linked.extend(f"{name}#{key}" for key in terms)
            assert get(".chapter-text + #glossary:last-child").count() == 1
            assert get("#glossary h2").inner_text() == heading + " glossary"
            assert get("#glossary .full-guide").get_attribute("href") == name
            assert get("#glossary .definition > p:visible").all_text_contents() == copy
            assert get("#glossary .term-example[open]").count() == 0
            assert get("#glossary .definition").evaluate_all("es => es.map(e => e.id)") == [
                "glossary-" + key for key in terms]
            links = get(".guide-nav [data-lookup]").evaluate_all("as => as.map(a => a.hash)")
            assert links == [f"#glossary-{key}" for key in terms]
            get(".term-example").evaluate_all("es => es.forEach(e => e.open = true)")
            for settings in reversed(LAYOUTS):
                layout(*settings)
                assert not (errors := page.evaluate(AUDIT)), (n, settings, errors)
            get(".term-example").evaluate_all("es => es.forEach(e => e.open = false)")
            if n == 1:
                get(".guide-link").click()
                page.wait_for_url("**/ch01.html#glossary")
                assert 52 <= get("#glossary-heading").bounding_box()["y"] < 160
                get("#glossary-measurement summary").press("Enter")
                assert get("#glossary-measurement figure").is_visible()
                page.evaluate("window.dispatchEvent(new Event('beforeprint'))")
                assert get(".term-example[open]").count() == len(terms)
                page.evaluate("window.dispatchEvent(new Event('afterprint'))")
                assert get(".term-example[open]").count() == 1
            assert get(".term-link").count() == len(terms), (n, terms)
            errors = page.evaluate(f"() => ({LOOKUPS})({AUDIT})")
            assert not errors, (n, errors)
            first_uses += get(".term-link").count()
            assert not get("code .term-link, .math-inline .term-link, figure .term-link, a .term-link").count()
            if n == 7:
                a = get(".term-link[data-lookup=silu]").first
                a.evaluate("el => el.scrollIntoView({block:'center',behavior:'instant'})")
                before = page.evaluate("scrollY")
                a.press("Enter")
                get("dialog[open] #lookup-heading").wait_for()
                assert get("#lookup-heading").inner_text() == "SiLU"
                page.keyboard.press("Escape")
                get("dialog[open]").wait_for(state="detached")
                assert a.evaluate("el => el === document.activeElement")
                assert abs(page.evaluate("scrollY") - before) < 2
                get(".guide-nav [data-lookup=symmetric-ring]").press("Enter")
                get('dialog[open] a[href$="#fig-cancellation"]').press("Enter")
                get("dialog[open]").wait_for(state="detached")
                page.wait_for_url("**/ch07.html#fig-cancellation")
        print(f"PASS Chapter {n:2} · {len(complete)} lookups, self-check and layouts")
    assert sorted(directory) == sorted(linked) and diagrams == len(PLOTS)
    plain = browser.new_page(java_script_enabled=False, reduced_motion="reduce",
                             viewport={"width": 390, "height": 844})
    plain.goto(origin + "ch01.html")
    plain.locator(".guide-link").click()
    plain.wait_for_url("**/ch01.html#glossary")
    assert plain.locator("#glossary .definition > p:visible").count() == 5
    plain.goto(origin + "ch07.html")
    plain.locator(".guide-nav [data-lookup=gelu]").click()
    plain.wait_for_url("**/ch07.html#glossary-gelu")
    plain.locator("#glossary-gelu summary").click()
    assert plain.locator("#glossary-gelu figure svg").is_visible()
    plain.locator(".full-guide").click()
    plain.wait_for_url("**/guide07.html")
    plain.locator(".guide-check summary").press("Enter")
    assert plain.locator(".guide-check details p").is_visible()
    # A reader following an older bookmark without JavaScript must see
    # the entire link underneath the sticky toolbar.
    plain.emulate_media(reduced_motion="no-preference")
    for old, new in [("guide05.html#hasse-derivative", "study01.html#polynomial-values-and-multiplicities"),
                     ("guide05.html#proximity-gap", "study01.html#checks-on-a-random-combination"),
                     ("ch14.html#fig-box_grid", "study03.html#fig-box_grid"),
                     ("ch15.html#theorem-15-19", "study10.html#theorem-15-19"),
                     ("ch18.html#lab-g", "study11.html#lab-g")]:
        plain.goto(origin + old)
        link = plain.locator(".moved-heading:target")
        link.wait_for(state="visible")
        toolbar = plain.locator(".topbar").bounding_box()
        assert link.bounding_box()["y"] >= toolbar["y"] + toolbar["height"], old
        link.click()
        plain.wait_for_url(origin + new)
        assert plain.locator("#" + new.split("#")[1]).is_visible()
        page.goto(origin + old, wait_until="commit")
        page.wait_for_url(origin + new)
    print("PASS older glossary, figure, theorem and lab links with and without scripts")
    plain.close()
    page.close()
    assert not failures, failures
    print(f"PASS {len(linked)} entries, {diagrams} illustrations, {first_uses} in-text links and no-script")


def main():
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=str(DOCS))) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(executable_path=which("chromium"))
                check_guides(browser, f"http://127.0.0.1:{server.server_port}/")
                browser.close()
        finally:
            server.shutdown()


if __name__ == "__main__":
    main()
