"""Exercise comparison tables, formula layout and keyboard navigation offline.

Run after build_site.py. A finite set of weights checks arithmetic, while the
chapter and the explanations in the table justify universal cancellations.
"""

from fractions import Fraction
from functools import partial
from http.server import ThreadingHTTPServer
from itertools import product
from math import cos, exp, fsum, isclose, log, pi, radians, sin, sqrt, tanh
from shutil import which
from statistics import median
from threading import Thread

from check_figures import DOCS, QuietHandler
from playwright.sync_api import sync_playwright

# Hand-derived signatures, in Ring, Ray, Axes, Triangles, Origin order.
ANSWERS = {
    "Identity": "00000",
    "ReLU": "00100",
    "Two ReLU layers": "00110",
    "Squared ReLU": "11110",
    "tanh": "01010",
    "Sigmoid": "01011",
    "SiLU": "11100",
    "Softplus": "11101",
    "SwiGLU": "11110",
    "ELU": "11110",
    "Exponential": "11111",
    "Biased ReLU": "11111",
}


def check_river(page, base):
    page.goto(base + "ch01.html#fig-river_table")
    root = page.locator(".river-table")
    # Sweep the square in half-foot steps. The general formulas in the
    # reading, rather than the grid, prove the positive entries.
    answers = [[{} for _ in range(5)] for _ in range(6)]
    for u, v in product(range(17), repeat=2):
        x, y = u / 2, v / 2
        reports = (x + y, y - x, max(x, y), tuple(sorted((x, y))), (x + y, y > x), (x + y, x + 3 * y))
        queries = ((x + y) / 2, y > x, abs(y - x), max(x, y), y)
        m, w = (x + y) / 2, (x + 3 * y) / 4
        assert (3 * m - 2 * w, 2 * w - m) == (x, y)
        for row, report in zip(answers, reports):
            for col, target in zip(row, queries):
                col.setdefault(report, set()).add(target)
    grid = [all(len(group) == 1 for group in column.values()) for row in answers for column in row]
    tests = root.evaluate("""root=>[...root.querySelectorAll("td button")].map(b=>{
        b.click();
        const result = root.querySelector(".atlas-result");
        const marker = result.querySelector("rect");
        return [b.textContent, b.getAttribute("aria-label"), result.innerText,
                marker && [(Number(marker.getAttribute("x"))-19)/15,
                           (139-Number(marker.getAttribute("y")))/15]];
    })""")
    assert len(tests) == 30
    for index, (mark, label, detail, marker) in enumerate(tests):
        yes = grid[index]
        assert (mark == "✓") == yes and ("Always recoverable" in label) == yes
        assert (marker is None) == yes and ("Yes." in detail) == yes
        if not yes:
            x, y = marker
            i, j = divmod(index, 5)
            assert (x + y, y - x, max(x, y), sorted((x, y)), (x + y, y > x), (x + y, x + 3 * y))[i] == (
                8,
                4,
                6,
                [2, 6],
                (8, True),
                (8, 20),
            )[i]
            assert ((x + y) / 2, y > x, abs(y - x), max(x, y), y)[j] != (4, True, 4, 6, 6)[j]
    after = root.locator(".atlas-result").inner_text()
    page.evaluate("window.dispatchEvent(new Event('beforeprint'))")
    assert root.locator("[data-initial]").get_attribute("aria-pressed") == "true"
    page.evaluate("window.dispatchEvent(new Event('afterprint'))")
    assert root.locator(".atlas-result").inner_text() == after
    print("PASS 30 river comparisons, 289 days and all counterexamples")


def check_short_screens(page, base):
    for n in (1, 8):
        for width in (320, 390, 1320):
            # Begin each case at its own width. Browser scroll anchoring after
            # resizing can move the intended cell between scrolling and clicking.
            page.set_viewport_size(dict(width=width, height=720))
            page.goto(base + f"ch{n:02d}.html")
            page.evaluate("""async ()=>{
              document.body.getBoundingClientRect();
              await document.fonts.ready;
              await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)));
            }""")
            root = page.locator(".atlas")
            target = root.locator("tbody tr").nth(4).locator("td button").nth(2)
            target.evaluate("""async e=>{
              e.scrollIntoView({block:'start',behavior:'instant'});
              await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)));
              if (e.getBoundingClientRect().top>170)
                e.scrollIntoView({block:'start',behavior:'instant'});
            }""")
            target.click()
            row = root.locator("thead").bounding_box()
            assert abs(row["y"] - page.locator(".topbar").bounding_box()["height"]) < 2, (
                n,
                width,
                row,
                target.bounding_box(),
                page.locator(".topbar").bounding_box(),
            )
            assert row["y"] + row["height"] <= target.bounding_box()["y"] + 1
            root.locator("thead .atlas-jump").click()
            details = root.locator(".atlas-result:focus").bounding_box()
            assert 52 <= details["y"] <= 720 - details["height"]
            root.locator(".atlas-result + .atlas-jump").click()
            assert target.evaluate("b=>b===document.activeElement")
    print("PASS sticky headings, explanation links and return to selection on short screens")


def check_other_diagrams(page, base):
    page.goto(base + "study03.html")
    labels = page.locator(".matches tbody td").all_text_contents()
    assert len(labels) == 16
    for (x, y), label in zip(product(range(4), repeat=2), labels):
        yes = lambda t: "Yes" if t else "No"
        assert label == yes(x == y) + " → " + yes((x + 1) % 4 == y)
    assert sum(v != "No → No" for v in labels) == 8

    page.goto(base + "study08.html")
    for tr, k in zip(page.locator(".shear-paths tbody tr").all(), (1, 8, 32), strict=True):
        pts = tr.locator("polyline").get_attribute("points").split()
        heights = [min(i % (2 * k), 2 * k - i % (2 * k)) / 2 for i in range(65)]
        assert [tuple(map(float, pt.split(","))) for pt in pts] == [
            (4 + 3.5 * i, 90 - 5 * x) for i, x in enumerate(heights)
        ]
        m = median(heights[1:])
        total = sum(abs(x - m) for x in heights[1:])
        assert tr.locator("td").all_text_contents()[1:] == [f"{m:g}", f"{total:g}", f"1/{64 + total:g}"]
    trees = page.locator(".tree-table tbody tr")
    for i, (letters, ranks, tenths, halves) in enumerate(
        (("abcd", "11", 1.3716, 19.25), ("abcd", "12", 1.4576, 19), ("acbd", "44", 2.3856, 35))
    ):
        tr = trees.nth(i)
        assert "".join(tr.locator("text").all_text_contents()) == letters + ranks
        assert list(map(float, tr.locator("td").all_text_contents()[1:])) == [tenths, halves]
    assert page.locator(".tree-winner").all_text_contents() == ["1.3716", "19.0000"]
    page.goto(base + "study10.html")
    for chart, shared in zip(page.locator(".read-graphs svg").all(), (1, 2, 3), strict=True):
        assert chart.locator("text").all_text_contents() == list("ABC")
        assert chart.locator('circle[stroke="var(--violet)"]').count() == shared
    print("PASS cyclic substitutions, shear trajectories, tree ranks, costs and shared cells")


def check_atlas(page, base):
    page.goto(base + "ch08.html#fig-activation_atlas")
    root = page.locator(".atlas")
    assert root.locator("tbody th").all_text_contents() == list(ANSWERS)
    cells = root.evaluate("""root => [...root.querySelectorAll("td button")].map(b => {
      b.click();
      const name = root.querySelector(".atlas-result strong").textContent;
      const reason = root.querySelector(".atlas-result p + p").textContent;
      return [name, reason, b.textContent, b.getAttribute("aria-label"),
              root.querySelectorAll("td [aria-pressed=true]").length];
    })""")
    assert len(cells) == 60
    patterns = ("Ring", "Ray", "Axes", "Triangles", "Origin")
    for i, (probe, expected) in enumerate(ANSWERS.items()):
        for j, name in enumerate(patterns):
            title, reason, symbol, label, selected = cells[5 * i + j]
            assert selected == 1 and title == probe + " · " + name
            assert label.startswith(probe + ", " + name + ", ")
            if expected[j] == "1":
                assert symbol == "✓" and label.endswith("visible")
                assert "One choice works." in reason and "F =" in reason
                assert abs(float(reason.split()[-1].replace("−", "-"))) > 1e-5
            else:
                assert symbol == "0" and label.endswith("silent")
                assert reason.startswith("Zero for every choice of weights.") and len(reason) > 70

    # Match the worked numbers in the extra table with all of the individual
    # cell explanations. Read the values before adding mobile column labels.
    panel = page.locator("#activation-readings")
    panel.locator("summary").press("Enter")
    numeric = panel.locator("tbody tr").evaluate_all("""rows => rows.map(row => [...row.cells].map(
        cell => (cell.querySelector(".column-value") || cell).textContent.trim()))""")
    assert len(numeric) == len(ANSWERS)
    for i, (probe, expected) in enumerate(ANSWERS.items()):
        row = numeric[i]
        assert row[0] == probe and len(row) == 7
        for j, char in enumerate(expected):
            reading = float(row[2 + j].replace("−", "-"))
            if char == "0":
                assert reading == 0
            else:
                answer = cells[5 * i + j][1].split()[-1]
                assert reading == float(answer.replace("−", "-")), (probe, j, reading, answer)
    panel.locator("summary").press("Enter")
    headers = root.locator(".cover-test")
    assert headers.count() == len(patterns)
    # Check all 32 choices of columns. The hatch must not disclose the answer.
    observed = root.evaluate("""root => {
      const headers = [...root.querySelectorAll(".cover-test")];
      const cases = [];
      for(let mask=0; mask<32; mask++){
        headers.forEach((b,j)=>{
          if ((b.getAttribute("aria-pressed")==="true") !== Boolean(mask & (1<<j))) b.click();
        });
        const covered = [...root.querySelectorAll("td.covered")];
        const stillVisible = [...root.querySelectorAll("td button")].filter(b => !b.hidden);
        cases.push([
          root.querySelector(".covered-count [role=status]").textContent,
          new Set(covered.map(c=>getComputedStyle(c).background)).size,
          covered.length, stillVisible.length, stillVisible.filter(b=>b.tabIndex===0).length
        ]);
      }
      return cases;
    }""")
    cases = []
    for mask, (note, backgrounds, hidden, visible, stops) in enumerate(observed):
        kept = [j for j in range(5) if not mask & (1 << j)]
        n = len({tuple(row[j] for j in kept) for row in ANSWERS.values()})
        cases.append(n)
        assert hidden == 12 * (5 - len(kept)) and visible == 60 - hidden
        assert backgrounds == int(bool(hidden)) and stops == int(bool(visible)), (mask, backgrounds)
        if mask:
            assert str(n) + " answer patterns" in note if kept else "all the rows look alike" in note, (
                note
            )
    assert cases[0] == cases[1] == cases[2] == 9
    assert all(n < 9 for n in cases[3:])
    root.locator(".covered-count button").press("Enter")
    headers.nth(1).press("Enter")
    root.locator("[data-initial]").focus()
    moves = [
        ("Home", "Ring"),
        ("ArrowRight", "Axes"),
        ("ArrowUp", "Axes"),
        ("End", "Origin"),
        ("ArrowLeft", "Triangles"),
        ("ArrowDown", "Triangles"),
    ]
    for key, name in moves:
        page.keyboard.press(key)
        assert root.locator("td button:focus").get_attribute("aria-label").split(", ")[1] == name
        assert root.locator("td button:focus").get_attribute("aria-pressed") == "true"
    page.keyboard.press("ArrowDown")
    selected = root.locator(".atlas-result strong").text_content()
    assert selected == "Two ReLU layers · Triangles"
    page.evaluate("window.dispatchEvent(new Event('beforeprint'))")
    assert root.locator("td.covered").count() == 0
    assert root.locator(".atlas-result strong").text_content() == "ReLU · Triangles"
    page.evaluate("window.dispatchEvent(new Event('afterprint'))")
    assert root.locator("td.covered").count() == 12
    assert root.locator(".atlas-result strong").text_content() == selected
    print("PASS all 60 comparisons, 32 column selections, keyboard, print and restore")


SWEEP = """root => {
  const input = root.querySelector("input");
  const read = css => [...root.querySelectorAll(css)].map(e => e.textContent);
  const coords = css => [...root.querySelectorAll(css)].map(e =>
      [Number(e.getAttribute("cx")), Number(e.getAttribute("cy"))]);
  const cases = [];
  const n = Math.round((+input.max - +input.min) / +input.step);
  for(let i=0; i<=n; i++){
    input.value = String(+input.min + i*input.step);
    input.dispatchEvent(new Event("input", {bubbles:true}));
    const x = input.valueAsNumber;
    const text = input.getAttribute("aria-valuetext");
    if (!text || root.querySelector("[data-reading]").textContent !== text)
      throw new Error("Missing slider label");
    switch(root.dataset.visual) {
      case "tilt":
        cases.push([x, read("tbody td"), [coords("[data-vertex]"), coords("[data-projection]")]]); break;
      case "project":
        cases.push([x, [read("[data-dot]"), read("[data-output]"), read("[data-share]")],
                    coords("[data-image]")]); break;
      case "groups":
        cases.push([x, read(".averaged span"), [read(".query-errors b"),
                    [...root.querySelectorAll(".divide")].map(e => e.cellIndex),
                    [...root.querySelectorAll(".averaged i")].map(e => parseFloat(e.style.width))]]); break;
      case "hinge":
        cases.push([x, read("[data-calc]")[0].split(" = ").pop(), coords("[data-current]")]); break;
      case "rates":
        cases.push([x, read("[data-value]"), coords("[data-mode]")]); break;
      case "growth":
        cases.push([x, read("[data-a]"), coords("[data-point]")]); break;
      case "rounding":
        cases.push([x, read("[data-restored]"), coords("[data-selected]")]); break;
      case "corners":
        cases.push([x, read("tbody td"), [...root.querySelectorAll("circle")].map(dot =>
          (+dot.getAttribute("r") / 18) ** 2)]); break;
      case "swap":
        cases.push([x, read("td[data-a],td[data-b]"), read("[data-ratio]")]); break;
    }
  }
  return cases;
}"""


def number(s):
    return float(s.replace("−", "-"))


def check_angle(degrees, values, coords):
    a = radians(degrees)
    projections = [cos(i * pi / 3 - a) for i in range(6)]
    functions = [lambda x: max(x, 0), lambda x: max(x, 0) ** 2, tanh, lambda x: x / (1 + exp(-x))]
    assert len(values) == 12
    for i, fn in enumerate(functions):
        u, v = [fsum(fn(p) for p in projections[j::2]) for j in range(2)]
        displayed = [number(x) for x in values[3 * i : 3 * i + 3]]
        assert all(
            abs(actual - expected) <= 0.00005001
            for actual, expected in zip(displayed, (u, v, u - v), strict=True)
        )
        cancels = i in (0, 3) or degrees % 60 == 30
        assert (displayed[2] == 0) == cancels
    strips, feet = coords
    assert len(strips) == len(feet) == 6
    for i, (x, y) in enumerate(feet):
        d = 1.76 * 39 * projections[i]
        assert isclose(x, 108 + d * cos(a)) and isclose(y, 108 - d * sin(a))
    for (cx, cy), index in zip(strips, (0, 2, 4, 1, 3, 5), strict=True):
        assert isclose(cx, 123 + 97 * projections[index])
        assert cy in ((56, 41) if index % 2 == 0 else (147, 132))
        assert sum(abs(x - cx) < 14 and y == cy for x, y in strips) == 1


def check_projected_keys(degrees, values, coords):
    angles, answers, shares = values
    u, v = cos(radians(degrees)), sin(radians(degrees))
    a, b = u + 2 * v, u - 3 * v
    for label, d, (cx, cy) in zip(angles, (a, b), coords, strict=True):
        assert abs(number(label) - d) <= 0.00005001
        assert isclose(cx, 130 + 31 * d * u) and isclose(cy, 130 - 31 * d * v)
    for t, answer, share in zip((1, 0, -1), answers, shares, strict=True):
        wa, wb = 2 * exp(t * a), 3 * exp(t * b)
        assert abs((10 * wa + 20 * wb) / (wa + wb) - number(answer)) <= 0.0005001
        assert (number(answer) == 16) == (degrees == 0 or t == 0)
        for s, w in zip(share.replace("%", "").split(" · "), (wa, wb), strict=True):
            assert abs(100 * w / (wa + wb) - float(s)) <= 0.05001


def check_partition(size, values, coords):
    errors, dividers, widths = coords
    assert dividers == [size] * 4
    assert len(values) == 16 and len(errors) == 5
    total = 0
    for i in range(4):
        original = [9 if i == j else 1 for j in range(4)]
        row = [Fraction(x) for x in values[4 * i : 4 * i + 4]]
        assert sum(row) == 12
        for j, v in enumerate(row):
            group = original[:size] if j < size else original[size:]
            assert v == Fraction(sum(group), len(group))
            assert abs(widths[4 * i + j] - 100 * (v - 1) / 8) < 0.001
        square = sum(((v - u) / 12) ** 2 for u, v in zip(original, row))
        total += square
        assert abs(number(errors[i]) - sqrt(square)) <= 0.00005001
    assert total / 4 == Fraction(2, 9)
    assert abs(number(errors[-1]) - sqrt(total / 4)) <= 0.00005001


def check_corner_keys(root):
    """Independently verify the four key sets in the picture and the worked example."""
    groups = root.locator("tbody tr").evaluate_all("""rows => rows.map(row =>
      [...row.querySelectorAll("circle")].map(node => {
        const {x, y, mass} = node.dataset;
        return [+x, +y, +mass, +node.getAttribute("cx"), +node.getAttribute("cy")];
      }))""")
    assert list(map(len, groups)) == [4, 2, 2, 3]
    for group, (xx, yy) in zip(groups, [(1, 4), (1, 0), (0, 4), (1, 4)], strict=True):
        for x, y, a, cx, cy in group:
            assert a > 0 and abs(cx - (60 + 20*x)) < 0.0001 and cy == 60 - 20*y
        moments = [fsum(a * x**i * y**j for x, y, a, *_ in group)
                   for i, j in [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]]
        for value, expected in zip(moments, [4, 0, 0, 4*xx, 0, 4*yy], strict=True):
            assert isclose(value, expected, abs_tol=1e-12)
    for s, t in product((-2, -0.5, 0, 0.5, 2), repeat=2):
        for group in groups[:2]:
            z = fsum(a * exp(x*s + y*t) for x, y, a, *_ in group)
            n = fsum(a * x * exp(x*s + y*t) for x, y, a, *_ in group)
            assert isclose(n / z, tanh(s), abs_tol=1e-12)


def check_practice_tables(page, base):
    for n, key, count in ((14, "seats", 9), (15, "mixing", 46), (18, "drift", 27)):
        page.goto(base + f"ch{n}.html")
        root = page.locator(f'[data-visual="{key}"]')
        slider = root.locator("input")
        initial = slider.input_value()
        status = root.locator("[role=status]").inner_text()
        step = float(slider.get_attribute("step"))
        slider.press("Home")
        for i in range(count):
            if i:
                slider.press("ArrowRight")
            x = float(slider.input_value())
            assert x == float(slider.get_attribute("min")) + i * step
            assert root.locator("[data-reading]").inner_text() == slider.get_attribute("aria-valuetext")
            if key == "seats":
                scores = list(map(number, root.locator(".seat-grid b").all_text_contents()))
                assert scores == [6, -6+x, 0, 8, -4, 2-x, 4, -8, -2]
                assert scores[6] + scores[1] + scores[5] == 0
                assert root.locator(".unexpected-score").count() == 2 * (x != 0)
            elif key == "mixing":
                # Evaluate the two quadratic forms on rotated unit vectors.
                c, s = cos(radians(x)), sin(radians(x))
                a, b = 3*c*c + s*s, c*c + 3*s*s
                values = root.locator("[data-first],[data-second],.mix-costs b").all_text_contents()
                for val, expected in zip(values, (a, b, a*a+b*b, 8, b*b), strict=True):
                    assert abs(number(val) - expected) < .000501
                assert root.locator("[data-axes]").get_attribute("transform") == f"rotate({-int(x)})"
            else:
                # Sum gains explicitly so the test does not share the chart's closed form.
                risks = []
                for t in range(1, 17):
                    norm = fsum(1.5**(2*j) for j in range(t))
                    risks.append(1/t + 1/norm + (x/1000)**2 * norm)
                best = 1 + risks.index(min(risks))
                assert root.locator(".best-risk span").inner_text() == str(best)
                msg = root.locator("[role=status]").inner_text()
                assert f"Stop after {best} passes" in msg
                assert ("eighth observation lowers" in msg) == (risks[7] < risks[6])
                for val, expected in zip(root.locator(".risk-stack b").all_text_contents(),
                                         risks[3:10], strict=True):
                    assert abs(number(val) - expected) < .000501
                assert root.locator(".risk-stack i+i").evaluate_all(
                    'bars => bars.every(b => getComputedStyle(b).backgroundImage.includes("gradient"))'
                )
        assert slider.input_value() == slider.get_attribute("max")
        for preset in root.locator("button[data-set]").all():
            preset.press("Enter")
            assert slider.input_value() == preset.get_attribute("data-set")
            assert preset.get_attribute("aria-pressed") == "true"
        slider.press("Home")
        saved = root.locator("[role=status]").inner_text()
        page.evaluate("window.dispatchEvent(new Event('beforeprint'))")
        assert slider.input_value() == initial and root.locator("[role=status]").inner_text() == status
        page.evaluate("window.dispatchEvent(new Event('afterprint'))")
        assert root.locator("[role=status]").inner_text() == saved
        print("PASS", count, key, "settings, including keyboard, presets and print")


def check_sliders(page, base):
    for n, key, count in (
        (7, "tilt", 181),
        (11, "hinge", 81),
        (12, "rates", 501),
        (13, "growth", 401),
        (16, "rounding", 101),
        (19, "project", 181),
        (19, "corners", 61),
        (20, "swap", 46),
        (21, "groups", 3),
    ):
        page.goto(base + f"ch{n:02d}.html")
        root = page.locator(f'[data-visual="{key}"]')
        slider = root.locator("input")
        initial = slider.input_value()
        if key == "corners":
            check_corner_keys(root)
        points = root.evaluate(SWEEP)
        assert len(points) == count
        for x, values, coords in points:
            if key == "tilt":
                check_angle(x, values, coords)
            elif key == "project":
                check_projected_keys(x, values, coords)
            elif key == "groups":
                check_partition(x, values, coords)
            elif key == "hinge":
                expected = max(1 - abs(x - 2), 0)
                assert isclose(float(values), expected, abs_tol=1e-12)
                assert isclose(coords[0][1], 138 - 120 * expected)
            elif key == "rates":
                for v, (cx, cy), rate in zip(values, coords, (10, 0.01, 0), strict=True):
                    expected = exp(-rate * 10**x)
                    assert isclose(cx, 236 + 100 * x) and isclose(cy, 198 - 174 * expected)
                    assert (
                        expected < 0.000001 if v.startswith("<") else abs(float(v) - expected) <= 5.01e-7
                    )
            elif key == "growth":
                params = [(1, 1), (0.2, 1), (0.7, 1), (-0.1, 1), (1.2, 2), (0.4, 2)]
                for v, (cx, cy), (a, b) in zip(values, coords, params, strict=True):
                    # The inverse coefficient satisfies a linear equation.
                    expected = 1 / (b / a + (100 - b / a) * exp(-2 * a * x))
                    assert isclose(cx, 8 + 6.25 * x) and isclose(cy, 96 - 88 * expected, abs_tol=1e-8)
                    assert (
                        expected < 0.0001 if v.startswith("<") else abs(float(v) - expected) <= 0.00005001
                    )
            elif key == "rounding":
                assert list(map(float, values)) == [int(x > 0.5), 0.5 * int(x > 0.25), int(x > 0.5)]
                assert [xy[0] for xy in coords] == [
                    152 + 66 * q for q in (x > 0.5, x > 0.25, 2 * (x > 0.5))
                ]
            elif key == "corners":
                # Closed forms independent of the diagram's weighted sums.
                mass = 2 * (x + 1/x)
                answer = 30 / (mass + 1)
                bottom = 1 / (1 + x**2)
                top = 1 - bottom
                expected = (1, mass, answer, 1, 4, 6, 0, mass, answer, 2 * bottom, mass, answer)
                for v, want in zip(values, expected, strict=True):
                    assert abs(float(v) - want) <= 0.000501, (x, v, want)
                shares = (top/2, top/2, bottom/2, bottom/2, 0.5, 0.5, top, bottom, top, bottom/2, bottom/2)
                for area, want in zip(coords, shares, strict=True):
                    assert isclose(area, want, abs_tol=1e-12), (x, area, want)
            elif key == "swap":
                q = 0.5 * log(x / (100 - x))
                for i, t in enumerate((-q, 0, q)):
                    a, b = exp(-t), exp(t)
                    assert isclose(float(values[2 * i]), (2 * a + 6 * b) / (a + b))
                    assert isclose(float(values[2 * i + 1]), (6 * a + 2 * b) / (a + b))
                    assert coords[i] == f"{round(100 * a / (a + b))}% · {round(100 * b / (a + b))}%"
        for b in root.locator("[data-set]").all():
            b.press("Enter")
            assert float(b.get_attribute("data-set")) == float(slider.input_value())
            assert b.get_attribute("aria-pressed") == "true"
        slider.press("End" if initial == slider.get_attribute("min") else "Home")
        value = slider.input_value()
        assert value != initial
        page.evaluate("window.dispatchEvent(new Event('beforeprint'))")
        assert slider.input_value() == initial
        page.evaluate("window.dispatchEvent(new Event('afterprint'))")
        assert slider.input_value() == value
        print("PASS", count, key, "settings, including presets and print")


AUDIT = r"""async ([width, theme, font]) => {
  Object.assign(document.documentElement.dataset,{theme, font});
  const all = s => [...document.querySelectorAll(s)];
  all("details").forEach(d=>d.open=true);
  document.body.getBoundingClientRect();
  await document.fonts.ready;
  await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
  const tests = ".content, .prose, .chapter-text, .theorem-box, .problem-card, .outline, " +
      "figure, .proof-body, .solution-body, .table-wrap, .math-block, .math-display, " +
      ".katex-display, .prose p, .prose :is(h1,h2,h3,h4,h5), .prose li, .prose summary";
  const errors = all(tests).filter(el=>el.clientWidth>0 && el.scrollWidth>el.clientWidth+2)
      .map(el=>[width, el.className, el.scrollWidth-el.clientWidth, el.innerText.slice(0,65)]);
  for(const el of all('.katex-error')) errors.push(['KaTeX', el.title, el.textContent]);
  if (width===1320) {
    for (const el of all('.prose p, .prose li, .prose td, .prose h3, .prose summary')){
      const raw = el.cloneNode(true);
      raw.querySelectorAll('.math-inline,.math-display,.math-block,code,pre,.katex,svg').forEach(e=>e.remove());
      if (/(?:\$\$|\$[^0-9. ]|[\\](?:math|left|frac|leq|big|sqrt|quad|operator|sum)|\*\*|\]\(|\x60)/.test(raw.textContent))
        errors.push(['markup', raw.textContent.slice(0,90)]);
    }
  }
  return [errors, all('.katex').length];
}"""


def check_layouts(page, base):
    issues = []
    math_count = 0
    checked = sorted(DOCS.rglob("*.html"))
    toggled = False
    for path in checked:
        page.goto(base + path.relative_to(DOCS).as_posix())
        for w, font, theme in ((1320, "serif", "light"), (390, "serif", "light"), (320, "sans", "dark")):
            page.set_viewport_size({"width": w, "height": 900})
            problems, n = page.evaluate(AUDIT, [w, theme, font])
            issues.extend((path.name, e) for e in problems)
            if w == 1320:
                math_count += n
            if not toggled and w == 320 and page.locator("table.row-view").count():
                choice = page.locator(".table-choice:visible").first
                table = choice.locator("xpath=following-sibling::div[1]/table")
                first = table.locator("tbody tr td .column-value").first.text_content()
                choice.press("Enter")
                assert choice.text_content() == "Read one row at a time"
                assert "row-view" not in table.get_attribute("class")
                choice.press("Enter")
                assert choice.text_content() == "Compare columns"
                assert "row-view" in table.get_attribute("class")
                assert first == table.locator("tbody tr td .column-value").first.text_content()
                toggled = True
    assert not issues, issues[:12]
    assert toggled and math_count > 0
    print("PASS", len(checked), "pages,", math_count, "math expressions at 1320, 390 and 320 px")


def check_reader_controls(page, base):
    page.goto(base)
    search = page.locator("#search-input")
    for q in ("activation atlas", "8.3"):
        search.fill(q)
        page.locator('#search-results a[href="ch08.html#fig-activation_atlas"]').first.wait_for()
        search.press("Escape")
    page.set_viewport_size({"width": 320, "height": 720})
    page.goto(base + "ch08.html")
    for td in page.locator(".atlas td button").all():
        td.evaluate("e => e.click()")
        assert page.locator(".atlas-result").evaluate("e=>e.clientWidth >= e.scrollWidth - 1")


def main():
    failures = []
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=str(DOCS))) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_port}/"
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch(executable_path=which("chromium"))

                def reader(js):
                    p = browser.new_page(reduced_motion="reduce", java_script_enabled=js)
                    p.set_default_timeout(10000)
                    p.on("pageerror", lambda e: failures.append(str(e)))
                    p.on("response", lambda r: failures.append(r.url) if r.status >= 400 else None)
                    p.route(
                        "**/*", lambda r: r.continue_() if r.request.url.startswith(base) else r.abort()
                    )
                    return p

                page = reader(True)
                check_river(page, base)
                check_atlas(page, base)
                check_other_diagrams(page, base)
                check_short_screens(page, base)
                check_sliders(page, base)
                check_practice_tables(page, base)
                check_reader_controls(page, base)
                plain = reader(False)
                for n in (1, 7, 8, 11, 12, 13, 14, 15, 16, 18, 19, 20, 21):
                    plain.goto(base + f"ch{n:02d}.html")
                    root = plain.locator("[data-visual]")
                    assert not root.locator(".vt-controls:visible, input:visible, button:visible").count()
                    assert root.locator("[role=status]:visible").count() == (2 if n == 19 else 1)
                    if n == 19:
                        corners = plain.locator('[data-visual="corners"]')
                        assert corners.locator("[data-answer]").all_text_contents() == ["5", "6", "5", "5"]
                        assert corners.locator("[data-slope]").all_text_contents() == ["1", "1", "0", "0.4"]
                    if n in (1, 8):
                        assert root.locator("td span:visible").count() == (30 if n == 1 else 60)
                plain.close()
                print("PASS numeric and alias search, narrow-screen explanations and static alternatives")
                check_layouts(page, base)
                browser.close()
        finally:
            server.shutdown()
    assert not failures, failures


if __name__ == "__main__":
    main()
