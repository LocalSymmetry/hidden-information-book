"""Make a statement comparison sheet from the current book and compiled Lean types.

Use check.py --review file.md. Each row below selects proof steps worth comparing
with a printed statement. Keep the status and scope in book/reference/THEOREMS.md.
"""
import hashlib
import re
import subprocess
from pathlib import Path

BOOK = Path(__file__).resolve().parents[1] / "book"
REPO = "https://github.com/LocalSymmetry/hidden-information-book"
H = "HiddenInformation."
A = "Vor.Gnomon.ActivationStructure."
W = "Gnomon.BlockWidth."
S = "Gnomon.Star."

# Only declarations compiled by check.py belong here. The index also records
# checks made in separate runs. Start with the short practitioner comparisons.
STEPS = {
    "15.1": [H + "balancing_bounds"],
    "U.5": [H + "cut_after_erasure"],
    "14.2": [H + "signed_error", H + "two_row_cost"],
    "18.2": [H + "Stopping." + n for n in ("successive", "earliest", "no_drift")],
    "1.1": [H + n for n in ("decoder_iff", "pair_error", "worst_error")],
    "1.2": [H + "first_loss"],
    "16.1": [H + "nearest_iff", H + "rounding_transport"],
    "17.3": [H + "allocation_regret"],
    "3.2": [H + "nuisance_and_target"],
    "8.1": [A + "silent_parity_decouple", A + "origin_vanish_of_antipodal_sum"],
    "8.2": [A + "largest_dilation_eventually_nonzero", A + "flat_dilation_contraction_zero"],
    "14.1": ["CorePool.multiplier"],
    "15.7": [W + "lower", W + "balanced", W + "attained"],
    "15.17": [S + "star"],
    "15.18": [S + "forest", S + "Forest.bound"],
    "21.1": [A + "calibration_nullspace_minimax", H + "response_gap", H + "response_swap"],
}

# Keep the same notation as the source whenever possible.
COMPARE = {
    "15.1": "Use the full set of d coordinates. Identify p and q with the two transformed "
            "diagonals and t with the sum of the singular values. Which premise needs the "
            "nuclear norm inequality? Look for a single attaining matrix and for the error at "
            "retained widths 0 and d.",
    "U.5": "Fix one cut. Use b for its row count, c for its private dimension and q for the "
           "floor of the moment order. Try c = 0 and s > b. Check divergence at equality in "
           "the tail argument separately. Order zero is a question of rank.",
    "14.2": "Map the 2k readings to the coefficient list. Derive the signs and the two "
            "multiplicities. Check h = 0, even k with h = k/2 and a different maximizing "
            "error vector for each pair.",
    "18.2": "Put T = n + 1 and r = ρ². Read the definitions of gain, threshold and risk "
            "in Practitioner.lean. Check equality at the first crossing. Which assumptions "
            "on noise would be needed to derive risk from the observations?",
    "1.1": "X is the admissible domain. Try an unused reading. The bound for a pair allows "
           "a pseudometric. The worst-error statement quantifies over every real upper bound. "
           "How should it be read if the errors are unbounded?",
    "1.2": "The first failing stage is n + 1. Confirm both inputs at stage n are reachable "
           "and the universal claim covers every prefix through n. F 0 need only determine T.",
    "16.1": "Substitute the printed quadratic form for Q and pull back the displacement by "
            "the inverse of G. Compare both set inclusions when two codewords tie.",
    "17.3": "Use the same feasible set for both minimizers. Spell out the supremum as a "
            "pointwise uniform bound and check the convention when errors are unbounded.",
}


def printed_statements():
    statements = {}
    for path in sorted(BOOK.glob("PART_*.md")) + sorted((BOOK / "companion").glob("*.md")):
        src = path.read_text(encoding="utf-8")
        for m in re.finditer(r"^> \*\*(?:Theorem (\d+\.\d+)\b|The Gaussian family rule)"
                             r"[^\n]*(?:\n>[^\n]*)*", src, re.M):
            num = m[1] or "U.5"
            if num in statements:
                raise ValueError(f"Duplicate printed statement {num}")
            start = 1 + src.count("\n", 0, m.start())
            statements[num] = (path.relative_to(BOOK.parent), start, m[0])
    return statements


def write_review(out, report, version, sources):
    """Emit a working copy only after the complete audit has passed."""
    printed = printed_statements()
    index = BOOK / "reference" / "THEOREMS.md"
    rows = re.findall(r"^\| \[([\dU]+\.\d+)\]\(([^)]+)\) \| "
                      r"(Fully verified|Partly verified|On paper) \| (.+) \|$",
                      index.read_text(encoding="utf-8"), re.M)
    record = {n: (url, status, scope) for n, url, status, scope in rows}
    if set(printed) != set(record) or len(record) != len(rows) or not printed:
        raise ValueError("Printed statements and proof index disagree")
    # Only a direct proof link in the scope column promises a local replay.
    sources = set(sources)
    proof = re.compile(rf"\]\({re.escape(REPO)}/blob/main/((?:formal|labs)/[^)]+\.lean)\)")
    linked = set()
    for n, (_, status, scope) in record.items():
        paths = {BOOK.parent / p for p in proof.findall(scope)}
        if not paths:
            continue
        linked.add(n)
        if status == "On paper":
            raise ValueError(f"Public proof linked for an on-paper result: {n}")
        if not paths <= sources:
            raise ValueError(f"Proof link for {n} is outside this audit: {paths - sources}")
    if linked != set(STEPS):
        raise ValueError(f"Check public proof links and Lean names for {linked ^ set(STEPS)}")

    types = {}
    selected = {s for group in STEPS.values() for s in group}
    for m in re.finditer(r"^STATEMENT (\S+) (\#\[.*?\])\n(.*?)\nEND STATEMENT$", report, re.M | re.S):
        if m[1] not in selected:
            continue
        if m[1] in types:
            raise ValueError(f"Ambiguous declaration {m[1]}")
        types[m[1]] = (m[2], m[3])

    # An edited checkout or a source archive need not correspond to any public commit.
    revision = ""
    try:
        def git(*args):
            return subprocess.check_output(["git", *args], cwd=BOOK.parent, text=True,
                                           stderr=subprocess.DEVNULL).strip()
        if Path(git("rev-parse", "--show-toplevel")).resolve() == BOOK.parent and not git(
                "status", "--porcelain", "--", "formal", "labs", "book"):
            revision = git("rev-parse", "HEAD")
    except (OSError, subprocess.CalledProcessError):
        pass

    draft = [n for n, (_, status, _) in record.items() if status == "On paper"]
    separate = [n for n in record if n not in STEPS and n not in draft]
    result = ["# Hidden Information · Statement review",
              "Compare each printed claim with the types Lean reports. Read the definitions "
              "and conventions at the chapter link first. Record any missing case, stronger "
              "assumption or weaker conclusion before approving a proof. This sheet records "
              "no approvals.",
              f"This audit supplies types for **{len(STEPS) - 1} numbered statements and U.5**. "
              f"**{len(separate)} other results** have checks from separate runs. "
              "Scope notes summarize all runs. Only the types displayed below come from this audit.",
              f"`{version}`",
              f"[Source revision {revision[:12]}]({REPO}/tree/{revision})" if revision else
              "Working copy. Use the source hashes at the end to identify these files.",
              "For each displayed type the axiom list includes dependencies. The module audit "
              "also checked private and generated declarations. The pretty printer can hide "
              "coercions. Inspect `#print` with `pp.all` if a type is ambiguous.",
              "## Review order", " · ".join(f"[{n}](#review-{n.replace('.', '-').lower()})"
                                          for n in STEPS)]
    for n, names in STEPS.items():
        url, status, scope = record[n]
        path, line, body = printed[n]
        label = f"{path.as_posix()} line {line}"
        if revision:
            label = f"[{label}]({REPO}/blob/{revision}/{path.as_posix()}#L{line})"
            scope = scope.replace(f"{REPO}/blob/main/", f"{REPO}/blob/{revision}/")
        result.append(f'<a id="review-{n.replace(".", "-").lower()}"></a>')
        result.extend([f"## Review {n}", f"**{status}** · [Read in context]({url}) · {label}",
                       body, scope])
        if n in COMPARE:
            result.append(COMPARE[n])
        for name in names:
            if name not in types:
                raise ValueError(f"No compiled statement found for {n}, {name}")
            axioms, typ = types[name]
            result.extend([f"**`{name}`**", f"```lean\n{typ}\n```", f"Axioms `{axioms}`"])
        result.extend(["- [ ] Compare definitions, variables, domains and quantifiers.\n"
                       "- [ ] Compare hypotheses, conclusions, directions and equality cases.\n"
                       "- [ ] Check the proof dependencies and the outstanding steps above.",
                       "Reviewer, revision, decision and remaining obligations ___________________"])
    for title, group in (("Checked in separate runs", separate), ("On paper", draft)):
        if group:
            result.append(f"## {title}")
            result.append("\n".join(f"- [{n}]({record[n][0]}) · {record[n][1]} · {record[n][2]}"
                                    for n in group))
    result.append("## SHA-256 of the sources")
    paths = sources | {BOOK.parent / p for p, _, _ in printed.values()} | {index}
    result.append("```text\n" + "\n".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(BOOK.parent).as_posix()}"
        for p in sorted(paths)) + "\n```")
    with out.open("x", encoding="utf-8") as f:
        f.write("\n\n".join(result) + "\n")
