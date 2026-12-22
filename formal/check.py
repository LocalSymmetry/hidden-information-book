#!/usr/bin/env python3
"""Compile the book's Lean sources and inspect transitive axioms in the resulting modules.

Run python3 formal/check.py --mathlib /path/to/mathlib4 at the repository root.
Use --list for dependencies, --statements for public theorem types, or --review file.md
for the printed statements and selected types in one working copy.
No downloads. See NEON.md for the tested toolchain and the separate statement review.
"""

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = ("propext", "Classical.choice", "Quot.sound")

# Import the compiled modules into a separate file. This keeps Lean imports and
# compiler settings in the files under test unchanged. collectAxioms is the
# operation behind #print axioms. Reading moduleData includes private helpers.
AUDIT = r"""
open Lean in
run_cmd do
  let env ← getEnv
  let allowed : List Name := [@ALLOWED@]
  for mod in [@MODULES@] do
    let some idx := env.getModuleIdx? mod | throwError "Module not loaded: {mod}"
    let decls := env.header.moduleData[idx.toNat]!.constants
    let mut proofs := 0
    for decl in decls do
      if decl.isAxiom then throwError "Local axiom: {decl.name}"
      if decl.isTheorem then proofs := proofs + 1
      let axioms ← collectAxioms decl.name
      for ax in axioms do
        unless allowed.contains ax do
          throwError "Unexpected axiom {ax} in {decl.name}"
      if @VERBOSE@ then IO.println s!"{decl.name} {axioms}"
      if @STATEMENTS@ && decl.isTheorem && !decl.name.isInternal && !isPrivateName decl.name then
        let typ ← Lean.Elab.Command.liftTermElabM do
          Lean.Meta.ppExpr decl.type
        IO.println s!"STATEMENT {decl.name} {axioms}\n{typ}\nEND STATEMENT"
    if proofs == 0 then throwError "No theorem in {mod}"
    IO.println s!"AUDITED {mod} {decls.size} declarations, {proofs} proof constants"
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mathlib", required=True, type=Path, help="prepared mathlib4 checkout")
    parser.add_argument("--list", action="store_true", help="show dependencies of all constants")
    parser.add_argument("--statements", action="store_true",
                        help="show public theorem types from the compiled modules")
    parser.add_argument("--review", type=Path, metavar="FILE.md",
                        help="write a statement review sheet after a successful audit")
    args = parser.parse_args()
    if args.review and args.review.exists():
        parser.error(f"Choose a new path for the review, {args.review} already exists")
    mathlib = args.mathlib.resolve()
    if not (mathlib / "lean-toolchain").is_file():
        parser.error(f"Missing lean-toolchain under {mathlib}")
    sources = sorted(p for name in ("formal", "labs")
                     for p in (ROOT / name).rglob("*.lean") if ".lake" not in p.parts)
    if not sources:
        parser.error("No Lean sources found")
    version = subprocess.check_output(["lake", "env", "lean", "--version"],
                                      text=True, cwd=mathlib).strip()
    print(version, flush=True)
    lib = subprocess.check_output(["lake", "env", "printenv", "LEAN_PATH"],
                                  text=True, cwd=mathlib).strip()
    binary = subprocess.check_output(["lake", "env", "which", "lean"],
                                     text=True, cwd=mathlib).strip()
    with tempfile.TemporaryDirectory(prefix="hidden-information-") as tmp:
        path = Path(tmp)
        env = {**os.environ, "LEAN_PATH": os.pathsep.join([tmp, lib])}
        modules = []

        def run(*argv):
            ret = subprocess.run([binary, *argv], cwd=mathlib, env=env, text=True,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if ret.returncode or re.search(r"\bwarning:.*\bsorry\b", ret.stdout):
                raise SystemExit(ret.stdout or f"Lean failed to compile {argv[-1]}")
            return ret.stdout

        for number, source in enumerate(sources):
            name = f"Book{number:02}_{source.stem}"
            modules.append(name)
            print(name, source.relative_to(ROOT), flush=True)
            target = path / (name + ".lean")
            shutil.copyfile(source, target)
            output = run("--root=" + tmp, "-o", str(target.with_suffix(".olean")), str(target))
            if "warning:" in output:
                print(output)
        driver = path / "Inspect.lean"
        imports = "".join(f"import {name}\n" for name in modules)
        quoted = lambda names: ", ".join("`" + name for name in names)
        driver.write_text("import Lean\n" + imports + AUDIT.replace("@MODULES@", quoted(modules))
                          .replace("@ALLOWED@", quoted(ALLOWED))
                          .replace("@VERBOSE@", "true" if args.list else "false")
                          .replace("@STATEMENTS@", "true" if args.statements or args.review else "false"),
                          encoding="utf-8")
        report = run("--root=" + tmp, str(driver))
        if re.findall(r"^AUDITED (\w+) ", report, re.M) != modules:
            raise SystemExit("Incomplete module report\n" + report)
        if args.review and not args.statements:
            print(re.sub(r"^STATEMENT .*?\nEND STATEMENT\n", "", report, flags=re.M | re.S).rstrip())
        else:
            print(report.rstrip())
        print("Axiom audit passed. Allowed dependencies:", ", ".join(ALLOWED))
        if args.review:
            from review import write_review
            write_review(args.review, report, version, sources)
            print("Statement review written to", args.review)


if __name__ == "__main__":
    main()
