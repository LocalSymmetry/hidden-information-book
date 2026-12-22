#!/usr/bin/env python3
"""run_all_book_labs.py · Extract and execute every Python lab embedded in the two volumes."""
from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

BOOK_MD = Path(__file__).resolve().parent.parent / "book" / "BOOK_HIDDEN_INFORMATION_COMPLETE.md"


def main() -> None:
    sources = [BOOK_MD, BOOK_MD.with_name("RESEARCH_COMPANION.md")]
    text = "\n".join(path.read_text(encoding="utf-8") for path in sources)
    blocks = re.findall(r'<a id="lab-([a-i])"></a>\s*```python\n(.*?)```', text, flags=re.DOTALL)
    if sorted(k for k, _ in blocks) != list("abcdefghi") or text.count("```python\n") != 9:
        raise SystemExit("Expected exactly one copy of labs A through I across the two volumes.")
    print(f"Found {len(blocks)} Python labs across the two volumes")
    for idx, code in sorted(blocks):
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(code)
            tpath = Path(tf.name)
        try:
            proc = subprocess.run([sys.executable, "-X", "utf8", str(tpath)], capture_output=True, text=True, timeout=30)
            if proc.returncode != 0:
                print(f"[FAIL] Lab {idx.upper()}:\n{proc.stderr}")
                sys.exit(1)
            out = proc.stdout.strip().replace("\n", " | ")
            print(f"[PASS] Lab {idx.upper()}: {out}")
        finally:
            tpath.unlink(missing_ok=True)
    print(f"ALL {len(blocks)}/{len(blocks)} EMBEDDED BOOK LABS PASSED.")


if __name__ == "__main__":
    main()
