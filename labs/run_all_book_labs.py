#!/usr/bin/env python3
"""run_all_book_labs.py · Extract and execute every Python lab embedded in book/BOOK_HIDDEN_INFORMATION_COMPLETE.md."""
from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

BOOK_MD = Path(__file__).resolve().parent.parent / "book" / "BOOK_HIDDEN_INFORMATION_COMPLETE.md"


def main() -> None:
    text = BOOK_MD.read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", text, flags=re.DOTALL)
    print(f"Found {len(blocks)} executable Python lab blocks in {BOOK_MD.name}")
    for idx, code in enumerate(blocks, start=1):
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(code)
            tpath = Path(tf.name)
        try:
            proc = subprocess.run([sys.executable, "-X", "utf8", str(tpath)], capture_output=True, text=True, timeout=30)
            if proc.returncode != 0:
                print(f"[FAIL] Lab block {idx}:\n{proc.stderr}")
                sys.exit(1)
            out = proc.stdout.strip().replace("\n", " | ")
            print(f"[PASS] Lab block {idx}: {out}")
        finally:
            tpath.unlink(missing_ok=True)
    print(f"ALL {len(blocks)}/{len(blocks)} EMBEDDED BOOK LABS PASSED.")


if __name__ == "__main__":
    main()
