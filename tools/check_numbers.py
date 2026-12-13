"""Check that every ``\\cnum{key}`` of the course has a computed value.

``python tools/check_numbers.py`` lists the keys that the chapters use but
that no ``course/figures/numbers-*.tex`` defines (run
``tools/course_figures.py`` first), and the keys defined but never used.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

COURSE = Path(__file__).resolve().parent.parent / "course"


def main() -> int:
    used = set()
    for tex in sorted((COURSE / "chapters").glob("*.tex")):
        used |= set(re.findall(r"\\cnum\{([^}]*)\}", tex.read_text()))
    defined = set()
    for num in sorted((COURSE / "figures").glob("numbers-*.tex")):
        defined |= set(re.findall(r"\\csname cnum@([^\\]*)\\endcsname", num.read_text()))
    missing = sorted(used - defined)
    for key in missing:
        print("missing:", key)
    for key in sorted(defined - used):
        print("unused:", key)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
