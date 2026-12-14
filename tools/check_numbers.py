"""Check that every ``\\cnum{key}`` of the course has a computed value.

``python tools/check_numbers.py`` lists the keys that the chapters (of the course
and of the Essentials) use but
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
    for tex in sorted([*(COURSE / "chapters").glob("*.tex"),
                       *(COURSE / "essentials").glob("*.tex")]):
        used |= set(re.findall(r"\\cnum\{([^}]*)\}", tex.read_text()))
    values: dict[str, str] = {}
    status = 0
    for num in sorted((COURSE / "figures").glob("numbers-*.tex")):
        for key, value in re.findall(r"\\csname cnum@([^\\]*)\\endcsname\{(.*)\}$",
                                     num.read_text(), flags=re.M):
            if values.get(key, value) != value:
                print(f"defined twice, differently: {key} ({values[key]}, {value})")
                status = 1
            values[key] = value
    defined = set(values)
    missing = sorted(used - defined)
    for key in missing:
        print("missing:", key)
    for key in sorted(defined - used):
        print("unused:", key)
    return 1 if missing else status


if __name__ == "__main__":
    sys.exit(main())
