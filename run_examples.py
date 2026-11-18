from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path
from typing import List, Optional

from validate_delaunay import process_file

EXAMPLES_DIR = Path(__file__).parent / "examples"


def expected_code(name: str) -> Optional[str]:
    if name.startswith("ok_"):
        return None
    return name[:-4].split("_", 1)[1]


def main() -> int:
    failures: List[str] = []
    files = sorted(EXAMPLES_DIR.glob("*.txt"))
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for src in files:
            copy = work / src.name
            shutil.copy2(src, copy)
            error = process_file(copy, work / "Done", work / "Failed")
            want = expected_code(src.name)
            got = None if error is None else error.code
            ok = want == got
            if ok and error is not None:
                header = (work / "Failed" / src.name).read_bytes().split(b"\n", 1)[0].decode("utf-8")
                ok = header.startswith(f"[VALIDATION_FAILED: {want} ")
                body = (work / "Failed" / src.name).read_bytes().split(b"\n", 1)[1]
                ok = ok and body == src.read_bytes()
            if ok and error is None:
                ok = (work / "Done" / src.name).read_bytes() == src.read_bytes()
            print(f"{'PASS' if ok else 'FAIL'}  {src.name}  expected={want} got={got}")
            if not ok:
                failures.append(src.name)
    print(f"{len(files) - len(failures)}/{len(files)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
