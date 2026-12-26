"""include/spear_champions.h must compile as C99 with -Wall -Werror, every champion called.

The vendored header is synced from superspear by tools/champions_sync.py, but
nothing in this repo ever compiled it - a broken champion would slip through.
"""
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
HEADER = ROOT / "include" / "spear_champions.h"


def _cc():
    for name in ("gcc", "cc", "clang"):
        p = shutil.which(name)
        if p:
            return p
    return None


@pytest.mark.skipif(not HEADER.exists(), reason="vendored champions header missing")
def test_champions_header_compiles(tmp_path):
    cc = _cc()
    if not cc:
        pytest.skip("no C compiler")
    sigs = re.findall(r"static inline double spear_(\w+)\(([^)]*)\)", HEADER.read_text(encoding="utf-8"))
    assert len(sigs) > 100  # the vendored registry is large; a parse regression must not pass silently
    calls = "\n".join(
        "  sink += spear_%s(%s);" % (name, ", ".join("0.5" for _ in [p for p in params.split(",") if p.strip()]))
        for name, params in sigs
    )
    src = tmp_path / "t.c"
    src.write_text(
        '#include "spear_champions.h"\n'
        "int main(void) {\n"
        "  volatile double sink = 0;\n"
        f"{calls}\n"
        "  (void)sink;\n"
        "  return 0;\n"
        "}\n",
        encoding="ascii",
    )
    exe = tmp_path / ("t.exe" if os.name == "nt" else "t")
    cmd = [cc, "-std=c99", "-Wall", "-Werror", "-O1", f"-I{ROOT / 'include'}", str(src), "-lm", "-o", str(exe)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, f"compile failed:\n{r.stderr}"
    subprocess.run([str(exe)], check=True)  # calling every champion must not crash
