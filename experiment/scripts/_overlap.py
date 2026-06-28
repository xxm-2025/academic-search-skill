import re
from pathlib import Path
txt = Path(__file__).resolve().parent.parent / "generated" / "rw_nomcp_glm51.md"
txt = txt.read_text()
parts = re.split(r"\n(?=## keg_)", txt)

def cites(t):
    s = set()
    for m in re.finditer(r"([A-Z][A-Za-z\.\-]+)\s+et al\.?,?\s*\(?(\d{4})", t):
        s.add(m.group(1))
    for m in re.finditer(r"\(([A-Z][A-Za-z\.\-]+) et al\.,?\s*(\d{4})", t):
        s.add(m.group(1))
    return s

print("paper    GT  gen  capGT  genOnly  chars")
for p in parts:
    m = re.match(r"## (keg_\d+)", p)
    if not m:
        continue
    pid = m.group(1)
    g = re.search(r"### glm-5.1 NO-MCP generation.*?\n\n(.*?)\n<details>", p, re.S)
    gen = g.group(1) if g else ""
    gt = re.search(r"```text\n(.*?)\n```", p, re.S)
    GTt = gt.group(1) if gt else ""
    G, Gen = cites(GTt), cites(gen)
    cm = re.search(r"gen=(\d+) chars", p)
    print("%-8s %3d  %3d   %3d     %3d    %5s" % (pid, len(G), len(Gen), len(Gen & G), len(Gen - G), cm.group(1)))
