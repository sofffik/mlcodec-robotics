"""Do all relative links and anchors in the Markdown files lead somewhere?     python docs/check_links.py"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def anchors(path):
    heads = re.findall(r"^#+ (.+)$", re.sub(r"```.*?```", "", path.read_text(encoding="utf8"), flags=re.S), re.M)
    return {re.sub(r"[^\w\- ]", "", h.strip().lower()).replace(" ", "-") for h in heads}


bad = []
files = [p for p in ROOT.rglob("*.md") if not {"node_modules", ".git", "build"} & set(p.relative_to(ROOT).parts)]
for f in files:
    text = re.sub(r"```.*?```", "", f.read_text(encoding="utf8"), flags=re.S)
    for link in re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'(?:src|srcset)="([^"]+)"', text):
        if re.match(r"[a-z]+:", link):
            continue
        name, _, anchor = link.partition("#")
        to = (f.parent / name).resolve() if name else f
        if not to.exists():
            bad.append(f"{f.relative_to(ROOT)}: {link} does not exist")
        elif anchor and to.suffix == ".md" and anchor not in anchors(to):
            bad.append(f"{f.relative_to(ROOT)}: no heading #{anchor}")
print("\n".join(bad) or f"{len(files)} files, all links lead somewhere")
sys.exit(bool(bad))
