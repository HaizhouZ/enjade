"""Validate local links in current public docs/contracts, not historical evidence."""

from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

root = Path(__file__).resolve().parents[1]
files = [root / "README.md", *sorted((root / "docs").glob("*.md"))]
for directory in ("docs/contracts", "docs/math"):
    files.extend(sorted((root / directory).glob("*.md")))
files.extend(sorted((root / "tests").rglob("README.md")))
errors = []
for path in files:
    text = path.read_text()
    for match in re.finditer(r"\]\(([^\s)]+)\)", text):
        link = urlsplit(match[1])
        if link.scheme or link.netloc or not link.path:
            continue
        target = (path.parent / unquote(link.path)).resolve()
        if not target.exists():
            errors.append(f"{path.relative_to(root)}: {match[1]}")
if errors:
    raise SystemExit("Broken local links:\n" + "\n".join(errors))
print(f"PASS local links in {len(files)} maintained documents")
