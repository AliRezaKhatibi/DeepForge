"""Reject misleading publication wording in source and built metadata."""
from email import policy
from email.parser import BytesParser
from pathlib import Path
import re
import sys
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = (
    r"\b(?:not\s+(?:(?:yet|currently|officially)\s+)*published|unpublished)\s+(?:on|to|in)\s+pypi\b",
    r"\bpypi\s+publication\s+is\s+not\s+(?:yet\s+)?available\b",
    r"\bnot\s+(?:yet\s+)?available\s+(?:on|from|via)\s+pypi\b",
    r"\bif\s+it\s+is\s+not\s+yet\s+available\b",
)


def check_text(text, name):
    for pattern in PATTERNS:
        if re.search(pattern, text, flags=re.IGNORECASE):
            raise AssertionError(f"Misleading publication wording in {name}")
    if "https://pypi.org/project/deepforge-research-toolkit/" not in text:
        raise AssertionError(f"Missing official PyPI project link in {name}")


def check_sources():
    check_text((ROOT / "README.md").read_text(encoding="utf-8"), "README.md")
    for path in (ROOT / "examples").glob("*.ipynb"):
        import json
        notebook = json.loads(path.read_text(encoding="utf-8"))
        for cell in notebook["cells"]:
            if cell.get("cell_type") == "markdown":
                source = "".join(cell.get("source", []))
                for pattern in PATTERNS:
                    if re.search(pattern, source, flags=re.IGNORECASE):
                        raise AssertionError(f"Misleading publication wording in {path.name}")


def check_artifact(path):
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as archive:
            names = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
            if len(names) != 1:
                raise AssertionError(f"Unexpected wheel metadata count: {path}")
            raw = archive.read(names[0])
    else:
        with tarfile.open(path, "r:gz") as archive:
            names = [name for name in archive.getnames() if name.count("/") == 1 and name.endswith("/PKG-INFO")]
            if len(names) != 1:
                raise AssertionError(f"Unexpected sdist metadata count: {path}")
            stream = archive.extractfile(names[0])
            if stream is None:
                raise AssertionError(f"Missing metadata: {path}")
            raw = stream.read()
    metadata = BytesParser(policy=policy.default).parsebytes(raw)
    check_text(metadata.get_payload(), str(path))


if __name__ == "__main__":
    check_sources()
    for arg in sys.argv[1:]:
        check_artifact(Path(arg))
    print("Publication documentation checks passed.")
