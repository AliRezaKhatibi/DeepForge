"""Verify the proposed DeepForge release against the official PyPI index."""
import ast
import json
from pathlib import Path
import tomllib
from urllib.request import Request, urlopen

from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
name = project["name"]
candidate = Version(project["version"])
module = ast.parse((ROOT / "src/deepforge/__init__.py").read_text(encoding="utf-8"))
versions = [
    ast.literal_eval(node.value)
    for node in module.body
    if isinstance(node, ast.Assign)
    and any(isinstance(target, ast.Name) and target.id == "__version__" for target in node.targets)
]
if versions != [str(candidate)]:
    raise SystemExit("Package and import versions are inconsistent.")
if f"## {candidate} " not in (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"):
    raise SystemExit("Candidate version is missing from the changelog.")
request = Request(
    f"https://pypi.org/pypi/{name}/json",
    headers={"Accept": "application/json", "User-Agent": "DeepForge-release-preflight/1.0"},
)
with urlopen(request, timeout=30) as response:
    data = json.load(response)
if data["info"]["name"].lower().replace("_", "-") != name:
    raise SystemExit("Unexpected package identity.")
published = [Version(version) for version in data["releases"]]
if not published:
    raise SystemExit("No release history returned; manual verification required.")
latest = max(published)
print(f"Official PyPI latest recorded release: {latest}; candidate: {candidate}")
if candidate <= latest:
    raise SystemExit("Candidate must be newer than every existing PyPI release.")
print("Version preflight passed.")
