# Publishing DeepForge

Use the existing Git history and a reviewed pull request. Do not overwrite existing PyPI distribution files.

## Release checklist

1. Check the actual published versions at https://pypi.org/project/deepforge-research-toolkit/#history and select an unused version higher than the latest published version.
2. Synchronize the version in `pyproject.toml`, `src/deepforge/__init__.py` and the changelog.
3. Run the test suite, build the wheel and source distribution, and inspect the packaged description.
4. Require successful CI and strict Twine validation before merging the release.
5. In GitHub Actions, run **Package and publish** on main with target `testpypi` if desired, then target `pypi` after approval. Use the configured trusted publisher; never commit credentials.
6. Verify the actual published version, description and release files on PyPI, and install the exact version in a fresh environment to smoke-test the CLI and import.
7. Create the matching GitHub release/tag only after verifying the published package.

The README describes installation from the official package index separately from development installation. Do not hard-code a pre-publication statement in the package description. Earlier published metadata is a historical snapshot and cannot be overwritten through README edits.

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m pip install build twine
python -m build
python -m twine check --strict dist/*
```
